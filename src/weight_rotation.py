"""Measure V2's 4-bit RTN on systematic rows from the five original merged adapters."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

from mnli_pilot import PROJECTIONS
from quant import _hadamard_blocks, apply_rtn

REVISION = 'da87bfb608c14b7cf20ba1ce41287e8de496c0cd'
BASE_SHA = 'cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba'
ADAPTERS = {
    42: '07ce4188b3c12a27c092702ff2426184b3ea64dabc39cbeb18ffd0ae47b24d34',
    43: 'd514832737521bd3d1955615c9aa1982b2382d6d8df9c4deb865d374a6c29799',
    44: 'eb4e2974e7f10125ad97a3f5bc08ef274a97e39e37fcaee97ca8c0c75d40bba3',
    45: '35de85e9541a617b9d3207b77769911fcc3832353e94c757a837e6fe8720492d',
    46: 'ba001cbbaee21dbd67b3c7de5eac76872aacf6710594dff56b2f1ef609492830',
}
ROWS = 32
OUT = Path(__file__).resolve().parents[1] / 'results' / 'weight_rotation.json'


def verify(path, expected):
    with path.open('rb') as source:
        if hashlib.file_digest(source, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected checkpoint: {path}')


def merged_rows(base, adapter):
    weights, indices, population = {}, {}, {}
    for key in sorted(base.keys()):
        if not key.endswith('.weight') or key.split('.')[-2] not in PROJECTIONS:
            continue
        name = key.removesuffix('.weight')
        matrix = base.get_tensor(key)
        n = matrix.shape[0]
        # Midpoint of each of 32 equal intervals. Each selected row is complete.
        ix = (2 * torch.arange(ROWS) + 1) * n // (2 * ROWS)
        w = matrix[ix].clone()
        assert w.dtype == torch.bfloat16
        if name.endswith(('.q_proj', '.v_proj')):
            prefix = 'base_model.model.' + name
            a = adapter.get_tensor(prefix + '.lora_A.weight')
            b = adapter.get_tensor(prefix + '.lora_B.weight')
            assert a.dtype == b.dtype == torch.float32 and a.shape[0] == 8
            # Original PEFT merge uses a FP32 delta with alpha/r=16/8 and stores BF16.
            w.add_((b[ix] @ a) * 2)
        weights[name], indices[name], population[name] = w, ix, n
    assert len(weights) == 196
    return weights, indices, population


def peaks(values, group_width):
    groups = values.reshape(-1, group_width)
    return groups.abs().amax(dim=1) / groups.square().mean(dim=1).sqrt()


def typical_example(candidates, weights, indices):
    target = torch.stack([torch.cat([c[i] for c in candidates]).quantile(.5) for i in (1, 2)])
    best = math.inf
    for name, before, after, signs in candidates:
        dist = (before - target[0]).square() + (after - target[1]).square()
        j = int(dist.argmin())
        if float(dist[j]) >= best:
            continue
        best = float(dist[j])
        w = weights[name].double()
        ri, bi = divmod(j, w.shape[1] // 128)
        original = w[ri].reshape(-1, 128)[bi]
        rotated = _hadamard_blocks(original * signs, 128) / math.sqrt(128)
        rms = original.square().mean().sqrt()
        sample = dict(seed=42, draw=0, module=name, row=int(indices[name][ri]), block=bi,
                      rms=float(rms), median_peaks=target.tolist(),
                      before=(original / rms).tolist(), after=(rotated / rms).tolist())
    return sample


def measure(weights, indices, population, seed, setting, draw):
    layers = {n: SimpleNamespace(weight=torch.empty_like(w)) for n, w in weights.items()}
    # Reuse the production path, including the inverse rotation and final BF16 cast.
    apply_rtn(layers, weights, 'rtn_asym', setting, 4, draw)
    rng = None if draw is None else torch.Generator().manual_seed(draw)
    candidates = []
    less_peak = groups = modules_lower = 0
    error = energy = 0.0
    for name, source in weights.items():  # sorted exactly as in apply_rtn
        w = source.double()
        width = w.shape[1]
        block, group, count = (128, 128, 128) if setting == 'g128' else (1024, width, width)
        before = peaks(w, group)
        after = before
        if rng is not None:
            signs = 2 * torch.randint(2, (count,), generator=rng) - 1
            signed = (w.reshape(-1, count) * signs).reshape_as(w)
            z = _hadamard_blocks(signed, block) / math.sqrt(block)
            torch.testing.assert_close(w.square().sum(1), z.square().sum(1), rtol=1e-12, atol=1e-13)
            after = peaks(z, group)
            if seed == 42 and setting == 'g128' and draw == 0:
                candidates.append((name, before, after, signs))
        # Row expansion gives the wide and narrow matrices their original weight counts.
        expansion = population[name] / ROWS
        energy += float(w.square().sum()) * expansion
        error += float((layers[name].weight.double() - w).square().sum()) * expansion
        less_peak += int((after < before).sum())
        groups += before.numel()
        modules_lower += int(after.quantile(.5) < before.quantile(.5))
    metrics = dict(seed=seed, setting=setting, draw=draw, relative_error=math.sqrt(error / energy),
                   groups=groups, lower_peak=less_peak, modules_with_lower_median=modules_lower)
    return metrics, typical_example(candidates, weights, indices) if candidates else None


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path, help='Pinned Qwen3-0.6B-Base model.safetensors')
    parser.add_argument('adapters', type=Path, nargs=5, help='Original adapter_model.safetensors, seeds 42–46 in order')
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('highest')
    verify(args.base, BASE_SHA)
    report = dict(base_revision=REVISION, base_sha256=BASE_SHA, adapter_sha256=ADAPTERS,
                  sampled_rows_per_projection=ROWS, results=[])
    with safe_open(str(args.base), framework='pt') as base:
        for (seed, digest), path in zip(ADAPTERS.items(), args.adapters, strict=True):
            verify(path, digest)
            with safe_open(str(path), framework='pt') as adapter:
                weights, indices, population = merged_rows(base, adapter)
            report['projections'] = len(weights)
            report['sampled_weights_per_model'] = sum(w.numel() for w in weights.values())
            for setting in ('g128', 'per_channel'):
                for draw in (None, 0, 1, 2):
                    metrics, sample = measure(weights, indices, population, seed, setting, draw)
                    report['results'].append(metrics)
                    if sample is not None:
                        report['example'] = sample
            print(f'Checked seed {seed}', flush=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
