"""Check signed weight distributions by input coordinate, using V2 seed 42 and draw 0."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from mnli_pilot import PROJECTIONS
from quant import _hadamard_blocks
from weight_rotation import ADAPTERS, BASE_SHA, verify

# Fixed before measurement: the previous figure's key matrix and the gate matrix
# of the tenth FFN, matching the depth and input side discussed in QuaRot Fig. 1.
EXAMPLES = ('model.layers.17.self_attn.k_proj', 'model.layers.9.mlp.gate_proj')
QUANTILES = [0.0, 0.01, 0.25, 0.75, 0.99, 1.0]


def bands(weight):
    # One distribution per input coordinate; all output rows contribute equally.
    return np.quantile(weight.numpy().T.copy(), QUANTILES, axis=1, overwrite_input=True)


def describe(values):
    low, p01, p25, p75, p99, high = values
    return {
        'peak': float(max(-low.min(), high.max())),
        'typical_peak': float(np.median(np.maximum(-low, high))),
        'central98_width': float(np.median(p99 - p01)),
        'iqr_width': float(np.median(p75 - p25)),
    }


@torch.no_grad()
def measure(base_path, adapter_path, output):
    verify(base_path, BASE_SHA)
    verify(adapter_path, ADAPTERS[42])
    summaries = []
    examples = {}
    rng = torch.Generator().manual_seed(0)
    with safe_open(str(base_path), framework='pt') as base, safe_open(str(adapter_path), framework='pt') as adapter:
        for key in sorted(base.keys()):
            if not key.endswith('.weight') or key.split('.')[-2] not in PROJECTIONS:
                continue
            name = key.removesuffix('.weight')
            original = base.get_tensor(key).clone()
            if name.endswith(('.q_proj', '.v_proj')):
                prefix = 'base_model.model.' + name
                a = adapter.get_tensor(prefix + '.lora_A.weight')
                b = adapter.get_tensor(prefix + '.lora_B.weight')
                original.add_((b @ a) * 2)
            original = original.double()
            rms = float(original.square().mean().sqrt())
            signs = 2 * torch.randint(2, (128,), generator=rng) - 1
            signed = (original.reshape(-1, 128) * signs).reshape_as(original)
            rotated = _hadamard_blocks(signed, 128) / math.sqrt(128)
            torch.testing.assert_close(original.square().sum(1), rotated.square().sum(1), rtol=1e-12, atol=1e-13)
            before = bands(original) / rms
            after = bands(rotated) / rms
            row = {'module': name, 'output_rows': original.shape[0], 'input_width': original.shape[1]}
            for side, result in [('before', before), ('after', after)]:
                row.update({f'{side}_{k}': v for k, v in describe(result).items()})
            summaries.append(row)
            if name in EXAMPLES:
                examples[name] = {'original_rms': rms, 'before': before, 'after': after}
    assert len(summaries) == 196 and set(examples) == set(EXAMPLES)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'weight_band_summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=summaries[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(summaries)
    np.savez_compressed(output / 'weight_bands.npz', quantiles=QUANTILES,
                        **{f'{name}.{side}': value for name, data in examples.items() for side, value in data.items()})
    for row in summaries:
        if row['module'] in EXAMPLES:
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('adapter42', type=Path)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'results')
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('highest')
    measure(args.base, args.adapter42, args.out)
