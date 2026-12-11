"""Weight-only GPTQ for the seven dense decoder projections of Qwen3-0.6B-Base."""

import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

from study_data import REV as MODEL_REVISION


C4_REVISION = "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
C4_SHARD = "en/c4-train.00000-of-01024.json.gz"
CALIBRATION_SEED = 0
QUANTIZATION = {"bits": 4, "group_size": 128, "block_size": 128, "damping_fraction": 0.01,
                "activation_reordering": False, "scale": "asymmetric rowwise min-max including zero",
                "hessian_accumulation": "float32; TF32 disabled", "weight_arithmetic": "float64",
                "within_decoder_layer": "one pre-quantization activation pass for all projections",
                "between_decoder_layers": "propagate quantized output to next layer"}


def cache_root(directory=None):
    fallback = Path.home() / ".cache" / "mnli-v2-gptq"
    path = Path(directory or os.environ.get("V2_GPTQ_CACHE", fallback))
    path.mkdir(parents=True, exist_ok=True)
    return path


def token_digest(tokens):
    return hashlib.sha256(tokens.cpu().to(torch.int32).contiguous().numpy().astype("<i4").tobytes()).hexdigest()


def load_calibration(tokenizer, cache_dir=None):
    """Sample one reproducible C4 shard per GPTQ's public datautils.get_c4 protocol."""
    # Reference for random document selection and random contiguous token offsets:
    # https://github.com/IST-DASLab/gptq/blob/main/datautils.py
    cache = cache_root(cache_dir)
    tokens_path, manifest_path = cache / "c4_windows.safetensors", cache / "c4_manifest.json"
    settings = {"dataset": "allenai/c4", "dataset_revision": C4_REVISION, "shard": C4_SHARD,
                "tokenizer_revision": MODEL_REVISION, "seed": CALIBRATION_SEED,
                "sequence_count": 128, "sequence_length": 2048, "add_special_tokens": False}
    if tokens_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        tokens = load_file(str(tokens_path))["tokens"].long()
        if (all(manifest.get(key) == value for key, value in settings.items())
                and tokens.shape == (128, 2048) and token_digest(tokens) == manifest.get("tokens_sha256")):
            return tokens, manifest
        raise ValueError("Cached C4 windows differ from their pinned manifest")
    from datasets import load_dataset
    path = hf_hub_download(repo_id="allenai/c4", repo_type="dataset", filename=C4_SHARD, revision=C4_REVISION)
    # Arrow memory-maps just the first shard for random row access.
    shard = load_dataset("json", data_files={"train": path}, split="train", cache_dir=str(cache / "arrow"))
    rng = random.Random(CALIBRATION_SEED)
    samples, locations = [], []
    while len(samples) < 128:
        row = rng.randrange(len(shard))
        ids = tokenizer.encode(shard[row]["text"], add_special_tokens=False, verbose=False)
        if len(ids) < 2048:
            continue
        start = rng.randint(0, len(ids) - 2049) if len(ids) > 2048 else 0
        samples.append(ids[start:start + 2048])
        locations.append({"document_row": row, "token_start": start, "document_tokens": len(ids)})
    tokens = torch.tensor(samples, dtype=torch.int64)
    manifest = {**settings, "source_shard_rows": len(shard), "samples": locations,
                "tokens_sha256": token_digest(tokens)}
    partial = tokens_path.with_suffix(".partial")
    save_file({"tokens": tokens.to(torch.int32)}, str(partial))
    partial.replace(tokens_path)
    partial = manifest_path.with_suffix(".partial")
    partial.write_text(json.dumps(manifest, indent=2) + "\n")
    partial.replace(manifest_path)
    return tokens, manifest


def inverse_cholesky(gram):
    """Compute the upper factor U, with U.T @ U = inverse(damped Hessian)."""
    hessian = gram.double()
    dead = hessian.diagonal() == 0
    hessian.diagonal()[dead] = 1.0
    hessian.diagonal().add_(0.01 * hessian.diagonal().mean())
    factor = torch.linalg.cholesky(hessian)
    inverse = torch.cholesky_inverse(factor)
    return torch.linalg.cholesky(inverse, upper=True), dead


def solve_weight(weight, upper, dead, bits=4):
    """GPTQ column error compensation with 128-column blocks and 128-weight groups.

    Based on Frantar et al., https://arxiv.org/abs/2210.17323 and the update in
    https://github.com/IST-DASLab/gptq/blob/main/gptq.py. Unlike the reference's
    FP32 weight updates, this study operates on stored BF16 weights in FP64.
    """
    if bits not in (None, 4):
        raise ValueError("This GPTQ experiment supports 4-bit weights or a no-rounding bypass")
    work = weight.detach().to(dtype=torch.float64, copy=True)
    if bits is not None:
        work[:, dead] = 0.0
    for start in range(0, work.shape[1], 128):
        stop = min(start + 128, work.shape[1])
        block = work[:, start:stop].clone()
        # Each row gets a separate affine scale for the current 128-column group.
        low = block.amin(dim=1).clamp(max=0)
        high = block.amax(dim=1).clamp(min=0)
        scale = (high - low) / 15
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        zero = (-low / scale).round().clamp(0, 15)
        errors = torch.empty_like(block)
        for column in range(stop - start):
            index = start + column
            current = block[:, column]
            if bits is None:
                reconstructed = current
            else:
                code = ((current / scale).round() + zero).clamp(0, 15)
                reconstructed = (code - zero) * scale
            work[:, index] = reconstructed
            error = (current - reconstructed) / upper[index, index]
            errors[:, column] = error
            # Apply this error inside the block. Errors from the whole block
            # update the remaining columns together after leaving the inner loop.
            if index + 1 < stop:
                block[:, column + 1:].addr_(error, upper[index, index + 1:stop], alpha=-1)
        if stop < work.shape[1]:
            work[:, stop:].addmm_(errors, upper[start:stop, stop:], alpha=-1)
    return work.to(weight.dtype)


# Qwen's query/key/value share one input, as do the gate and up projections.
# The four groups below therefore cover seven projections while measuring each
# distinct input Gram matrix only once.
INPUT_GROUPS = (
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ("self_attn.o_proj",),
    ("mlp.gate_proj", "mlp.up_proj"),
    ("mlp.down_proj",),
)


def rotation_signs(model, draw):
    """Match the RTN signs, including their sorted projection-name traversal."""
    from mnli_pilot import projection_modules
    generator = torch.Generator(device="cpu").manual_seed(draw)
    return {name: 2 * torch.randint(2, (128,), generator=generator) - 1
            for name in sorted(projection_modules(model))}


def rotate_blocks(values, signs, inverse=False):
    """Right multiply by the signed orthogonal transform or its transpose."""
    from quant import _hadamard_blocks
    blocks = values.double().reshape(-1, 128)
    signs = signs.to(values.device)
    if not inverse:
        blocks = blocks * signs
    blocks = _hadamard_blocks(blocks, 128) / (128 ** 0.5)
    if inverse:
        blocks = blocks * signs
    return blocks.reshape_as(values)


def solve_rotated_weight(weight, gram, signs, bits):
    # If activations are rows of X, XR and WR represent the same linear map.
    # The Gram for quantizing WR therefore equals R.T @ gram @ R.
    gram_right = rotate_blocks(gram, signs)
    rotated_gram = rotate_blocks(gram_right.T, signs).T.contiguous()
    upper, dead = inverse_cholesky(rotated_gram)
    rounded = solve_weight(rotate_blocks(weight, signs), upper, dead, bits)
    return rotate_blocks(rounded, signs, inverse=True).to(weight.dtype)


@torch.inference_mode()
def quantize_layers(model, calibration_tokens, bits, calibration_batch=4, draw=None):
    """Process decoder blocks in order. The input buffer is reused between blocks."""
    if model.config.model_type != "qwen3" or model.model.has_sliding_layers:
        raise ValueError("Expected the pinned Qwen3 full-attention decoder")
    if model.config._attn_implementation != "sdpa":
        raise ValueError("This unpadded calibration path requires causal SDPA")
    if bits not in (None, 4) or calibration_batch < 1:
        raise ValueError("Unsupported GPTQ bits or calibration batch")
    torch.set_float32_matmul_precision("highest")
    model.eval()
    device = model.model.embed_tokens.weight.device
    if model.model.embed_tokens.weight.dtype != torch.bfloat16:
        raise ValueError("GPTQ requires source weights stored in BF16")
    hidden = model.model.embed_tokens(calibration_tokens.to(device))
    positions = torch.arange(hidden.shape[1], device=device)
    inputs = {"position_ids": positions.unsqueeze(0), "cache_position": positions, "use_cache": False,
              "attention_mask": None, "position_embeddings": model.model.rotary_emb(hidden[:1], positions[None])}
    signs = rotation_signs(model, draw) if draw is not None else None
    results = []
    for index, layer in enumerate(model.model.layers):
        start = time.monotonic()
        grams, handles = {}, []
        for group in INPUT_GROUPS:
            representative = layer.get_submodule(group[0])
            gram = torch.zeros((representative.in_features, representative.in_features),
                               device=device, dtype=torch.float32)
            grams[group] = gram
            def accumulate(_module, args, gram=gram):
                activations = args[0].reshape(-1, gram.shape[0]).float()
                gram.addmm_(activations.T, activations)
            handles.append(representative.register_forward_pre_hook(accumulate))
        try:
            for batch in hidden.split(calibration_batch):
                layer(batch, **inputs)
        finally:
            for handle in handles:
                handle.remove()
        for group in INPUT_GROUPS:
            gram = grams.pop(group)
            # The global scalar does not affect this damped GPTQ solution; this
            # matches the reference's factor of 2 / number of calibration sequences.
            gram.mul_(2.0 / hidden.shape[0])
            if signs is None:
                upper, dead = inverse_cholesky(gram)
            for name in group:
                weight = layer.get_submodule(name).weight
                if signs is None:
                    weight.copy_(solve_weight(weight, upper, dead, bits=bits))
                else:
                    key = f"model.layers.{index}.{name}"
                    weight.copy_(solve_rotated_weight(weight, gram, signs[key], bits))
        # Every subsequent layer sees the output of the already quantized prefix.
        for batch in hidden.split(calibration_batch):
            batch.copy_(layer(batch, **inputs))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        results.append({"layer": index, "seconds": time.monotonic() - start})
        print(f"GPTQ bits={bits} layer {index + 1}/{len(model.model.layers)}: {results[-1]['seconds']:.1f}s",
              flush=True)
    return results


def quantize_model(model, calibration_tokens, bits=4, draw=None):
    if calibration_tokens.shape != (128, 2048) or calibration_tokens.dtype != torch.int64:
        raise ValueError("GPTQ calibration requires exactly 128 x 2048 token IDs")
    times = quantize_layers(model, calibration_tokens, bits, draw=draw)
    return {**QUANTIZATION, "bits": bits, "rotation_draw": draw, "calibration_tokens_sha256": token_digest(calibration_tokens),
            "layers": times, "quantization_seconds": sum(row["seconds"] for row in times)}
