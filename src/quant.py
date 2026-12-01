"""Simulate groupwise and per-channel weight rounding in double precision."""

import torch

from mnli_pilot import hadamard, simulate_weight


@torch.no_grad()
def apply_rtn_sym(layers, source_weights, bits, rotation_seed=None):
    """Build each condition from the same BF16 weights, never from another condition."""
    device = next(iter(layers.values())).weight.device
    if rotation_seed is not None:
        basis = hadamard(128, device)
        # V1 consumed one CPU random draw per projection in sorted module-name order.
        generator = torch.Generator(device="cpu").manual_seed(rotation_seed)
    for name, layer in sorted(layers.items()):
        weight = source_weights[name].to(device)
        if weight.shape[1] % 128:
            raise ValueError(f"Input width of {name} is not divisible by 128")
        if bits is None and rotation_seed is None:
            layer.weight.copy_(weight)
            continue
        rotation = None
        if rotation_seed is not None:
            signs = torch.randint(2, (128,), generator=generator).to(device) * 2 - 1
            rotation = signs[:, None] * basis
        layer.weight.copy_(simulate_weight(weight, bits, rotation))


def _hadamard_blocks(values, block_size):
    """Multiply contiguous blocks by the unnormalized Sylvester Hadamard matrix."""
    blocks = values.reshape(-1, block_size)
    half = 1
    while half < block_size:
        pairs = blocks.reshape(-1, 2, half)
        left, right = pairs.unbind(dim=1)
        blocks = torch.cat((left + right, left - right), dim=1).reshape(-1, block_size)
        half *= 2
    return blocks.reshape_as(values)


def _affine_rtn(values, bits, group_width):
    """Use all unsigned codes and include zero in every group's real range."""
    groups = values.reshape(-1, group_width)
    lower = groups.amin(dim=1, keepdim=True).clamp(max=0)
    upper = groups.amax(dim=1, keepdim=True).clamp(min=0)
    largest_code = 2**bits - 1
    scale = (upper - lower) / largest_code
    # An all-zero group remains exactly zero.
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    zero_point = (-lower / scale).round().clamp(0, largest_code)
    codes = ((groups / scale).round() + zero_point).clamp(0, largest_code)
    return ((codes - zero_point) * scale).reshape_as(values)


@torch.no_grad()
def apply_rtn(layers, source_weights, quantizer, granularity, bits, rotation_seed=None):
    """Install one condition from source weights. Use bits=None for a genuine bypass."""
    if bits not in (None, 4, 8):
        raise ValueError(f"Unsupported bit width: {bits}")
    if quantizer == "rtn_sym" and granularity == "g128":
        apply_rtn_sym(layers, source_weights, bits, rotation_seed)
        return
    if quantizer != "rtn_asym" or granularity not in ("g128", "per_channel"):
        raise ValueError(f"Unsupported RTN configuration: {quantizer}, {granularity}")

    block_size = 128 if granularity == "g128" else 1024
    generator = None if rotation_seed is None else torch.Generator(device="cpu").manual_seed(rotation_seed)
    for name, layer in sorted(layers.items()):
        weight = source_weights[name].to(device=layer.weight.device, dtype=torch.float64)
        width = weight.shape[1]
        group_width = 128 if granularity == "g128" else width
        if width % group_width or (generator is not None and width % block_size):
            raise ValueError(f"Unsupported {granularity} input width in {name}: {width}")
        if generator is not None:
            # Repeat the v1 signs across g128 groups. For per-channel, the blocks
            # have independent signs, shared by every output row of this matrix.
            sign_count = block_size if granularity == "g128" else width
            signs = (2 * torch.randint(2, (sign_count,), generator=generator) - 1).to(weight.device)
            weight = (weight.reshape(-1, sign_count) * signs).reshape_as(weight)
            weight = _hadamard_blocks(weight, block_size)
        if bits is not None:
            weight = _affine_rtn(weight, bits, group_width)
        if generator is not None:
            # H H^T = block_size * I. Avoid approximate square-root scaling.
            weight = _hadamard_blocks(weight, block_size) / block_size
            weight = (weight.reshape(-1, sign_count) * signs).reshape_as(weight)
        layer.weight.copy_(weight.to(layer.weight.dtype))


@torch.no_grad()
def install_fixed_width_rtn(layers, originals, scale, draw, rounded=True):
    """Apply the study’s signed 128-wide transform at either rounding scale."""
    rng=None if draw is None else torch.Generator(device="cpu").manual_seed(draw)
    for name,layer in sorted(layers.items()):
        device=layer.weight.device
        w=originals[name].to(device=device,dtype=torch.float64)
        width=w.shape[1]
        if rng is not None:
            signs=(2*torch.randint(2,(128,),generator=rng)-1).to(device,torch.float64)
            w=_hadamard_blocks((w.reshape(-1,128)*signs).reshape_as(w),128)
        if rounded:
            w=_affine_rtn(w,4,128 if scale=="g128" else width)
        if rng is not None:
            w=(_hadamard_blocks(w,128).reshape(-1,128)*signs/128).reshape_as(w)
        layer.weight.copy_(w.to(layer.weight.dtype))
