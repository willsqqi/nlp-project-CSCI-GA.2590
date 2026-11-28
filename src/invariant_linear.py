"""A fixed-order BF16 linear layer for testing sensitivity to evaluation batch size."""

from contextlib import contextmanager
from types import MethodType

import torch
import triton
import triton.language as tl
from peft import PeftModel


# Blocked multiplication follows the Triton matrix multiplication tutorial:
# https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html
# Each program owns its output tile. No split-K summation or shape autotuning
# can change the sequence of partial sums when more token rows are batched.
@triton.jit
def _linear_kernel(inputs, weights, bias, output, rows,
                   IN_FEATURES: tl.constexpr, OUT_FEATURES: tl.constexpr,
                   HAS_BIAS: tl.constexpr, TILE_M: tl.constexpr,
                   TILE_N: tl.constexpr, TILE_K: tl.constexpr):
    row = tl.program_id(0) * TILE_M + tl.arange(0, TILE_M)
    col = tl.program_id(1) * TILE_N + tl.arange(0, TILE_N)
    feature = tl.arange(0, TILE_K)
    sums = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    for block in range(triton.cdiv(IN_FEATURES, TILE_K)):
        k = block * TILE_K + feature
        x = tl.load(inputs + row[:, None] * IN_FEATURES + k[None, :],
                    mask=(row[:, None] < rows) & (k[None, :] < IN_FEATURES), other=0)
        w = tl.load(weights + col[:, None] * IN_FEATURES + k[None, :],
                    mask=(col[:, None] < OUT_FEATURES) & (k[None, :] < IN_FEATURES), other=0)
        sums = tl.dot(x, tl.trans(w), sums)
    if HAS_BIAS:
        sums += tl.load(bias + col, mask=col < OUT_FEATURES, other=0).to(tl.float32)[None, :]
    tl.store(output + row[:, None] * OUT_FEATURES + col[None, :], sums.to(tl.bfloat16),
             mask=(row[:, None] < rows) & (col[None, :] < OUT_FEATURES))


def _fixed_forward(layer, inputs):
    if torch.is_grad_enabled():
        raise RuntimeError("The fixed BF16 linear kernel is for inference only")
    weight = layer.weight
    if not inputs.is_cuda or inputs.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("Fixed decoder projections require CUDA BF16 inputs and weights")
    if inputs.shape[-1] != layer.in_features:
        raise ValueError("Input width differs from the linear projection width")
    flat = inputs.contiguous().view(-1, layer.in_features)
    rows = flat.shape[0]
    result = inputs.new_empty((*inputs.shape[:-1], layer.out_features))
    if rows:
        tile_m, tile_n, tile_k = 32, 64, 32
        grid = (triton.cdiv(rows, tile_m), triton.cdiv(layer.out_features, tile_n))
        # Supply a valid pointer for the compile-time branch without a bias.
        bias = layer.bias if layer.bias is not None else weight
        _linear_kernel[grid](flat, weight.contiguous(), bias, result, rows,
                             layer.in_features, layer.out_features, layer.bias is not None,
                             tile_m, tile_n, tile_k, num_warps=4, num_stages=3)
    return result


@contextmanager
def fixed_decoder_linear(model):
    """Patch dense decoder leaves temporarily; active PEFT wrappers still run normally."""
    causal_lm = model.get_base_model() if isinstance(model, PeftModel) else model
    sentinel = object()
    previous = {}
    try:
        for layer in causal_lm.model.modules():
            if type(layer) is torch.nn.Linear:
                previous[layer] = vars(layer).get("forward", sentinel)
                layer.forward = MethodType(_fixed_forward, layer)
        if not previous:
            raise ValueError("No dense decoder projections found")
        yield
    finally:
        for layer, original in previous.items():
            if original is sentinel:
                del layer.forward
            else:
                layer.forward = original
