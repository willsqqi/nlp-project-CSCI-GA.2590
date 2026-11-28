"""Inference-only BF16 configurations for the MNLI batch-size comparison."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from peft import PeftModel
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


# Ordered before looking at the new check. The first two preserve dynamic padding.
CANDIDATES = (
    "full_accumulation",
    "full_accumulation_math_attention",
    "batched_projection_math_attention",
    "fixed_projection_math_attention",
)


def _pad_decoder(pad_id, width):
    """Add masked columns on the left; the final nonpadding token stays at -1."""
    def pad(_module, args, kwargs):
        extra = width - kwargs["input_ids"].shape[1]
        if extra < 0:
            raise ValueError(f"Input exceeds the selected {width}-token bucket width")
        if extra:
            kwargs = kwargs.copy()
            for key in ("input_ids", "attention_mask", "position_ids"):
                kwargs[key] = F.pad(kwargs[key], (extra, 0), value=pad_id if key == "input_ids" else 0)
        return args, kwargs
    return pad


def _batched_linear(layer):
    def forward(x):
        # Every batch element receives the same W. bmm retains the actual batch
        # dimension and gives every sequence its own width-by-input GEMM.
        if x.ndim != 3 or x.dtype != torch.bfloat16 or layer.weight.dtype != torch.bfloat16:
            raise ValueError("Batched decoder linear expects BF16 (batch, tokens, hidden) inputs")
        output = torch.bmm(x, layer.weight.T.expand(x.shape[0], -1, -1))
        return output if layer.bias is None else output + layer.bias
    return forward


@contextmanager
def configure(model, name, pad_id=None, *, width=256):
    """Scope numerical controls and restore the model, including active LoRA leaves."""
    if name not in CANDIDATES:
        raise ValueError(f"Unknown BF16 configuration: {name}")
    if not isinstance(width, int) or not 1 <= width <= 256:
        raise ValueError("The decoder padding width must be in [1, 256]")
    lm = model.get_base_model() if isinstance(model, PeftModel) else model
    matmul = torch.backends.cuda.matmul
    reduced = matmul.allow_bf16_reduced_precision_reduction
    # Some PyTorch versions expose a separate split-K control via tuple assignment.
    split_k = getattr(matmul, "allow_bf16_reduced_precision_reduction_split_k", None)
    with ExitStack() as stack:
        previous = reduced if split_k is None else (reduced, split_k)
        matmul.allow_bf16_reduced_precision_reduction = False if split_k is None else (False, False)
        stack.callback(setattr, matmul, "allow_bf16_reduced_precision_reduction", previous)
        if name != CANDIDATES[0]:
            stack.enter_context(sdpa_kernel(SDPBackend.MATH))
            old_math = torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed()
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
            stack.callback(torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp, old_math)
        if name in CANDIDATES[2:]:
            if pad_id is None:
                pad_id = lm.config.eos_token_id
            # This hook runs before Qwen builds its causal mask. Existing tokens
            # and their position IDs stay identical to the v1 encoding.
            hook = lm.model.register_forward_pre_hook(_pad_decoder(pad_id, width), with_kwargs=True)
            stack.callback(hook.remove)
        if name == "batched_projection_math_attention":
            for layer in lm.model.modules():
                if isinstance(layer, torch.nn.Linear):
                    stack.enter_context(patch.object(layer, "forward", _batched_linear(layer)))
        if name == "fixed_projection_math_attention":
            from invariant_linear import fixed_decoder_linear
            stack.enter_context(fixed_decoder_linear(model))
        yield
