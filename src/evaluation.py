"""Score the three MNLI answer tokens from the last (unmasked) prompt token."""

import torch
from peft import PeftModel
from torch.nn import functional as F


def padded_inputs(rows, pad_id, device):
    """Left-pad like v1 and start each unpadded sequence at position zero."""
    width = max(len(row[0]) for row in rows)
    input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for index, row in enumerate(rows):
        ids = row[0]
        input_ids[index, -len(ids):] = torch.as_tensor(ids, dtype=torch.long)
        attention_mask[index, -len(ids):] = 1
    attention_mask = attention_mask.to(device)
    return dict(input_ids=input_ids.to(device), attention_mask=attention_mask,
                position_ids=(attention_mask.cumsum(-1) - 1).clamp(min=0),
                use_cache=False)


@torch.inference_mode()
def evaluate(model, rows, choices, pad_id, eval_batch_size, device, legacy_bf16=False):
    """Return an (examples, 3) CPU float32 tensor in the original example order."""
    if eval_batch_size <= 0:
        raise ValueError("Evaluation batch size must be positive")
    if len(choices) != 3 or len(set(choices)) != 3:
        raise ValueError("Expected three distinct answer token IDs")
    model.eval()
    choice_ids = torch.as_tensor(choices, dtype=torch.long, device=device)
    if not legacy_bf16:
        torch.set_float32_matmul_precision("highest")
        # Ordinary LoRA injects modules into the decoder itself. This returns
        # the causal LM containing those active modules without merging them.
        causal_lm = model.get_base_model() if isinstance(model, PeftModel) else model
        choice_weights = causal_lm.lm_head.weight.index_select(0, choice_ids).float()
    scores = []
    for start in range(0, len(rows), eval_batch_size):
        batch = padded_inputs(rows[start:start + eval_batch_size], pad_id, device)
        if legacy_bf16:
            full_logits = model(**batch, logits_to_keep=1).logits[:, -1]
            logits = full_logits.index_select(1, choice_ids).float()
        else:
            hidden = causal_lm.model(**batch).last_hidden_state[:, -1]
            # Only the decoder runs in the checkpoint dtype. Qwen's LM head
            # has no bias, so three float32 dot products suffice.
            with torch.autocast(device_type=choice_ids.device.type, enabled=False):
                logits = F.linear(hidden.float(), choice_weights)
        scores.append(logits.cpu())
    return torch.cat(scores) if scores else torch.empty((0, 3), dtype=torch.float32)
