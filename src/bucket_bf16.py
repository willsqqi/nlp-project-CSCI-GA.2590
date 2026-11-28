"""Run real BF16 batches at a fixed token width chosen separately for each prompt."""

import torch

from evaluation import evaluate
from stable_bf16 import configure


NAME = "bucketed_batched_projection_math_attention"
BASE_MODE = "batched_projection_math_attention"
WIDTHS = (64, 128, 192, 256)


def evaluate_bucketed(model, rows, choices, pad_id, eval_batch_size, device):
    if eval_batch_size < 1:
        raise ValueError("Batch size must be positive")
    groups = {width: [] for width in WIDTHS}
    for i, row in enumerate(rows):
        length = len(row[0])
        if not 1 <= length <= WIDTHS[-1]:
            raise ValueError(f"Token length {length} is outside the study range")
        width = next(limit for limit in WIDTHS if length <= limit)
        groups[width].append(i)

    scores = torch.empty((len(rows), 3), dtype=torch.float32)
    for width, indices in groups.items():
        if indices:
            bucket = [rows[i] for i in indices]
            with configure(model, BASE_MODE, pad_id, width=width):
                values = evaluate(model, bucket, choices, pad_id, eval_batch_size, device)
            # Scatter by source position. Pair IDs in MNLI are not always unique.
            scores.index_copy_(0, torch.tensor(indices), values)
    return scores
