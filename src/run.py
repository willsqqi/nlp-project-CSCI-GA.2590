"""Retrain the adapters and save scores for the reference and merged RTN runs to rerun/predictions."""
import csv
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import mnli_pilot as study
from bucket_bf16 import evaluate_bucketed
from eval_data import load_splits
from quant import apply_rtn

REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
OUTPUT = Path("rerun/predictions")


def save(folder, split, rows, scores):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{split}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["pair_id", "gold", *study.LABELS])
        for row, values in zip(rows, scores.tolist()):
            writer.writerow([row[2], study.LABELS[row[1]], *values])


def score(model, name, seed, splits, choices, pad_id):
    for split in ("dev", "matched"):
        rows = splits[split]
        values = evaluate_bucketed(model, rows, choices, pad_id, 8, "cuda")
        save(OUTPUT / f"seed-{seed}" / name, split, rows, values)


def main():
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(study.MODEL_ID, revision=REVISION)
    choices = study.choice_ids(tokenizer)
    pad_id = tokenizer.eos_token_id
    train, splits, _ = load_splits(tokenizer)
    for seed in range(42, 47):
        torch.manual_seed(seed)
        ordered = list(train)
        if seed != 42:
            random.Random(seed).shuffle(ordered)
        model = AutoModelForCausalLM.from_pretrained(study.MODEL_ID, revision=REVISION,
                dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
        adapter = study.fit(model, ordered, choices, pad_id, 8, "cuda")
        merged = adapter.merge_and_unload().eval()
        score(merged, "ref_reference_none_w16_rotnone", seed, splits, choices, pad_id)
        layers = study.projection_modules(merged)
        original = {k: layer.weight.detach().cpu().clone() for k, layer in layers.items()}
        for granularity in ("g128", "per_channel"):
            for rotation in (None, 0, 1, 2):
                apply_rtn(layers, original, "rtn_asym", granularity, 4, rotation)
                name = f"merged_rtn_asym_{granularity}_w4_rot{'none' if rotation is None else rotation}"
                score(merged, name, seed, splits, choices, pad_id)
        del model, adapter, merged, layers, original


if __name__ == "__main__":
    main()
