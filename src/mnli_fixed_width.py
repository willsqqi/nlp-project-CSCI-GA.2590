"""Replay the MNLI controls, then score the 54 additional width-128 settings on a GPU."""
import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ADAPTERS = ROOT / "src/mnli_adapters"
ARMS = ("base", "42", "43", "44", "45", "46")


def evaluate_arm(arm, splits, tokenizer, receipt, saved, output):
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    from bucket_bf16 import evaluate_bucketed
    from mnli_pilot import MODEL_ID, projection_modules
    from mnli_predictions import write_predictions
    from quant import install_fixed_width_rtn

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=receipt["revision"],
        dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    if arm != "base":
        adapter = ADAPTERS / arm
        digest = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
        if digest != receipt["adapters"][arm]:
            raise ValueError(f"Adapter differs for seed {arm}")
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload().eval()
    layers = projection_modules(model)
    if len(layers) != 196:
        raise ValueError("Expected 196 attention and feed-forward projections")
    originals = {name: layer.weight.detach().cpu().clone() for name, layer in layers.items()}

    def score(rows):
        return evaluate_bucketed(model, rows, receipt["choices"], tokenizer.eos_token_id, 8, "cuda")

    # Score the full development split to preserve batch companions in the 300-item gate.
    for condition in ("bf16", "g128-0"):
        if condition == "g128-0":
            install_fixed_width_rtn(layers, originals, "g128", 0)
        actual = score(splits["dev"]).numpy()[:300]
        ref = saved[f"{arm}__{condition}__dev"][:300]
        if not np.array_equal(actual.argmax(1), ref.argmax(1)):
            raise ValueError(f"300-decision replay failed for {arm}/{condition}")

    for scale, draws in (("g128", range(3, 6)), ("row", range(6))):
        for draw in draws:
            condition = f"{scale}-{draw}"
            install_fixed_width_rtn(layers, originals, scale, draw)
            for split, rows in splits.items():
                scores = score(rows)
                write_predictions(output / arm / condition, split, condition, rows, scores)
                ref = saved[f"{arm}__{condition}__{split}"]
                values = scores.numpy()
                same = (values.argmax(1) == ref.argmax(1)).sum()
                print(f"{arm}/{condition}/{split}: {same}/{len(rows)} decisions match; "
                      f"maximum logit difference {np.abs(values - ref).max():.6g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", choices=ARMS, help="Default: base and all five adapters")
    parser.add_argument("--output", type=Path, default=Path("rerun/mnli_fixed_width"))
    args = parser.parse_args()
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from eval_data import load_splits
    from mnli_pilot import MODEL_ID, choice_ids

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    receipt = json.loads((ADAPTERS / "manifest.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=receipt["revision"])
    if list(choice_ids(tokenizer)) != receipt["choices"] or tokenizer.eos_token_id != receipt["pad"]:
        raise ValueError("Tokenizer choices or padding differ from the recorded study")
    _, all_splits, _ = load_splits(tokenizer)
    splits = {key: all_splits[key] for key in ("dev", "matched")}
    for split, rows in splits.items():
        digest = hashlib.sha256()
        for row in rows:
            digest.update((json.dumps(row, separators=(",", ":")) + "\n").encode())
        if digest.hexdigest() != receipt["splits"][split]:
            raise ValueError(f"Tokenized {split} inputs differ from the recorded split")
    with np.load(ROOT / "results/mnli/predictions.npz") as saved:
        for arm in (args.checkpoint,) if args.checkpoint else ARMS:
            evaluate_arm(arm, splits, tokenizer, receipt, saved, args.output)


if __name__ == "__main__":
    main()
