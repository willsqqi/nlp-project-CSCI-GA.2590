"""Adjusted accuracy when the offsets are fitted on fewer dev pairs. Usage: python check_dev_size.py [output.csv]"""
import csv
import random
import sys
from pathlib import Path
from statistics import mean

from score_predictions import HERE, Source, fit_offsets, predict

RUNS = [("reference", "ref_reference_none_w16_rotnone"),
        ("merged, rtn", "merged_rtn_asym_g128_w4_rotnone"),
        ("separate, rtn", "baseq_rtn_asym_g128_w4_rotnone"),
        ("merged, gptq", "merged_gptq_g128_w4_rotnone")]
SIZES = [25, 50, 100, 200, 500, 2000]
DRAWS = 30


def main():
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results/dev_size_table.csv"
    source = Source(HERE / "results/prediction.zip")
    rng = random.Random(0)
    rows = []
    for label, condition in RUNS:
        results = {size: [] for size in SIZES}
        raw = []
        for seed in range(42, 47):
            dev_scores, dev_gold = source.read(f"seed-{seed}", condition, "dev")
            scores, gold = source.read(f"seed-{seed}", condition, "matched")
            raw.append(100 * sum(predict(r) == g for r, g in zip(scores, gold)) / len(gold))
            for size in SIZES:
                draws = 1 if size == len(dev_gold) else DRAWS
                for _ in range(draws):
                    while True:
                        pick = rng.sample(range(len(dev_gold)), size)
                        if len({dev_gold[i] for i in pick}) == 3:
                            break
                    offsets = fit_offsets([dev_scores[i] for i in pick], [dev_gold[i] for i in pick])
                    correct = sum(predict(r, offsets) == g for r, g in zip(scores, gold))
                    results[size].append(100 * correct / len(gold))
        rows.append([label, f"{mean(raw):.2f}", *[f"{mean(results[s]):.2f}" for s in SIZES]])
        print(f"done: {label}", file=sys.stderr)
    with open(output, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["setup", "no_adjustment", *[f"dev_{s}" for s in SIZES]])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
