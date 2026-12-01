"""HellaSwag scoring sensitivity using the same saved endings, seeds and draws."""
import argparse
import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SEEDS = tuple(str(seed) for seed in range(42, 47))
DRAWS = range(6)
T95_DF5 = 2.57058183661474


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for k, v in row.items()})


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "results/hellaswag/predictions.npz") as packed:
        scores = dict(packed)
    gold = scores["gold"]
    index = np.arange(len(gold))
    _, groups = np.unique(scores["source"], return_inverse=True)
    group_sizes = np.bincount(groups)
    measured, rotation_draws, likelihoods = [], [], []
    cluster_sums = []
    for rule, divisor in (("character", scores["characters"]), ("token", scores["tokens"]), ("sum", 1)):
        correct = {}
        for key, sums in scores.items():
            if "__" in key:
                normalized = sums / np.asarray(divisor, dtype=np.float32)
                correct[tuple(key.split("__"))] = (normalized.argmax(1) == gold).astype(float)

        def tuned(condition, separate=False):
            return np.mean([correct["separate-" + s if separate else s, condition] for s in SEEDS], axis=0)

        def record(contrast, scale, delta):
            measured.append(dict(rule=rule, contrast=contrast, scale=scale, point_pp=100 * delta.mean()))
            cluster_sums.append(np.bincount(groups, weights=delta))

        record("tuned minus base", "bf16", tuned("bf16") - correct["base", "bf16"])
        for scale in ("g128", "row", "gptq"):
            off = "gptq" if scale == "gptq" else scale + "-off"
            record("tuned minus base", scale, tuned(off) - correct["base", off])
            record("tuned minus tuned BF16", scale, tuned(off) - tuned("bf16"))
            if scale == "gptq":
                continue
            record("separate minus merged", scale, tuned(off, separate=True) - tuned(off))
            rotated = np.stack([tuned(f"{scale}-{draw}") - tuned(off) for draw in DRAWS])
            base = np.stack([correct["base", f"{scale}-{draw}"] - correct["base", off] for draw in DRAWS])
            for contrast, deltas in (("rotation, tuned", rotated), ("rotation, tuned minus base gain", rotated - base)):
                record(contrast, scale, deltas.mean(axis=0))
                means = 100 * deltas.mean(axis=1)
                half = T95_DF5 * means.std(ddof=1) / np.sqrt(len(means))
                rotation_draws.append(dict(rule=rule, contrast=contrast, scale=scale,
                    **{f"draw_{d}_pp": means[d] for d in DRAWS}, mean_pp=means.mean(),
                    draw_lo95_pp=means.mean() - half, draw_hi95_pp=means.mean() + half))

    # One paired bootstrap sample of sources is shared by all scoring rules.
    # Each resampled source carries all of its examples and all model predictions.
    rng = np.random.default_rng(2026)
    totals = np.asarray(cluster_sums).T
    bootstrap = np.empty((2000, len(measured)))
    for i in range(len(bootstrap)):
        draws = rng.integers(0, len(group_sizes), size=len(group_sizes))
        frequencies = np.bincount(draws, minlength=len(group_sizes))
        bootstrap[i] = 100 * (frequencies @ totals) / (frequencies @ group_sizes)
    bounds = np.percentile(bootstrap, [2.5, 97.5], axis=0)
    for i, row in enumerate(measured):
        row.update(source_lo95_pp=bounds[0, i], source_hi95_pp=bounds[1, i])

    wrong = np.arange(4)[None, :] != gold[:, None]
    for arm in ("base", *SEEDS):
        means = scores[f"{arm}__bf16"] / scores["tokens"].astype(np.float32)
        likelihoods.append(dict(checkpoint=arm, gold_nats_per_token=means[index, gold].mean(dtype=np.float64),
                                wrong_nats_per_token=means[wrong].mean(dtype=np.float64)))
    write_table(out / "scoring_sensitivity.csv", measured)
    write_table(out / "draw_intervals.csv", rotation_draws)
    write_table(out / "ending_likelihoods.csv", likelihoods)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    main(parser.parse_args().output)
