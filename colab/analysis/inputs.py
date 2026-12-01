"""Read the CPU review inputs and verify the seed-42 development comparison."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results"
REFERENCE = ROOT / "colab" / "reference"


def provenance():
    return json.loads((REFERENCE / "provenance.json").read_text())


def validate_inputs():
    for name, expected in provenance()["sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input checksum differs: {name}")


def development_audit():
    with (DATA / "hellaswag/seed42_dev.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    gold = np.array([int(r["gold"]) for r in rows])
    predictions = {arm: np.array([int(r[arm]) for r in rows]) for arm in ("base", "separate", "merged")}
    groups, inverse = np.unique([r["source"] for r in rows], return_inverse=True)
    sizes = np.bincount(inverse)
    gain = (predictions["merged"] == gold).astype(int) - (predictions["base"] == gold)
    totals = np.bincount(inverse, weights=gain)
    rng = np.random.default_rng(2026)
    samples = []
    for _ in range(2000):
        draw = rng.integers(0, len(groups), size=len(groups))
        samples.append(100 * totals[draw].sum() / sizes[draw].sum())
    values = {
        "n": len(rows),
        "merged_separate_agree": int((predictions["merged"] == predictions["separate"]).sum()),
        "merged_dev_gain_pp": float(100 * gain.mean()),
        "merged_dev_gain_source_ci95_pp": np.percentile(samples, [2.5, 97.5]).tolist(),
    }
    audit = provenance()["seed42_dev_audit"]
    for field, value in values.items():
        if not np.allclose(value, audit[field], rtol=0, atol=1e-10):
            raise ValueError(f"Development check differs: {field}")
    return {**audit, **values}

