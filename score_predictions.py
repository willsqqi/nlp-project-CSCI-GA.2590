"""Raw and label-adjusted accuracy for every run. Usage: python score_predictions.py [output.csv] [predictions]"""
import csv
import math
import sys
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

LABELS = ("entailment", "neutral", "contradiction")
HERE = Path(__file__).parent

SETUPS = {"base": "base model", "ref": "reference", "merged": "merged",
          "baseq": "separate", "qtrain": "retrained"}


def describe(condition):
    setup = SETUPS[condition.split("_")[0]]
    if "reference" in condition:
        return setup, "bf16", "none", "none"
    method = "gptq" if "_gptq_" in condition else "rtn"
    granularity = "per_channel" if "per_channel" in condition else "g128"
    return setup, method, granularity, condition.rsplit("_rot", 1)[1]


class Source:
    def __init__(self, path):
        self.path = Path(path)
        self.zip = ZipFile(self.path) if self.path.suffix == ".zip" else None
        names = self.zip.namelist() if self.zip else [
            str(p.relative_to(self.path)) for p in self.path.rglob("*.csv")]
        self.runs = sorted({tuple(n.split("/")[:2]) for n in names if n.endswith("/matched.csv")})

    def read(self, seed, condition, split):
        name = f"{seed}/{condition}/{split}.csv"
        if self.zip:
            with self.zip.open(name) as raw, TextIOWrapper(raw, encoding="utf-8") as text:
                rows = list(csv.DictReader(text))
        else:
            with open(self.path / name, newline="", encoding="utf-8") as text:
                rows = list(csv.DictReader(text))
        scores = [[float(r[label]) for label in LABELS] for r in rows]
        gold = [LABELS.index(r["gold"]) for r in rows]
        return scores, gold


def predict(row, offsets=(0.0, 0.0, 0.0)):
    shifted = [s + b for s, b in zip(row, offsets)]
    return max(range(3), key=lambda i: shifted[i])


def fit_offsets(scores, gold):
    n = len(gold)
    if sorted(set(gold)) != [0, 1, 2]:
        raise ValueError("All three labels must occur in the dev data")
    rows = [[v - max(row) for v in row] for row in scores]
    freq = [gold.count(k) / n for k in range(3)]

    def evaluate(b):
        loss, mean_p, cross = 0.0, [0.0, 0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]]
        for row, g in zip(rows, gold):
            z = [v + o for v, o in zip(row, b)]
            top = max(z)
            e = [math.exp(v - top) for v in z]
            total = sum(e)
            loss += (math.log(total) + top - z[g]) / n
            p = [v / total for v in e]
            for k in range(3):
                mean_p[k] += p[k] / n
            for i in (1, 2):
                for j in (1, 2):
                    cross[i - 1][j - 1] += p[i] * p[j] / n
        return loss, mean_p, cross

    mean_scores = [sum(r[k] for r in rows) / n for k in range(3)]
    b = [math.log(freq[k]) - mean_scores[k] for k in range(3)]
    b = [v - b[0] for v in b]
    for _ in range(200):
        loss, mean_p, cross = evaluate(b)
        g1, g2 = mean_p[1] - freq[1], mean_p[2] - freq[2]
        if max(abs(g1), abs(g2)) < 1e-9:
            return b
        h11 = mean_p[1] - cross[0][0] + 1e-12
        h22 = mean_p[2] - cross[1][1] + 1e-12
        h12 = -cross[0][1]
        det = h11 * h22 - h12 * h12
        d1 = (h22 * g1 - h12 * g2) / det
        d2 = (h11 * g2 - h12 * g1) / det
        step = min(1.0, 10.0 / max(1.0, abs(d1), abs(d2)))
        slope = g1 * d1 + g2 * d2
        for _ in range(45):
            candidate = [0.0, b[1] - step * d1, b[2] - step * d2]
            if evaluate(candidate)[0] <= loss - 1e-4 * step * slope + 1e-15:
                b = candidate
                break
            step *= 0.5
        else:
            raise RuntimeError("Line search failed to reduce the dev cross-entropy")
    raise RuntimeError("Offset fit did not converge")


def main():
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results/runs.csv"
    source = Source(sys.argv[2] if len(sys.argv) > 2 else HERE / "results/prediction.zip")
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "run", "setup", "method", "granularity", "rotation", "pairs",
                         "raw_correct", "adjusted_correct", "offset_neutral", "offset_contradiction",
                         "pred_entailment", "pred_neutral", "pred_contradiction",
                         "gold_entailment", "gold_neutral", "gold_contradiction"])
        for seed, condition in source.runs:
            dev_scores, dev_gold = source.read(seed, condition, "dev")
            scores, gold = source.read(seed, condition, "matched")
            offsets = fit_offsets(dev_scores, dev_gold)
            raw = [predict(row) for row in scores]
            adjusted = [predict(row, offsets) for row in scores]
            writer.writerow([seed.replace("seed-", ""), condition, *describe(condition), len(gold),
                             sum(p == g for p, g in zip(raw, gold)),
                             sum(p == g for p, g in zip(adjusted, gold)),
                             f"{offsets[1]:.6f}", f"{offsets[2]:.6f}",
                             *[raw.count(k) for k in range(3)], *[gold.count(k) for k in range(3)]])
            print(f"scored {seed}/{condition}", file=sys.stderr)


if __name__ == "__main__":
    main()
