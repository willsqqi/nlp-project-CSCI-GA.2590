"""Save one aligned vector of three MNLI label scores per input example."""

import csv
import math
from pathlib import Path


LABEL_COLUMNS = ("entailment", "neutral", "contradiction")


def write_predictions(directory, split, condition, rows, scores):
    """Write raw logits in input order and return first-index argmax accuracy."""
    if split not in ("dev", "matched", "mismatched"):
        raise ValueError(f"Unsupported evaluation split: {split}")
    if not len(rows) or len(rows) != len(scores):
        raise ValueError("Expected an equally sized, nonempty set of rows and scores")
    if hasattr(scores, "tolist"):
        scores = scores.tolist()

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{split}_predictions.csv"
    partial = destination.with_suffix(".csv.partial")
    correct = 0
    top_ties = 0
    with partial.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("pair_id", "premise_group", "split", "gold", "condition", *LABEL_COLUMNS))
        for (_, gold, pair_id, premise_group, _), values in zip(rows, scores, strict=True):
            logits = tuple(float(value) for value in values)
            if len(logits) != len(LABEL_COLUMNS) or not all(map(math.isfinite, logits)):
                raise ValueError(f"Invalid label scores for {pair_id}: {logits}")
            if gold not in range(len(LABEL_COLUMNS)):
                raise ValueError(f"Invalid gold label for {pair_id}: {gold}")
            top = max(logits)
            correct += logits.index(top) == gold
            top_ties += logits.count(top) > 1
            writer.writerow((pair_id, premise_group, split, LABEL_COLUMNS[gold], condition, *logits))
    partial.replace(destination)
    return {"rows": len(rows), "correct": correct, "accuracy": correct / len(rows), "top_ties": top_ties}
