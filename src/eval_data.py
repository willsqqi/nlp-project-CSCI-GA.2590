"""Build the fixed MNLI training/dev sample and full eligible held-out splits."""

import hashlib

from datasets import load_dataset

import mnli_pilot as legacy
DATA_REVISION = "da70db2af9d09693783c3320c4249840212ee221"
SEED = 42


def full_validation(dataset, tokenizer, train_groups, dev_groups):
    """Keep source order and count every example excluded by the v1 eligibility rules."""
    mapping = [legacy.LABELS.index(label) for label in dataset.features["label"].names]
    excluded = dict(invalid_label=0, train_premise=0, dev_premise=0, unencodable=0)
    rows = []
    for item in dataset:
        label = item["label"]
        if label < 0 or label >= len(mapping):
            excluded["invalid_label"] += 1
            continue
        normalized = " ".join(item["premise"].split())
        group = hashlib.sha256(normalized.encode()).hexdigest()
        if group in train_groups:
            excluded["train_premise"] += 1
            continue
        if group in dev_groups:
            excluded["dev_premise"] += 1
            continue
        tokens, truncated = legacy.encode_example(tokenizer, item["premise"], item["hypothesis"])
        if tokens is None:
            excluded["unencodable"] += 1
            continue
        rows.append((tokens, mapping[label], str(item["pairID"]), group, truncated))

    groups = {row[3] for row in rows}
    audit = {"source_rows": len(dataset), "scored_rows": len(rows), "excluded": excluded,
             "unique_premises": len(groups), "truncated": sum(row[4] for row in rows),
             "retained_train_overlap": len(groups & train_groups),
             "retained_dev_overlap": len(groups & dev_groups)}
    if len(rows) + sum(excluded.values()) != len(dataset):
        raise ValueError("Held-out row counts do not reconcile")
    if audit["retained_train_overlap"] or audit["retained_dev_overlap"]:
        raise ValueError("Retained held-out rows overlap the training or development premises")
    return rows, audit


def load_splits(tokenizer):
    """Return v1-format training rows, scoring splits and JSON-serializable coverage counts."""
    training_source = load_dataset(legacy.DATA_ID, revision=DATA_REVISION, split="train")
    train, dev = legacy.prepare_data(training_source, tokenizer, 10000, 2000, SEED)
    train_groups = {row[3] for row in train}
    dev_groups = {row[3] for row in dev}
    if train_groups & dev_groups:
        raise ValueError("Training and development samples share a premise")
    splits = {"dev": dev}
    audit = {"dataset": legacy.DATA_ID, "revision": DATA_REVISION, "data_seed": SEED,
             "train": {"partition": "train", "rows": len(train), "unique_premises": len(train_groups)},
             "dev": {"partition": "train", "rows": len(dev), "unique_premises": len(dev_groups),
                     "train_overlap": 0}}
    for split in ("matched", "mismatched"):
        source_name = "validation_" + split
        source = load_dataset(legacy.DATA_ID, revision=DATA_REVISION, split=source_name)
        splits[split], audit[split] = full_validation(source, tokenizer, train_groups, dev_groups)
        audit[split]["partition"] = source_name
    return train, splits, audit
