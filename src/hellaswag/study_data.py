"""Pin HellaSwag and prepare disjoint pilot, training, and evaluation samples."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

MODEL = "Qwen/Qwen3-0.6B-Base"
REV = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
DATA = "Rowan/hellaswag"
DATA_REV = "218ec52e09a7e7462a5400043bb9a69a41d06b76"
OUT = Path("rerun") / "hellaswag"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(path)


def clean(text):
    return re.sub(r"\[.*?\]", "", text.strip().replace(" [title]", ". ")).replace("  ", " ")


def prompt(r):
    return clean(r["activity_label"] + ": " + r["ctx_a"] + " " + r["ctx_b"].capitalize())


def prompt_key(r):
    return " ".join(prompt(r).casefold().split())


def select(rows, count, tag):
    return sorted(rows, key=lambda r: digest(f"2026:{tag}:{r['row_id']}"))[:count]


def prepare():
    from datasets import load_dataset
    from transformers import AutoTokenizer
    if (OUT / "manifest.json").exists():
        for split in ("train", "dev", "eval"):
            path = OUT / (split + ".jsonl")
            expected = json.loads((OUT / "manifest.json").read_text())["hashes"][split]
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Prepared split changed: {split}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    rev_path = OUT / "data_revision.json"
    if not rev_path.exists():
        save_json(rev_path, DATA_REV)
    rev = json.loads(rev_path.read_text())
    dataset = load_dataset(DATA, revision=rev)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    train = [dict(r,row_id=f"train-{i}") for i,r in enumerate(dataset["train"])]
    val = [dict(r,row_id=f"validation-{i}") for i,r in enumerate(dataset["validation"])]
    assert (len(train), len(val)) == (39905, 10042)
    val_groups = {r["source_id"] for r in val}
    val_keys = {prompt_key(r) for r in val}
    eligible = [r for r in train if r["source_id"] not in val_groups and prompt_key(r) not in val_keys]
    groups = defaultdict(list)
    for r in eligible:
        groups[r["source_id"]].append(r)
    dev = []
    for group in sorted(groups, key=lambda x: digest(f"2026:dev:{x}")):
        dev.extend(groups[group])
        if len(dev) >= 1000:
            break
    dev_groups = {r["source_id"] for r in dev}
    dev_keys = {prompt_key(r) for r in dev}
    fit = select([r for r in eligible if r["source_id"] not in dev_groups and prompt_key(r) not in dev_keys], 10000, "train")
    strata = defaultdict(list)
    for r in val:
        strata[r["split_type"]].append(r)
    ev = val
    assert len(fit) == 10000 and len(ev) == 10042
    summary = {"dataset": DATA, "revision": rev, "model": MODEL, "model_revision": REV,
               "data_seed": 2026, "excluded_train": len(train)-len(eligible), "official_strata": {k: len(v) for k,v in strata.items()}, "hashes": {}, "splits": {}}
    for split, rows in (("train",fit), ("dev",dev), ("eval",ev)):
        path = OUT / (split + ".jsonl")
        temp = path.with_suffix(".partial")
        max_length = 0
        with temp.open("w") as f:
            for r in rows:
                ctx = prompt(r)
                choices = [clean(c) for c in r["endings"]]
                # The harness transfers trailing context whitespace to the continuation.
                head = ctx.rstrip()
                prefix = tokenizer.encode(head, add_special_tokens=False)
                encodings = tokenizer([ctx+" "+c for c in choices], add_special_tokens=False)["input_ids"]
                if not all(seq[:len(prefix)] == prefix for seq in encodings):
                    # The pinned harness slices each joint encoding at the standalone context length.
                    if not prefix or not all(len(seq) > len(prefix) for seq in encodings):
                        raise ValueError(f"Unscorable boundary in {r['ind']}")
                assert all(len(seq)>len(prefix)>0 and len(c)>0 for seq,c in zip(encodings,choices))
                max_length = max(max_length,max(map(len, encodings)))
                out = {"id":r["row_id"],"ind":r["ind"], "source":r["source_id"], "stratum":r["split_type"],
                       "gold":int(r["label"]), "prefix":len(prefix), "ids":encodings,
                       "lengths":list(map(len,choices))}
                f.write(json.dumps(out,separators=(",",":"))+"\n")
        temp.replace(path)
        summary["hashes"][split] = hashlib.sha256(path.read_bytes()).hexdigest()
        summary["splits"][split] = {"n":len(rows),"max_length":max_length,"strata":dict(Counter(r["split_type"] for r in rows))}
    save_json(OUT/"manifest.json",summary)
    print(json.dumps(summary["splits"]),flush=True)


def load_rows(split):
    return [json.loads(line) for line in (OUT/(split+".jsonl")).read_text().splitlines()]


if __name__ == "__main__":
    prepare()

