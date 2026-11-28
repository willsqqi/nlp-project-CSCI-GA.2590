"""Build the result tables from runs.csv. Usage: python aggregate.py [runs.csv] [output_folder]"""
import csv
import sys
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).parent
SEEDS = ["42", "43", "44", "45", "46"]


def load(path):
    runs = {}
    with open(path, newline="") as stream:
        for r in csv.DictReader(stream):
            pairs = int(r["pairs"])
            r["raw"] = 100 * int(r["raw_correct"]) / pairs
            r["adjusted"] = 100 * int(r["adjusted_correct"]) / pairs
            runs[(r["seed"], r["setup"], r["method"], r["granularity"], r["rotation"])] = r
    return runs


def per_seed(runs, setup, method, granularity="g128", rotation="none", key="adjusted"):
    if setup == "reference":
        method, granularity = "bf16", "none"
    values = []
    for seed in SEEDS:
        run = runs.get((seed, setup, method, granularity, rotation))
        if run is None:
            raise ValueError(f"Missing run: seed {seed}, {setup}, {method}, {granularity}, rotation {rotation}")
        values.append(run[key] if isinstance(key, str) else key(run))
    return values


def fmt(values):
    return f"{mean(values):.2f}", f"{stdev(values):.2f}"


def write(path, header, rows):
    with open(path, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    runs = load(sys.argv[1] if len(sys.argv) > 1 else HERE / "results/runs.csv")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "results"
    out.mkdir(parents=True, exist_ok=True)

    for name, build in (("main_table", main_table), ("label_shift_table", label_shift_table),
                        ("loss_breakdown", loss_breakdown), ("rotation_table", rotation_table)):
        try:
            header, rows = build(runs)
        except ValueError as error:
            print(f"skipped {name}: {error}", file=sys.stderr)
            continue
        write(out / f"{name}.csv", header, rows)


SETUPS = [("reference", "bf16"), ("merged", "rtn"), ("separate", "rtn"), ("retrained", "rtn"),
          ("merged", "gptq"), ("separate", "gptq"), ("retrained", "gptq")]


def main_table(runs):
    base = runs.get(("base", "base model", "bf16", "none", "none"))
    rows = [["base model (no fine-tuning)", "bf16", f"{base['raw']:.2f}", "", f"{base['adjusted']:.2f}", ""]] if base else []
    for setup, method in SETUPS:
        rows.append([setup, method, *fmt(per_seed(runs, setup, method, key="raw")),
                     *fmt(per_seed(runs, setup, method))])
    return ["setup", "method", "raw_acc", "raw_sd", "adjusted_acc", "adjusted_sd"], rows


def label_shift_table(runs):
    def shares(run):
        return [100 * int(run[f"pred_{label}"]) / int(run["pairs"]) for label in ("entailment", "neutral", "contradiction")]
    first = runs[(SEEDS[0], "reference", "bf16", "none", "none")]
    gold = [100 * int(first[f"gold_{label}"]) / int(first["pairs"]) for label in ("entailment", "neutral", "contradiction")]
    rows = [["gold labels", "", *[f"{v:.1f}" for v in gold], "", "", ""]]
    ref_raw = per_seed(runs, "reference", "bf16", key="raw")
    ref_adj = per_seed(runs, "reference", "bf16")
    for setup, method in SETUPS:
        share = [mean(values) for values in zip(*per_seed(runs, setup, method, key=shares))]
        row = [setup, method, *[f"{v:.1f}" for v in share]]
        if setup == "reference":
            row += ["", "", ""]
        else:
            raw_drop = [a - b for a, b in zip(ref_raw, per_seed(runs, setup, method, key="raw"))]
            adj_drop = [a - b for a, b in zip(ref_adj, per_seed(runs, setup, method))]
            row += [f"{mean(raw_drop):.2f}", f"{mean(adj_drop):.2f}",
                    f"{100 * (1 - mean(adj_drop) / mean(raw_drop)):.0f}"]
        rows.append(row)
    return (["setup", "method", "pred_entailment_pct", "pred_neutral_pct", "pred_contradiction_pct",
             "raw_drop", "adjusted_drop", "pct_of_drop_from_label_preference"], rows)


def loss_breakdown(runs):
    rows = []
    for method in ("rtn", "gptq"):
        ref = per_seed(runs, "reference", "bf16")
        sep = per_seed(runs, "separate", method)
        mrg = per_seed(runs, "merged", method)
        ret = per_seed(runs, "retrained", method)
        for name, first_values, second_values in [
                ("rounding the base weights (reference - separate)", ref, sep),
                ("merging the adapter first (separate - merged)", sep, mrg),
                ("retraining on the 4-bit base (retrained - separate)", ret, sep),
                ("loss left after retraining (reference - retrained)", ref, ret)]:
            diff = [a - b for a, b in zip(first_values, second_values)]
            rows.append([method, name, *fmt(diff), sum(d > 0 for d in diff)])
    return ["method", "comparison", "mean_points", "sd_points", "adapters_positive"], rows


def rotation_table(runs):
    rows = []
    for granularity in ("g128", "per_channel"):
        raw0 = mean(per_seed(runs, "merged", "rtn", granularity, "none", "raw"))
        adj0 = mean(per_seed(runs, "merged", "rtn", granularity, "none"))
        for rotation in ("none", "0", "1", "2"):
            raw = mean(per_seed(runs, "merged", "rtn", granularity, rotation, "raw"))
            adj = mean(per_seed(runs, "merged", "rtn", granularity, rotation))
            rows.append([granularity, rotation, f"{raw:.2f}", f"{raw - raw0:+.2f}", f"{adj:.2f}", f"{adj - adj0:+.2f}"])
    return ["granularity", "rotation", "raw_acc", "raw_change", "adjusted_acc", "adjusted_change"], rows


if __name__ == "__main__":
    main()
