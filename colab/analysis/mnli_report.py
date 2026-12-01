"""Reproduce raw and development-adjusted matched MNLI accuracy at fixed width."""
import csv

import numpy as np

from inputs import DATA, REFERENCE, provenance
from study_matrix import DRAWS, RTN, SCALES, SEED_NAMES
from summarize import write_csv
from label_offsets import fit_label_offsets

ARMS = ("base", *SEED_NAMES)
REUSE=("bf16","g128-off","row-off","g128-0","g128-1","g128-2")


def compare_archived_table(records):
    """Match each reused model to the accuracy and fitted offsets published in V2."""
    with (REFERENCE/"original_mnli.csv").open() as f:
        archived={(r["seed"] or "base",r["arm"],r["quantizer"],r["granularity"],r["bits"],r["rotation"]):r
                  for r in csv.DictReader(f)}
    checked=0
    for rec in records:
        if rec["source"]!="archived V2":
            continue
        arm,condition=rec["checkpoint"],rec["condition"]
        if condition=="bf16":
            key=(arm,"base" if arm=="base" else "ref","reference","none","16","none")
        else:
            scale,draw=condition.split("-")
            key=(arm,"base" if arm=="base" else "merged","rtn_asym","per_channel" if scale=="row" else "g128","4","none" if draw=="off" else draw)
        old=archived[key]
        for new_col,old_col in (("raw_pct","accuracy_pct"),("adjusted_pct","corrected_accuracy_pct"),
                                ("offset_neutral","offset_neutral"),("offset_contradiction","offset_contradiction")):
            if abs(rec[new_col]-float(old[old_col]))>0.00000051:
                raise ValueError(f"Published MNLI value differs for {key}, {old_col}")
        checked+=1
    assert checked==36
    return archived


def main(out):
    records, lookup, replays = [], {}, []
    meta = provenance()
    with np.load(DATA / "mnli/predictions.npz", allow_pickle=False) as packed:
        gold = packed["matched_gold"]
        dev_gold = packed["dev_gold"]
        assert len(dev_gold) == 2000 and len(gold) == 9780
        for arm in ARMS:
            for c in ("bf16", *RTN):
                key = f"{arm}__{c}"
                reused = c in REUSE
                data = {split: packed[f"{key}__{split}"].astype(np.float64)
                        for split in ("dev", "matched")}
                if c in ("bf16", "g128-0"):
                    check = meta["mnli_prefix_checks"][key]
                    old, fresh = data["dev"], packed[f"replay__{key}"]
                    same = fresh.argmax(1) == old.argmax(1)
                    assert same[:300].sum() == 300
                    replays.append({"checkpoint": arm, "condition": c, "questions": len(same),
                                    "same_decision": int(same.sum()), "exact_three_logits": int((fresh == old).all(1).sum()),
                                    "max_abs_logit_difference": float(np.abs(fresh-old).max()),
                                    "first_300_same_decision": int(same[:300].sum()),
                                    "standalone_300_same_decision": check["standalone_prefix_agree"],
                                    "standalone_300_max_abs_logit_difference": check["standalone_prefix_max_abs_logit_difference"]})
                offsets=fit_label_offsets(data["dev"],dev_gold)
                raw=data["matched"].argmax(1);adj=(data["matched"]+offsets).argmax(1)
                rec={"checkpoint":arm,"condition":c,"source":"archived V2" if reused else "new fixed-width evaluation",
                     "n":len(gold),"raw_pct":100*(raw==gold).mean(),"adjusted_pct":100*(adj==gold).mean(),
                     "neutral_raw_pct":100*(raw==1).mean(),"offset_neutral":offsets[1],"offset_contradiction":offsets[2]}
                records.append(rec);lookup[arm,c]=rec
    archived=compare_archived_table(records)
    effects=[]
    for arm in ARMS:
        for s in SCALES:
            for d in DRAWS:
                row={"checkpoint":arm,"scale":s,"draw":d}
                for k in ("raw_pct","adjusted_pct"):
                    row[k.removesuffix("_pct")+"_rotation_pp"]=lookup[arm,f"{s}-{d}"][k]-lookup[arm,s+"-off"][k]
                    row[k.removesuffix("_pct")+"_vs_bf16_pp"]=lookup[arm,f"{s}-{d}"][k]-lookup[arm,"bf16"][k]
                effects.append(row)
    write_csv(out/"mnli_aligned.csv",records);write_csv(out/"mnli_rotation_effects.csv",effects)
    write_csv(out/"mnli_reference_replay.csv",replays)
    width_results=[]
    for arm in ARMS:
        for draw in (0,1,2):
            old=archived[arm,"base" if arm=="base" else "merged","rtn_asym","per_channel","4",str(draw)]
            off=lookup[arm,"row-off"]
            new=lookup[arm,f"row-{draw}"]
            row={"checkpoint":arm,"draw":draw}
            for metric,old_col in (("raw","accuracy_pct"),("adjusted","corrected_accuracy_pct")):
                baseline=off[metric+"_pct"]
                row[f"old_1024_{metric}_effect_pp"]=float(old[old_col])-baseline
                row[f"matched_128_{metric}_effect_pp"]=new[metric+"_pct"]-baseline
            width_results.append(row)
    write_csv(out/"mnli_per_channel_transforms.csv",width_results)
    with (out/"paired_contrasts.csv").open() as f:
        hs={(r["scale"],int(r["draw"])):float(r["point_pp"]) for r in csv.DictReader(f)
            if r["seed"]=="completed mean" and r["effect"]=="tuned rotation effect" and r["draw"].isdigit()}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(9.6,3.4),sharey=True,layout="constrained")
    for ax,title,metric in zip(axes,("HellaSwag · length-normalized","MNLI · raw","MNLI · offset-adjusted"),(None,"raw_rotation_pp","adjusted_rotation_pp")):
        for scale,label,color,marker in (("g128","Group 128","#246D79","o"),("row","Per channel","#AB4B30","s")):
            points=[hs[scale,d] if metric is None else np.mean([r[metric] for r in effects if r["checkpoint"]!="base" and r["scale"]==scale and r["draw"]==d]) for d in DRAWS]
            ax.plot(DRAWS,points,color=color,marker=marker,linewidth=1.3,markersize=4.5,label=label)
        ax.axhline(0,ls="--",color=".45",lw=.8)
        ax.set(title=title,xticks=DRAWS,xlabel="Rotation draw")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Accuracy change from unrotated (pp)")
    axes[-1].legend(frameon=False,fontsize=8)
    fig.savefig(out/"cross_task_rotation.png",dpi=180)
    plt.close(fig)
    print(f"Verified {len(records)} MNLI settings and {len(replays)} development replays.")
