"""Recreate full HellaSwag accuracy, paired contrasts and flip counts on CPU."""
import csv

import numpy as np

from inputs import DATA
from study_matrix import DRAWS, FULL, MATRIX, SCALES, SEED_NAMES, SEPARATE, complete_prefix


def write_csv(path, records):
    if not records:
        return
    tmp = path.with_suffix(".partial")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def main(directory):
    packed = np.load(DATA / "hellaswag/predictions.npz", allow_pickle=False)
    gold, strata = packed["gold"], packed["stratum"]
    n_questions = len(gold)
    assert len(np.unique(packed["id"])) == n_questions == 10042
    c = packed["characters"]
    assert c.shape == (n_questions, 4) and np.all(c > 0)
    groups, inverse = np.unique(packed["source"], return_inverse=True)
    group_n = np.bincount(inverse)
    # Draw the same source multiplicities once for every paired contrast.
    weights = None
    denominators = None
    def ci_and_point(values):
        nonlocal weights, denominators
        if weights is None:
            rng = np.random.default_rng(2026)
            weights = np.empty((2000,len(groups)),dtype=np.float32)
            for i in range(len(weights)):
                draws = rng.integers(0,len(groups),size=len(groups))
                weights[i] = np.bincount(draws,minlength=len(groups))
            denominators = weights @ group_n.astype(np.float32)
        weighted = np.bincount(inverse, weights=values)
        samples = (weights @ weighted.astype(np.float32))/denominators
        lo,hi = np.percentile(samples,[2.5,97.5])
        return {k: round(100*float(v),4) for k,v in (("point_pp",values.mean()),("lo95_pp",lo),("hi95_pp",hi))}

    outcomes, winners, margins, acc, flips = {}, {}, {}, [], []
    for label,conditions in MATRIX.items():
        for cond in conditions:
            s = packed[f"{label}__{cond}"]
            assert s.shape == (n_questions, 4) and np.isfinite(s).all()
            # Match the scorer's FP32 division before computing decision margins.
            normalized = (s / c.astype(np.float32)).astype(np.float64)
            raw_winner = s.argmax(1)
            winner = normalized.argmax(1)
            right = winner==gold
            key = (label,cond)
            outcomes[key] = right.astype(float)
            winners[key] = winner
            other = normalized.copy()
            other[np.arange(n_questions),gold] = -np.inf
            margin = normalized[np.arange(n_questions),gold]-other.max(1)
            margins[key] = margin
            for name,mask in (("all",np.ones(n_questions,bool)),("indomain",strata=="indomain"),("zeroshot",strata=="zeroshot")):
                acc.append({"checkpoint":label,"condition":cond,"stratum":name,"n":int(mask.sum()),
                            "accuracy_pct":round(100*float((raw_winner[mask]==gold[mask]).mean()),4),
                            "normalized_accuracy_pct":round(100*float(right[mask].mean()),4),
                            "mean_winner_characters":round(float(c[np.arange(n_questions),winner][mask].mean()),3),
                            "raw_mean_winner_characters":round(float(c[np.arange(n_questions),raw_winner][mask].mean()),3),
                            "raw_vs_normalized_disagree_pct":round(100*float((raw_winner[mask]!=winner[mask]).mean()),4)})
    effects = []
    def paired(name, scale, draw, terms, seed):
        if all(key in outcomes for _,key in terms):
            values = sum(sign*outcomes[key] for sign,key in terms)
            effects.append({"seed":seed,"effect":name,"scale":scale,"draw":draw,**ci_and_point(values)})

    for label,conditions in MATRIX.items():
        for k in conditions:
            if k=="bf16":continue
            key=(label,k)
            ref=(label.removeprefix("separate-"),"bf16")
            if key not in outcomes or ref not in outcomes:
                continue
            pre,post=outcomes[ref].astype(bool),outcomes[key].astype(bool)
            flips.append({"checkpoint":label,"condition":k,"n":n_questions,"bf16_correct":int(pre.sum()),
                          "bf16_wrong":int((~pre).sum()),"correct_to_wrong":int((pre&~post).sum()),"wrong_to_correct":int((~pre&post).sum()),
                          "changed_answers":int((winners[ref]!=winners[key]).sum())})
            paired("change from BF16",k,"",[(1,key),(-1,ref)],label)
    prefix=complete_prefix(outcomes)
    for seed in (*SEED_NAMES,"completed mean"):
        if seed=="completed mean":
            if not prefix:continue
            for c in FULL:
                outcomes[seed,c]=np.mean([outcomes[s,c] for s in prefix],axis=0)
            for c in SEPARATE:
                outcomes["separate-"+seed,c]=np.mean([outcomes["separate-"+s,c] for s in prefix],axis=0)
        paired("BF16 tuned gain","none","off",[(1,(seed,"bf16")),(-1,("base","bf16"))],seed)
        for c in FULL[1:]:
            paired("tuned gain over matching quantized base",c,"",[(1,(seed,c)),(-1,("base",c))],seed)
        for c in SEPARATE:
            paired("separate minus merged",c,"",[(1,("separate-"+seed,c)),(-1,(seed,c))],seed)
        both_scales=[]
        for scale in SCALES:
            gains=[]; retentions=[]
            for d in DRAWS:
                off=scale+"-off"; on=f"{scale}-{d}"
                gain=[(1,(seed,on)),(-1,(seed,off))]
                retention=gain+[(-1,("base",on)),(1,("base",off))]
                paired("tuned rotation effect",scale,d,gain,seed)
                paired("rotation effect on tuned gain",scale,d,retention,seed)
                gains.extend((a/len(DRAWS),k) for a,k in gain)
                retentions.extend((a/len(DRAWS),k) for a,k in retention)
            paired("tuned rotation effect",scale,"six-draw mean",gains,seed)
            paired("rotation effect on tuned gain",scale,"six-draw mean",retentions,seed)
            both_scales.extend((w if scale=="g128" else -w,k) for w,k in gains)
        paired("group-128 minus per-channel tuned rotation effect","both","six-draw mean",both_scales,seed)
    for scale in SCALES:
        for d in DRAWS:
            paired("base rotation effect",scale,d,[(1,("base",f"{scale}-{d}")),(-1,("base",scale+"-off"))],"base")
    directory.mkdir(exist_ok=True)
    write_csv(directory/"accuracy.csv",acc)
    write_csv(directory/"paired_contrasts.csv",effects)
    write_csv(directory/"flips.csv",flips)
    coverage=[{"checkpoint":label,"complete":sum((label,c) in outcomes for c in conditions),"planned":len(conditions)} for label,conditions in MATRIX.items()]
    write_csv(directory/"coverage.csv",coverage)
    print(f"Verified {sum(r['complete'] for r in coverage)}/106 full-split conditions. Complete seed prefix: {prefix}.")
    chart_keys=[("42",x) for x in ("bf16","g128-off","g128-0","row-off","row-0")]
    if all(key in margins for key in chart_keys):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        limit = max(abs(margins[key]).max() for key in chart_keys)*1.015
        from matplotlib.colors import LogNorm
        fig,axes=plt.subplots(2,2,figsize=(8.2,6.9),sharex=True,sharey=True,layout="constrained")
        panels=[]
        for ax,key,title in zip(axes.flat,chart_keys[1:],("Group 128 · unrotated","Group 128 · rotation draw 0","Per channel · unrotated","Per channel · rotation draw 0")):
            panels.append(ax.hexbin(margins[chart_keys[0]],margins[key],gridsize=65,mincnt=1,cmap="viridis",extent=(-limit,limit,-limit,limit)))
            ax.axhline(0,color="0.5",linewidth=.6);ax.axvline(0,color="0.5",linewidth=.6)
            ax.plot([-limit,limit],[-limit,limit],color="0.4",ls="--",lw=.7)
            ax.set(xlim=(-limit,limit),ylim=(-limit,limit),title=title,aspect="equal")
        color_scale=LogNorm(vmin=1,vmax=max(max(p.get_array()) for p in panels))
        for panel in panels:
            panel.set_norm(color_scale)
        fig.colorbar(panels[0],ax=axes.ravel().tolist(),shrink=.70,label="Questions per hexagon")
        fig.supxlabel("BF16 gold-answer margin (nats per character)");fig.supylabel("Four-bit gold-answer margin (nats per character)")
        fig.savefig(directory/"decision_margins.png",dpi=180)
        plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(8.4,3.5),sharey=True,layout="constrained")
        index={r["condition"]:r for r in flips if r["checkpoint"]=="42"}
        for ax,scale,title in zip(axes,("g128","row"),("Group 128","Per channel")):
            entries=[index[f"{scale}-{d}"] for d in ("off",*DRAWS) if f"{scale}-{d}" in index]
            x=np.arange(len(entries))
            loss=[100*r["correct_to_wrong"]/r["n"] for r in entries]
            gain=[100*r["wrong_to_correct"]/r["n"] for r in entries]
            ax.bar(x-.19,gain,.38,color="#24776A",label="Wrong to correct")
            ax.bar(x+.19,loss,.38,color="#B75D38",label="Correct to wrong")
            ax.set_xticks(x,["Off" if r["condition"].endswith("off") else r["condition"].split("-")[1] for r in entries])
            ax.set_xlabel("Rotation draw")
            ax.set_title(title)
            ax.spines[["top","right"]].set_visible(False)
        axes[0].set_ylabel("Share of all questions (%)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="outside lower center",ncols=2,frameon=False,fontsize=9)
        fig.savefig(directory/"answer_flips.png",dpi=180)
        plt.close(fig)
