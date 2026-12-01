"""Write the presentation handoff from verified full-split prediction summaries."""
import csv
from statistics import mean, stdev
from inputs import development_audit, provenance
from study_matrix import DRAWS, FULL, MATRIX, SCALES, SEED_NAMES, complete_prefix


def main(report):
    def read(name):
        with (report / name).open() as stream:
            return list(csv.DictReader(stream))

    meta = provenance()
    accuracy_rows=read("accuracy.csv")
    results={(r["checkpoint"],r["condition"]):r for r in accuracy_rows if r["stratum"]=="all"}
    complete=complete_prefix(results)
    fitted=[str(r["seed"]) for r in meta["training"]]
    coverage=sum(int(r["complete"]) for r in read("coverage.csv"))
    lines=["# HellaSwag and MNLI · Presentation handoff","",
           f"Verified {coverage} of 106 HellaSwag conditions on the entire 10,042-question validation split. Fitted adapter seeds ({len(fitted)} of 5) are {', '.join(fitted) or 'pending'}. Fully evaluated seeds in the prespecified order ({len(complete)} of 5) are {', '.join(complete) or 'pending'}.",
           "","Each HellaSwag seed fits a rank-8 LoRA adapter on Qwen3-0.6B-Base’s query and value projections. It sees the same 10,000 training questions for one epoch. All 18 comparisons for that seed reuse its saved adapter. The MNLI comparisons reuse the five original adapters trained on MNLI.",
           "","[Condition coverage](coverage.csv) · [Overall and subgroup accuracy](accuracy.csv)",""]
    if complete:
        effects={(r["seed"],r["effect"],r["scale"],r["draw"]):r for r in read("paired_contrasts.csv")}
        def ci(key):
            r=effects[key]
            return f"{float(r['point_pp']):+.2f} pp (source-group 95% CI {float(r['lo95_pp']):+.2f} to {float(r['hi95_pp']):+.2f})"
        def accuracy(arms,conditions):
            return mean(float(results[a,c]["normalized_accuracy_pct"]) for a in arms for c in conditions)
        reference=accuracy(complete,["bf16"])
        lines+=["## Accuracy on HellaSwag","","| Model setting | Untuned base | Merged adapter | Tuned change from BF16 | Fine-tuning gain |","|---|---:|---:|---:|---:|"]
        for title,conds in (("BF16",["bf16"]),("Group 128, unrotated",["g128-off"]),("Group 128, mean rotated",[f"g128-{d}" for d in DRAWS]),
                            ("Per channel, unrotated",["row-off"]),("Per channel, mean rotated",[f"row-{d}" for d in DRAWS]),("GPTQ, group 128",["gptq"])):
            a=accuracy(["base"],conds);b=accuracy(complete,conds)
            lines.append(f"| {title} | {a:.2f}% | {b:.2f}% | {b-reference:+.2f} pp | {b-a:+.2f} pp |")
        lines+=["","The tuned column averages the completed seeds. Each rotated entry also averages six common fixed draws. Group 128 assigns a scale to each 128-weight group within an output row. Per-channel rounding assigns one scale to the entire row. Both use the same 128-wide rotation. The primary accuracy divides each candidate ending’s summed log likelihood by its character count.","","## Rotation, merging and uncertainty",""]
        spread=[]
        for scale,title in (("g128","Group 128"),("row","Per channel")):
            arms=[float(effects["completed mean","tuned rotation effect",scale,str(d)]["point_pp"]) for d in DRAWS]
            seeds=[float(effects[s,"tuned rotation effect",scale,"six-draw mean"]["point_pp"]) for s in complete]
            r=ci(("completed mean","tuned rotation effect",scale,"six-draw mean"))
            base_rotation=mean(float(effects["base","base rotation effect",scale,str(d)]["point_pp"]) for d in DRAWS)
            retention=ci(("completed mean","rotation effect on tuned gain",scale,"six-draw mean"))
            separate=ci(("completed mean","separate minus merged",scale+"-off",""))
            lines.extend([f"- **{title}.** Rotation changed tuned accuracy by {r} and untuned accuracy by {base_rotation:+.2f} pp. The mean change in the tuned model’s advantage over the equally quantized base was {retention}. Unrotated separate minus merged accuracy was {separate}."])
            for d,x in zip(DRAWS,arms):
                spread.append({"scale":scale,"level":"rotation draw","seed_or_draw":d,"tuned_effect_pp":x})
            for s,x in zip(complete,seeds):
                spread.append({"scale":scale,"level":"adapter seed","seed_or_draw":s,"tuned_effect_pp":x})
            lines.append(f"  The six draw-level effects ranged from {min(arms):+.2f} to {max(arms):+.2f} points (SD {stdev(arms):.2f})."+
                         (f" The between-adapter SD after averaging draws was {stdev(seeds):.2f} points." if len(seeds)>1 else " One fitted adapter contributes to this interim comparison."))
        from summarize import write_csv
        write_csv(report/"seed_draw_effects.csv",spread)
        lines+=["","The paired intervals resample 8,407 HellaSwag sources and condition on the evaluated seeds and six fixed draws. An effect qualifies as practically equivalent to zero at ±1 percentage point only if its entire interval lies within that band.","",
                "[Seed and draw effects](seed_draw_effects.csv) · [All paired contrasts](paired_contrasts.csv) · [Flip counts](flips.csv) · [Seed-42 decision margins](decision_margins.png) · [Seed-42 answer flips](answer_flips.png)","",
                "A decision margin is the gold ending’s length-normalized score minus the highest score among the three alternatives. The lower-right quadrant counts questions the BF16 model answered correctly and the four-bit model missed, apart from exact ties. The upper-left quadrant shows the reverse. Every panel uses the same axes and count scale.",""]
        lines+=["## Answer length and activity categories","",
                "| Tuned model | Ordinary accuracy | Length-normalized accuracy | Raw / normalized mean winning length | In-domain accuracy | Held-out category accuracy |",
                "|---|---:|---:|---:|---:|---:|"]
        for c,title in (("bf16","BF16"),("g128-off","Group 128, unrotated"),("row-off","Per channel, unrotated"),("gptq","GPTQ, group 128")):
            def cell(metric,stratum="all"):
                return mean(float(r[metric]) for r in accuracy_rows if r["checkpoint"] in complete and r["condition"]==c and r["stratum"]==stratum)
            lines.append(f"| {title} | {cell('accuracy_pct'):.2f}% | {cell('normalized_accuracy_pct'):.2f}% | {cell('raw_mean_winner_characters'):.1f} / {cell('mean_winner_characters'):.1f} chars | {cell('normalized_accuracy_pct','indomain'):.2f}% | {cell('normalized_accuracy_pct','zeroshot'):.2f}% |")
        lines+=["","The two likelihood rules can choose different endings for the same question. Winning-answer length describes that change in preference. The final two columns use the primary length-normalized score on 5,001 in-domain and 5,041 held-out-category questions. Both groups use the same supervised adapter.",""]
    else:
        lines+=["## Available full-split baseline pairs","","| Seed | Setting | Base | Tuned | Gain |","|---:|---|---:|---:|---:|"]
        for s in fitted:
            for c in ("bf16","g128-off","row-off","gptq"):
                if ("base",c) in results and (s,c) in results:
                    a=float(results["base",c]["normalized_accuracy_pct"])
                    b=float(results[s,c]["normalized_accuracy_pct"])
                    lines.append(f"| {s} | {c} | {a:.2f}% | {b:.2f}% | {b-a:+.2f} pp |")
        lines+=["","Six-draw rotation estimates will appear once the shared base and a complete adapter are verified.",""]
    text_checks=meta["text_checks"]
    checks=meta["hellaswag_checks"]
    audit = development_audit()
    lower,upper=audit["merged_dev_gain_source_ci95_pp"]
    lines+=["## Development check","",
            f"On {audit['n']:,} development questions, seed 42 improved BF16 length-normalized accuracy over the base by {audit['merged_dev_gain_pp']:+.2f} points (paired source-group 95% CI {lower:+.2f} to {upper:+.2f}). Applying the saved adapter separately and merging it into BF16 gave the same answer on {audit['merged_separate_agree']:,} questions. The separate path used {', '.join(x.removeprefix('torch.') for x in audit['separate_factor_dtypes'])} LoRA factors.",""]
    lines+=["## Verification","",f"All {sum(text_checks['matched_items'].values()):,} training, development and validation items matched the pinned harness preprocessing. Batch size {checks['scoring_batch']} matched all 300 reference decisions. Removing the rounding step reconstructed the original weights exactly and preserved all 300 decisions. The direct full-logit probe found a maximum absolute likelihood-sum difference of {checks['direct_reference_max_sum_diff']:.6g}.","",
            "MNLI’s original V2 per-channel arm used 1,024-wide blocks. The new comparison uses 128-wide blocks at both scales and the same six draws as HellaSwag. The separate-adapter control also differs across studies. HellaSwag keeps its saved FP32 adapter factors, while the original MNLI control casts its factors to BF16. The cross-task rotation comparison uses merged models. MNLI’s label-offset correction uses development labels. HellaSwag’s character normalization uses candidate length.","",
            "[Original MNLI V2 results](../../README.md)",""]
    if (report/"mnli_aligned.csv").exists():
        align=read("mnli_rotation_effects.csv")
        lines+=["## Six-draw comparison across tasks","",
                "| Scale | MNLI matched, raw | MNLI matched, offset-adjusted | HellaSwag, length-normalized |",
                "|---|---:|---:|---:|"]
        for s,title in (("g128","Group 128"),("row","Per channel")):
            chosen=[r for r in align if r["scale"]==s and r["checkpoint"] in complete]
            if chosen:
                raw=mean(float(r["raw_rotation_pp"]) for r in chosen)
                adj=mean(float(r["adjusted_rotation_pp"]) for r in chosen)
                hs=float(effects["completed mean","tuned rotation effect",s,"six-draw mean"]["point_pp"])
                lines.append(f"| {title} | {raw:+.2f} pp | {adj:+.2f} pp | {hs:+.2f} pp |")
        lines+=["","Each entry compares the rotated merged model with its unrotated counterpart on the same questions. All 36 reused MNLI settings reproduced the original per-seed table’s raw accuracy, adjusted accuracy, and fitted offsets. The datasets, learned adapters, and answer-scoring rules vary together. The comparison therefore tests whether the pattern recurs across these two tasks. Both use one Qwen3-0.6B-Base checkpoint and simulated four-bit weight rounding.","",
                "[Cross-task rotation figure](cross_task_rotation.png) · [Matched-transform MNLI results](mnli_aligned.csv) · [MNLI rotation effects](mnli_rotation_effects.csv)",""]
        replays=read("mnli_reference_replay.csv")
        total=sum(int(r["questions"]) for r in replays)
        decisions=sum(int(r["same_decision"]) for r in replays)
        identical=sum(int(r["exact_three_logits"]) for r in replays)
        largest=max(float(r["max_abs_logit_difference"]) for r in replays)
        lines+=[f"On the original full development batches, the 12 fresh MNLI reference runs reproduced {decisions:,} of {total:,} archived decisions and {identical:,} complete three-logit vectors exactly. The largest absolute logit difference was {largest:.6g}. [Reference replay by model](mnli_reference_replay.csv)",""]
        transform_rows=[r for r in read("mnli_per_channel_transforms.csv") if r["checkpoint"] in complete]
        lines+=["## Revisiting the original MNLI per-channel result","",
                "| Rotation draw | Original transform, raw | Matched transform, raw | Original, offset-adjusted | Matched, offset-adjusted |",
                "|---|---:|---:|---:|---:|"]
        for draw in ("0","1","2","Mean"):
            selected=[r for r in transform_rows if draw=="Mean" or r["draw"]==draw]
            values=[mean(float(r[f"{config}_{metric}_effect_pp"]) for r in selected)
                    for metric in ("raw","adjusted") for config in ("old_1024","matched_128")]
            lines.append("| "+draw+" | "+" | ".join(f"{v:+.2f} pp" for v in values)+" |")
        lines+=["","Each column measures the accuracy change from the same unrotated per-channel model. This comparison uses the original three draw IDs and the same five fitted adapters on matched MNLI. Block width and sign sharing changed together, so the table estimates their combined effect. A common draw ID indexes a signed transform under each convention.","",
                "[Per-seed transform comparison](mnli_per_channel_transforms.csv)",""]
    temp=report/"presentation_handoff.partial"
    temp.write_text("\n".join(lines))
    temp.replace(report/"presentation_handoff.md")
