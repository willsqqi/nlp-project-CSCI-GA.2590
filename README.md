# How much of an MNLI fine-tune survives low-bit quantization?

Train a LoRA adapter on Qwen3-0.6B-Base and measure how much of its accuracy gain on Multi-Genre Natural Language Inference (MNLI) survives simulated weight quantization. The extension tests whether a fixed rotation before 4-bit rounding preserves more of that gain.

## Setup

Each MNLI pair is posed as a question with three answers: A (entailment), B (neutral) and C (contradiction). The model's prediction is the answer token with the highest score. The adapter is a rank 8 LoRA on the query and value projections, trained for one epoch on 10,000 training pairs.

Quantization is simulated. We round the weights of every attention and MLP projection to 4 bits and keep inference in 16-bit. With rotation, each block of weights is multiplied by a signed Hadamard matrix before rounding and rotated back afterwards.

## Initial runs

We first followed the proposal: two adapters (seeds 42 and 43), 2,000 validation pairs and symmetric 4-bit rounding. The two seeds disagreed about rotation. It lowered the 4-bit task gain by 9.4 points for seed 42 and raised it by 3.5 points for seed 43. Both 4-bit models also predicted "neutral" much more often than the gold labels do.

## Revised design

With two seeds pointing in opposite directions, we needed more runs before drawing any conclusion about rotation. The final study uses five adapters (seeds 42–46), three rotation draws and the full validation_matched split (9,780 pairs). Rounding is asymmetric round-to-nearest (RTN) or GPTQ, both with groups of 128.

To see where the 4-bit loss comes from, we build a 4-bit model from each adapter in three ways:

- *merged*: merge the adapter into the base, then quantize
- *separate*: quantize the base and keep the adapter in 16-bit
- *retrained*: train a new adapter on the quantized base

Because of the shift toward "neutral", we also report adjusted accuracy. Two label-score offsets are fitted on 2,000 pairs from the training split and applied unchanged to validation. The offsets need little data: with only 100 fitting pairs, adjusted accuracy stays within about 0.8 points of the full fit (`dev_size_table.csv`).

## Results

All numbers are on matched validation, as accuracy in %, mean ± SD over the five adapters.

### How much of the fine-tuning gain survives?

| Setup | Raw | Adjusted |
|---|---|---|
| Base model, no fine-tuning | 33.3 | 52.8 |
| 16-bit reference | 83.5 ± 0.5 | 83.7 ± 0.2 |
| 4-bit RTN, merged | 69.3 ± 6.1 | 80.4 ± 0.7 |
| 4-bit RTN, separate | 66.8 ± 6.6 | 80.5 ± 0.6 |
| 4-bit RTN, retrained | 82.0 ± 0.6 | 82.5 ± 0.4 |
| 4-bit GPTQ, merged | 77.6 ± 2.4 | 81.2 ± 1.0 |
| 4-bit GPTQ, separate | 80.3 ± 2.1 | 81.8 ± 0.6 |
| 4-bit GPTQ, retrained | 82.6 ± 0.3 | 83.1 ± 0.3 |

| Model | Predicted neutral (%) | Raw drop | Adjusted drop |
|---|---|---|---|
| Gold labels | 31.8 | | |
| 16-bit reference | 32.2 | | |
| 4-bit RTN, merged | 57.8 | 14.1 | 3.3 |
| 4-bit GPTQ, merged | 44.0 | 5.9 | 2.5 |

Plain RTN takes raw accuracy from 83.5% to 69.3%. Most of that drop comes from the model leaning toward "neutral", which it predicts for 57.8% of pairs against 31.8% in the gold labels. After the offsets correct for this, RTN loses 3.3 points and GPTQ loses 2.5.

### What did rotation preserve?

All rows use the merged RTN model. Rows marked "none" have no rotation, and the numbers in brackets are changes from that row.

| Rounding | Rotation | Raw | Adjusted |
|---|---|---|---|
| Groups of 128 | none | 69.3 | 80.4 |
| Groups of 128 | draw 0 | 73.3 (+4.0) | 80.6 (+0.2) |
| Groups of 128 | draw 1 | 78.8 (+9.5) | 81.3 (+0.8) |
| Groups of 128 | draw 2 | 78.2 (+8.9) | 81.0 (+0.6) |
| Per output channel | none | 67.2 | 71.4 |
| Per output channel | draw 0 | 52.0 (−15.1) | 73.5 (+2.1) |
| Per output channel | draw 1 | 67.0 (−0.1) | 76.4 (+5.0) |
| Per output channel | draw 2 | 59.7 (−7.5) | 73.8 (+2.4) |

Raw accuracy moves by up to 15 points from one draw to the next, so on raw numbers rotation can look helpful or harmful. Adjusted accuracy goes up for every draw. The gain is small with groups of 128 (0.2–0.8 points) and larger with per-channel rounding (2.1–5.0), where the unrotated model is much weaker.

### Where does the 4-bit loss come from?

| Adjusted accuracy change (points) | RTN | GPTQ |
|---|---|---|
| Rounding the base weights (reference − separate) | +3.2 ± 0.5 | +1.9 ± 0.4 |
| Keeping the adapter separate (separate − merged) | +0.1 ± 0.3 | +0.6 ± 1.0 |
| Retraining on the 4-bit base (retrained − separate) | +2.0 ± 0.7 | +1.3 ± 0.3 |
| Remaining loss (reference − retrained) | +1.2 ± 0.3 | +0.6 ± 0.3 |

Keeping the adapter in 16-bit barely matters. Most of the loss comes from rounding the base weights, and retraining the adapter on the quantized base wins back about two thirds of it with either method.

## Conclusion

Most of the fine-tuning gain survives 4-bit quantization once the shift toward "neutral" is taken into account. What remains comes mainly from rounding the base weights. GPTQ makes that loss smaller, and retraining the adapter on the quantized base brings the model within 1.2 points of the 16-bit reference with RTN and 0.6 with GPTQ. Rotation gives a small, consistent gain in adjusted accuracy, while its effect on raw accuracy depends heavily on the draw.

## Scope

All results come from one model, one task and one fine-tuning recipe, with quantization simulated on the weights only.

## Repository structure

```
.
├── README.md
├── results/
│   ├── prediction.zip           per-example label scores for 71 runs
│   ├── runs.csv                 raw and adjusted counts per run
│   ├── main_table.csv           accuracy by setup
│   ├── label_shift_table.csv    predicted label shares
│   ├── rotation_table.csv       rotation results
│   ├── loss_breakdown.csv       where the 4-bit loss comes from
│   └── dev_size_table.csv       adjusted accuracy with fewer fitting pairs
├── score_predictions.py         builds runs.csv
├── aggregate.py                 builds the tables
├── check_dev_size.py            builds dev_size_table.csv
├── src/                         GPU training and scoring code
└── requirements.txt
```

Run names in `prediction.zip` and `runs.csv` combine the setup (`ref`, `merged`, `baseq` for separate, `qtrain` for retrained), the rounding rule (`rtn_asym` or `gptq`), the granularity (`g128` or `per_channel`), the bit width (`w4` or `w16`) and the rotation (`rotnone` or `rot0`–`rot2`).
