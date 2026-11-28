# How much of an MNLI fine-tune survives low-bit quantization?

Train a LoRA adapter on Qwen3-0.6B-Base and measure how much of its accuracy gain on Multi-Genre Natural Language Inference (MNLI) survives simulated weight quantization. The extension tests whether a fixed rotation before 4-bit rounding preserves more of that gain.

## Setup

- **Task:** MNLI with an A/B/C prompt. The prediction is the highest-scoring answer token.
- **Fine-tuning:** rank 8 LoRA on the query and value projections, 10,000 training pairs, one epoch.
- **Quantization:** simulated weight rounding of the attention and MLP projections. Rotation multiplies each weight block by a signed Hadamard matrix before rounding.

## Initial runs

Two adapters (seeds 42 and 43) were evaluated on 2,000 validation pairs with symmetric 4-bit rounding.

- Rotation lowered the 4-bit task gain by 9.4 points for seed 42 and raised it by 3.5 points for seed 43.
- The 4-bit models over-predicted "neutral".

## Revised design

- Five adapters (seeds 42–46), three rotation draws and the full validation_matched split (9,780 pairs).
- Two 4-bit rules: asymmetric round-to-nearest (RTN) and GPTQ, both with groups of 128.
- Three ways to build the 4-bit model: *merged* (merge the adapter, then quantize), *separate* (quantize the base, keep the adapter in 16-bit) and *retrained* (train a new adapter on the quantized base).
- **Adjusted accuracy:** two label-score offsets fitted on 2,000 training-split examples, which removes the shift in label preference.

## Results

Matched validation, accuracy in %, mean ± SD over five adapters.

### Question 1: How much of the fine-tuning gain survives?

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

Most of the raw 4-bit drop comes from the shift toward "neutral". The adjusted loss is 3.3 points with RTN and 2.5 with GPTQ.

### Question 2: What did rotation preserve?

| Rounding | Rotation draw | Raw change | Adjusted change |
|---|---|---|---|
| Groups of 128 | 0 | +4.0 | +0.2 |
| Groups of 128 | 1 | +9.5 | +0.8 |
| Groups of 128 | 2 | +8.9 | +0.6 |
| Per output channel | 0 | −15.1 | +2.1 |
| Per output channel | 1 | −0.1 | +5.0 |
| Per output channel | 2 | −7.5 | +2.4 |

Change from the merged RTN model without rotation. Raw changes vary widely with the seed and draw. Adjusted changes are small and positive.

### Question 4: Does rounding distort the learned weight update?

| Adjusted accuracy change (points) | RTN | GPTQ |
|---|---|---|
| Rounding the base weights (reference − separate) | +3.2 ± 0.5 | +1.9 ± 0.4 |
| Keeping the adapter separate (separate − merged) | +0.1 ± 0.3 | +0.6 ± 1.0 |
| Retraining on the 4-bit base (retrained − separate) | +2.0 ± 0.7 | +1.3 ± 0.3 |
| Remaining loss (reference − retrained) | +1.2 ± 0.3 | +0.6 ± 0.3 |

Keeping the adapter separate changes little. Most of the loss comes from rounding the base weights, and retraining on the quantized base recovers most of it.

## Conclusion

- Most of the fine-tuning gain survives 4-bit quantization. Plain RTN lowers raw accuracy from 83.5% to 69.3%. Most of this drop is a shift toward "neutral", and adjusted accuracy is 80.4%.
- The remaining loss comes mainly from rounding the base weights. GPTQ reduces it to about 2 points, and retraining the adapter on the quantized base brings the model within about 1 point of the 16-bit model.
- Rotation adds a small gain once the label shift is removed.

## Scope

One model, one task, one fine-tuning recipe and simulated weight-only quantization.

## Repository structure

```
.
├── README.md
├── results/
│   ├── prediction.zip           per-example label scores for 71 runs
│   ├── runs.csv                 raw and adjusted counts per run
│   ├── main_table.csv           question 1
│   ├── label_shift_table.csv    question 1
│   ├── dev_size_table.csv       adjusted accuracy with fewer development pairs
│   ├── rotation_table.csv       question 2
│   └── loss_breakdown.csv       question 4
├── score_predictions.py         builds runs.csv
├── aggregate.py                 builds the tables
├── check_dev_size.py            builds dev_size_table.csv
├── src/                         GPU training and scoring code
└── requirements.txt
```

Run names: `ref_` 16-bit reference, `merged_`, `baseq_` (separate), `qtrain_` (retrained); `rtn_asym` or `gptq`; `g128` or `per_channel`; `rot0`–`rot2` rotation seed.
