# Four-bit weight quantization on MNLI and HellaSwag

## Experimental design

How much fine-tuned accuracy survives four-bit weight quantization, and does rotating the weights before rounding help?

### Tasks and evaluation

| | MNLI | HellaSwag |
| --- | --- | --- |
| Task | Classify a premise and hypothesis as entailment, neutral, or contradiction. | Select the most plausible of four endings for a context. |
| Training objective | Predict the token for the correct label. | Rank the correct ending highest using mean log likelihood per token. |
| Development and validation | Fit two label-score offsets on 2,000 development pairs. Report raw and adjusted accuracy on 9,780 matched validation pairs. | Check scoring on a separate development set of 1,001 questions. On all 10,042 validation questions, rank endings by log likelihood per character. |

### Adapter training

Both tasks start from Qwen3-0.6B-Base. For each task, we trained five independent LoRA adapters (seeds 42–46) on the same 10,000 task-specific examples for one epoch. Only the rank-8 adapters on the attention query and value projections were trained. Both tasks used AdamW with a learning rate of 0.0002 and an effective batch size of eight.

### Quantization and rotation

For each seed, we merged its adapter into the base model once and kept the merged BF16 weights as the reference. Every four-bit setting in the table starts from that same reference. We simulated weight rounding on the attention and feed-forward projections and ran inference in BF16.

With round-to-nearest (RTN), we used one scale per group of 128 weights or one per output channel. For each scale we scored the unrotated weights and six signed Hadamard rotations. Both scales used the same six draws and the same 128-weight rotation width. We rotated the weights back after rounding. Unrotated group-128 GPTQ provided a second quantization method.

## Results

Validation accuracy (%). Tuned rows average five adapters. Rotated rows also average six rotation draws per adapter.

| Model setting | MNLI raw | MNLI adjusted | HellaSwag length-normalized |
| --- | ---: | ---: | ---: |
| Untuned base, BF16 | 33.27 | 52.77 | 53.81 |
| Tuned, BF16 | 83.45 | 83.73 | 76.02 |
| RTN, group 128 | 69.33 | 80.44 | 69.07 |
| RTN, group 128, rotated | 76.91 | 80.99 | 69.32 |
| RTN, per channel | 67.15 | 71.43 | 63.10 |
| RTN, per channel, rotated | 63.61 | 75.09 | 60.54 |
| GPTQ, group 128 | 77.57 | 81.22 | 72.33 |

With group-128 RTN, rotation raised raw MNLI accuracy by 7.58 percentage points and HellaSwag accuracy by 0.24 points. With per-channel RTN, raw MNLI and HellaSwag accuracy fell, while adjusted MNLI accuracy rose.

## Repository structure

- `results/mnli/` and `results/hellaswag/` — start with each task’s `accuracy.csv`. The per-example scores are in `predictions.npz`, and the rotation effects are in `rotation_effects.csv`.
- `colab/` — open `reproduce_results.ipynb` in Colab on a CPU runtime. Run all cells and upload the accompanying `mnli-hellaswag-colab-review.zip` when prompted to rebuild the tables and figures.
- `src/run.py` and `src/hellaswag/run.py` — the original MNLI and HellaSwag training and evaluation scripts, respectively. Shared weight-rounding code is in `src/quant.py`.
- `results/` — the original MNLI predictions and tables, including separate and retrained adapters, plus the weight-analysis figures. The root scripts `score_predictions.py`, `aggregate.py`, and `check_dev_size.py` rebuild the original MNLI tables.
