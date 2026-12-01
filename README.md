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

Validation accuracy (%), mean ± sample SD across five adapters. For rotated rows we averaged the six draws within each adapter before computing the SD.

| Model setting | MNLI raw | MNLI adjusted | HellaSwag length-normalized |
| --- | ---: | ---: | ---: |
| Untuned base, BF16 | 33.27 | 52.77 | 53.81 |
| Tuned, BF16 | 83.45 ± 0.45 | 83.73 ± 0.23 | 76.02 ± 0.91 |
| RTN, group 128 | 69.33 ± 6.09 | 80.44 ± 0.72 | 69.07 ± 1.47 |
| RTN, group 128, rotated | 76.91 ± 2.27 | 80.99 ± 0.66 | 69.32 ± 0.98 |
| RTN, per channel | 67.15 ± 7.54 | 71.43 ± 1.96 | 63.10 ± 1.03 |
| RTN, per channel, rotated | 63.61 ± 6.16 | 75.09 ± 1.47 | 60.54 ± 1.51 |
| GPTQ, group 128 | 77.57 ± 2.41 | 81.22 ± 1.00 | 72.33 ± 1.11 |

With group-128 RTN, rotation raised raw MNLI accuracy by 7.58 percentage points and adjusted accuracy by 0.56. On HellaSwag the mean change was +0.24 points under the primary per-character score, +0.75 per token and −0.23 with summed scores. The group-128 rotation benefit depends on how endings are scored.

![Accuracy change from rotation across six draws, for HellaSwag and both MNLI metrics](results/figures/cross_task_rotation.png)

On HellaSwag, the tuned model’s advantage over the base was 22.20 points in BF16, 20.24 with unrotated group-128 RTN and 21.66 with GPTQ under the primary rule. All three scoring rules showed a drop in tuned accuracy after rounding.

## Repository structure

- `results/mnli/` and `results/hellaswag/` — start with each task’s `accuracy.csv`. The per-example scores are in `predictions.npz`, and the rotation effects are in `rotation_effects.csv`.
- `colab/` — open `reproduce_results.ipynb` on a CPU runtime, run all cells, and upload the repository ZIP from GitHub’s **Code → Download ZIP** menu. Alternatively, run `python colab/build_inputs.py` in a checkout and upload the smaller ZIP from `rebuilt/`. The analysis code is in `colab/analysis/`.
- `src/` — `run.py` trains the original MNLI adapters. `hellaswag/run.py` trains and evaluates HellaSwag. Run `python src/mnli_fixed_width.py` on a GPU to replay the controls and score the 54 additional MNLI settings with the original five adapters. GPU and CPU dependencies are in `requirements.txt` and `requirements-analysis.txt`.
- `results/rotation_table.csv` — the original MNLI study used three draws and 1,024-wide per-channel rotation blocks. The main table above and `results/mnli/rotation_effects.csv` use six draws and width 128 at both scales. The five `g128-8bit-off` matched arrays in the MNLI score file are the unrotated eight-bit controls.
- `results/figures/` contains the rotation, answer-flip and decision-margin figures. `results/hellaswag/scoring_sensitivity.md` gives the alternative scoring rules and uncertainty estimates. Original MNLI tables and weight-analysis figures are at the top of `results/`.

**Data.** The scripts pin revisions of `nyu-mll/multi_nli`, `Rowan/hellaswag` and `allenai/c4`. The prediction archives contain example and group IDs, labels, scores and, for HellaSwag, candidate lengths. The C4 calibration file contains tokenized windows. Refer to each upstream dataset card for its terms.
