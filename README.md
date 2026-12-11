# Four-bit weight quantization on MNLI and HellaSwag

## Experimental design

We tested whether rotating weights before four-bit quantization preserves task accuracy. We trained five rank-8 LoRA adapters per task on Qwen3-0.6B-Base, each for one epoch on the same 10,000 task-specific examples.

| | MNLI | HellaSwag |
| --- | --- | --- |
| Task | Classify a premise and hypothesis as entailment, neutral, or contradiction. | Select the most plausible of four endings for a context. |
| Training objective | Predict the token for the correct label. | Rank the correct ending highest using mean log likelihood per token. |
| Development and validation | Fit two label-score offsets on 2,000 development pairs. Report raw and adjusted accuracy on 9,780 matched validation pairs. | Check scoring on a separate development set of 1,001 questions. On all 10,042 validation questions, rank endings by log likelihood per character. |

Each comparison used the same merged checkpoint and held-out questions. Round-to-nearest (RTN) used six rotations per adapter at each scale. Group-128 GPTQ used three. For the WANLI transfer test, we reused the MNLI adapters and froze their label-score offsets.

## Results

Validation accuracy (%) across five adapters, shown as mean ± sample standard deviation. Each rotated RTN row averages six draws within each adapter.

| Model setting | MNLI raw | MNLI adjusted | HellaSwag length-normalized |
| --- | ---: | ---: | ---: |
| Untuned base, BF16 | 33.27 | 52.77 | 53.81 |
| Tuned, BF16 | 83.45 ± 0.45 | 83.73 ± 0.23 | 76.02 ± 0.91 |
| RTN, group 128 | 69.33 ± 6.09 | 80.44 ± 0.72 | 69.07 ± 1.47 |
| RTN, group 128, rotated | 76.91 ± 2.27 | 80.99 ± 0.66 | 69.32 ± 0.98 |
| RTN, per channel | 67.15 ± 7.54 | 71.43 ± 1.96 | 63.10 ± 1.03 |
| RTN, per channel, rotated | 63.61 ± 6.16 | 75.09 ± 1.47 | 60.54 ± 1.51 |
| GPTQ, group 128 | 77.57 ± 2.41 | 81.22 ± 1.00 | 72.33 ± 1.11 |

With group-128 RTN, adjusting label scores reduced the apparent MNLI gain, and HellaSwag accuracy changed little. With group-128 GPTQ, rotation improved adjusted MNLI and per-character HellaSwag accuracy. On WANLI, the adjusted balanced gain was positive, but its interval across adapters included zero.

![Accuracy change from rotation across six draws, for HellaSwag and both MNLI metrics](results/figures/cross_task_rotation.png)

## Repository structure

- `src/` — training, quantization and evaluation scripts.
- `results/` — task scores and tables. `rotated_gptq/correct_counts.csv` gives correct answers and question counts by adapter and rotation. `wanli_gptq/` contains the transfer scores, frozen label offsets and prespecified decision rule.
- `colab/reproduce_results.ipynb` — paired rotation gains for MNLI, HellaSwag and WANLI.

## Supplementary tables

<details>
<summary>A. MNLI uncertainty and earlier controls</summary>

| Setting | Scoring | Change | Premises | Draws | Adapters |
| --- | --- | --- | --- | --- | --- |
| Group-128 RTN | Raw | +7.58 | 7.07 to 8.10 | 5.33 to 9.84 | 1.05 to 14.12 |
| Group-128 RTN | Adjusted | +0.56 | 0.17 to 0.94 | 0.34 to 0.77 | −0.25 to 1.37 |
| Per-channel RTN | Raw | −3.53 | −4.00 to −3.06 | −6.60 to −0.47 | −13.37 to 6.30 |
| Per-channel RTN | Adjusted | +3.66 | 3.14 to 4.19 | 2.88 to 4.43 | 0.99 to 6.32 |

A1. Matched MNLI accuracy change (percentage points) and 95% intervals across premises, rotation draws or adapters.

Earlier MNLI controls used three draws and a rotation width of 1,024 for per-channel RTN. The comparisons above use width 128.

</details>

<details>
<summary>B. RTN transfer to WANLI</summary>

| RTN setting | Scoring | Accuracy | Balanced | Neutral (%) | Recall E | Recall N | Recall C |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tuned BF16 | Raw | 56.26 | 62.95 | 17.67 | 84.37 | 28.28 | 76.21 |
| Group-128 | Raw | 58.88 | 59.20 | 40.78 | 66.21 | 53.51 | 57.88 |
| Group-128 + rot. | Raw | 55.39 | 59.01 | 22.94 | 81.45 | 32.96 | 62.61 |
| Tuned BF16 | Adjusted | 56.63 | 63.09 | 17.75 | 85.18 | 28.68 | 75.41 |
| Group-128 | Adjusted | 55.84 | 61.88 | 19.35 | 82.02 | 30.05 | 73.58 |
| Group-128 + rot. | Adjusted | 55.39 | 61.24 | 18.18 | 83.93 | 28.26 | 71.53 |
| Per-channel | Raw | 51.40 | 54.01 | 25.63 | 73.93 | 32.69 | 55.41 |
| Per-channel + rot. | Raw | 50.00 | 50.35 | 24.31 | 78.56 | 30.32 | 42.19 |
| Per-channel | Adjusted | 52.59 | 55.89 | 20.73 | 80.51 | 29.34 | 57.83 |
| Per-channel + rot. | Adjusted | 53.28 | 57.82 | 20.09 | 80.87 | 28.57 | 64.00 |

B1. WANLI scores (%). Neutral is the share of predictions labeled neutral. Recall columns correspond to entailment, neutral and contradiction.

| RTN setting | Measure | Scoring | Change | Premises | Adapters |
| --- | --- | --- | --- | --- | --- |
| Group-128 | Accuracy | Raw | −3.49 | −4.30 to −2.69 | −6.35 to −0.63 |
| Group-128 | Accuracy | Adjusted | −0.45 | −0.95 to 0.03 | −0.97 to 0.07 |
| Group-128 | Accuracy | Raw − adjusted | −3.04 | −3.81 to −2.27 | −5.81 to −0.26 |
| Group-128 | Balanced | Raw | −0.19 | −0.99 to 0.60 | −3.30 to 2.92 |
| Group-128 | Balanced | Adjusted | −0.64 | −1.26 to −0.05 | −0.98 to −0.31 |
| Group-128 | Balanced | Raw − adjusted | +0.45 | −0.26 to 1.16 | −2.95 to 3.85 |
| Per-channel | Accuracy | Raw | −1.39 | −2.01 to −0.76 | −7.57 to 4.79 |
| Per-channel | Accuracy | Adjusted | +0.69 | 0.02 to 1.36 | −0.33 to 1.71 |
| Per-channel | Accuracy | Raw − adjusted | −2.08 | −2.59 to −1.59 | −8.96 to 4.80 |
| Per-channel | Balanced | Raw | −3.66 | −4.40 to −2.91 | −8.99 to 1.68 |
| Per-channel | Balanced | Adjusted | +1.93 | 1.14 to 2.72 | −0.16 to 4.01 |
| Per-channel | Balanced | Raw − adjusted | −5.58 | −6.11 to −5.05 | −11.50 to 0.33 |

B2. Paired changes (percentage points) and 95% intervals across premises or adapters.

Five pairs shared a premise with MNLI training or development and were excluded, leaving 4,995 WANLI pairs.

</details>

<details>
<summary>C. Quantization and scoring on MNLI and HellaSwag</summary>

| Task and score | Plain | Rotated | Gain | Questions | Draws | Adapters |
| --- | --- | --- | --- | --- | --- | --- |
| MNLI raw | 77.57 | 81.68 | +4.11 | 3.70 to 4.52 | 3.14 to 5.08 | 0.29 to 7.93 |
| MNLI adjusted | 81.22 | 82.82 | +1.61 | 1.31 to 1.90 | 1.05 to 2.17 | 0.24 to 2.98 |
| HellaSwag, char. | 72.33 | 73.88 | +1.55 | 1.25 to 1.85 | 1.07 to 2.03 | 1.12 to 1.99 |
| HellaSwag, token | 75.70 | 77.35 | +1.64 | 1.34 to 1.94 | 1.38 to 1.91 | 1.11 to 2.18 |
| HellaSwag, sum | 56.70 | 58.24 | +1.54 | 1.29 to 1.82 | 0.64 to 2.44 | 0.53 to 2.55 |

C1. Group-128 GPTQ accuracy (%) and paired rotation gain (percentage points). The 95% intervals vary one source at a time.

| Setting | Scoring | Change | Sources | Draws | Adapters |
| --- | --- | --- | --- | --- | --- |
| Group-128 RTN | Per character | +0.24 | −0.15 to 0.65 | −0.33 to 0.82 | −0.52 to 1.01 |
| Group-128 RTN | Per token | +0.75 | 0.37 to 1.15 | 0.48 to 1.03 | −0.18 to 1.68 |
| Group-128 RTN | Summed | −0.23 | −0.59 to 0.09 | −0.99 to 0.52 | −0.94 to 0.47 |
| Per-channel RTN | Per character | −2.56 | −3.11 to −2.11 | −4.05 to −1.07 | −3.42 to −1.70 |
| Per-channel RTN | Per token | −0.66 | −1.20 to −0.14 | −1.88 to 0.56 | −1.22 to −0.10 |
| Per-channel RTN | Summed | −2.78 | −3.25 to −2.33 | −4.12 to −1.44 | −3.67 to −1.89 |

C2. HellaSwag RTN rotation effects (percentage points) under three scoring rules on the same questions. Sources, draws and adapters give separate 95% intervals.

</details>

<details>
<summary>D. MNLI on held-out genres</summary>

| Setting | Scoring | Change | Premises | Draws | Adapters |
| --- | --- | --- | --- | --- | --- |
| Group-128 RTN | Raw | +6.61 | 6.10 to 7.14 | 4.79 to 8.43 | 0.42 to 12.81 |
| Group-128 RTN | Adjusted | +0.43 | 0.05 to 0.80 | 0.11 to 0.74 | −0.18 to 1.03 |
| Per-channel RTN | Raw | −4.32 | −4.79 to −3.85 | −7.58 to −1.05 | −14.21 to 5.58 |
| Per-channel RTN | Adjusted | +3.29 | 2.78 to 3.83 | 2.39 to 4.20 | 1.17 to 5.41 |

D1. RTN rotation effects (percentage points) and 95% intervals on 9,832 mismatched-validation pairs, using frozen MNLI offsets.

</details>

<details>
<summary>E. GPTQ transfer to WANLI</summary>

| Measure | Projected | Observed | Premises | Draws | Adapters |
| --- | --- | --- | --- | --- | --- |
| Accuracy, raw | −0.31 | −1.53 | −2.10 to −0.96 | −4.77 to 1.72 | −3.77 to 0.71 |
| Accuracy, adjusted | +1.75 | +1.07 | 0.68 to 1.47 | 0.73 to 1.41 | 0.40 to 1.74 |
| Balanced, raw | +3.85 | +2.83 | 2.20 to 3.47 | 2.24 to 3.42 | −2.28 to 7.94 |
| Balanced, adjusted | +1.57 | +1.23 | 0.73 to 1.73 | 0.70 to 1.76 | −0.42 to 2.88 |

E1. Projected and observed changes (percentage points). The prespecified transfer criterion required the across-adapter interval for adjusted balanced accuracy to lie above zero.

| Scoring | Gold label | Unrotated (%) | Rotated (%) | Change (points) |
| --- | --- | --- | --- | --- |
| Raw | Entailment | 80.65 | 84.12 | +3.47 |
| Raw | Neutral | 39.43 | 28.63 | −10.80 |
| Raw | Contradiction | 56.83 | 72.66 | +15.83 |
| Adjusted | Entailment | 83.87 | 84.82 | +0.95 |
| Adjusted | Neutral | 28.16 | 29.11 | +0.95 |
| Adjusted | Contradiction | 71.46 | 73.25 | +1.79 |

E2. WANLI recall by label (%), averaged across adapters.

| WANLI measure | GPTQ | GPTQ + rotation | Change | Adapter 95% interval |
| --- | --- | --- | --- | --- |
| Accuracy, raw | 57.33 | 55.81 | −1.53 | −3.77 to 0.71 |
| Accuracy, adjusted | 55.31 | 56.38 | +1.07 | 0.40 to 1.74 |
| Balanced, raw | 58.97 | 61.80 | +2.83 | −2.28 to 7.94 |
| Balanced, adjusted | 61.16 | 62.39 | +1.23 | −0.42 to 2.88 |

E3. WANLI accuracy (%) and paired change (percentage points). Balanced accuracy gives each label equal weight.

</details>
