# HellaSwag scoring sensitivity

We rescored the same four candidate endings on all 10,042 validation questions. The prespecified score divides the summed log likelihood by the ending’s character count. The training objective uses the mean per token. The third rule uses the sum directly. All three select the highest-scoring ending.

## Changes in accuracy

Values are paired changes in percentage points, averaged across five adapters. The rotation rows compare the same merged weights before and after each of six rotation draws.

| Contrast | Per character | Per token | Sum |
| --- | ---: | ---: | ---: |
| Rotation, group 128 | +0.24 | +0.75 | −0.23 |
| Rotation, per channel | −2.56 | −0.66 | −2.78 |
| Separate minus merged adapter, group 128 | −1.23 | −0.74 | −2.38 |
| Separate minus merged adapter, per channel | −1.76 | −0.15 | −2.73 |
| Unrotated group-128 RTN minus tuned BF16 | −6.94 | −6.62 | −7.92 |
| Unrotated per-channel RTN minus tuned BF16 | −12.91 | −13.85 | −13.22 |
| Group-128 GPTQ minus tuned BF16 | −3.68 | −3.45 | −4.06 |

The four-bit accuracy loss and the group-128 disadvantage of applying the adapter separately have the same sign under all three rules. Each of their paired source-group 95% intervals excludes zero. For the per-channel separate adapter, the per-token interval is −0.56 to +0.26 points.

Under the primary rule, the tuned model’s advantage over an equally quantized base is 22.20 points in BF16, 20.24 in unrotated group-128 RTN and 21.66 in GPTQ. For group-128 RTN, rotation changes that advantage by −0.53 points on average (source-group 95% interval −1.13 to +0.13). Draw 1 increases it by 0.77 points. A claim that rotation never improves retained gain would therefore be too strong.

## Uncertainty across rotation draws

For each draw we first averaged the five paired seed effects. The table gives an approximate 95% Student t interval across the six draw means (five degrees of freedom). It measures draw variation conditional on these adapters and questions. The paired source bootstrap in `scoring_sensitivity.csv` instead resamples 8,407 source groups 2,000 times with all six draws held fixed. Neither interval jointly covers new questions, adapters and rotations.

| Rotation contrast | Per character | Per token | Sum |
| --- | ---: | ---: | ---: |
| Group 128 | [−0.33, +0.82] | [+0.48, +1.03] | [−0.99, +0.52] |
| Per channel | [−4.05, −1.07] | [−1.88, +0.56] | [−4.12, −1.44] |

For the primary group-128 score, both the source interval [−0.15, +0.65] and the draw interval fit within the study’s ±1 point practical-equivalence band. Per-token scoring places the upper bound above +1 under both analyses. The per-channel means are negative under all three rules, but the per-token draw interval includes zero. These are separate checks on the prespecified conclusion.

## What the adapter learned

BF16 mean ending log likelihood, in nats per token. Each question contributes one gold ending and three incorrect endings.

| Checkpoint | Gold endings | Incorrect endings |
| --- | ---: | ---: |
| Untuned base | −2.610 | −3.111 |
| Seed 42 | −6.873 | −10.736 |
| Seed 43 | −7.458 | −11.397 |
| Seed 44 | −8.022 | −11.357 |
| Seed 45 | −5.835 | −8.944 |
| Seed 46 | −7.654 | −11.420 |

At every seed, both means fell and the gap favoring the gold ending widened. The training loss rewards ranking the correct ending above the other three and has no term preserving absolute language-model likelihood. These measurements establish a change in ranking and average scores. They do not establish why rotation responds differently to the three scoring rules.
