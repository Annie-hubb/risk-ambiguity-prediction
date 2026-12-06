# Results: alpha vs acceptance rate, and staircase stages

Run on 2026-12-06 with 277 participants (10 excluded by QC), 24,731 usable ambiguity trials.
Same 5-fold participant-grouped CV and 1,000-resample participant bootstrap as `compare_models.py`.

## Task 1: alpha vs acceptance rate (`src/alpha_vs_rate.py`)

Spearman rho(alpha_map, acceptance rate) = 0.963 (alpha_mle: 0.954).

| Model | Subset | AUC(+alpha) | AUC(+rate) | delta AUC [95% CI] | delta log-loss [95% CI] |
|---|---|---|---|---|---|
| logreg | all | 0.634 | 0.632 | +0.002 [-0.000, +0.004] | -0.0006 [-0.0016, +0.0005] |
| logreg | partial | 0.649 | 0.648 | +0.001 [-0.002, +0.003] | -0.0000 [-0.0010, +0.0011] |
| logreg | full | 0.620 | 0.615 | +0.004 [+0.001, +0.008] | -0.0012 [-0.0024, +0.0001] |
| rf | all | 0.692 | 0.691 | +0.000 [-0.003, +0.005] | +0.0003 [-0.0027, +0.0030] |

Reading: alpha and the acceptance rate are nearly interchangeable (rho 0.96), and alpha's advantage is at most a few thousandths of AUC. The only CI excluding 0 is logreg on full-ambiguity trials (+0.004), and its log-loss CI includes 0, so treat it as weak.

## Task 2: staircase stages (`src/staircase_analysis.py`)

Each 15-trial staircase starts at p = 0.5; the spread of p across people jumps from 0 (pos 0) to about 0.15-0.19 by position 2-3 and stays flat after that.

| Model | Stage | AUC trial only | Gain from +alpha [95% CI] |
|---|---|---|---|
| logreg | early (0-4) | 0.666 | +0.007 [+0.001, +0.014] |
| logreg | middle (5-9) | 0.620 | +0.012 [+0.003, +0.024] |
| logreg | late (10-14) | 0.584 | +0.011 [+0.001, +0.025] |
| logreg | early minus late | | -0.004 [-0.012, +0.003] |
| rf | early / middle / late | 0.700 / 0.697 / 0.681 | +0.004 / -0.002 / +0.001 (all CIs include 0) |

Spearman, across participants: log_alpha vs late-stage mean p = -0.15 (p = 0.013); vs early or late ambiguous-choice rate: about 0 (n.s.).

Reading: the prediction that alpha helps more early is NOT supported (early-minus-late contrast CI includes 0 for both models). What the staircase does remove is trial-level predictability: the trial-only logreg AUC falls from 0.67 early to 0.58 late, as choices converge toward 50/50 around each person's indifference point. Alpha's small gain stays roughly constant across stages, and the staircase end point is only weakly related to alpha (rho = -0.15), which suggests the staircase mainly tracks ambiguity attitude, not risk preference.
