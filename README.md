# Do Risk Preferences Transfer to Ambiguity?

CSCI-UA 381 Final Project, Group 4: Annie and Yuqing (December 2026).

We ask whether a person's risk preference, estimated only from decisions with **known** probabilities, helps predict that person's choices under **ambiguity**, for people the model has never seen, and whether this depends on the ambiguity level and on experience within an adaptive (staircase) task.

**The final deliverable is the notebook [`final/risk_ambiguity_final.ipynb`](final/risk_ambiguity_final.ipynb).** It is self-contained: it reads one dataset file, cleans it, explores it, fits the model, runs all predictive models and tests, and saves every figure and number in its outputs.

## Research question and hypotheses

> To what extent can individual risk preferences, estimated from decisions under known probabilities, generalize to predict individual choices under ambiguity, and how does this predictive relationship vary with ambiguity level and experience within an adaptive decision-making task?

| | Hypothesis | Primary test |
|---|---|---|
| H1 | Adding α improves out-of-sample prediction of ambiguity choices | Log-loss gain, participant-grouped 5-fold CV, paired participant bootstrap + permutation test |
| H2 | α's gain differs between partial and full ambiguity | Direct contrast of gains on shared bootstrap draws (+ GEE interaction, supplementary) |
| H3 | α's gain is larger early than late in each staircase | Direct contrast early − late (+ GEE interaction, supplementary) |
| H4 | α predicts better than the risk acceptance rate | Paired log-loss comparison |
| H5 | α and the acceptance rate are correlated | Spearman ρ with bootstrap CI; participant-level correlation matrix |

These hypotheses and the log-loss focus were adopted after our December 9 presentation, following Professor Hasan's feedback; they were not preregistered (see notebook Section 2).

## Main results (from the executed notebook; 277 participants, 24,731 ambiguity trials)

Gain = log loss(baseline) − log loss(extended model); positive = better. 95% CIs from 2,000 participant bootstrap draws.

| | Estimate [95% CI] | Test | Conclusion |
|---|---|---|---|
| H1 | +0.0041 [−0.0002, +0.0091] | permutation p = 0.068 (Holm 0.136) | not established; positive in 20/20 fold splits and in the 280-participant sensitivity analysis |
| H2 | partial − full: +0.0007 [−0.0036, +0.0046] | paired bootstrap | not established |
| H2 (GEE) | α × full ambiguity: −0.043 [−0.084, −0.003] log-odds | robust Wald p = 0.035 (Holm 0.071) | not established after Holm correction |
| H3 | early − late: +0.0038 [−0.0005, +0.0076] | paired bootstrap | not established (expected direction) |
| H4 | rate → α: +0.0001 [−0.0011, +0.0013] | permutation p = 0.83 (Holm 0.83) | not established; not evidence of equivalence |
| H5 | ρ = 0.963 [0.942, 0.979] | Spearman | supported (largely a consequence of the task design) |

In short: risk-task information adds at most a small, uncertain improvement in predicting ambiguity choices of new people, and a model-based α adds nothing beyond the simple acceptance rate, because fixed reward amounts make the two nearly interchangeable. See notebook Sections 10–12 for interpretation, recommendations and limitations.

## Data

- Source: Wyngaarden, J. B., III, Yang, Y., Dennison, J. B., & Smith, D. V. (2025). A dataset of risky and ambiguous decisions using a novel Linked Colored Lottery Task across two studies. *Data in Brief, 61*, 111844. https://doi.org/10.1016/j.dib.2025.111844
- Repository: <https://github.com/DVS-Lab/risk-ambiguity-DataInBrief>, folder `beh_risk_amb_Exp2/` (Experiment 2, 287 participants), license CC0 1.0.
- [`final/risk_ambiguity_exp2_trials.csv`](final/risk_ambiguity_exp2_trials.csv) is the submitted dataset: every raw row and column of the risk (60 trials) and ambiguity (90 trials) task files for all 287 participants, merged into one file with raw values unchanged. It adds `task`, `sub`, `row_in_file` and `risk_run`, and leaves out demographics, questionnaires and the other tasks. It was built with [`final/build_dataset.py`](final/build_dataset.py), which also verifies that all 574 raw files can be reconstructed exactly from it:

```bash
git clone https://github.com/DVS-Lab/risk-ambiguity-DataInBrief.git
python final/build_dataset.py risk-ambiguity-DataInBrief/beh_risk_amb_Exp2 final/risk_ambiguity_exp2_trials.csv
```

All cleaning happens inside the notebook (Section 4). The cleaned participant and trial sets match the earlier files in `data/processed/*_clean.csv` row by row (277 participants, 16,469 risk trials, 24,731 ambiguity trials).

## How to run

1. Install Python ≥ 3.10 and the dependencies:

   ```bash
   pip install numpy pandas scipy scikit-learn statsmodels matplotlib jupyter
   ```

   scikit-learn ≥ 1.6 is required (`GroupKFold(shuffle=True)`); pandas ≥ 2.0 and statsmodels ≥ 0.14 are recommended. The versions used for the saved outputs are printed in the notebook's first code cell.
2. Open `final/risk_ambiguity_final.ipynb` with the CSV in the same folder and run *Kernel → Restart & Run All*. No internet access or other files are needed; runtime is about 1–2 minutes. All random steps use seed 381.

## Repository structure

```
final/                          final submission (canonical)
  risk_ambiguity_final.ipynb    executed notebook
  risk_ambiguity_exp2_trials.csv submitted dataset
  build_dataset.py              builds the CSV from the public source and checks it is lossless
src/                            development scripts used before the final notebook (Dec 3-7)
data/processed/*_clean.csv      earlier cleaned outputs (identical to the notebook's cleaned sets)
figures/, results/              earlier figures and summaries (superseded by the notebook)
data_notes.md                   early data notes
```

The scripts in `src/` document how the analysis developed (AUC-based evaluation, separate EDA scripts). They are kept for transparency; the notebook supersedes them, and their figures and numbers are not part of the final results.

## Author contributions

- **Yuqing**: data-quality EDA and post-cleaning validation (assertion checks and cleaning summary, adopted in notebook Section 4), risk / ambiguity / α EDA, and the random forest vs. logistic regression and per-ambiguity-level evaluation that shaped Section 9 (`src/data_quality_eda.py`, `src/risk_eda.py`, `src/amb_eda.py`, `src/alpha_eda.py`, `src/rf_vs_lr_&_per_ambiguity_evaluation.py`).
- **Annie**: research design, data cleaning pipeline, α estimation (MLE, MAP, no-noise), parameter recovery, grouped cross-validation, bootstrap and permutation inference, α vs. acceptance rate and staircase analyses; after the December 9 presentation, the independent re-audit of the raw data, the revised H1–H5 framework, log-loss evaluation, condition contrasts, correlation matrix, GEE analysis, and the final notebook.

**AI use.** Claude (Anthropic) was used as a coding and writing assistant for auditing the data, drafting code and text, and checking analyses. All analysis decisions were reviewed by the authors, every reported number is produced by the notebook's code, and all commits were made by the authors.
