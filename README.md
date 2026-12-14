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
| H5 | ρ = 0.963 [0.942, 0.979] | Spearman | supported (very strong but not perfect; expected from the task design) |

In short: in this dataset, risk-task information added at most a small, uncertain improvement in predicting ambiguity choices of new people. We found no clear evidence that model-based alpha improves out-of-sample prediction beyond the simple acceptance rate in this dataset. With fixed reward amounts the two are very strongly correlated, which leaves little room for a difference; non-significant results are not evidence that α has no effect, and H4 does not directly test whether α carries unique information given the acceptance rate. P-values are Holm-corrected within two pre-specified families only (H1/H4; the three GEE α interaction terms). See notebook Sections 10–12 for interpretation, recommendations and limitations.

## Data

- Source: Wyngaarden, J. B., III, Yang, Y., Dennison, J. B., & Smith, D. V. (2025). A dataset of risky and ambiguous decisions using a novel Linked Colored Lottery Task across two studies. *Data in Brief, 61*, 111844. https://doi.org/10.1016/j.dib.2025.111844
- Repository: <https://github.com/DVS-Lab/risk-ambiguity-DataInBrief>, folder `beh_risk_amb_Exp2/` (Experiment 2, 287 participants), license CC0 1.0.
- [`final/risk_ambiguity_exp2_trials.csv`](final/risk_ambiguity_exp2_trials.csv) is the submitted dataset: every raw row and column of the risk (60 trials) and ambiguity (90 trials) task files for all 287 participants, merged into one file with raw values unchanged. It adds `task`, `sub`, `row_in_file` and `risk_run`, and leaves out demographics, questionnaires and the other tasks. It was built with [`final/build_dataset.py`](final/build_dataset.py), which also verifies that all 574 raw files can be reconstructed exactly from it:

```bash
git clone https://github.com/DVS-Lab/risk-ambiguity-DataInBrief.git
python final/build_dataset.py risk-ambiguity-DataInBrief/beh_risk_amb_Exp2 final/risk_ambiguity_exp2_trials.csv
```

All cleaning happens inside the notebook (Section 4). We compared the notebook's cleaned data with the earlier files in `data/processed/*_clean.csv` (keys = participant ID + trial number): the participant IDs are identical (277), every risk (16,469) and ambiguity (24,731) trial key matches with none missing on either side, and choices, probabilities and response times agree in every matched row. Fitted parameter estimates are a separate matter: MAP estimates agree closely, while MLE estimates can shift slightly across software versions because the likelihood is flat for some participants.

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
data/processed/*_clean.csv      earlier cleaned outputs (same trial sets and values as the notebook's cleaned data)
figures/, results/              earlier figures and summaries (superseded by the notebook)
data_notes.md                   early data notes
```

The scripts in `src/` document how the analysis developed (AUC-based evaluation, separate EDA scripts). They are kept for transparency; the notebook supersedes them, and their figures and numbers are not part of the final results.

## Author contributions

### Xiangyue (Annie) Fan — Computational Modeling, Predictive Analysis, and Research Development

**Initial research and methodology (December 3–9)**

- Research conceptualization, research question development, methodological design, and repository initialization.
- Raw data acquisition, initial data cleaning, preprocessing, and participant-level quality control (`src/clean_data.py`).
- Computational modeling of individual risk preferences using power utility and a logistic choice rule.
- Implementation of MLE, MAP, and no-noise parameter estimation (`src/fit_alpha.py`).
- Parameter recovery simulations under realistic and stress-test scenarios (`src/param_recovery.py`).
- Implementation of the Logistic Regression and Random Forest predictive modeling pipeline, feature engineering, participant-grouped cross-validation, out-of-fold prediction, and participant-level bootstrap evaluation (`src/compare_models.py`).
- Paired comparisons between model-based alpha and behavioral acceptance rate (`src/alpha_vs_rate.py`).
- Adaptive staircase progression analysis, statistical comparisons, and visualization (`src/staircase_analysis.py`).
- Research documentation and communication with the course instructor.

**Independent post-presentation research extensions (December 9–14)**

- Independent re-audit of the original raw data, reconstruction of the cleaning pipeline, and validation of the canonical analysis dataset.
- Construction of a self-contained trial-level dataset and implementation of the lossless data-merging utility (`final/build_dataset.py`).
- Revision of the research question and H1–H5 hypothesis-testing framework in response to instructor feedback.
- Log-loss-based predictive evaluation, paired participant bootstrap, permutation tests, and Holm multiple-comparison correction.
- Direct comparisons of predictive gains across ambiguity levels and staircase stages.
- Participant-level feature engineering and correlation analysis.
- Supplementary statistical inference using generalized estimating equations (GEE), including interaction analysis and convergence diagnostics.
- Robustness analysis across 20 alternative cross-validation splits and sensitivity analysis using alternative participant exclusion rules.
- Integration of the complete research pipeline into the final reproducible Jupyter Notebook, scientific interpretation, methodological recommendations, documentation, and final quality assurance (`final/risk_ambiguity_final.ipynb`).

### Yuqing Jiang — Exploratory Data Analysis and Comparative Model Evaluation

- Data quality assessment, secondary data cleaning, and post-cleaning validation (`src/data_quality_eda.py`).
- Exploratory analysis of risk choices, ambiguity choices, and estimated risk preference parameters (`src/risk_eda.py`, `src/amb_eda.py`, `src/alpha_eda.py`).
- Analysis of behavioral distributions and relationships across experimental conditions.
- Comparative evaluation of Logistic Regression and Random Forest using the existing out-of-fold predictions and model evaluation outputs.
- ROC analysis, per-ambiguity-level evaluation, comparative bootstrap analysis, and visualization of predictive performance (`src/rf_vs_lr_&_per_ambiguity_evaluation.py`).

Both authors contributed to the December 9 final project presentation. The subsequent research extensions and final notebook development were independently led and reviewed by Annie.

## AI Assistance

Claude (Anthropic) was used as a coding and writing assistant for data auditing, code development, documentation, and analytical review. The post-presentation AI-assisted code, text, and methodological decisions were reviewed by Annie. All reported numerical results are generated by the notebook's code.
