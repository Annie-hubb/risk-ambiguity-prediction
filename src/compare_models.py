"""
compare_models.py
Predict choices in the AMBIGUITY block and test whether person-level risk measures
(estimated from the RISK block only) improve prediction beyond trial features.

Target
    chose_amb = 1 if the participant chose the occluded (ambiguous) lottery, 0 if the known one

Feature sets (each adds person-level information on top of the same trial features)
    majority     : always predict the training-set base rate (naive baseline)
    trial        : p (known lottery's win probability), ambiguity level, distribution shape
    trial+rate   : + acceptance rate in the risk block (the TA's simple measure)
    trial+alpha  : + log(alpha)                       (risk preference from the model)
    trial+alpha+beta : + log(alpha) + log(beta)       (preference + choice consistency)
    trial+SV     : + subjective value difference on each person's own scale
                   SV_diff = 7^alpha * (p - 0.5)
                   (known lottery minus ambiguous lottery, assuming the ambiguous one is
                    valued at its midpoint 0.5; both ranges [0.25,0.75] and [0,1] center on 0.5)
Each person-level feature also enters as an interaction with p, because the model predicts
alpha should change how strongly people react to p, not which option they prefer on average.

Models: logistic regression and random forest.
Validation: 5-fold cross-validation grouped by participant (no person is in both train and test).
Uncertainty: bootstrap over participants (resample people, not trials) for 95% CIs.
Reported overall and separately for partial vs full ambiguity.

Usage (run from the repo root, after fit_alpha.py):
    python src/compare_models.py
Output: data/processed/oof_predictions.csv     (out-of-fold predicted probabilities)
        data/processed/model_results.csv       (metrics with bootstrap CIs)
        figures/model_comparison_auc.png
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

AMB_FILE = "data/processed/amb_trials.csv"
PARAMS_FILE = "data/processed/alpha_params.csv"
OOF_FILE = "data/processed/oof_predictions.csv"
RESULTS_FILE = "data/processed/model_results.csv"
FIG_FILE = "figures/model_comparison_auc.png"

DROP_EXCLUDED = True   # main analysis drops flagged participants; set False for a sensitivity check
N_FOLDS = 5
N_BOOT = 1000
SEED = 381

TRIAL_FEATURES = ["p", "amb_full", "dist_narrow", "dist_skew", "p_x_amb_full"]
PERSON_FEATURES = {
    "trial": [],
    "trial+rate": ["risky_rate"],
    "trial+alpha": ["log_alpha"],
    "trial+alpha+beta": ["log_alpha", "log_beta"],
    "trial+SV": ["sv_diff"],
}


def build_features():
    """Merge ambiguity trials with each person's risk-block measures and create features."""
    amb = pd.read_csv(AMB_FILE)
    amb = amb[amb["use"]]                       # answered, non-anticipatory trials only
    params = pd.read_csv(PARAMS_FILE)
    df = amb.merge(params[["sub", "risky_rate", "alpha_map", "beta_map", "exclude"]],
                   on="sub", how="left")
    if DROP_EXCLUDED:
        df = df[~df["exclude"]]

    # Trial features
    df["amb_full"] = (df["amb_level"] == "full").astype(int)
    df["dist_narrow"] = (df["dist"] == "narrow").astype(int)   # "wide" is the reference category
    df["dist_skew"] = (df["dist"] == "skew").astype(int)
    df["p_x_amb_full"] = df["p"] * df["amb_full"]

    # Person-level features (log scale: alpha and beta act multiplicatively and are skewed)
    df["log_alpha"] = np.log(df["alpha_map"])
    df["log_beta"] = np.log(df["beta_map"])
    df["sv_diff"] = 7 ** df["alpha_map"] * (df["p"] - 0.5)

    # Interactions with p for every person-level feature
    for f in ["risky_rate", "log_alpha", "log_beta"]:
        df[f"{f}_x_p"] = df[f] * df["p"]

    df["y"] = df["chose_amb"].astype(int)
    return df.reset_index(drop=True)


def feature_list(name):
    """Columns used by a feature set: trial features + person features + their interactions with p."""
    cols = TRIAL_FEATURES + PERSON_FEATURES[name]
    for f in PERSON_FEATURES[name]:
        if f != "sv_diff":            # sv_diff already contains p
            cols = cols + [f"{f}_x_p"]
    return cols


def make_model(kind):
    if kind == "logreg":
        # Standardize so coefficients are comparable; light default L2 regularization
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    # min_samples_leaf keeps trees from memorizing individual trials
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=50,
                                  n_jobs=-1, random_state=SEED)


def assign_folds(df):
    """Randomly assign each PARTICIPANT to one of N_FOLDS folds (all their trials go together)."""
    rng = np.random.default_rng(SEED)
    subs = rng.permutation(df["sub"].unique())
    fold_of = {s: i % N_FOLDS for i, s in enumerate(subs)}
    return df["sub"].map(fold_of).to_numpy()


def cross_validate(df):
    """Out-of-fold predicted probabilities for every model, using the same folds for all."""
    folds = assign_folds(df)
    preds = pd.DataFrame({"sub": df["sub"], "amb_level": df["amb_level"], "y": df["y"]})

    # Naive baseline: predict the training folds' share of ambiguous choices for everyone
    preds["majority"] = np.nan
    for k in range(N_FOLDS):
        test = folds == k
        preds.loc[test, "majority"] = df.loc[~test, "y"].mean()

    for name in PERSON_FEATURES:
        cols = feature_list(name)
        for kind in ["logreg", "rf"]:
            col = f"{kind}:{name}"
            preds[col] = np.nan
            for k in range(N_FOLDS):
                test = folds == k
                model = make_model(kind).fit(df.loc[~test, cols], df.loc[~test, "y"])
                preds.loc[test, col] = model.predict_proba(df.loc[test, cols])[:, 1]
            print(f"  done: {col}")
    return preds


def metrics(y, prob):
    """AUC, log-loss, F1 (threshold 0.5). AUC is undefined for a constant prediction -> 0.5."""
    auc = roc_auc_score(y, prob) if np.unique(prob).size > 1 else 0.5
    return {"auc": auc,
            "log_loss": log_loss(y, np.clip(prob, 1e-6, 1 - 1e-6), labels=[0, 1]),
            "f1": f1_score(y, prob >= 0.5, zero_division=0)}


def bootstrap(preds, model_cols, subset):
    """Resample participants with replacement; return point estimates and 95% CIs for AUC,
    plus the AUC difference of each model vs the trial-only model of the same kind."""
    rng = np.random.default_rng(SEED)
    d = preds[subset].reset_index(drop=True)
    rows_of = d.groupby("sub").indices                 # participant -> row positions
    subs = np.array(list(rows_of))

    boot_auc = {c: [] for c in model_cols}
    for _ in range(N_BOOT):
        sample = rng.choice(subs, size=len(subs), replace=True)
        idx = np.concatenate([rows_of[s] for s in sample])
        y = d["y"].to_numpy()[idx]
        for c in model_cols:
            prob = d[c].to_numpy()[idx]
            boot_auc[c].append(roc_auc_score(y, prob) if np.unique(prob).size > 1 else 0.5)

    out = []
    for c in model_cols:
        point = metrics(d["y"], d[c])
        kind = c.split(":")[0]
        ref = f"{kind}:trial"
        diff = (np.array(boot_auc[c]) - np.array(boot_auc[ref])) if ref in boot_auc else np.full(N_BOOT, np.nan)
        out.append({
            "model": c, **point,
            "auc_lo": np.percentile(boot_auc[c], 2.5), "auc_hi": np.percentile(boot_auc[c], 97.5),
            "auc_gain_vs_trial": point["auc"] - (metrics(d["y"], d[ref])["auc"] if ref in d else np.nan),
            "gain_lo": np.nanpercentile(diff, 2.5) if ref in boot_auc else np.nan,
            "gain_hi": np.nanpercentile(diff, 97.5) if ref in boot_auc else np.nan,
        })
    return pd.DataFrame(out)


def plot(results):
    """Dot plot of AUC with 95% CI: one panel per ambiguity subset."""
    subsets = ["all", "partial", "full"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True, sharex=True)
    for ax, s in zip(axes, subsets):
        r = results[results["subset"] == s].iloc[::-1]       # first model on top
        ypos = np.arange(len(r))
        ax.errorbar(r["auc"], ypos, xerr=[r["auc"] - r["auc_lo"], r["auc_hi"] - r["auc"]],
                    fmt="o", color="#257de0", ecolor="#257de0", elinewidth=2, capsize=0, markersize=6)
        ax.axvline(0.5, color="#999999", linewidth=1)          # chance
        ax.set_yticks(ypos)
        ax.set_yticklabels(r["model"])
        ax.set_title(f"Ambiguity: {s}", fontsize=11)
        ax.set_xlabel("ROC-AUC (95% bootstrap CI)")
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    fig.suptitle("Predicting ambiguous choices: does risk-block information help?", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(FIG_FILE), exist_ok=True)
    fig.savefig(FIG_FILE, dpi=200)


def main():
    df = build_features()
    print(f"Trials: {len(df)}  Participants: {df['sub'].nunique()}  "
          f"Share choosing ambiguous: {df['y'].mean():.3f}")
    preds = cross_validate(df)
    preds.to_csv(OOF_FILE, index=False)

    model_cols = [c for c in preds.columns if c not in ("sub", "amb_level", "y")]
    results = []
    for name, mask in [("all", preds["y"].notna()),
                       ("partial", preds["amb_level"] == "partial"),
                       ("full", preds["amb_level"] == "full")]:
        print(f"Bootstrapping subset: {name}")
        results.append(bootstrap(preds, model_cols, mask).assign(subset=name))
    results = pd.concat(results, ignore_index=True)
    results.to_csv(RESULTS_FILE, index=False)
    plot(results)

    pd.set_option("display.width", 200)
    show = ["subset", "model", "auc", "auc_lo", "auc_hi", "auc_gain_vs_trial",
            "gain_lo", "gain_hi", "log_loss", "f1"]
    print(results[show].round(3).to_string(index=False))
    print(f"\nWrote {OOF_FILE}, {RESULTS_FILE}, {FIG_FILE}")


if __name__ == "__main__":
    main()
