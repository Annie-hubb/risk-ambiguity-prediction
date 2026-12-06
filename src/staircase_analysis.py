"""
staircase_analysis.py
Does the ambiguity-block staircase already absorb each person's preference into p?

Background
    The ambiguity block has 6 staircases of 15 trials (3 distributions x 2 ambiguity levels).
    Each staircase starts at p = 0.5 and moves p toward the person's indifference point:
    after choosing the known lottery p goes down, after choosing the ambiguous one p goes up.
    So in LATE trials, p itself is already tuned to the person, and person-level information
    (like alpha) may have little left to add. In EARLY trials p is still near 0.5 for everyone,
    so person-level information should help more.

Steps
    1. Plot staircase trajectories of p by position (0-14) for each ambiguity level.
    2. Split trials by position into early (0-4), middle (5-9), late (10-14).
    3. Within each stage, fit trial-only, +rate and +alpha models with the SAME participant-grouped
       5-fold CV as compare_models.py (same folds, same features).
    4. Paired participant bootstrap: gain from alpha (AUC(+alpha) - AUC(trial)) in each stage,
       and the contrast gain(early) - gain(late).
    5. Direct check: does the person's late-stage p (their staircase end point) correlate with alpha?

Usage (run from the repo root, after fit_alpha.py):
    python src/staircase_analysis.py
Output: data/processed/staircase_oof.csv
        data/processed/staircase_results.csv
        figures/staircase_trajectories.png
        figures/staircase_alpha_gain.png
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

# Reuse the exact feature building, model settings and fold assignment of the main analysis
from compare_models import (N_BOOT, N_FOLDS, SEED, assign_folds, build_features,
                            feature_list, make_model)

OOF_FILE = "data/processed/staircase_oof.csv"
RESULTS_FILE = "data/processed/staircase_results.csv"
FIG_TRAJ = "figures/staircase_trajectories.png"
FIG_GAIN = "figures/staircase_alpha_gain.png"

STAIRCASE_LEN = 15
STAGES = ["early", "middle", "late"]
MODELS = ["trial", "trial+rate", "trial+alpha"]
KINDS = ["logreg", "rf"]


def add_staircase_columns(df):
    """Position within the staircase (0-14) and stage (early / middle / late)."""
    df["pos"] = df["tnum"] % STAIRCASE_LEN               # tnum 0-89; every 15 trials is a new staircase
    df["staircase"] = df["tnum"] // STAIRCASE_LEN        # 0-5, which staircase in the block
    df["stage"] = pd.cut(df["pos"], bins=[-1, 4, 9, 14], labels=STAGES).astype(str)
    return df


def plot_trajectories(df):
    """Left two panels: p by position (median and 10-90% range across staircases, plus a few
    example staircases). Right panel: share choosing the ambiguous lottery by position."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    rng = np.random.default_rng(SEED)
    colors = {"partial": "#257de0", "full": "#e0702a"}

    for ax, level in zip(axes[:2], ["partial", "full"]):
        d = df[df["amb_level"] == level]
        q = d.groupby("pos")["p"].quantile([0.1, 0.5, 0.9]).unstack()
        ax.fill_between(q.index, q[0.1], q[0.9], color=colors[level], alpha=0.15,
                        label="10-90% of staircases")
        # A few example staircases (one person, one staircase each) to show individual paths
        keys = d[["sub", "staircase"]].drop_duplicates().to_numpy()
        for sub, sc in keys[rng.choice(len(keys), size=6, replace=False)]:
            one = d[(d["sub"] == sub) & (d["staircase"] == sc)]
            ax.plot(one["pos"], one["p"], color="#888888", linewidth=0.8, alpha=0.8)
        ax.plot(q.index, q[0.5], color=colors[level], linewidth=2.5, label="median")
        for x in [4.5, 9.5]:                              # stage boundaries
            ax.axvline(x, color="#cccccc", linestyle="--", linewidth=1)
        ax.set_title(f"Staircase of known-lottery p: {level} ambiguity", fontsize=11)
        ax.set_xlabel("Position in staircase")
        ax.set_ylabel("p (known lottery)")
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=9, loc="upper right")

    ax = axes[2]
    for level in ["partial", "full"]:
        rate = df[df["amb_level"] == level].groupby("pos")["y"].mean()
        ax.plot(rate.index, rate.values, marker="o", color=colors[level], label=level)
    ax.axhline(0.5, color="#999999", linewidth=1)
    for x in [4.5, 9.5]:
        ax.axvline(x, color="#cccccc", linestyle="--", linewidth=1)
    ax.set_title("Share choosing the ambiguous lottery", fontsize=11)
    ax.set_xlabel("Position in staircase")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=9)

    for ax in axes:
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(FIG_TRAJ), exist_ok=True)
    fig.savefig(FIG_TRAJ, dpi=200)


def cross_validate_by_stage(df):
    """Fit separate models within each stage, so alpha's weight can differ by stage.
    Folds are assigned once for the whole data set, so a person is in the same fold in every stage."""
    df["fold"] = assign_folds(df)
    preds = df[["sub", "stage", "amb_level", "y"]].copy()
    for kind in KINDS:
        for name in MODELS:
            col = f"{kind}:{name}"
            preds[col] = np.nan
            cols = feature_list(name)
            for stage in STAGES:
                for k in range(N_FOLDS):
                    train = (df["stage"] == stage) & (df["fold"] != k)
                    test = (df["stage"] == stage) & (df["fold"] == k)
                    model = make_model(kind).fit(df.loc[train, cols], df.loc[train, "y"])
                    preds.loc[test, col] = model.predict_proba(df.loc[test, cols])[:, 1]
            print(f"  done: {col}")
    return preds


def stage_aucs(y, stage, probs):
    """AUC of every model column within every stage, for one (possibly resampled) data set."""
    out = {}
    for s in STAGES:
        m = stage == s
        for c, p in probs.items():
            out[(s, c)] = roc_auc_score(y[m], p[m])
    return out


def bootstrap_gains(preds):
    """Paired participant bootstrap. In each resample, compute every stage's AUCs on the same
    people, so gains and the early-minus-late contrast are paired."""
    rng = np.random.default_rng(SEED)
    rows_of = preds.groupby("sub").indices
    subs = np.array(list(rows_of))
    y = preds["y"].to_numpy()
    stage = preds["stage"].to_numpy()
    cols = [f"{k}:{m}" for k in KINDS for m in MODELS]
    probs = {c: preds[c].to_numpy() for c in cols}

    point = stage_aucs(y, stage, probs)
    boot = []
    for _ in range(N_BOOT):
        sample = rng.choice(subs, size=len(subs), replace=True)
        idx = np.concatenate([rows_of[s] for s in sample])
        boot.append(stage_aucs(y[idx], stage[idx], {c: p[idx] for c, p in probs.items()}))

    def ci(values):
        return np.percentile(values, 2.5), np.percentile(values, 97.5)

    rows = []
    for kind in KINDS:
        base = f"{kind}:trial"
        for name in ["trial+rate", "trial+alpha"]:
            c = f"{kind}:{name}"
            for s in STAGES:
                gains = [b[(s, c)] - b[(s, base)] for b in boot]
                lo, hi = ci(gains)
                rows.append({"model": kind, "feature": name, "stage": s,
                             "auc_trial": point[(s, base)], "auc_model": point[(s, c)],
                             "gain": point[(s, c)] - point[(s, base)], "gain_lo": lo, "gain_hi": hi})
            # Contrast: is the gain larger early than late?
            contrast = [(b[("early", c)] - b[("early", base)]) - (b[("late", c)] - b[("late", base)])
                        for b in boot]
            lo, hi = ci(contrast)
            rows.append({"model": kind, "feature": name, "stage": "early-late",
                         "gain": (point[("early", c)] - point[("early", base)])
                                 - (point[("late", c)] - point[("late", base)]),
                         "gain_lo": lo, "gain_hi": hi})
    return pd.DataFrame(rows)


def plot_gains(results):
    """AUC gain from adding alpha (vs trial-only) in each stage, with 95% CI."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, kind in zip(axes, KINDS):
        r = results[(results["model"] == kind) & (results["feature"] == "trial+alpha")
                    & (results["stage"].isin(STAGES))]
        x = np.arange(len(r))
        ax.errorbar(x, r["gain"], yerr=[r["gain"] - r["gain_lo"], r["gain_hi"] - r["gain"]],
                    fmt="o", color="#257de0", elinewidth=2, capsize=0, markersize=7)
        ax.axhline(0, color="#999999", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s}\n(pos {i * 5}-{i * 5 + 4})" for i, s in enumerate(STAGES)])
        ax.set_title(f"{kind}: AUC gain from adding alpha", fontsize=11)
        ax.set_ylabel("AUC(+alpha) - AUC(trial only)")
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_GAIN, dpi=200)


def main():
    df = add_staircase_columns(build_features())
    print(f"Trials: {len(df)}  Participants: {df['sub'].nunique()}")

    # 1. Trajectories
    plot_trajectories(df)
    spread = df.groupby("pos")["p"].std()
    print("\nSD of p across people by position (larger = staircase has spread people apart):")
    print(spread.round(3).to_string())

    # 5. Does the staircase end point track risk preference?
    #    Person's mean p in late trials ~ their indifference point between known and ambiguous lottery
    person = df.groupby("sub").agg(log_alpha=("log_alpha", "first"), risky_rate=("risky_rate", "first"))
    person["late_p"] = df[df["stage"] == "late"].groupby("sub")["p"].mean()
    person["early_amb_rate"] = df[df["stage"] == "early"].groupby("sub")["y"].mean()
    person["late_amb_rate"] = df[df["stage"] == "late"].groupby("sub")["y"].mean()
    print("\nSpearman correlations across participants:")
    for col in ["late_p", "early_amb_rate", "late_amb_rate"]:
        r = spearmanr(person["log_alpha"], person[col])
        print(f"  log_alpha vs {col:15s} rho = {r.statistic:+.3f}  p = {r.pvalue:.3g}")

    # 3-4. Stage-wise CV and paired bootstrap
    preds = cross_validate_by_stage(df)
    preds.to_csv(OOF_FILE, index=False)
    print("Bootstrapping...")
    results = bootstrap_gains(preds)
    results.to_csv(RESULTS_FILE, index=False)
    plot_gains(results)

    pd.set_option("display.width", 200)
    print("\nAUC gain over the trial-only model by staircase stage (95% paired bootstrap CI):")
    print(results.round(4).to_string(index=False))
    print(f"\nWrote {OOF_FILE}, {RESULTS_FILE}, {FIG_TRAJ}, {FIG_GAIN}")


if __name__ == "__main__":
    main()
