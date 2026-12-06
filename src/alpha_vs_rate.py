"""
alpha_vs_rate.py
Is the model-based risk preference (alpha) any better than the simple acceptance rate
(share of lotteries accepted in the risk block) for predicting ambiguity-block choices?

Both models use the same trial features; they differ only in the person-level feature:
    trial+alpha : log(alpha) and log(alpha) x p
    trial+rate  : risky_rate and risky_rate x p

Paired bootstrap: in each bootstrap resample of PARTICIPANTS, compute the metric for both
models on exactly the same resampled trials and take the difference. Because both models
see the same resample, the shared noise cancels and the CI of the difference is much
narrower than comparing two separate CIs.
    delta_auc      = AUC(alpha) - AUC(rate)             > 0 means alpha ranks choices better
    delta_log_loss = log-loss(alpha) - log-loss(rate)   < 0 means alpha is better

We also report the Spearman correlation between alpha and the acceptance rate:
if it is close to 1, the two carry almost the same information, so a delta near 0 is expected.

Usage (run from the repo root, after compare_models.py):
    python src/alpha_vs_rate.py
Output: data/processed/alpha_vs_rate.csv
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import log_loss, roc_auc_score

OOF_FILE = "data/processed/oof_predictions.csv"
PARAMS_FILE = "data/processed/alpha_params.csv"
OUT_FILE = "data/processed/alpha_vs_rate.csv"

N_BOOT = 1000
SEED = 381


def auc_and_loss(y, prob):
    """Return (AUC, log-loss) for one set of predictions."""
    prob = np.clip(prob, 1e-6, 1 - 1e-6)            # avoid log(0)
    return roc_auc_score(y, prob), log_loss(y, prob, labels=[0, 1])


def paired_bootstrap(d, col_a, col_b):
    """Resample participants; return point deltas and 95% CIs of (col_a - col_b)."""
    rng = np.random.default_rng(SEED)
    rows_of = d.groupby("sub").indices                # participant -> row positions
    subs = np.array(list(rows_of))
    y_all = d["y"].to_numpy()
    a_all = d[col_a].to_numpy()
    b_all = d[col_b].to_numpy()

    d_auc, d_loss = [], []
    for _ in range(N_BOOT):
        sample = rng.choice(subs, size=len(subs), replace=True)
        idx = np.concatenate([rows_of[s] for s in sample])
        auc_a, loss_a = auc_and_loss(y_all[idx], a_all[idx])
        auc_b, loss_b = auc_and_loss(y_all[idx], b_all[idx])
        d_auc.append(auc_a - auc_b)
        d_loss.append(loss_a - loss_b)

    auc_a, loss_a = auc_and_loss(y_all, a_all)        # point estimates on the original data
    auc_b, loss_b = auc_and_loss(y_all, b_all)
    return {
        "auc_alpha": auc_a, "auc_rate": auc_b,
        "delta_auc": auc_a - auc_b,
        "delta_auc_lo": np.percentile(d_auc, 2.5), "delta_auc_hi": np.percentile(d_auc, 97.5),
        "delta_log_loss": loss_a - loss_b,
        "delta_log_loss_lo": np.percentile(d_loss, 2.5), "delta_log_loss_hi": np.percentile(d_loss, 97.5),
    }


def main():
    preds = pd.read_csv(OOF_FILE)

    # Correlation between the two person-level measures (only participants used in the models)
    params = pd.read_csv(PARAMS_FILE)
    params = params[params["sub"].isin(preds["sub"].unique())]
    rho_map = spearmanr(params["alpha_map"], params["risky_rate"]).statistic
    rho_mle = spearmanr(params["alpha_mle"], params["risky_rate"]).statistic
    print(f"Participants: {len(params)}")
    print(f"Spearman rho(alpha_map, acceptance rate) = {rho_map:.3f}")
    print(f"Spearman rho(alpha_mle, acceptance rate) = {rho_mle:.3f}\n")

    rows = []
    for kind in ["logreg", "rf"]:
        for subset in ["all", "partial", "full"]:
            d = preds if subset == "all" else preds[preds["amb_level"] == subset]
            d = d.reset_index(drop=True)
            res = paired_bootstrap(d, f"{kind}:trial+alpha", f"{kind}:trial+rate")
            rows.append({"model": kind, "subset": subset, **res})
            print(f"  done: {kind} / {subset}")

    out = pd.DataFrame(rows)
    out["rho_alpha_rate"] = rho_map
    out.to_csv(OUT_FILE, index=False)

    pd.set_option("display.width", 200)
    print("\nalpha model minus acceptance-rate model (95% paired bootstrap CI over participants):")
    print(out.drop(columns="rho_alpha_rate").round(4).to_string(index=False))
    print(f"\nWrote {OUT_FILE}")


if __name__ == "__main__":
    main()
