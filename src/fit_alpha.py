"""
fit_alpha.py
Fit each participant's risk preference alpha with a power-utility model,
using RISK-block trials only (the ambiguity block is never touched, to avoid data leakage).

Task structure (risk block): on each trial, choose between
    Lottery: win $7 with probability p, otherwise $0
    Safe:    get $3 for sure
(In Experiment 2 the amounts are fixed; only p changes across trials.)

Model
    Utility:       U(x) = x ** alpha        alpha < 1 risk averse, = 1 risk neutral, > 1 risk seeking
    Value diff:    dV = p * 7**alpha - 3**alpha
    Choice rule:   P(choose lottery) = 1 / (1 + exp(-beta * dV))   beta = choice consistency (higher = less noise)

Because the amounts are fixed, alpha alone sets the indifference probability
p* = (3/7) ** alpha: the lottery is better whenever p > p*.
beta sets how sharply choices switch from 0 to 1 around p*.

Three fitting methods (compared in the report):
    1. mle    : maximum likelihood with parameter bounds and multiple starting points.
                Participants whose estimates hit a bound are flagged.
    2. map    : maximum likelihood + a weak prior (equivalent to a penalty term),
                which keeps estimates for extreme participants in a sensible range.
    3. nonoise: deterministic model without noise; grid search for the alpha whose
                predicted choices agree with the most actual choices.

Usage (run from the repo root, after the cleaning script):
    python src/fit_alpha.py
Output: data/processed/alpha_params.csv
"""

import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr

IN_FILE = "data/processed/risk_trials.csv"
QC_FILE = "data/processed/subject_qc.csv"
OUT_FILE = "data/processed/alpha_params.csv"

PRIZE, SAFE = 7.0, 3.0                 # Experiment 2 amounts
ALPHA_BOUNDS = (0.05, 5.0)            # p* from 0.96 to 0.01, covers every p in the task
BETA_BOUNDS = (1e-3, 200.0)
ALPHA_STARTS = [0.3, 1.0, 2.0]        # multiple starts to avoid local optima
BETA_STARTS = [0.5, 5.0, 50.0]

# Weak priors for MAP (both are normal distributions on the log scale):
#   log(alpha) ~ N(0, 1)      -> centered on alpha = 1 (risk neutral); 95% between about 0.14 and 7
#   log(beta)  ~ N(log 5, 2)  -> very wide; only stops beta from running to infinity
#                                when choices are perfectly separated
PRIOR_LOG_ALPHA = (0.0, 1.0)
PRIOR_LOG_BETA = (np.log(5.0), 2.0)


def value_diff(alpha, p):
    """Subjective value difference between lottery and safe option: p * 7^alpha - 3^alpha."""
    return p * PRIZE ** alpha - SAFE ** alpha


def neg_log_lik(params, p, y):
    """Negative log-likelihood. y = 1 means the lottery was chosen.
    Written with logaddexp for numerical stability."""
    alpha, beta = params
    z = beta * value_diff(alpha, p)
    # log P(y=1) = -log(1 + e^{-z}),  log P(y=0) = -log(1 + e^{z})
    return np.sum(np.where(y == 1, np.logaddexp(0, -z), np.logaddexp(0, z)))


def neg_log_prior(params):
    """Negative log of the weak prior (constants dropped). Used only by MAP."""
    alpha, beta = params
    (ma, sa), (mb, sb) = PRIOR_LOG_ALPHA, PRIOR_LOG_BETA
    return 0.5 * ((np.log(alpha) - ma) / sa) ** 2 + 0.5 * ((np.log(beta) - mb) / sb) ** 2


def fit_noisy(p, y, use_prior=False):
    """Multi-start L-BFGS-B optimization. Returns the best (alpha, beta, nll, converged)."""
    def objective(params):
        loss = neg_log_lik(params, p, y)
        if use_prior:
            loss += neg_log_prior(params)
        return loss

    best = None
    for a0 in ALPHA_STARTS:
        for b0 in BETA_STARTS:
            res = minimize(objective, x0=[a0, b0], method="L-BFGS-B",
                           bounds=[ALPHA_BOUNDS, BETA_BOUNDS])
            if best is None or res.fun < best.fun:
                best = res
    alpha, beta = best.x
    return alpha, beta, neg_log_lik(best.x, p, y), best.success


def fit_nonoise(p, y, grid=np.linspace(*ALPHA_BOUNDS, 1000)):
    """Deterministic model: choose the lottery whenever dV > 0.
    Find the alpha whose predictions match the most actual choices.
    Usually a whole range of alphas ties (p only moves in steps of 0.1),
    so we take the median of the tied range."""
    accuracy = np.array([np.mean((value_diff(a, p) > 0) == (y == 1)) for a in grid])
    best_alphas = grid[accuracy == accuracy.max()]
    return np.median(best_alphas), accuracy.max()


def simulate_choices(alpha, beta, p, rng):
    """Generate simulated choices from given parameters (used for parameter recovery)."""
    prob = expit(beta * value_diff(alpha, p))   # expit(z) = 1 / (1 + e^{-z}), without overflow
    return (rng.random(len(p)) < prob).astype(int)


def at_bound(x, bounds, tol=1e-3):
    """Is the estimate stuck at a bound? (The data cannot pin it down; report this.)"""
    return (x - bounds[0] < tol) or (bounds[1] - x < tol)


def main():
    trials = pd.read_csv(IN_FILE)
    trials = trials[trials["use"]]          # only answered, non-anticipatory risk trials

    rows = []
    for sub, d in trials.groupby("sub"):
        p = d["p"].to_numpy()
        y = d["chose_risky"].to_numpy()

        a_mle, b_mle, nll_mle, ok_mle = fit_noisy(p, y, use_prior=False)
        a_map, b_map, nll_map, ok_map = fit_noisy(p, y, use_prior=True)
        a_nn, acc_nn = fit_nonoise(p, y)

        rows.append({
            "sub": sub,
            "n_trials": len(y),
            "risky_rate": y.mean(),                      # simple measure: share of lotteries accepted
            "alpha_mle": a_mle, "beta_mle": b_mle, "nll_mle": nll_mle,
            "converged_mle": ok_mle,
            "alpha_mle_at_bound": at_bound(a_mle, ALPHA_BOUNDS),
            "beta_mle_at_bound": at_bound(b_mle, BETA_BOUNDS),
            "alpha_map": a_map, "beta_map": b_map, "nll_map": nll_map,
            "alpha_nonoise": a_nn, "acc_nonoise": acc_nn,
            "p_indiff_map": (SAFE / PRIZE) ** a_map,     # indifference probability, easy to interpret
        })

    out = pd.DataFrame(rows).set_index("sub")

    # Attach exclusion flags from cleaning (nobody is dropped here; downstream
    # analyses decide, and can run a sensitivity check with and without them)
    qc = pd.read_csv(QC_FILE, index_col="sub")
    out = out.join(qc[["all_safe", "all_risky", "exclude"]])
    out.to_csv(OUT_FILE)

    # ---- Fit summary ----
    print(f"Participants fitted: {len(out)}")
    print(f"MLE not converged: {(~out.converged_mle).sum()}")
    print(f"MLE alpha at bound: {out.alpha_mle_at_bound.sum()}  beta at bound: {out.beta_mle_at_bound.sum()}")
    print("\nalpha median [IQR] by method:")
    for col in ["alpha_mle", "alpha_map", "alpha_nonoise"]:
        q = out[col].quantile([0.25, 0.5, 0.75])
        print(f"  {col:14s} {q[0.5]:.2f} [{q[0.25]:.2f}, {q[0.75]:.2f}]")
    print("\nSpearman correlation with acceptance rate (near 1 = alpha is almost a monotone transform of it):")
    for col in ["alpha_mle", "alpha_map", "alpha_nonoise"]:
        rho = spearmanr(out[col], out["risky_rate"]).statistic
        print(f"  {col:14s} rho = {rho:.3f}")
    print(f"\nWrote {OUT_FILE}")


if __name__ == "__main__":
    main()
