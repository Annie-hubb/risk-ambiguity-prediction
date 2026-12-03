"""
param_recovery.py
Parameter recovery: can each of the three fitting methods find a KNOWN true alpha again?

Idea
    1. Draw (alpha, beta) "true values" from the real MAP fits, in two scenarios:
       realistic = looks like the real participants;
       stress    = deliberately creates more extreme, noisy combinations
    2. Simulate 60 choices from the model with those true values
       (same probabilities as the real experiment)
    3. Fit the simulated choices with all three methods to get "recovered" values
    4. Repeat N_SIM times and compare true vs recovered:
       higher correlation and smaller error = more reliable method

Usage (run from the repo root; needs data/processed/alpha_params.csv first):
    python src/param_recovery.py
Output: data/processed/param_recovery.csv
        figures/param_recovery_alpha.png
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Reuse the model and fitting functions from fit_alpha.py,
# so simulation and fitting use exactly the same model
from fit_alpha import fit_noisy, fit_nonoise, simulate_choices

TRIALS_FILE = "data/processed/risk_trials.csv"
PARAMS_FILE = "data/processed/alpha_params.csv"
OUT_FILE = "data/processed/param_recovery.csv"
FIG_FILE = "figures/param_recovery_alpha.png"

N_SIM = 200    # simulated participants per scenario
SEED = 381     # fixed random seed so results are reproducible


def run_recovery(true_pairs, p, rng):
    """For each true (alpha, beta): simulate 60 choices, then fit them back with all three methods."""
    rows = []
    for alpha_true, beta_true in true_pairs:
        y = simulate_choices(alpha_true, beta_true, p, rng)
        a_mle, b_mle, _, _ = fit_noisy(p, y, use_prior=False)
        a_map, b_map, _, _ = fit_noisy(p, y, use_prior=True)
        a_nn, _ = fit_nonoise(p, y)
        rows.append({
            "alpha_true": alpha_true, "beta_true": beta_true,
            "alpha_mle": a_mle, "beta_mle": b_mle,
            "alpha_map": a_map, "beta_map": b_map,
            "alpha_nonoise": a_nn,
            "risky_rate": y.mean(),   # also record how well the simple measure tracks true alpha
        })
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)

    # Everyone saw the same 60 probabilities, so any one participant's set works
    trials = pd.read_csv(TRIALS_FILE)
    first_sub = trials["sub"].iloc[0]
    p = trials.loc[trials["sub"] == first_sub, "p"].to_numpy()

    params = pd.read_csv(PARAMS_FILE)

    # Scenario 1 "realistic": non-excluded participants only; alpha and beta are drawn
    # as pairs, keeping their real-data relationship
    good = params[~params["exclude"]]
    realistic = good[["alpha_map", "beta_map"]].sample(
        n=N_SIM, replace=True, random_state=SEED).to_numpy()

    # Scenario 2 "stress test": all participants (including random responders); alpha and
    # beta drawn independently, which creates more "extreme preference + high noise"
    # combinations, to see which method holds up in hard cases
    stress = np.column_stack([
        rng.choice(params["alpha_map"], N_SIM),
        rng.choice(params["beta_map"], N_SIM),
    ])

    rec = pd.concat([
        run_recovery(realistic, p, rng).assign(scenario="realistic"),
        run_recovery(stress, p, rng).assign(scenario="stress"),
    ], ignore_index=True)
    rec.to_csv(OUT_FILE, index=False)

    # ---- Numeric summary ----
    # Spearman rho: is the ranking right? (prediction mostly uses relative differences between people)
    # Median absolute error: are the values themselves accurate?
    methods = {"MLE": "alpha_mle", "MAP": "alpha_map", "No-noise": "alpha_nonoise"}
    for scenario, d in rec.groupby("scenario"):
        print(f"\n[{scenario}] parameter recovery ({len(d)} simulated participants)")
        for name, col in methods.items():
            rho = spearmanr(d["alpha_true"], d[col]).statistic
            mae = np.median(np.abs(d[col] - d["alpha_true"]))
            print(f"  alpha {name:9s} Spearman rho = {rho:.3f}   median abs error = {mae:.3f}")
        rho_rate = spearmanr(d["alpha_true"], d["risky_rate"]).statistic
        print(f"  acceptance rate vs true alpha: Spearman rho = {rho_rate:.3f}")

    # ---- Figure: rows = scenario, columns = method; diagonal = perfect recovery ----
    os.makedirs(os.path.dirname(FIG_FILE), exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True)
    lims = (0.04, 6)
    for i, (scenario, d) in enumerate(rec.groupby("scenario")):
        for ax, (name, col) in zip(axes[i], methods.items()):
            rho = spearmanr(d["alpha_true"], d[col]).statistic
            ax.plot(lims, lims, color="#999999", linewidth=1, zorder=1)  # diagonal
            ax.scatter(d["alpha_true"], d[col], s=18, color="#257de0",
                       alpha=0.6, edgecolor="white", linewidth=0.5, zorder=2)
            ax.set_xscale("log")   # alpha acts multiplicatively (0.5 and 2 are symmetric around 1)
            ax.set_yscale("log")
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.set_title(f"{scenario}: {name}  (ρ = {rho:.2f})", fontsize=11)
            ax.grid(color="#e6e6e6", linewidth=0.6)
            for side in ["top", "right"]:
                ax.spines[side].set_visible(False)
        axes[i, 0].set_ylabel("Recovered α")
    for ax in axes[1]:
        ax.set_xlabel("True α")
    fig.suptitle("Parameter recovery of risk preference α", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_FILE, dpi=200)
    print(f"\nWrote {OUT_FILE} and {FIG_FILE}")


if __name__ == "__main__":
    main()
