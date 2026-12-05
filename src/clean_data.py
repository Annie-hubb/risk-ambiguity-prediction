"""
clean_data.py
Merge all Experiment 2 participants' risk and ambiguity trials, run basic cleaning
checks, and write two trial-level tables plus one participant-level QC table.

Usage (run from the repo root):
    python src/clean_data.py

Input:  data/raw/beh_risk_amb_Exp2/sub-*/sub-*_task-risk_run-1_beh.tsv
        data/raw/beh_risk_amb_Exp2/sub-*/sub-*_task-amb_run-1_beh.tsv
Output: data/processed/risk_trials.csv
        data/processed/amb_trials.csv
        data/processed/subject_qc.csv
"""

import glob
import os

import numpy as np
import pandas as pd

RAW_DIR = "data/raw/beh_risk_amb_Exp2"
OUT_DIR = "data/processed"

# ---- Cleaning thresholds: kept in one place so they are easy to report and vary ----
FAST_RT_MS = 200          # RT < 200 ms = anticipatory press (too fast to see the options); not used for modeling
MAX_FAST_SHARE = 0.20     # flag a participant if >20% of their trials are anticipatory
MAX_DOMINANCE_ERR = 0.50  # risk block: lottery at p=0 or safe at p=1 violates dominance; >50% wrong = not attending

# This participant's risk file contains two full 60-trial runs (different distribution order); see data_notes.md
DUPLICATE_RISK_SUB = "sub-6365b83b80397324720dc562"


def load_task(task):
    """Read one task ('risk' or 'amb') for all participants and stack into one table."""
    pattern = os.path.join(RAW_DIR, "sub-*", f"sub-*_task-{task}_run-1_beh.tsv")
    files = sorted(glob.glob(pattern))
    frames = []
    for f in files:
        df = pd.read_csv(f, sep="\t")
        df["sub"] = os.path.basename(os.path.dirname(f))  # folder name is the participant ID
        df["row_in_file"] = np.arange(len(df))           # original row number, used to handle duplicates
        frames.append(df)
    print(f"[{task}] read {len(files)} participant files")
    return pd.concat(frames, ignore_index=True)


def clean_risk(raw):
    """Risk block: each trial is 'win $7 with probability p' vs '$3 for sure'."""
    df = raw.copy()

    # 1) Duplicate data: this participant has 120 rows. Keep the first run
    #    (their first exposure to the task, comparable to everyone else)
    dup = (df["sub"] == DUPLICATE_RISK_SUB) & (df["row_in_file"] >= 60)
    print(f"[risk] dropped second run of duplicated participant: {dup.sum()} rows")
    df = df[~dup]

    # 2) Probabilities have float noise (0.6000000000000001); round to 2 decimals
    df["p"] = df["winprob"].round(2)

    # 3) The side column looks like [""left""]; extract left/right = side of the screen the lottery was on
    df["risky_side"] = df["side"].str.extract(r"(left|right)", expand=False)

    # 4) Responded or not: select == 'none' means the participant timed out
    df["responded"] = df["select"] != "none"

    # 5) Outcome: lottery = 1, safe = 0, no response = NaN
    df["chose_risky"] = np.where(
        df["responded"], (df["select"] == df["risky_side"]).astype(float), np.nan
    )

    # 6) Anticipatory response flag
    df["fast_rt"] = df["rt"] < FAST_RT_MS

    # 7) Dominance violation: lottery at p=0, or safe at p=1 (attention check)
    df["dominance_err"] = ((df["p"] == 0) & (df["chose_risky"] == 1)) | (
        (df["p"] == 1) & (df["chose_risky"] == 0)
    )

    # 8) Usable for modeling: answered and not anticipatory
    df["use"] = df["responded"] & ~df["fast_rt"]

    # Note: the color-to-distribution mapping is counterbalanced across participants,
    # so we keep dist rather than color
    keep = ["sub", "tnum", "dist", "p", "risky_side", "rt",
            "responded", "chose_risky", "fast_rt", "dominance_err", "use"]
    return df[keep].reset_index(drop=True)


def clean_amb(raw):
    """Ambiguity block: known-probability lottery vs occluded lottery; both pay $7."""
    df = raw.copy()
    df["p"] = df["winprob"].round(2)  # win probability of the KNOWN lottery (adjusted by a staircase)

    # Ambiguity level: [0.25,0.75] = partial occlusion (width 0.5), [0,1] = full occlusion (width 1.0)
    df["amb_level"] = df["Amb"].map({"[0.25,0.75]": "partial", "[0,1]": "full"})
    df["amb_width"] = df["Amb"].map({"[0.25,0.75]": 0.5, "[0,1]": 1.0})

    # Responded or not: an empty response means a timeout
    df["responded"] = df["response"].notna()

    # Trap: in the raw files, trials with no response have choice filled in as "Ambiguous".
    # These must become NaN.
    df["chose_amb"] = np.where(
        df["responded"], (df["choice"] == "Ambiguous").astype(float), np.nan
    )

    df["fast_rt"] = df["rt"] < FAST_RT_MS
    df["use"] = df["responded"] & ~df["fast_rt"]

    keep = ["sub", "tnum", "dist", "amb_level", "amb_width", "p", "rt",
            "responded", "chose_amb", "fast_rt", "use"]
    return df[keep].reset_index(drop=True)


def subject_qc(risk, amb):
    """Participant-level QC table: missing, anticipatory, dominance errors, all-accept/all-reject."""
    r = risk.groupby("sub").agg(
        risk_n=("tnum", "size"),
        risk_missing=("responded", lambda s: (~s).sum()),
        risk_fast=("fast_rt", "sum"),
        risky_rate=("chose_risky", "mean"),          # share of lotteries accepted (the TA's simple measure)
    )
    # Dominance error rate: only on answered p=0 / p=1 "attention check" trials (8 per person)
    catch = risk[risk["p"].isin([0, 1]) & risk["responded"]]
    r["dominance_err_rate"] = catch.groupby("sub")["dominance_err"].mean()

    a = amb.groupby("sub").agg(
        amb_n=("tnum", "size"),
        amb_missing=("responded", lambda s: (~s).sum()),
        amb_fast=("fast_rt", "sum"),
        amb_choice_rate=("chose_amb", "mean"),
    )
    qc = r.join(a, how="outer")

    qc["fast_share"] = (qc["risk_fast"] + qc["amb_fast"]) / (qc["risk_n"] + qc["amb_n"])
    qc["all_safe"] = qc["risky_rate"] == 0     # never chose the lottery in the risk block
    qc["all_risky"] = qc["risky_rate"] == 1    # always chose the lottery in the risk block
    qc["flag_fast"] = qc["fast_share"] > MAX_FAST_SHARE
    qc["flag_dominance"] = qc["dominance_err_rate"] > MAX_DOMINANCE_ERR
    qc["exclude"] = qc["flag_fast"] | qc["flag_dominance"]
    return qc


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    risk = clean_risk(load_task("risk"))
    amb = clean_amb(load_task("amb"))
    qc = subject_qc(risk, amb)

    # ---- Cleaning log: printed so it can be copied into the report ----
    print("\n===== Cleaning log =====")
    print(f"Participants: {qc.shape[0]}")
    print(f"Risk block: {len(risk)} trials, no response {(~risk.responded).sum()}, anticipatory {risk.fast_rt.sum()}")
    print(f"Ambiguity block: {len(amb)} trials, no response {(~amb.responded).sum()}, anticipatory {amb.fast_rt.sum()}")
    print(f"All-safe participants: {qc.all_safe.sum()}  All-lottery participants: {qc.all_risky.sum()}")
    print(f"Participants with >{MAX_FAST_SHARE:.0%} anticipatory trials: {qc.flag_fast.sum()}")
    print(f"Participants with >{MAX_DOMINANCE_ERR:.0%} dominance errors: {qc.flag_dominance.sum()}")
    print(f"Suggested exclusions: {qc.exclude.sum()} -> {list(qc.index[qc.exclude])}")

    risk.to_csv(os.path.join(OUT_DIR, "risk_trials.csv"), index=False)
    amb.to_csv(os.path.join(OUT_DIR, "amb_trials.csv"), index=False)
    qc.to_csv(os.path.join(OUT_DIR, "subject_qc.csv"))
    print(f"\nWrote to {OUT_DIR}/")


if __name__ == "__main__":
    main()
