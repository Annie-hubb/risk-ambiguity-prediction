"""
build_dataset.py
Merge the raw Experiment 2 risk and ambiguity files into ONE trial-level CSV for submission,
then verify that the merged file can be split back into the raw files without any loss.

Source: Wyngaarden et al. (2025), Data in Brief, Experiment 2
        https://github.com/DVS-Lab/risk-ambiguity-DataInBrief  (folder beh_risk_amb_Exp2, CC0 1.0)

Usage:
    python build_dataset.py <path to beh_risk_amb_Exp2> <output csv>

What is kept: every raw row of task-risk and task-amb, every raw column, raw values unchanged
(missing values stay missing). Nothing is cleaned here; all cleaning happens in the notebook.
What is added: task (risk/amb), sub (folder name), row_in_file (0-based raw row order),
risk_run (1 or 2; only one participant has a second risk run).
What is left out: participants.tsv (age, sex, race), questionnaires, learning and memory tasks.
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

RAW_COLS = {
    "risk": ["Blocktype", "tnum", "rt", "color", "winprob", "select", "dist", "side", "response"],
    "amb": ["Blocktype", "tnum", "rt", "color", "winprob", "Amb", "choice", "dist", "side", "response"],
}
OUT_COLS = ["task", "sub", "risk_run", "row_in_file", "Blocktype", "tnum", "rt", "color", "winprob",
            "dist", "side", "response", "select", "Amb", "choice"]
RISK_RUN_LEN = 60


def read_raw(path):
    """Read one raw tsv with every column as text, so values are kept exactly as written."""
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def load_task(raw_dir, task):
    frames = []
    for sub_dir in sorted(glob.glob(os.path.join(raw_dir, "sub-*"))):
        sub = os.path.basename(sub_dir)
        files = glob.glob(os.path.join(sub_dir, f"{sub}_task-{task}_run-1_beh.tsv"))
        assert len(files) == 1, f"expected one {task} file for {sub}, found {len(files)}"
        df = read_raw(files[0])
        assert list(df.columns) == RAW_COLS[task], f"unexpected columns in {files[0]}"
        df.insert(0, "row_in_file", np.arange(len(df)))
        df.insert(0, "sub", sub)
        df.insert(0, "task", task)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    if task == "risk":
        out["risk_run"] = (out["row_in_file"] // RISK_RUN_LEN + 1).astype("Int64")
    return out


def verify(merged_path, raw_dir):
    """Split the merged CSV back into per-participant tables and compare with every raw tsv."""
    merged = pd.read_csv(merged_path, dtype=str, keep_default_na=False)
    n_files = 0
    for task, cols in RAW_COLS.items():
        part = merged[merged["task"] == task]
        for sub, rows in part.groupby("sub"):
            raw = read_raw(os.path.join(raw_dir, sub, f"{sub}_task-{task}_run-1_beh.tsv"))
            rows = rows.sort_values("row_in_file", key=lambda s: s.astype(int))
            rebuilt = rows[cols].reset_index(drop=True)
            assert rebuilt.equals(raw), f"mismatch for {task} {sub}"
            n_files += 1
    return n_files


def main(raw_dir, out_path):
    merged = pd.concat([load_task(raw_dir, "risk"), load_task(raw_dir, "amb")], ignore_index=True)
    merged = merged.reindex(columns=OUT_COLS)
    merged["risk_run"] = merged["risk_run"].astype("Int64")
    merged.to_csv(out_path, index=False)
    n_files = verify(out_path, raw_dir)
    print(f"Wrote {out_path}: {len(merged)} rows "
          f"({(merged.task == 'risk').sum()} risk, {(merged.task == 'amb').sum()} amb), "
          f"{merged['sub'].nunique()} participants")
    print(f"Lossless check passed for {n_files} raw files")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
