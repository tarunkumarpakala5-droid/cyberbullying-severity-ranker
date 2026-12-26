"""Severity rules for the Jigsaw data: count each level and save samples to review.

Usage: python severity.py <path to train.csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = ["none", "mild", "moderate", "severe"]
COLUMNS = ["comment_text", "target", "threat", "identity_attack"]


def add_severity(df):
    """Label each row. The first matching rule wins, so 'severe' is checked first."""
    rules = [
        (df["threat"] >= 0.5) | (df["identity_attack"] >= 0.5),
        df["target"] >= 0.5,
        df["target"] >= 0.3,
    ]
    df["severity"] = np.select(rules, ["severe", "moderate", "mild"], default="none")
    return df


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = Path(sys.argv[1])
    df = pd.read_csv(path, usecols=COLUMNS).dropna()
    df = add_severity(df)

    counts = df["severity"].value_counts().reindex(LEVELS, fill_value=0)
    print(f"Comments read: {len(df):,}")
    for level, n in counts.items():
        print(f"{level:<9}{n:>10,}  {100 * n / len(df):5.1f}%")

    # Samples go next to the dataset, outside the project, so they are never uploaded.
    samples = pd.concat(
        group.sample(min(10, len(group)), random_state=42)
        for _, group in df.groupby("severity")
    )
    out = path.parent / "severity_samples.csv"
    samples[["severity", "target", "threat", "identity_attack", "comment_text"]].to_csv(
        out, index=False, encoding="utf-8-sig"
    )
    print(f"Samples to review: {out}")


if __name__ == "__main__":
    main()
