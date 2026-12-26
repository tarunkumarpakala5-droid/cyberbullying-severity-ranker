"""Train and evaluate the risk model on the Hugging Face dataset cike-dev/cyberbullying_dataset.

Usage: python train.py
"""
import json
import os
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from nlp_utils import (BAND_TEXT, ID_TO_LABEL, LABEL_THRESHOLD, LABEL_TO_ID, LEVELS,
                       clean_text, risk_level, risk_scores)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # hides a harmless Windows warning
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")  # never crash on odd characters in a Windows console

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "model.joblib"
METRICS_PATH = BASE / "models" / "metrics.json"
REPORT_PATH = BASE / "models" / "evaluation_report.txt"

DATASET_ID = "cike-dev/cyberbullying_dataset"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"
SPLITS = ("train", "validation", "test")
TEXT_COLUMN, LABEL_COLUMN = "cleaned_text", "label"
FEATURE_SETS = ("word", "word+char")  # TF-IDF variants compared on the validation split
C_VALUES = (1, 3, 10)                 # Logistic Regression regularisation strengths compared

ACCESS_HELP = """
Could not load the dataset '{dataset}'.
Original error: {error}

This dataset is gated on Hugging Face, so a one-time, free setup is needed:
  1. Log in or sign up (free): https://huggingface.co/join
  2. Open {url} and accept the conditions.
  3. Create an access token with Read permission: https://huggingface.co/settings/tokens
  4. In this terminal run:  hf auth login   (paste the token; it stays hidden)
  5. Run  python train.py  again.
If the error above is about the network, a proxy or a firewall, check your internet connection instead.
"""

REPORT_LINES = []


def log(message=""):
    """Print a line and keep it for models/evaluation_report.txt."""
    print(message)
    REPORT_LINES.append(str(message))


def load_hf_dataset():
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("The 'datasets' package is not installed. Run: pip install -r requirements.txt")
    log(f"Loading '{DATASET_ID}' from Hugging Face (the first run downloads about 3 MB)...")
    try:
        return load_dataset(DATASET_ID)
    except Exception as exc:  # gated access, network problems, ...
        sys.exit(ACCESS_HELP.format(dataset=DATASET_ID, error=exc, url=DATASET_URL))


def inspect_and_prepare(dataset):
    """Print the columns and labels of every split, check them, and return cleaned DataFrames."""
    log("\n=== Dataset inspection ===")
    if any(name not in dataset for name in SPLITS):
        sys.exit(f"Expected the splits {list(SPLITS)} but the dataset has {list(dataset.keys())}.")

    frames = {}
    for name in SPLITS:
        split = dataset[name]
        log(f"[{name}] rows: {split.num_rows} | columns: {split.column_names}")
        log(f"[{name}] column types: {dict(split.features)}")
        absent = [c for c in (TEXT_COLUMN, LABEL_COLUMN) if c not in split.column_names]
        if absent:
            sys.exit(f"Split '{name}' has no column {absent}. Columns found: {split.column_names}")

        df = split.to_pandas()[[TEXT_COLUMN, LABEL_COLUMN]].copy()
        label_type = split.features[LABEL_COLUMN]
        if hasattr(label_type, "names"):  # a ClassLabel column stores integers; use their names
            df[LABEL_COLUMN] = df[LABEL_COLUMN].map(dict(enumerate(label_type.names)))
        df = df.dropna().copy()
        df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(str).str.strip().str.lower()

        counts = df[LABEL_COLUMN].value_counts()
        log(f"[{name}] label counts: {counts.to_dict()}")
        unknown = sorted(set(counts.index) - set(LABEL_TO_ID))
        if unknown:
            sys.exit(f"Unexpected label values in '{name}': {unknown}. "
                     f"Expected only {sorted(LABEL_TO_ID)}.")

        df["y"] = df[LABEL_COLUMN].map(LABEL_TO_ID).astype(int)
        df["text"] = df[TEXT_COLUMN].map(clean_text)
        empty = int((df["text"] == "").sum())
        if empty:
            log(f"[{name}] dropped {empty} row(s) with no usable words after cleaning")
        frames[name] = df[df["text"] != ""].reset_index(drop=True)

    log(f"\nLabel mapping used: {LABEL_TO_ID} (bully is the positive class)")
    log("Rows kept: " + ", ".join(f"{n}={len(frames[n])}" for n in SPLITS))
    train_texts = set(frames["train"]["text"])
    for name in ("validation", "test"):
        shared = int(frames[name]["text"].isin(train_texts).sum())
        log(f"[{name}] messages that also appear in train after cleaning: {shared} "
            "(the official splits are kept as provided)")
    return frames


def make_features(kind):
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    if kind == "word":
        return words
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
    return FeatureUnion([("word", words), ("char", chars)])


def select_model(train, val):
    """Fit each candidate on train, score it on validation, and return the best pipeline."""
    best, candidates = None, []
    for kind in FEATURE_SETS:
        tfidf = make_features(kind)
        X_train = tfidf.fit_transform(train["text"])
        X_val = tfidf.transform(val["text"])
        for C in C_VALUES:
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
            clf.fit(X_train, train["y"])
            pred = clf.predict(X_val)
            row = {"features": kind, "C": C,
                   "val_accuracy": round(float(accuracy_score(val["y"], pred)), 4),
                   "val_macro_f1": round(float(f1_score(val["y"], pred, average="macro")), 4)}
            candidates.append(row)
            log(f"features={kind:<10} C={C:<3} validation accuracy={row['val_accuracy']:.4f} "
                f"macro-F1={row['val_macro_f1']:.4f}")
            if best is None or row["val_macro_f1"] > best[1]["val_macro_f1"]:
                best = (Pipeline([("tfidf", tfidf), ("clf", clf)]), row)
    return best[0], best[1], candidates


def evaluate(model, test):
    """Score the test split and return the measured results."""
    y_true = test["y"].to_numpy()
    scores = risk_scores(model, test["text"])
    y_pred = (scores > LABEL_THRESHOLD).astype(int)
    mismatches = int((y_pred != model.predict(test["text"])).sum())

    names = [ID_TO_LABEL[0], ID_TO_LABEL[1]]
    options = dict(labels=[0, 1], target_names=names, zero_division=0)
    report = classification_report(y_true, y_pred, output_dict=True, **options)
    accuracy = float(accuracy_score(y_true, y_pred))
    rows = [{"Class": key,
             "Precision": round(float(report[key]["precision"]), 4),
             "Recall": round(float(report[key]["recall"]), 4),
             "F1-score": round(float(report[key]["f1-score"]), 4),
             "Support": int(report[key]["support"])}
            for key in (*names, "macro avg", "weighted avg")]
    bully, macro = rows[1], rows[2]
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

    # How often each display band was labelled "bully" in the dataset (the score is not certainty).
    levels = np.array([risk_level(s) for s in scores])
    reliability = []
    for level in sorted(LEVELS):
        mask = levels == level
        reliability.append({
            "Band": f"{LEVELS[level][0]} ({BAND_TEXT[level]})",
            "Messages": int(mask.sum()),
            "Labelled bully (%)": round(100 * float(y_true[mask].mean()), 1) if mask.any() else None,
        })

    log(f"Accuracy : {accuracy:.4f}")
    log(f"Bully class -> precision {bully['Precision']:.4f} | recall {bully['Recall']:.4f} | "
        f"F1 {bully['F1-score']:.4f}")
    log(f"Macro average -> precision {macro['Precision']:.4f} | recall {macro['Recall']:.4f} | "
        f"F1 {macro['F1-score']:.4f}")
    log("\nClassification report (test split):")
    log(classification_report(y_true, y_pred, digits=3, **options))
    log("Confusion matrix (rows = actual label, columns = model label):")
    log(pd.DataFrame(matrix, index=[f"actual {n}" for n in names],
                     columns=[f"model {n}" for n in names]).to_string())
    log("\nHow often messages in each risk band were labelled bully in the dataset:")
    log(pd.DataFrame(reliability).to_string(index=False))
    log(f"\nConsistency check: model label from the risk score (> {LABEL_THRESHOLD}) vs "
        f"model.predict -> {mismatches} mismatches")

    return {"accuracy": round(accuracy, 4), "table": rows,
            "confusion_matrix": {"labels": names, "matrix": matrix.tolist()},
            "reliability": reliability, "label_check_mismatches": mismatches}


def main():
    dataset = load_hf_dataset()
    frames = inspect_and_prepare(dataset)

    log("\n=== Choosing TF-IDF settings on the validation split ===")
    log(f"Comparing {len(FEATURE_SETS)} feature sets x {len(C_VALUES)} values of C. "
        "This can take a few minutes...")
    model, chosen, candidates = select_model(frames["train"], frames["validation"])
    log(f"\nSelected: features={chosen['features']}, C={chosen['C']} (best validation macro-F1)")

    log("\n=== Final evaluation on the test split (scored once, after selection) ===")
    results = evaluate(model, frames["test"])

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    log(f"\nSaved model to {MODEL_PATH.relative_to(BASE).as_posix()}")
    metrics = {"dataset": DATASET_ID, "created": date.today().isoformat(),
               "rows": {name: len(frames[name]) for name in SPLITS},
               "selected": chosen, "candidates": candidates, "test": results}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    REPORT_PATH.write_text("\n".join(REPORT_LINES) + "\n", encoding="utf-8")
    print(f"Saved metrics to {METRICS_PATH}\nSaved the full report to {REPORT_PATH}")
    print("Next step: streamlit run app.py")


if __name__ == "__main__":
    main()
