"""Data helpers for the dashboard. No Streamlit code here.

Reads the files written by train.py (never modifies them), explains predictions, keeps session
statistics and builds the bulk-ranking table and its CSV export.
"""
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nlp_utils import LEVELS, clean_text, model_label, risk_level

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "model.joblib"
METRICS_PATH = BASE / "models" / "metrics.json"
REPORT_PATH = BASE / "models" / "evaluation_report.txt"
MAX_BULK_MESSAGES = 5000
BAND_EMOJI = {0: "\U0001F7E2", 1: "\U0001F7E1", 2: "\U0001F534"}  # green, yellow, red circle


# ---------------------------------------------------------------- training artifacts (read only)
def read_metrics():
    """The dict saved in models/metrics.json, or None if it is missing or unreadable."""
    try:
        data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_report():
    """The text of models/evaluation_report.txt, or an empty string."""
    try:
        return REPORT_PATH.read_text(encoding="utf-8")
    except OSError:
        return ""


_COUNTS_LINE = re.compile(r"^\[(train|validation|test)\] label counts: (.*)$", re.M)
_PAIR = re.compile(r"'([^']+)':\s*(?:np\.\w+\()?(\d+)")
_ROWS_LINE = re.compile(r"^\[(train|validation|test)\] rows: (\d+)", re.M)


def parse_label_counts(report):
    """{split: {label: count}} from the inspection lines train.py logged."""
    found = {}
    for split, body in _COUNTS_LINE.findall(report):
        pairs = {label: int(n) for label, n in _PAIR.findall(body)}
        if pairs:
            found[split] = pairs
    return found


def parse_raw_rows(report):
    """{split: rows in the dataset before cleaning} from the inspection lines train.py logged."""
    return {split: int(n) for split, n in _ROWS_LINE.findall(report)}


def extract_classification_report(report):
    """The classification-report block of the evaluation report, or None."""
    lines = report.splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("Classification report"):
            block = []
            for following in lines[i + 1:]:
                if following.strip().startswith("Confusion matrix"):
                    break
                block.append(following)
            text = "\n".join(block).strip("\n")
            return text or None
    return None


# ---------------------------------------------------------------- the trained pipeline (read only)
def describe_model(model):
    """Facts about the saved pipeline, read from the model object itself."""
    info = {}
    try:
        tfidf, clf = model.named_steps["tfidf"], model.named_steps["clf"]
        vectorizers = [t for _, t in tfidf.transformer_list] if hasattr(tfidf, "transformer_list") else [tfidf]
        parts = []
        for vec in vectorizers:
            kind = "Character" if vec.analyzer in ("char", "char_wb") else "Word"
            parts.append(f"{kind} {vec.ngram_range[0]}-{vec.ngram_range[1]}-grams")
        info["tfidf"] = " + ".join(parts)
        info["sublinear_tf"] = all(bool(v.sublinear_tf) for v in vectorizers)
        info["n_features"] = int(clf.coef_.shape[1])
        info["C"] = float(clf.C)
        info["class_weight"] = clf.class_weight
        info["max_iter"] = int(clf.max_iter)
    except Exception:  # an unexpected pipeline shape just means fewer details are shown
        pass
    return info


def prepare_explainer(model):
    """Feature names for word-level explanations, or None if the pipeline has an unexpected shape."""
    try:
        tfidf = model.named_steps["tfidf"]
        names = [str(n) for n in tfidf.get_feature_names_out()]
        if hasattr(tfidf, "transformer_list"):  # word + character features: names look like word__x
            is_word = np.array([n.startswith("word__") for n in names])
            names = [n[6:] if n.startswith("word__") else n for n in names]
            has_chars = True
        else:
            is_word = np.ones(len(names), dtype=bool)
            has_chars = False
        return {"names": np.array(names, dtype=object), "is_word": is_word, "has_chars": has_chars}
    except Exception:
        return None


def known_word_counts(model, texts):
    """How many TF-IDF features each text activates (0 = no word the model knows), or None."""
    try:
        matrix = model.named_steps["tfidf"].transform([clean_text(t) for t in texts])
        return np.asarray(matrix.getnnz(axis=1)).ravel()
    except Exception:
        return None


def explain_prediction(model, explainer, text, top_n=5):
    """Words that pushed the score up (toward bully) or down (toward normal).

    Logistic Regression is linear, so each feature's contribution is its coefficient times its
    TF-IDF value. Returns None if the pipeline cannot be explained.
    """
    if explainer is None:
        return None
    try:
        matrix = model.named_steps["tfidf"].transform([clean_text(text)]).tocoo()
        coef = model.named_steps["clf"].coef_[0]
        contributions = matrix.data * coef[matrix.col]
        items = [(str(explainer["names"][c]), float(v))
                 for c, v in zip(matrix.col, contributions) if explainer["is_word"][c]]
        up = sorted((i for i in items if i[1] > 0), key=lambda t: -t[1])[:top_n]
        down = sorted((i for i in items if i[1] < 0), key=lambda t: t[1])[:top_n]
        return {"up": up, "down": down, "known": int(matrix.nnz), "has_chars": explainer["has_chars"]}
    except Exception:
        return None


# ---------------------------------------------------------------- session statistics
def record_history(history, source, scores):
    """Append one entry per analysed message (score and band only, never the text)."""
    now = datetime.now().strftime("%H:%M:%S")
    history.extend({"time": now, "source": source, "score": float(s), "band": risk_level(float(s))}
                   for s in scores)
    return history


def summarize_history(history):
    counts = [0, 0, 0]
    for item in history:
        counts[item["band"]] += 1
    total = len(history)
    mean = sum(item["score"] for item in history) / total if total else None
    return {"total": total, "counts": counts, "mean": mean}


# ---------------------------------------------------------------- bulk ranking and CSV export
def build_results(messages, scores):
    """One row per message: score, band, model label and its rank (1 = highest risk)."""
    df = pd.DataFrame({"message": list(messages), "score": np.asarray(scores, dtype=float)})
    df["order"] = np.arange(1, len(df) + 1)
    df["level"] = df["score"].map(risk_level)
    df["band"] = df["level"].map(lambda level: LEVELS[level][0])
    df["label"] = df["score"].map(model_label)
    df["rank"] = df["score"].rank(method="first", ascending=False).astype(int)
    return df.sort_values("rank").reset_index(drop=True)


def apply_sort(df, mode):
    if mode == "Lowest risk first":
        return df.sort_values("rank", ascending=False).reset_index(drop=True)
    if mode == "Original order":
        return df.sort_values("order").reset_index(drop=True)
    return df.sort_values("rank").reset_index(drop=True)


def display_frame(df):
    """The table shown on screen."""
    return pd.DataFrame({
        "Rank": df["rank"],
        "Message": df["message"],
        "Risk score": df["score"].round(1),
        "Risk band": [f"{BAND_EMOJI[lvl]} {band}" for lvl, band in zip(df["level"], df["band"])],
        "Model label": df["label"],
    })


_FORMULA_START = ("=", "+", "-", "@")


def csv_safe(text):
    """Stop spreadsheets from running a message as a formula (CSV injection)."""
    text = str(text)
    return "'" + text if text.lstrip().startswith(_FORMULA_START) else text


def to_csv_bytes(df):
    """CSV for download (UTF-8 with BOM so Excel on Windows shows every character correctly)."""
    bully = df["score"].round(1)
    out = pd.DataFrame({
        "rank": df["rank"],
        "message": df["message"].map(csv_safe),
        "risk_score_0_100": bully,
        "risk_band": df["band"],
        "model_label": df["label"],
        "normal_probability_pct": (100 - bully).round(1),
        "bully_probability_pct": bully,
    })
    return out.to_csv(index=False).encode("utf-8-sig")
