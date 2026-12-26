import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

LEVELS = ["none", "mild", "moderate", "severe"]  # stored as 0, 1, 2, 3
GROUPS = ["male", "female", "homosexual_gay_or_lesbian", "christian", "jewish",
          "muslim", "black", "white", "psychiatric_or_mental_illness"]
MAX_NONE_FOR_TRAINING = 250_000  # keeps training small enough for a laptop


def error_rates(truth, predicted):
    """False alarm: harmless marked harmful. Miss: harmful marked harmless."""
    harmless, harmful = truth == 0, truth > 0
    return {
        "comments": int(len(truth)),
        "false_alarm_rate": float((predicted[harmless] > 0).mean()) if harmless.any() else None,
        "miss_rate": float((predicted[harmful] == 0).mean()) if harmful.any() else None,
    }


print("Reading data...")
columns = ["comment_text", "target", "threat", "identity_attack"]
df = pd.read_csv(sys.argv[1], usecols=columns + GROUPS)
df = df.dropna(subset=columns).drop_duplicates(subset="comment_text")

# Same rules as severity.py. The first match wins.
df["level"] = np.select(
    [(df["threat"] >= 0.5) | (df["identity_attack"] >= 0.5),
     df["target"] >= 0.5,
     df["target"] >= 0.3],
    [3, 2, 1], default=0)

train, test = train_test_split(df, test_size=0.2, stratify=df["level"], random_state=42)

# Reduce only the training "none" rows. The test set keeps the real mix.
none = train[train["level"] == 0]
none = none.sample(min(MAX_NONE_FOR_TRAINING, len(none)), random_state=42)
train = pd.concat([none, train[train["level"] > 0]])

print(f"Training on {len(train):,} comments. This can take a while...")
model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=60_000,
                    sublinear_tf=True, strip_accents="unicode"),
    LogisticRegression(class_weight="balanced", max_iter=300),
)
mentions_identity = (train[GROUPS] >= 0.5).any(axis=1)
weights = np.where((train["level"] == 0) & mentions_identity, 4.0, 1.0)
model.fit(train["comment_text"], train["level"], logisticregression__sample_weight=weights)

print("Testing...")
truth = test["level"].to_numpy()
probabilities = model.predict_proba(test["comment_text"])
predicted = probabilities.argmax(axis=1)
score = probabilities @ np.arange(4) / 3 * 100  # 0-100, used for ranking

# How well the ranking places the worst comments first.
top = np.argsort(-score)[: int((truth == 3).sum())]
labelled = test[GROUPS].notna().all(axis=1).to_numpy()
results = {
    "train_size": int(len(train)),
    "test_size": int(len(test)),
    "per_level": classification_report(
        truth, predicted, labels=[0, 1, 2, 3], target_names=LEVELS,
        output_dict=True, zero_division=0),
    "confusion_matrix": confusion_matrix(truth, predicted, labels=[0, 1, 2, 3]).tolist(),
    "auc_harmful_vs_none": float(roc_auc_score(truth > 0, score)),
    "auc_severe_vs_rest": float(roc_auc_score(truth == 3, score)),
    "share_severe_in_top_ranked": float((truth[top] == 3).mean()),
    "fairness": {"all_identity_labelled": error_rates(truth[labelled], predicted[labelled])},
}
for group in GROUPS:
    mask = (test[group] >= 0.5).to_numpy()
    results["fairness"][group] = error_rates(truth[mask], predicted[mask])

folder = Path(__file__).resolve().parent / "models"
folder.mkdir(exist_ok=True)
joblib.dump(model, folder / "severity_model.joblib", compress=3)
(folder / "severity_results.json").write_text(json.dumps(results, indent=2))

print("\nLevel      precision  recall  comments")
for level in LEVELS:
    r = results["per_level"][level]
    print(f"{level:<10}{r['precision']:>9.3f}{r['recall']:>8.3f}{int(r['support']):>10,}")
for key in ("auc_harmful_vs_none", "auc_severe_vs_rest", "share_severe_in_top_ranked"):
    print(f"{key}: {results[key]:.3f}")
print("\nGroup: comments, false alarm rate, miss rate")
for group, r in results["fairness"].items():
    print(f"{group}: {r['comments']:,}, {r['false_alarm_rate']}, {r['miss_rate']}")
print(f"\nSaved to {folder.name}/")