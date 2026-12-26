import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODELS = Path(__file__).resolve().parent / "models"
LEVELS = ["None", "Mild", "Moderate", "Severe"]
REVIEW_AT = 0.25  # also review messages with at least this "severe" probability
DECISIONS = ["Pending", "Confirm severe", "Change to moderate", "Change to mild",
             "Reject (not harmful)"]

# Simple keyword rules added as a safety net. They do not change the model's score.
THREAT = re.compile(r"\b(i|we)\s*(will|['\u2019]ll|am going to|['\u2019]m going to|gonna)\b"
                    r".{0,30}\b(kill|hurt|beat|shoot|stab|attack)\b", re.IGNORECASE)
IDENTITY = re.compile(r"\b(muslims?|christians?|jews?|jewish|hindus?|gay|lesbian|transgender|"
                      r"black|white|woman|women|man|men|disabled)\b", re.IGNORECASE)


@st.cache_resource
def load_model(modified_time):
    return joblib.load(MODELS / "severity_model.joblib")


def score(model, messages):
    probabilities = model.predict_proba(messages)
    rows = pd.DataFrame({
        "message": messages,
        "level": [LEVELS[i] for i in probabilities.argmax(axis=1)],
        "score": (probabilities @ np.arange(4) / 3 * 100).round(1),
        "severe_probability": probabilities[:, 3].round(3),
    })
    rows["needs_review"] = (rows["level"] == "Severe") | (rows["severe_probability"] >= REVIEW_AT)
    threat = rows["message"].map(lambda m: bool(THREAT.search(m)))
    identity = rows["message"].map(lambda m: bool(IDENTITY.search(m)))
    rows["needs_review"] = rows["needs_review"] | threat
    rows["note"] = ""
    rows.loc[identity & rows["needs_review"], "note"] = "Mentions a group: the model may be biased"
    rows.loc[threat, "note"] = "Possible threat (keyword rule)"
    order = rows.assign(threat=threat).sort_values(["threat", "score"], ascending=False).index
    return rows.loc[order].reset_index(drop=True)


def csv_safe(text):
    """Stop a spreadsheet from running a message as a formula."""
    return "'" + text if text.startswith(("=", "+", "-", "@")) else text


def show_results_file():
    path = MODELS / "severity_results.json"
    if not path.exists():
        return
    results = json.loads(path.read_text())
    with st.expander("Test results and fairness check"):
        st.write("Per level, on held-out comments")
        st.dataframe(pd.DataFrame(results["per_level"]).T.loc[["none", "mild", "moderate", "severe"]])
        st.write("Error rates by group mentioned (0.25 means 25%)")
        st.dataframe(pd.DataFrame(results["fairness"]).T)


def render():
    st.title("Severity Review")
    st.warning("Estimates only. The model often flags harmless comments that mention identity "
               "groups, and it misses some harmful ones. A person must decide. "
               "Do not enter private or identifying messages.")
    path = MODELS / "severity_model.joblib"
    if not path.exists():
        st.error("No severity model found. Run train_severity.py first.")
        return
    model = load_model(path.stat().st_mtime)

    text = st.text_area("Messages (one per line)", height=160, max_chars=10000)
    if st.button("Rank by severity", type="primary"):
        messages = [line.strip() for line in text.splitlines() if line.strip()]
        if messages:
            st.session_state["severity_rows"] = score(model, messages)
            st.session_state["severity_batch"] = st.session_state.get("severity_batch", 0) + 1
        else:
            st.info("Type at least one message.")

    rows = st.session_state.get("severity_rows")
    if rows is not None:
        st.subheader("Ranked messages")
        st.dataframe(rows, hide_index=True)

        st.subheader("Human review queue")
        queue = rows[rows["needs_review"]]
        if queue.empty:
            st.write("Nothing in this batch was sent to review. This does not prove it is safe.")
        decisions = {}
        for i, row in queue.iterrows():
            with st.container(border=True):
                st.text(row["message"])
                st.caption(f"Model: {row['level']}, score {row['score']}")
                if row["note"]:
                    st.info(row["note"])
                decisions[i] = st.selectbox("Reviewer decision", DECISIONS,
                                            key=f"decision_{st.session_state['severity_batch']}_{i}")
        if decisions:
            report = queue.assign(decision=pd.Series(decisions))
            report["message"] = report["message"].map(csv_safe)
            st.download_button("Download decisions (CSV)",
                               report.to_csv(index=False).encode("utf-8-sig"),
                               "review_decisions.csv", "text/csv")
    show_results_file()
