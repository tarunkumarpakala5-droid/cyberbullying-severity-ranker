"""Dashboard pages. Each function draws one page; shared objects arrive through `ctx`.

ctx.model, ctx.explainer, ctx.metrics, ctx.report and ctx.pages are set up in app.py.
"""
import streamlit as st

import insights
import ui
from nlp_utils import BAND_TEXT, LEVELS, clean_text, model_label, risk_level, risk_scores

DATASET_ID = "cike-dev/cyberbullying_dataset"
DATASET_URL = "https://huggingface.co/datasets/cike-dev/cyberbullying_dataset"
SORT_OPTIONS = ("Highest risk first", "Lowest risk first", "Original order")
EXAMPLES = {
    "Friendly": "Great job on the presentation today, you did really well!",
    "Neutral": "The meeting has been moved to 3 pm tomorrow.",
    "Insulting": "You are so stupid, nobody likes you.",
    "Sarcastic": "Wow, you're a real genius. Thanks for ruining everything.",
}
RESPONSIBLE_USE = (
    "<b>Responsible use.</b> Scores are automated estimates, not proof of bullying. The model cannot see "
    "context, intent, sarcasm or conversation history. A person must review a message before any action is "
    "taken, and a result must never be the only basis for judging or punishing anyone.")
BANDS_EXPLAINED = (
    "Low, Medium and High are <b>probability-based risk bands</b> applied to the model's bully probability "
    f"(Low {BAND_TEXT[0]}, Medium {BAND_TEXT[1]}, High {BAND_TEXT[2]}). They are not severity classes the "
    "model was trained on: it learned only two labels, normal and bully.")
GUIDANCE = {
    0: "Few of this message's words resemble patterns the model links to harmful language.",
    1: "The signals are mixed, so the model is unsure. A person should read this message in context.",
    2: "The wording closely resembles patterns the model links to harmful language in its training data. "
       "That is a reason for human review, not a finding that bullying occurred.",
}


def md(markup):
    st.markdown(ui.compact(markup), unsafe_allow_html=True)


def _empty_card(title, text):
    return ui.card(f'<div class="csr-label">{ui.esc(title)}</div><p>{ui.esc(text)}</p>')


def _num(value, fmt):
    """Format a number from metrics.json, or 'n/a' if it is missing or not a number."""
    try:
        return format(float(value), fmt)
    except (TypeError, ValueError):
        return "n/a"


# ------------------------------------------------------------------------------------ Dashboard
def _clear_session():
    st.session_state["history"] = []
    st.session_state["single_result"] = None
    st.session_state["bulk_result"] = None


def _distribution_card(summary):
    counts, total = summary["counts"], summary["total"]
    title = "<h4>Risk distribution (this session)</h4>"
    if not total:
        return ui.card(title + ui.donut(counts)
                       + "<p>No messages have been analysed in this session yet. Run a single analysis or a "
                         "bulk ranking and the Low, Medium and High distribution will appear here.</p>")
    bars = "".join(ui.bar_row(LEVELS[i][0] + " risk", 100 * counts[i] / total, f"{counts[i]:,}", ui.BAND_COLORS[i], stacked=True)
                   for i in range(3))
    footer = (f'<p class="csr-muted">Average risk score {summary["mean"]:.1f} across {total:,} messages. '
              "Session data stays in memory and is lost when you refresh the page.</p>")
    return ui.card(title + f'<div class="csr-split">{ui.donut(counts)}<div>{bars}</div></div>' + footer)


def dashboard(ctx):
    md(ui.page_header(
        "Cyberbullying Severity Ranker",
        "Estimate how closely a message resembles harmful language in a research dataset, and rank messages "
        "by estimated risk. It uses a free, open-source model and calls no external AI service."))

    history = st.session_state["history"]
    summary = insights.summarize_history(history)
    low, medium, high = summary["counts"]
    total = summary["total"]
    metrics = ctx.metrics or {}

    purpose = ui.card(
        "<h4>What this system does</h4>"
        "<p>It reads a message, estimates the probability that it resembles text labelled <b>bully</b> in a public "
        "research dataset, and turns that probability into a <b>0-100 estimated risk score</b> with a "
        "<b>Low / Medium / High</b> risk band.</p>"
        "<p>Use it to triage and rank many messages quickly so that a person can review the most concerning ones "
        "first. It supports human review and never replaces it.</p>")
    status = [("Model", "Loaded"), ("Dataset", DATASET_ID)]
    accuracy = (metrics.get("test") or {}).get("accuracy")
    if accuracy is not None:
        status.append(("Test accuracy", _num(accuracy, ".1%")))
    if metrics.get("created"):
        status.append(("Trained", metrics["created"]))
    status.append(("Processing", "On the app server, no external APIs"))
    caption = ('<p class="csr-muted">Test accuracy is measured on the dataset\'s held-out test split.</p>'
               if accuracy is not None else "")
    snapshot = ui.card("<h4>System status</h4>" + ui.status_box(status) + caption)
    md(ui.grid([purpose, snapshot], "two"))

    def share(count):
        return f"{count / total:.0%} of session" if total else "none yet"

    md(ui.grid([
        ui.kpi("Messages analysed", f"{total:,}", "this session"),
        ui.kpi("Low risk", f"{low:,}", share(low), ui.BAND_COLORS[0]),
        ui.kpi("Medium risk", f"{medium:,}", share(medium), ui.BAND_COLORS[1]),
        ui.kpi("High risk", f"{high:,}", share(high), ui.BAND_COLORS[2]),
    ]))

    left, right = st.columns([3, 2], gap="large")
    with left:
        md(_distribution_card(summary))
    with right:
        with st.container(border=True):
            md('<div class="csr-label">Quick access</div><p class="csr-muted" style="margin:0 0 .8rem">'
               "Jump straight to a task.</p>")
            if st.button("Analyze a message", type="primary", key="go_single", icon=":material/search:"):
                st.switch_page(ctx.pages["single"])
            if st.button("Rank multiple messages", key="go_bulk", icon=":material/sort:"):
                st.switch_page(ctx.pages["bulk"])

    if history:
        rows = [[h["time"], h["source"], LEVELS[h["band"]][0] + " risk", f"{h['score']:.1f}"]
                for h in reversed(history[-5:])]
        md(ui.card("<h4>Recent activity</h4>" + ui.table(["Time", "Source", "Risk band", "Score"], rows, numeric=(3,))
                   + '<p class="csr-muted">Activity shows scores and bands only.</p>'))
        clear_col, _ = st.columns([1, 3])
        clear_col.button("Clear session data", key="clear_session", on_click=_clear_session)

    md(ui.note(RESPONSIBLE_USE))
    md(ui.note(BANDS_EXPLAINED))


# ------------------------------------------------------------------------------ Single message
def _load_example(text):
    st.session_state["single_text"] = text


def _analyze_single(ctx):
    text = st.session_state.get("single_text", "")
    if not clean_text(text):
        st.info("No analyzable words found. Enter an English message with at least one real word.")
        return
    score = float(risk_scores(ctx.model, [text])[0])
    known = insights.known_word_counts(ctx.model, [text])
    insights.record_history(st.session_state["history"], "Single", [score])
    st.session_state["single_result"] = {
        "text": text.strip(), "clean": clean_text(text), "score": score,
        "level": risk_level(score), "label": model_label(score),
        "known": int(known[0]) if known is not None else None,
        "explain": insights.explain_prediction(ctx.model, ctx.explainer, text),
    }


def _result_card(result):
    level, bully = result["level"], round(result["score"], 1)
    normal = round(100 - bully, 1)
    text = result["text"]
    snippet = text if len(text) <= 160 else text[:157] + "..."
    return ui.card(
        '<div class="csr-label">Estimated risk score</div>'
        f'<div class="csr-quote">&ldquo;{ui.esc(snippet)}&rdquo;</div>'
        + ui.gauge(result["score"])
        + f'<div class="csr-center">{ui.band_pill(level)}&nbsp; {ui.pill("Model label: " + result["label"], ui.BLUE)}</div>'
        + ui.bar_row("Normal probability", normal, f"{normal:.1f}%", ui.BLUE)
        + ui.bar_row("Bully probability", bully, f"{bully:.1f}%", ui.BAND_COLORS[level])
        + '<p class="csr-muted">Model estimates, not certainties. Risk score = 100 &times; the model\'s estimated '
          "probability of the bully class.</p>")


def _explanation(result):
    level, score = result["level"], result["score"]
    name = LEVELS[level][0]
    story = (f'The model estimates a <b>{score:.1f}%</b> probability that this message resembles the dataset\'s '
             f'&ldquo;bully&rdquo; class. That places it in the <b>{name}</b> risk band ({BAND_TEXT[level]}) and '
             f'gives the model label <b>{result["label"]}</b>. {GUIDANCE[level]}')
    md(ui.card("<h4>Why the model gave this result</h4>" + f"<p>{story}</p>"
               + f'<p class="csr-muted">{BANDS_EXPLAINED}</p>'))
    if result["known"] == 0:
        md(ui.note("<b>No known words.</b> None of this message's words appear in the model's vocabulary, so the "
                   "score is only the model's baseline and says little about the message.", "warn"))
    detail = result["explain"]
    if detail:
        scale = max([abs(v) for _, v in detail["up"] + detail["down"]] or [1.0])

        def rows(items, color):
            html_rows = "".join(ui.bar_row(term, 100 * abs(v) / scale, None, color) for term, v in items)
            return html_rows or '<p class="csr-muted">No word-level signals in this direction.</p>'

        md(ui.grid([
            ui.card("<h4>Words pushing the score up</h4>" + rows(detail["up"], ui.BAND_COLORS[2])),
            ui.card("<h4>Words pulling the score down</h4>" + rows(detail["down"], ui.BLUE)),
        ], "two"))
        extra = " The model also uses character patterns, so words are only part of the score." if detail["has_chars"] else ""
        st.caption("Bars show each word's relative influence on this score (model weight x TF-IDF value)." + extra
                   + " These are statistical patterns from the training data, not evidence of intent.")
    with st.expander("Preprocessed text"):
        st.caption("The cleaned text the model actually scored: lowercase, with URLs, @mentions, emoji, numbers "
                   "and punctuation removed.")
        st.code(result["clean"], language=None)
    md(ui.note(RESPONSIBLE_USE))


def single_message(ctx):
    md(ui.page_header("Single Message Analysis",
                      "Paste one message to get its estimated risk score, risk band and the model's probabilities."))
    left, right = st.columns([5, 4], gap="large")
    with left:
        with st.container(border=True):
            md('<div class="csr-label">Example messages</div>')
            for col, (name, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
                col.button(name, key="example_" + name, on_click=_load_example, args=(example,))
            md('<div class="csr-label" style="margin-top:.9rem">Message</div>')
            st.text_area("Message to analyze", key="single_text", height=170,
                         placeholder="Type or paste an English message here", label_visibility="collapsed")
            analyze = st.button("Analyze Message", type="primary", key="analyze_single", icon=":material/search:")
        if analyze:
            _analyze_single(ctx)

    result = st.session_state.get("single_result")
    with right:
        md(_result_card(result) if result else _empty_card(
            "Estimated risk score", "Analyze a message to see its risk gauge, risk band and probabilities here."))
    if result:
        _explanation(result)


# ---------------------------------------------------------------------------- Bulk ranking
def _clear_bulk():
    st.session_state["bulk_text"] = ""
    st.session_state["bulk_result"] = None


def _run_bulk(ctx):
    lines = [ln.strip() for ln in st.session_state.get("bulk_text", "").splitlines() if ln.strip()]
    if not lines:
        st.info("No messages entered. Paste at least one message, one per line.")
        return
    usable = [ln for ln in lines if clean_text(ln)]
    if not usable:
        st.info("None of the lines contain analyzable words. Enter English messages with at least one real word each.")
        return
    skipped = len(lines) - len(usable)
    cut = max(len(usable) - insights.MAX_BULK_MESSAGES, 0)
    usable = usable[:insights.MAX_BULK_MESSAGES]
    scores = risk_scores(ctx.model, usable)
    known = insights.known_word_counts(ctx.model, usable)
    st.session_state["bulk_result"] = {
        "df": insights.build_results(usable, scores), "skipped": skipped, "cut": cut,
        "no_vocab": int((known == 0).sum()) if known is not None else 0,
    }
    insights.record_history(st.session_state["history"], "Bulk", scores)


def _show_bulk(result):
    df = result["df"]
    counts = df["level"].value_counts()
    md(ui.grid([
        ui.kpi("Messages ranked", f"{len(df):,}"),
        ui.kpi("High risk", f"{int(counts.get(2, 0)):,}", color=ui.BAND_COLORS[2]),
        ui.kpi("Medium risk", f"{int(counts.get(1, 0)):,}", color=ui.BAND_COLORS[1]),
        ui.kpi("Low risk", f"{int(counts.get(0, 0)):,}", color=ui.BAND_COLORS[0]),
        ui.kpi("Highest score", f"{df['score'].max():.1f}"),
    ], "five"))
    if result["skipped"]:
        st.caption(f"{result['skipped']} line(s) had no analyzable words and were skipped.")
    if result["cut"]:
        st.warning(f"Only the first {insights.MAX_BULK_MESSAGES:,} messages were ranked; {result['cut']:,} more were left out.")
    if result["no_vocab"]:
        st.caption(f"{result['no_vocab']} message(s) contained no words the model knows, so their scores reflect "
                   "the model's baseline only.")

    st.radio("Sort order", SORT_OPTIONS, key="bulk_sort", horizontal=True)
    shown = insights.apply_sort(df, st.session_state["bulk_sort"])
    st.dataframe(
        insights.display_frame(shown), hide_index=True,
        column_config={
            "Rank": st.column_config.NumberColumn("Rank", help="1 = highest estimated risk", format="%d"),
            "Message": st.column_config.TextColumn("Message", width="large"),
            "Risk score": st.column_config.ProgressColumn("Risk score (0-100)", min_value=0, max_value=100, format="%.1f"),
            "Risk band": st.column_config.TextColumn("Risk band"),
            "Model label": st.column_config.TextColumn("Model label"),
        })
    download_col, _ = st.columns([1, 2])
    download_col.download_button("Download results (CSV)", data=insights.to_csv_bytes(shown),
                                 file_name="risk_ranking.csv", mime="text/csv", key="download_csv",
                                 icon=":material/download:")
    st.caption("Estimates only, not proof of bullying. Rank 1 = highest estimated risk. Risk score = 100 x the "
               "model's estimated probability of the bully class.")


def bulk_ranking(ctx):
    md(ui.page_header("Bulk Message Ranking",
                      "Paste several messages, one per line. They are scored with the same model and ranked from "
                      "highest to lowest estimated risk."))
    with st.container(border=True):
        md('<div class="csr-label">Messages (one per line)</div>')
        st.text_area("Messages", key="bulk_text", height=220, placeholder="Paste messages here, one per line",
                     label_visibility="collapsed")
        rank_col, clear_col = st.columns([3, 1])
        run = rank_col.button("Rank Messages", type="primary", key="rank_bulk", icon=":material/sort:")
        clear_col.button("Clear", key="clear_bulk", on_click=_clear_bulk)
    if run:
        _run_bulk(ctx)
    result = st.session_state.get("bulk_result")
    if result:
        _show_bulk(result)
    else:
        md(_empty_card("Ranking results", "Add messages and press Rank Messages to see them ranked by estimated risk."))


# ------------------------------------------------------------------------- Model performance
def _performance(ctx, metrics, test):
    rows = {r["Class"]: r for r in test["table"]}
    macro = rows["macro avg"]
    md(ui.grid([
        ui.kpi("Test accuracy", _num(test["accuracy"], ".1%"), "share of test messages labelled correctly"),
        ui.kpi("Precision", _num(macro["Precision"], ".1%"), "macro average of both classes"),
        ui.kpi("Recall", _num(macro["Recall"], ".1%"), "macro average of both classes"),
        ui.kpi("F1-score", _num(macro["F1-score"], ".1%"), "macro average of both classes"),
    ]))

    per_class = ""
    for name in ("normal", "bully"):
        r = rows[name]
        per_class += (f'<div class="csr-label" style="margin-top:.9rem">{ui.esc(name)} class &middot; '
                      f'{int(r["Support"]):,} test messages</div>'
                      + ui.bar_row("Precision", 100 * r["Precision"], _num(r["Precision"], ".3f"))
                      + ui.bar_row("Recall", 100 * r["Recall"], _num(r["Recall"], ".3f"))
                      + ui.bar_row("F1-score", 100 * r["F1-score"], _num(r["F1-score"], ".3f")))
    matrix = test["confusion_matrix"]
    md(ui.grid([
        ui.card("<h4>Per-class metrics</h4>" + per_class),
        ui.card("<h4>Confusion matrix</h4>" + ui.confusion_matrix_html(matrix["matrix"], matrix["labels"])
                + '<p class="csr-muted">Rows are the dataset label, columns are the model label. '
                  '&ldquo;bully&rdquo; is the positive class.</p>'),
    ], "two"))

    headers = ["Class", "Precision", "Recall", "F1-score", "Support"]
    body = [[r["Class"], _num(r["Precision"], ".3f"), _num(r["Recall"], ".3f"), _num(r["F1-score"], ".3f"),
             f"{int(r['Support']):,}"] for r in test["table"]]
    md(ui.card("<h4>Classification report (test split)</h4>" + ui.table(headers, body, numeric=(1, 2, 3, 4))
               + f'<p class="csr-muted">Overall accuracy {_num(test["accuracy"], ".3f")}. Macro average treats both '
                 "classes equally; weighted average weights them by their size.</p>"))
    raw = insights.extract_classification_report(ctx.report)
    if raw:
        with st.expander("Raw report from the training log"):
            st.code(raw, language=None)

    # Dataset size and splits
    used = metrics.get("rows") or {}
    raw_rows = insights.parse_raw_rows(ctx.report)
    total = sum(used.values())
    md('<div class="csr-section">Dataset and splits</div>')
    split_cards = []
    for split in ("train", "validation", "test"):
        if split in used:
            hint = f"{used[split] / total:.1%} of rows used" if total else ""
            if split in raw_rows:
                hint += f" &middot; {raw_rows[split]:,} in the dataset"
            split_cards.append(ui.card(f'<div class="csr-kpi__label">{split} split</div>'
                                       f'<div class="csr-kpi__value">{used[split]:,}</div>'
                                       f'<div class="csr-kpi__hint">{hint}</div>'))
    md(ui.grid(split_cards, "three"))
    st.caption(f"Dataset: {metrics.get('dataset', DATASET_ID)}. The official train, validation and test splits are "
               "kept as provided. Rows with no usable words after cleaning are left out.")

    # Training labels and their distribution
    counts = insights.parse_label_counts(ctx.report)
    colors = {"normal": ui.BLUE, "bully": ui.PURPLE}
    if counts:
        blocks = ""
        for split in ("train", "validation", "test"):
            c = counts.get(split)
            if c:
                tot = sum(c.values())
                blocks += f'<div class="csr-label" style="margin-top:.8rem">{split}</div>' + "".join(
                    ui.bar_row(label, 100 * n / tot, f"{n:,} ({n / tot:.0%})", colors.get(label), stacked=True)
                    for label, n in sorted(c.items()))
        text = "Label counts as logged by train.py (models/evaluation_report.txt), before empty rows were removed."
    else:
        blocks = "".join(ui.bar_row(n, 100 * rows[n]["Support"] / sum(rows[k]["Support"] for k in ("normal", "bully")),
                                    f"{int(rows[n]['Support']):,}", colors[n], stacked=True) for n in ("normal", "bully"))
        text = ("Training label counts were not found in models/evaluation_report.txt, so only the test split "
                "(from metrics.json) is shown.")
    md(ui.card("<h4>Training labels and distribution</h4>"
               "<p>Two labels are used: <b>normal</b> and <b>bully</b>. There is no third training label.</p>"
               + blocks + f'<p class="csr-muted">{ui.esc(text)}</p>'))

    # Model architecture
    info = insights.describe_model(ctx.model)
    chosen = metrics.get("selected") or {}
    steps = ["Text input", "Preprocessing", "TF-IDF", "Logistic Regression", "Bully probability", "Risk band"]
    details = []
    if "tfidf" in info:
        details.append(("TF-IDF features", info["tfidf"]))
        details.append(("Feature count", f"{info['n_features']:,}"))
        details.append(("Classifier", f"Logistic Regression (C = {info['C']:g}, class weight = {info['class_weight']})"))
    if chosen:
        details.append(("Chosen on validation", f"{chosen.get('features')}, C = {chosen.get('C')}"))
    md('<div class="csr-section">Model architecture</div>')
    md(ui.card(ui.flow(steps) + ui.status_box(details)))

    candidates = metrics.get("candidates") or []
    if candidates:
        hl = tuple(i for i, c in enumerate(candidates)
                   if c.get("features") == chosen.get("features") and c.get("C") == chosen.get("C"))
        table_rows = [[c.get("features"), c.get("C"), _num(c.get("val_accuracy"), ".4f"), _num(c.get("val_macro_f1"), ".4f")]
                      for c in candidates]
        md(ui.card("<h4>How the model was chosen (validation split)</h4>"
                   + ui.table(["Features", "C", "Validation accuracy", "Validation macro-F1"], table_rows,
                              numeric=(1, 2, 3), highlight=hl)
                   + '<p class="csr-muted">The highlighted row was selected. The test split was scored once, after '
                     "this choice.</p>"))

    # What the risk bands meant on the test split
    reliability = test.get("reliability") or []
    if reliability:
        bars = ""
        for i, r in enumerate(reliability):
            share = r.get("Labelled bully (%)")
            value = f"{share:.1f}% bully" if share is not None else "no messages"
            bars += (ui.bar_row(r["Band"], share or 0, value, ui.BAND_COLORS[min(i, 2)], stacked=True)
                     + f'<p class="csr-muted" style="margin:-.2rem 0 .7rem">{int(r["Messages"]):,} test messages</p>')
        md(ui.card("<h4>What the risk bands meant on the test split</h4>"
                   "<p>Share of test messages in each band that the dataset labels <b>bully</b>.</p>" + bars
                   + f'<p class="csr-muted">{BANDS_EXPLAINED}</p>'))

    mismatches = test.get("label_check_mismatches")
    if mismatches is not None:
        if mismatches == 0:
            md(ui.note("<b>Consistency check passed.</b> The model label derived from the risk score matched the "
                       "model's own prediction on every test message (0 mismatches)."))
        else:
            md(ui.note(f"<b>Consistency check.</b> The model label derived from the risk score differed from the "
                       f"model's own prediction for <b>{int(mismatches):,}</b> test messages.", "warn"))


def model_performance(ctx):
    md(ui.page_header("Model Performance",
                      "How the saved model performed on the dataset's held-out test split, read from the files "
                      "written by train.py."))
    test = (ctx.metrics or {}).get("test")
    if not test:
        md(ui.note("<b>No evaluation results found.</b> Run <code>python train.py</code> to create "
                   "<code>models/metrics.json</code>, then reload this page.", "warn"))
        return
    md(ui.note("<b>Held-out test-set results.</b> These numbers describe the model on the dataset's official test "
               "split, which it did not see during training. They are not a guarantee of real-world performance."))
    try:
        _performance(ctx, ctx.metrics, test)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        st.warning("models/metrics.json does not have the structure written by train.py, so some sections cannot "
                   "be shown. Run `python train.py` again to regenerate it.")


# ------------------------------------------------------------------------------------ About
TECH = (
    ("Python", "Programming language for the whole project."),
    ("Streamlit", "Builds this web dashboard."),
    ("Pandas", "Tables for bulk ranking and CSV export."),
    ("Scikit-learn", "TF-IDF features and the Logistic Regression classifier."),
    ("TF-IDF", "Turns text into weighted word (and character) features."),
    ("Logistic Regression", "Estimates the probability that a message is in the bully class."),
    ("Hugging Face Datasets", "Downloads the training data when train.py runs."),
    ("Joblib", "Saves and loads the trained model."),
)
RESPONSIBLE_AI = (
    "Predictions are estimates, not proof of bullying.",
    "The model cannot fully understand context, intent, sarcasm or conversation history.",
    "The dataset may not represent every language or communication style. This model reads English text only.",
    "Human review is necessary before taking any action.",
    "Do not use a result alone to judge or punish anyone.",
    "The dataset is balanced between bully and normal, so scores overstate how common harmful messages are in everyday conversation.",
)


def about(ctx):
    md(ui.page_header("About Project", "What the Cyberbullying Severity Ranker is, how it works and where its limits are."))
    md(ui.card("<h4>Project overview</h4>"
               "<p>The Cyberbullying Severity Ranker is a decision-support prototype. It estimates how closely a "
               "message resembles language that a public research dataset labels <b>bully</b>, converts the "
               "model's probability into a 0-100 <b>estimated risk score</b>, and places it in a Low, Medium or "
               "High risk band. Many messages can be ranked at once so that people can review the highest-risk "
               "ones first.</p>"
               f'<p class="csr-muted">{BANDS_EXPLAINED}</p>'))

    md('<div class="csr-section">Technology stack</div>')
    md(ui.grid([ui.tech_card(name, text) for name, text in TECH], "three"))

    md('<div class="csr-section">Model workflow</div>')
    md(ui.card(ui.flow(["Text Input", "Text Preprocessing", "TF-IDF Vectorization", "Logistic Regression",
                        "Estimated Bully Probability", "Risk Band", "Result Display"])))

    used = (ctx.metrics or {}).get("rows") or {}
    sizes = ", ".join(f"{name} {n:,}" for name, n in used.items())
    md('<div class="csr-section">Dataset information</div>')
    md(ui.card(
        f'<h4><a href="{DATASET_URL}" target="_blank" rel="noopener noreferrer" style="color:{ui.BLUE}">'
        f"{DATASET_ID}</a></h4>"
        "<p>A Hugging Face dataset that merges five public hate-speech and offensive-language datasets. The model "
        "uses its <code>cleaned_text</code> column as input and its <code>label</code> column as the target, "
        "with the official train, validation and test splits preserved"
        + (f" (rows used: {ui.esc(sizes)})" if sizes else "") + ".</p>"
        "<ul><li><b>Normal</b>: posts labelled as not hateful or offensive in the source datasets.</li>"
        "<li><b>Bully</b>: posts labelled hateful or offensive in the source datasets.</li></ul>"
        '<p class="csr-muted">This marks potentially harmful language in individual posts. It is a proxy and '
        "does not establish that cyberbullying occurred, which also depends on repetition, intent, targeting "
        "and context. Released under CC BY 4.0 according to its dataset card.</p>"))

    md('<div class="csr-section">Responsible AI</div>')
    md(ui.card("<ul>" + "".join(f"<li>{ui.esc(item)}</li>" for item in RESPONSIBLE_AI) + "</ul>"))
