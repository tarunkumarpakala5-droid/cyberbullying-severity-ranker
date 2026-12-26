"""Cyberbullying Severity Ranker - dashboard entry point.

Usage: streamlit run app.py   (run `python train.py` first)
"""
from types import SimpleNamespace

import joblib
import streamlit as st

import insights
import review_page
import ui
import views

st.set_page_config(page_title="Cyberbullying Severity Ranker", page_icon="\U0001F6E1\uFE0F",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown(ui.css(), unsafe_allow_html=True)

# Session defaults. They are assigned on every run so that values (including text typed into
# inputs) survive when you move between pages.
DEFAULTS = {
    "history": [], "single_text": "", "single_result": None,
    "bulk_text": "", "bulk_result": None, "bulk_sort": views.SORT_OPTIONS[0],
}
for _key, _value in DEFAULTS.items():
    st.session_state[_key] = st.session_state.get(_key, _value)


@st.cache_resource
def load_model(modified_time):
    """Reloads automatically when model.joblib changes (the argument is the cache key)."""
    return joblib.load(insights.MODEL_PATH)


@st.cache_resource
def load_explainer(_model, modified_time):
    return insights.prepare_explainer(_model)


if not insights.MODEL_PATH.exists():
    st.error("No trained model found. Run `python train.py` in the project folder, then reload this page.")
    st.stop()

model_time = insights.MODEL_PATH.stat().st_mtime
try:
    model = load_model(model_time)
except Exception as error:  # damaged file, incompatible scikit-learn version, ...
    st.error(f"The saved model could not be loaded ({error}). Run `python train.py` again, then reload this page.")
    st.stop()

if list(model.classes_) != [0, 1]:
    st.error("This saved model is from an older version of the project. "
             "Run `python train.py` again, then reload this page.")
    st.stop()

ctx = SimpleNamespace(model=model, explainer=load_explainer(model, model_time),
                      metrics=insights.read_metrics(), report=insights.read_report(), pages={})


def dashboard_page():
    views.dashboard(ctx)


def single_page():
    views.single_message(ctx)


def bulk_page():
    views.bulk_ranking(ctx)


def performance_page():
    views.model_performance(ctx)


def about_page():
    views.about(ctx)


ctx.pages.update({
    "dashboard": st.Page(dashboard_page, title="Dashboard", icon=":material/dashboard:", default=True),
    "single": st.Page(single_page, title="Single Message Analysis", icon=":material/search:"),
    "bulk": st.Page(bulk_page, title="Bulk Message Ranking", icon=":material/sort:"),
    "review": st.Page(review_page.render, title="Severity Review", icon=":material/flag:",
                      url_path="severity_review"),
    "performance": st.Page(performance_page, title="Model Performance", icon=":material/analytics:"),
    "about": st.Page(about_page, title="About Project", icon=":material/info:"),
})
navigation = st.navigation(list(ctx.pages.values()))
navigation.run()

# Drawn after the page has run so that the session count is up to date.
with st.sidebar:
    session_total = insights.summarize_history(st.session_state["history"])["total"]
    st.markdown(ui.compact(
        ui.brand()
        + ui.status_box([("Model", "Loaded"), ("Analysed this session", f"{session_total:,}")])
        + '<p class="csr-muted">Estimates only, not proof of bullying. Human review is required.</p>'),
        unsafe_allow_html=True)