"""Shared helpers: labels, risk bands, text preprocessing and risk scoring."""
import re
from html import unescape

# Dataset label -> class id. "bully" is the positive class.
LABEL_TO_ID = {"normal": 0, "bully": 1}
ID_TO_LABEL = {i: name for name, i in LABEL_TO_ID.items()}
BULLY_ID = LABEL_TO_ID["bully"]

# The model label is "bully" when P(bully) > 0.5, i.e. when the risk score is above 50.
LABEL_THRESHOLD = 50

# Display bands for the 0-100 risk score. This is a display convention, not a validated
# severity scale. The middle band straddles the model's 50 cut-off: the model is unsure there.
LOW_CUTOFF = 35   # below this: Low
HIGH_CUTOFF = 65  # this or above: High (in between: Medium)
LEVELS = {
    0: ("Low", 'The model sees little that resembles the harmful ("bully") examples it was trained on.'),
    1: ("Medium", "Mixed signals: the model is unsure about this message."),
    2: ("High", 'The message closely resembles the harmful ("bully") examples the model was trained on.'),
}
BAND_TEXT = {
    0: f"below {LOW_CUTOFF}",
    1: f"{LOW_CUTOFF} to below {HIGH_CUTOFF}",
    2: f"{HIGH_CUTOFF} and above",
}

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_APOSTROPHE = re.compile("[\u2019'`]")
_NOT_LETTER = re.compile(r"[^a-z\s]")
_REPEATS = re.compile(r"(.)\1{2,}")


def clean_text(text):
    """Turn raw text into the same plain form the model was trained on.

    Lowercase; remove HTML entities, URLs, @mentions, emoji, numbers and punctuation; shorten
    stretched letters ("stuuupid" -> "stuupid"); drop 1-letter words. Stop words are kept on
    purpose: words like "you", "they" and "not" carry signal in abusive text.
    """
    text = unescape(str(text)).lower()
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _APOSTROPHE.sub("", text)
    text = _NOT_LETTER.sub(" ", text)
    text = _REPEATS.sub(r"\1\1", text)
    return " ".join(w for w in text.split() if len(w) > 1)


def risk_scores(model, texts):
    """Estimated risk score (0-100) for each raw text.

    score = 100 x the model's estimated probability of the "bully" class, so the model label
    ("bully" when the score is above 50) always agrees with the score.
    """
    probabilities = model.predict_proba([clean_text(t) for t in texts])
    bully_column = list(model.classes_).index(BULLY_ID)
    return 100 * probabilities[:, bully_column]


def risk_level(score):
    """Display band for a risk score: 0 = Low, 1 = Medium, 2 = High."""
    if score < LOW_CUTOFF:
        return 0
    return 1 if score < HIGH_CUTOFF else 2


def model_label(score):
    """The model's label for a risk score: "bully" or "normal"."""
    return "bully" if score > LABEL_THRESHOLD else "normal"
