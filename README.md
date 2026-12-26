# Cyberbullying Severity Ranker

A free dashboard that estimates a **risk score (0-100)** for potentially harmful language in a message, using TF-IDF + Logistic Regression. It scores single messages, ranks many messages from highest to lowest estimated risk, and shows the model's real evaluation results.

> **Disclaimer:** Predictions are automated estimates, not proof of bullying. The model can be wrong, cannot see context, and must not be used on its own to judge or punish anyone. Human review is required before any action.

## Dashboard pages

| Page | What it does |
|---|---|
| **Dashboard** | Project summary, system status, and the messages analysed **in the current session** with their Low / Medium / High distribution. Quick links to the two analysis pages and a responsible-use notice. |
| **Single Message Analysis** | Paste a message (or load an example) to see the 0-100 risk gauge, risk band, model label, normal and bully probabilities, a plain-language explanation, the words that pushed the score up or down, and the preprocessed text. |
| **Bulk Message Ranking** | Paste messages one per line. They are ranked from highest to lowest estimated risk, can be re-sorted, and exported as CSV. |
| **Model Performance** | Test accuracy, precision, recall, F1-score, classification report, confusion matrix, dataset and split sizes, label distribution, model architecture and how it was selected. All values are read from `models/metrics.json` and `models/evaluation_report.txt`. |
| **About Project** | Overview, technology stack, model workflow, dataset information and responsible-AI limitations. |

## What the score means (and does not mean)

- **Dataset:** [`cike-dev/cyberbullying_dataset`](https://huggingface.co/datasets/cike-dev/cyberbullying_dataset), a Hugging Face dataset that merges five public datasets (tdavidson, OLID, Stormfront, Gab Hate Corpus, HateXplain). Posts labelled hate or offensive became **"bully"**; the rest became **"normal"**. The model is trained on these two labels only.
- **It is a proxy.** The labels mark *potentially harmful language in individual posts* (from Twitter, Gab and a forum). They do **not** establish that cyberbullying happened. Cyberbullying depends on repetition, intent, targeting, relationships and context, and none of those are labelled.
- **Risk score** = 100 x the model's estimated probability of the "bully" class. It means "this message resembles text labelled bully in the dataset", nothing more.
- **Model label** is "bully" when the score is above 50 (the same as probability > 0.5).
- **Low, Medium and High are probability-based risk bands, not independently trained severity classes.** Low = below 35, Medium = 35 to below 65 (the model is unsure), High = 65 and above. They are a display convention applied to the score. The Model Performance page shows how often each band was labelled "bully" on the test split.
- **Scores are not certainties.** The dataset is balanced (half bully, half normal, per its dataset card), so scores overstate how common harmful messages are in everyday conversation.

## Project structure

```
cyberbullying-severity-ranker/
├── app.py             # Entry point: theme, navigation, model loading, session state
├── views.py           # The five dashboard pages
├── ui.py              # Dark navy theme (CSS) and HTML/SVG components: gauge, donut, bars, tables
├── insights.py        # Reads models/ files, explains predictions, session statistics, CSV export
├── nlp_utils.py       # Preprocessing, risk score, risk bands (prediction logic)
├── train.py           # Downloads data, trains, evaluates, saves the model
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml    # Dark navy theme and privacy-friendly Streamlit settings
└── models/            # Created by train.py. The app only reads it and never changes it.
    ├── model.joblib
    ├── metrics.json
    └── evaluation_report.txt
```

## Upgrading from the previous version

You do **not** need to retrain. Your trained model and results stay exactly as they are.

- Extract the ZIP over your current project folder, or extract it elsewhere and copy your existing `models` folder into it. The ZIP contains no `models` folder, so it cannot overwrite your model or results.
- `nlp_utils.py` and `train.py` are identical to the previous version, so predictions are unchanged. `app.py` is replaced; `views.py`, `ui.py`, `insights.py` and `.streamlit/config.toml` are new.
- Run `pip install -r requirements.txt` once. The only change is a higher minimum Streamlit version (1.40); no new packages are needed.

## Run on Windows with VS Code

Requires Python 3.10+ ([python.org](https://www.python.org/downloads/); tick "Add python.exe to PATH" when installing).

In VS Code: **File > Open Folder** and choose `cyberbullying-severity-ranker`, then open a terminal with **Ctrl+\`** (PowerShell). Always start the app from this folder so the theme in `.streamlit/config.toml` is applied.

**If you have already trained the model:**

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

**First-time setup (training included):**

```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
hf auth login
python train.py
streamlit run app.py
```

- `Set-ExecutionPolicy ... -Scope Process` only affects this terminal window. It allows the activation script to run. Command Prompt users can activate with `venv\Scripts\activate.bat` instead.
- `streamlit run app.py` opens the dashboard at <http://localhost:8501>. If Streamlit asks for an email, press Enter to skip.
- In VS Code, choose the interpreter with **Ctrl+Shift+P > Python: Select Interpreter > .\venv\Scripts\python.exe**.

### One-time Hugging Face setup (only needed to run `train.py`)

The dataset is gated. The dashboard itself never contacts Hugging Face.

1. Log in or sign up (free) at <https://huggingface.co/join>.
2. Open <https://huggingface.co/datasets/cike-dev/cyberbullying_dataset> and accept the conditions. The page states that this shares your Hugging Face profile information with the dataset's owner.
3. Create an access token with **Read** permission at <https://huggingface.co/settings/tokens>.
4. Run `hf auth login` and paste the token (pasting is hidden, so nothing appears on screen). If asked about git credentials, answer `n`.

## Using the dashboard

- **Single Message Analysis:** the gauge shows the 0-100 score and the band edges at 35 and 65. "Words pushing the score up / down" is computed exactly from the model's own weights (weight x TF-IDF value) for the words in your message. These are statistical patterns from the training data, not evidence of intent. If none of the words are in the model's vocabulary, the page says so, because the score then only reflects the model's baseline.
- **Bulk Message Ranking:** one message per line (up to 5,000). Blank lines and lines with no analyzable words are skipped and counted. Sort by highest risk first, lowest risk first, or original order. **Rank 1 is always the highest estimated risk.**
- **CSV export:** columns are `rank, message, risk_score_0_100, risk_band, model_label, normal_probability_pct, bully_probability_pct`. The file is UTF-8 with a BOM so Excel on Windows shows every character correctly. Messages that start with `=`, `+`, `-` or `@` get a leading apostrophe so a spreadsheet cannot run them as formulas.
- **Session data:** the Dashboard counts only what you analysed since the page was opened. It stores scores and bands, never message text, and is cleared when you refresh the page or press "Clear session data". Results shown on the analysis pages stay in memory for the session only.
- **No external AI services at prediction time:** scoring runs wherever the app runs. On your computer, messages stay there. On a hosted copy, typed messages are sent to the host's server, so do not enter private or identifying messages. Only `train.py` contacts Hugging Face, to download the dataset.

## Where the Model Performance numbers come from

Nothing is hard-coded. The page reads:

- `models/metrics.json`: test accuracy, per-class and averaged precision / recall / F1, confusion matrix, rows per split, the settings chosen on the validation split, and how often each risk band was labelled "bully" on the test split.
- `models/evaluation_report.txt`: the label counts per split and the raw classification report from the training log.
- `models/model.joblib`: the model architecture (feature type, number of features, regularisation), read from the saved model itself.

If a file is missing, the page says so instead of showing made-up values. These are **held-out test-set results**, not a guarantee of real-world performance. This README contains no performance numbers on purpose.

## Dataset details

- Columns used: `cleaned_text` (input) and `label` (target, "bully" or "normal"). A third column, `__index_level_0__`, is ignored.
- Splits per the dataset card: train 30,240 rows, validation 3,780, test 3,780. The official splits are kept as provided: the model is fitted on train, settings are chosen on validation, and test is used once for the final evaluation. `train.py` prints the actual row and label counts it finds.
- Mapping: `normal` -> 0, `bully` -> 1 (positive class). `train.py` stops with a clear message if it finds any other label value.

## How it works

1. **Preprocessing** (`nlp_utils.clean_text`, applied to `cleaned_text` for training and to your text in the app): lowercase; remove HTML entities, URLs, @mentions, emoji, numbers and punctuation; shorten stretched letters; drop 1-letter words. Stop words are kept on purpose because words like "you", "they" and "not" carry signal in abusive text.
2. **TF-IDF** features, with two variants compared on the validation split: word 1-2-grams, or word 1-2-grams plus character 3-5-grams (more robust to misspellings).
3. **Logistic Regression** with three regularisation strengths (C = 1, 3, 10) compared on the validation split. The best validation macro-F1 is selected. `class_weight="balanced"` is kept as a safeguard.
4. **Evaluation** on the test split: accuracy, precision, recall, F1-score, classification report and confusion matrix.
5. **Risk score and band** (in the dashboard): estimated bully probability x 100, then the Low / Medium / High band.

## Limitations

- English only; short, informal text works best.
- The model reads words, not context, so sarcasm, quoting, reclaimed language and in-group banter can be misjudged.
- The labels come from five source datasets with different definitions, collected from different platforms. Research on such datasets reports annotation bias, including against some dialects.
- Scores come from a simple baseline model, are not calibrated for real-world prevalence, and are not a measure of harm.
- Use the results as a prompt for human review, never as a decision.

## Troubleshooting

| Problem | Fix |
|---|---|
| Page looks light or the colours are wrong | Start the app from the project folder (`cd` into it, then `streamlit run app.py`) so `.streamlit/config.toml` is found. |
| `StreamlitAPIException` about pages, icons or buttons | Your Streamlit is too old. Run `pip install -U streamlit`. |
| `No trained model found` | Run `python train.py`, then reload the page. |
| `saved model is from an older version` | Run `python train.py` again. It replaces the old model. |
| Model Performance says "No evaluation results found" | `models/metrics.json` is missing. Run `python train.py`. |
| Label distribution shows only the test split | `models/evaluation_report.txt` is missing. Run `python train.py` to recreate it. |
| `Could not load the dataset ...` (train.py) | Complete the one-time Hugging Face setup above, then rerun `python train.py`. `hf auth whoami` shows whether you are logged in. |
| `hf` is not recognized | Activate the virtual environment first, or run `python -c "from huggingface_hub import login; login()"`. |
| PowerShell says running scripts is disabled | Run the `Set-ExecutionPolicy -Scope Process ...` line from the commands, or use Command Prompt. |
| `python` is not recognized | Try `py -m venv venv`, or reinstall Python with "Add python.exe to PATH" ticked. |
| Windows Firewall prompt when starting Streamlit | Allow access on private networks. |
| Port already in use | `streamlit run app.py --server.port 8502` |
| Message about symlinks or unauthenticated requests | Harmless. |
| `data/labeled_data.csv` from an earlier version | No longer used. You can delete the `data` folder. |

## Credits and licence

Dataset: `cike-dev/cyberbullying_dataset`, released under CC BY 4.0 according to its dataset card, which asks users to cite the sources it combines:

- Davidson, Warmsley, Macy & Weber (2017). Automated Hate Speech Detection and the Problem of Offensive Language. ICWSM.
- Zampieri et al. (2019). Predicting the Type and Target of Offensive Posts in Social Media (OLID). NAACL.
- de Gibert, Perez, Garcia-Pablos & Cuadros (2018). Hate Speech Dataset from a White Supremacy Forum (Stormfront). ALW2.
- Kennedy et al. (2022). The Gab Hate Corpus. OSF.
- Mathew et al. (2021). HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection. AAAI.

The data contains offensive language.
## Severity levels (Jigsaw Unintended Bias dataset, CC0)

The first matching rule wins. Scores are the share or weighting of human rater judgements.

| Level | Rule |
|---|---|
| Severe | threat >= 0.5 or identity_attack >= 0.5 |
| Moderate | toxicity >= 0.5 |
| Mild | toxicity >= 0.3 |
| None | everything else |

Scripts: `severity.py` (label counts), `train_severity.py` (training and group error rates).
Results: `models/severity_results.json`. The dataset is not included in this repository.

## Limitations of the severity model

- Harmless comments that mention some identity groups are often flagged, for example "I am a gay man."
- Direct threats can be missed. A small keyword rule sends some of them to human review.
- The keyword rules were added after seeing failures and are not part of the model's test results.
- A person must make every decision. Nothing is removed or punished automatically.
