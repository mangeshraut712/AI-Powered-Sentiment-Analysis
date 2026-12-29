# Sentiment and Emotion Analysis

Classifies **binary sentiment** (positive / negative) and **seven emotions** (happiness, sadness, anger, love, surprise, worry, neutral) from text. Naive Bayes and logistic regression sit behind a Flask API; the Next.js UI is the product surface.

**[Live demo](https://mangeshraut712.github.io/AI-Powered-Sentiment-Analysis/)** — GitHub Pages hosts a static export. Flask cannot run on Pages, so the hosted demo uses an on-device lexicon that still shows the product: type text, see emotion + sentiment, inspect dataset charts. Run the API locally for the trained models.

![Project Status](https://img.shields.io/badge/Status-Live-success)
![Pages](https://img.shields.io/badge/Demo-GitHub%20Pages-222)
![Next.js](https://img.shields.io/badge/Next.js-16-black)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Flask](https://img.shields.io/badge/Flask-API-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

Compare a positive and a negative sentence, then inspect which preprocessing choices affect the predictions.

[Quick start](docs/QUICK_START.md) · [Methodology](docs/methodology.md) · [Prediction script](scripts/predict.py) · [All guides](docs/README.md)

## Screenshots

Unframed capture of the [live demo](https://mangeshraut712.github.io/AI-Powered-Sentiment-Analysis/) home page, taken with headless Chromium on 22 October 2026:

<p align="center"><img src="docs/screenshots/live-home.webp" alt="AI-Powered-Sentiment-Analysis live demo home page" width="720" /></p>

Framed captures of the live app (current UI).

<div align="center">

<img src="docs/screenshots/01-home.webp" alt="Hero: Understanding Happiness, with Try Demo and View Analytics" width="720" />

<img src="docs/screenshots/02-insights.webp" alt="Dataset Insights charts for tweet counts, proportions, radar, and sentiment balance" width="720" />

<img src="docs/screenshots/03-demo.webp" alt="Live demo classifying I love this amazing day as Happiness with positive sentiment" width="720" />

<img src="docs/screenshots/04-features.webp" alt="Features grid covering tweets, emotions, TF-IDF, models, and live analysis" width="720" />

</div>

## How to run

### Web UI (GitHub Pages or local static)

```bash
cd web
npm install
npm run dev          # http://localhost:3000
# or production static export:
GITHUB_PAGES=true npm run build   # writes web/out for Pages
```

### Flask API (trained models)

Open a second terminal in the repository root. The requirements and `src/app.py` are outside the `web` directory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader punkt stopwords wordnet
```

A fresh checkout can serve `/health` with both model flags set to `false`. Prepare the models you need before starting Flask.

- **Binary sentiment** — Prepare labeled files as described in the [CLI instructions](#cli), then run `python cli.py train --train-dir ./train`.
- **Emotion** — Follow the [dataset guide](data/README.md), place `tweet_emotions.csv` in `data/raw/`, and run `python scripts/run_analysis.py` from the repository root.

For a custom emotion dataset, run `python scripts/run_analysis.py --data-path sample.csv --output-dir run`. The loader preserves literal text such as `NA` and `00123` in both `content` and `cleaned_text`. Labels and metadata use normal CSV inference. The report shows the rows retained after label filtering. In `run/data/processed/processed_tweets.csv`, lengths use cleaned text while punctuation and capitalization use the original text. The report lists the model and metrics directories for that run.

To predict with the custom run above, use the model and vectorizer from the same training directory. Only load pickle files you trust.

```bash
python cli.py emotion --models-dir run/results/models --text "A wonderful afternoon"
python scripts/predict.py --models-dir run/results/models --demo
```

Omit `--demo` for interactive input. The CLI reports the number of classes in the fitted model. These options apply only to the command you run.

Choose an output directory where none of the generated files would overwrite the input CSV. Training stages the processed CSV, three model files and two metrics files before replacing the previous outputs. Allow space for the new files and a backup, and run one writer per output directory. If a replacement fails, training attempts to restore the previous files. If recovery also fails, the error identifies the retained backup directory. An abrupt process termination or power loss can still interrupt the sequence of replacements.

New emotion exports include a shared training-run ID. Copy the classifier and vectorizer together. Mixing runs can assign words to the wrong features, even when the vocabulary sizes match. Prediction tools reject mismatched IDs and feature counts. For two older files without IDs, only the feature counts can be checked.

`EmotionClassifier.cross_validate` raises the underlying error if a fold
cannot train or score. For example, a label with just one sample can leave
logistic regression with only one class in a training split. Check label
counts and split membership before interpreting the mean accuracy.

In Python, `EmotionClassifier.load_model` rejects unfitted estimators without replacing the current classifier. Refitting a loaded classifier clears its previous pairing on success. Run the analysis pipeline to export a new matched model and vectorizer together.

Restart Flask after training. Check `binary_loaded` and `emotion_loaded` at `/health` before relying on inference.
If binary sentiment is unavailable or prediction fails, `/api/analyze`
returns `"Error"` with zero sentiment confidence. An available emotion
prediction still appears in the same response.

```bash
python src/app.py
# http://localhost:5001  —  POST /api/analyze  GET /api/stats  GET /health
```

`POST /api/analyze` accepts a JSON object with a string `text` field. Text is
limited to 10,000 characters, and the complete JSON request body is limited to
128 KiB.

With the API running, `npm run dev` in `web/` calls `http://localhost:5001` automatically. To point a build at a hosted API:

```bash
NEXT_PUBLIC_API_URL=https://your-api.example.com npm run dev
```

### CLI

In the Python API, `BinaryClassifier.train` checks the combined counts from
the existing model and the new reviews. If either class is missing or no words
remain after filtering, it raises `ValueError` before changing the classifier
or saving the model. You can correct the input and retry. Once the
model has both classes, a batch of only positive or only negative reviews
extends the existing counts.

A fresh checkout has no trained binary model. Put plain-text reviews in
`./train`, including both ratings above 3 (positive) and ratings 3 or below
(negative). The rating is the second dash-separated field in the filename,
for example `review-5-good.txt` or `review-1-bad.txt`. Training and evaluation skip empty or
whitespace-only files with a warning. They contribute neither class counts
nor scores. Nonblank reviews with unfamiliar words still count. Install the Python
dependencies above, then train and classify from the repository root:

```bash
python cli.py train --train-dir ./train
python cli.py classify --text "This product is a complete failure."
# After generating the emotion artifacts above:
python cli.py emotion --text "I am feeling wonderful today!"
python cli.py stats --top-n 15
python demo.py
```

Keep the positive and negative files in `data/pickles` together. New saves
record a shared identifier and the class in each file. If the pair is mixed
or reversed, restore both files from the same save or retrain. Older pairs
without identifiers still load, but their origin cannot be checked.

Run `python cli.py evaluate --test-dir ./test` on separate labeled reviews
using the same filename format. If you trained a named model, pass the same
`--model-name` before `evaluate`. A missing model, missing test directory
or zero evaluated reviews produces exit status 1 without a metrics report.

For a named model, use `python cli.py --model-name NAME stats`. If that model
is missing, `stats` exits with status 1 and prints a training command instead of
reporting zero counts.

The `classify` and `emotion` commands exit with status 1 and report
`No text provided` for empty or whitespace-only input. This also applies to
files passed to `classify --file`.

Emotion detection needs artifacts from `python scripts/run_analysis.py` (`results/models/`).

New binary models store the training settings for bigrams, stop words and minimum
word length in both count files. Loading restores these settings. Older models
use the settings supplied at load time. Retrain older models with custom options
before using them with Flask. Training and prediction both treat curly and
straight apostrophes in contractions alike.

Training writes both binary model files to temporary storage before replacing
the saved counts. If the second replacement fails, training attempts to restore
the first file and exits with status 1. If restoration also fails, the error
identifies the retained backup and its destination. Stop using the mismatched
model files and restore that backup to the indicated path before retrying.
Run one training process at a time.

---

## Comparing emotion models

The default emotion cleaner treats straight and curly apostrophes inside
contractions alike. Count and TF-IDF features keep negations such as
`not`, `never` and `cant` (cleaned from “can’t”) when they meet the vocabulary
thresholds. Retrain to update a saved vocabulary. A distinct feature does
not guarantee a different prediction.

Use at least two emotions after label consolidation, at least two rows per emotion, and enough rows for the 20% holdout to include each class. TF-IDF needs at least one term that survives cleaning and stop word removal in two or more training documents. Stratification can still round rare classes down to zero. Check the per-emotion counts and holdout coverage before interpreting accuracy. The summary also counts rows with at least one term in the fitted vocabulary. Rows without matching terms still contribute to the scores.

The summary counts holdout rows whose cleaned text also appears in training,
regardless of label. When only some rows overlap, it also reports accuracy
on the remaining rows for each model. Matching uses exact cleaned strings,
so different strings can still have identical feature vectors. Full scores
and exported metrics include every holdout row.

The training report compares holdout accuracy and identifies ties. It shows both models’ predictions for the same sample of up to five held-out rows. The CLI and Flask still use logistic regression for emotion prediction regardless of the comparison result.

Pass the results of `compare_models` directly to the chart. Both panels use each fitted classifier’s evaluation scores. You can also pass a dictionary mapping model names to numeric score dictionaries. Missing scores appear as `N/A` in both panels. A measured zero remains zero.

```python
from src.models import compare_models
from src.visualization import plot_model_comparison

results = compare_models(X_train, X_test, y_train, y_test)
plot_model_comparison(results, save_path="comparison.png")
```

## What it is

A unified NLP stack from a DSCI-521 project: movie-review-style **binary Naive Bayes** plus tweet **7-class logistic regression** (TF-IDF), with a Next.js 16 / Tailwind / Recharts UI.

| Surface | Role |
| --- | --- |
| [GitHub Pages demo](https://mangeshraut712.github.io/AI-Powered-Sentiment-Analysis/) | Static UI + on-device demo analyzer |
| `src/app.py` | Flask inference + dataset stats |
| `cli.py` | Train / evaluate / classify / emotion |

```mermaid
flowchart LR
    User["User"] --> UI["Web UI"]
    UI -->|Pages: lexicon demo| Demo["On-device analyzer"]
    UI -->|Local: HTTP/JSON| API["Flask :5001"]
    API --> Binary["Naive Bayes sentiment"]
    API --> Emotion["LogReg emotion"]
```

## Project structure

```
├── cli.py                  # Unified CLI
├── demo.py                 # Quick verification
├── src/
│   ├── app.py              # Flask API
│   ├── models/             # Binary + emotion classifiers
│   └── preprocessing.py
├── web/                    # Next.js UI (static export for Pages)
├── docs/screenshots/       # Product screenshots for README / portfolio
├── data/                   # Datasets
└── scripts/                # Training / analysis
```

## License

MIT — see [LICENSE](LICENSE).

## Temporary page counts

From 6 December 2026 at 16:30 UTC until 5 January 2027 at 16:30 UTC, the GitHub Pages site counts visible page loads. It sends only a fixed site code to Supabase, without cookies, referrer, page URL or app content. The database keeps daily totals. Hosting providers may process standard network metadata. Do Not Track and Global Privacy Control opt out.

## Official end-to-end regression

See [Tester Army flow inventory](docs/TESTER_ARMY.md) for six real browser/API/CLI/ML journeys, isolated setup and concrete limits. Run `npm --prefix web run test:tester-army`. Tests use temporary synthetic emotion models and preserve existing data. The original emotion vectorizer is currently absent; successful synthetic tests do not restore the original model.

[Repository guide](REPOSITORY_GUIDE.md) · [Contributing](CONTRIBUTING.md) · [Agent instructions](AGENTS.md)
