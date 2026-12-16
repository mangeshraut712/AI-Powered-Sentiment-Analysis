# Official e2e user journeys

The official SDK versions are pinned in `web/package.json`: e2e 0.26.1, @e2e-dev/web 0.17.2, Playwright 1.65.1. Node 24.8+ is required. No agent/model credentials are required; SDK and Next telemetry are disabled.

Set up Python dependencies in `.venv`, install web packages, then run:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
npm ci --prefix web
npx --prefix web playwright install chromium
npm --prefix web run test:tester-army
```

## Implemented and verified flows

| Journey | Concrete outcomes |
| --- | --- |
| API inference and stats | Actual Flask requests; trained binary stats and probability bounds; genuine seven-class Logistic Regression inference; null/list/missing/number/blank text return 400 JSON |
| Browser demo and analytics | All four example buttons populate the input; actual backend analysis displays results; blank input disables Analyze; demo and analytics anchors work; binary charts appear |
| Responsive themes | 375px and 1440px, both light and dark, theme state, document overflow and hero heading containment; screenshots retained |
| API failure/recovery | Aborted transport request shows the labelled on-device demo; removing interception allows real inference to recover |
| Binary/emotion CLI | Actual temporary training and evaluation (four positive/four negative documents), exact positive/negative predictions from text and file, model stats; real temporary emotion inference; missing training directory exits 1; original model availability/fallback inspected separately |
| Emotion pipeline | Actual `scripts/run_analysis.py` on a synthetic 140-row, seven-class CSV, processed row count, three paired model/vectorizer artifacts, metrics bounded 0–1, actual downstream CLI happiness inference |

The managed command allocates isolated ports, waits for Flask health, starts real Next.js, and shuts down both owned children. Python fixtures and model writes are confined to temporary workspaces and removed on exit. Existing binary models are copied into the test workspace when available and used for real local inference. Clean CI checkouts have no tracked pickle artifacts, so they train a small real synthetic binary model. `SENTIMENT_QA_SYNTHETIC_BINARY=1 npm --prefix web run test:tester-army` exercises this CI path locally.

## Original emotion model limitation

In the original local workspace, the `results/models/logistic_regression_model.pkl` and Naive Bayes model exist, but `results/models/tfidf_vectorizer.pkl` is absent. With no complete model pair, Flask reports `emotion_loaded: false` and `System Not Ready`; this is directly tested. Temporary seven-class training verifies implementation behavior, not restoration or quality of the original model. No fixture is installed as a production replacement, and original datasets/models are preserved.

`scripts/predict.py` now loads real saved model artifacts. Its separate regression tests cover the demo and missing files. Notebooks, full original corpus training, model quality, Firefox/WebKit, and remote CI are outside these verified results.

## Fixes

- Flask now rejects malformed JSON shapes and non-string/blank text with actionable 400 responses instead of 500s; model readiness requires actual trained binary vocabulary.
- Browser requests use same-origin `/api` routes via supported Next rewrites; the server-only `API_BACKEND_URL` selects the Flask origin, for the managed test server. The static Pages export retains on-device analysis.
- The theme control has an accessible name; constrained hero width, smaller mobile heading and wrapping emotion controls fix observed mobile clipping hidden by `overflow-hidden`.
- CLI failure paths return nonzero exits.
- The full emotion script imports `Path` before first use, accepts explicit `--data-path`/`--output-dir`, and creates required output directories.
- Logistic Regression relies on the supported lbfgs default multiclass behavior rather than removed `multi_class`; official API: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
- Typed API stats remove three existing lint failures on the changed page.
