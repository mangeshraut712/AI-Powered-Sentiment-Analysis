"""Managed Flask server using original binary inference and synthetic trained emotions."""
import os
from pathlib import Path
import pickle
import shutil
import sys
import signal
import tempfile
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(0))
with tempfile.TemporaryDirectory(prefix='sentiment-qa-') as temp:
    workspace = Path(temp)
    if (ROOT / 'data/pickles').is_dir() and os.environ.get('SENTIMENT_QA_SYNTHETIC_BINARY') != '1':
        shutil.copytree(ROOT / 'data/pickles', workspace / 'data/pickles')
    else:
        os.chdir(workspace)
        from src.models import BinaryClassifier
        train = workspace / 'train'
        train.mkdir()
        for rating, text in [(5, 'amazing wonderful happy love'), (1, 'terrible worst sad hate')]:
            for i in range(4):
                (train / f'review-{rating}-{i}.txt').write_text(text)
        BinaryClassifier().train(str(train))
    models = workspace / 'results/models'
    models.mkdir(parents=True)
    examples = {'Happiness': 'happy amazing wonderful joy', 'Sadness': 'sad depressed unhappy sorrow', 'Anger': 'angry furious worst rage', 'Love': 'love lovely adore caring', 'Surprise': 'wow surprise unbelievable astonished', 'Worry': 'worried nervous fear anxious', 'Neutral': 'ordinary normal routine average'}
    texts, labels = [], []
    for label, text in examples.items():
        for suffix in ['today', 'tomorrow', 'feeling', 'moment', 'day']:
            texts.append(text + ' ' + suffix)
            labels.append(label)
    vec = TfidfVectorizer()
    model = LogisticRegression(max_iter=300).fit(vec.fit_transform(texts), labels)
    for name, obj in [('tfidf_vectorizer.pkl', vec), ('logistic_regression_model.pkl', model)]:
        with (models / name).open('wb') as file: pickle.dump(obj, file)
    os.chdir(workspace)
    from src.app import app
    app.run(host='127.0.0.1', port=int(sys.argv[1]), debug=False, use_reloader=False)
