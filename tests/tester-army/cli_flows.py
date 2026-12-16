import json
import contextlib
import io
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
ROOT=Path(__file__).resolve().parents[2]
with tempfile.TemporaryDirectory(prefix='sentiment-cli-') as temp:
    workspace=Path(temp)
    train=workspace/'train'; train.mkdir()
    for rating,text in [(5,'amazing wonderful happy love'),(1,'terrible worst sad hate')]:
        for i in range(4): (train/f'review-{rating}-{i}.txt').write_text(text)
    def run(*args):
        result=subprocess.run([sys.executable,str(ROOT/'cli.py'),*args],cwd=workspace,capture_output=True,text=True,timeout=75)
        if result.returncode: raise RuntimeError(result.stderr[-1200:])
        return result.stdout
    run('train','--train-dir',str(train))
    trained=all((workspace/'data/pickles'/f'{name}_enhanced.pkl').exists() for name in ['positive','negative'])
    evaluated='Accuracy:  100.00%' in run('evaluate','--test-dir',str(train))
    classified='Sentiment:  POSITIVE' in run('classify','--text','amazing wonderful happy love')
    file=workspace/'review.txt'; file.write_text('terrible worst sad hate')
    file_ok='Sentiment:  NEGATIVE' in run('classify','--file',str(file))
    stats='Positive Documents: 4' in run('stats','--top-n','3')
    modeldir=workspace/'results/models'; modeldir.mkdir(parents=True)
    texts=['happy wonderful joy','sad depressed sorrow','furious angry rage','love adore care','wow surprise amazing','fear worry anxious','normal average ordinary']
    labels=['happiness','sadness','anger','love','surprise','worry','neutral']
    vec=TfidfVectorizer(); model=LogisticRegression(max_iter=300).fit(vec.fit_transform(texts),labels)
    for name,obj in [('tfidf_vectorizer.pkl',vec),('logistic_regression_model.pkl',model)]:
        with (modeldir/name).open('wb') as file: pickle.dump(obj,file)
    emotion='Emotion:    HAPPINESS' in run('emotion','--text','happy wonderful joy')
    sys.path.insert(0, str(ROOT))
    with contextlib.redirect_stdout(io.StringIO()):
        os.chdir(ROOT)
        from src.app import app
        client = app.test_client()
        health = client.get('/health').get_json()
        original = client.post('/api/analyze', json={'text': 'I love this amazing day!'}).get_json()
    print(json.dumps({'trained':trained,'evaluated':evaluated,'classified':classified,'file':file_ok,'stats':stats,'emotion':emotion,'original_emotion_available':health['emotion_loaded'], 'original_emotion_expected':all((ROOT / 'results/models' / name).is_file() for name in ('tfidf_vectorizer.pkl','logistic_regression_model.pkl')), 'original_binary_ready':health['binary_loaded'], 'original_binary_expected':(ROOT/'data/pickles/positive_enhanced.pkl').exists() and (ROOT/'data/pickles/negative_enhanced.pkl').exists(), 'original_emotion_fallback':original['emotion'] == 'System Not Ready', 'invalid_cli': subprocess.run([sys.executable,str(ROOT/'cli.py'),'train','--train-dir',str(workspace/'absent')], cwd=workspace, capture_output=True,timeout=75).returncode == 1}))
