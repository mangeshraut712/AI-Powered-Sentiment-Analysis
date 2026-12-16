import json
from pathlib import Path
import subprocess
import sys
import tempfile
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
with tempfile.TemporaryDirectory(prefix='emotion-pipeline-') as temp:
    workspace=Path(temp)
    examples={'happiness':'happy wonderful joy smile', 'sadness':'sad depressed sorrow lonely', 'anger':'angry furious rage annoyed', 'love':'love adore care lovely', 'surprise':'wow surprise astonished unbelievable', 'worry':'worried anxious nervous fear', 'neutral':'normal ordinary average routine'}
    rows=[{'tweet_id':i*20+j, 'sentiment':label, 'content':words+' today moment '+str(j)} for i,(label,words) in enumerate(examples.items()) for j in range(20)]
    dataset=workspace/'fixture.csv'; pd.DataFrame(rows).to_csv(dataset,index=False)
    result=subprocess.run([sys.executable,str(ROOT/'scripts/run_analysis.py'),'--data-path',str(dataset),'--output-dir',str(workspace)],capture_output=True,text=True,timeout=120)
    if result.returncode:
        print(result.stderr[-2000:],file=sys.stderr); sys.exit(result.returncode)
    metrics=pd.read_csv(workspace/'results/metrics/model_comparison.csv',index_col=0)
    prediction=subprocess.run([sys.executable,str(ROOT/'cli.py'),'emotion','--text','happy wonderful joy'],cwd=workspace,capture_output=True,text=True,timeout=75)
    print(json.dumps({'models':len(list(workspace.glob('results/models/*.pkl'))),'rows':len(pd.read_csv(workspace/'data/processed/processed_tweets.csv')),'metrics_valid':bool(((metrics>=0)&(metrics<=1)).all().all()),'prediction':prediction.returncode==0 and 'Emotion:    HAPPINESS' in prediction.stdout}))
