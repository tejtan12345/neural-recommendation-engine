import argparse,json,os
from pathlib import Path
os.environ.setdefault('MLFLOW_ALLOW_FILE_STORE','true');os.environ.setdefault('MLFLOW_DISABLE_AGENT_HINT','1')
import mlflow
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--benchmarks',type=Path,required=True);p.add_argument('--tracking',type=Path,required=True);a=p.parse_args();mlflow.set_tracking_uri(a.tracking.resolve().as_uri());mlflow.set_experiment('neural-recommendation-v4');runs={}
 for rel in ['tiny-overfit.json','matched-budget-diagnostic.json','standard/freeze.json','standard/paired.json','strict/test.json','strict-seq/test.json','onnx.json']:
    f=a.benchmarks/rel;d=json.loads(f.read_text());
    with mlflow.start_run(run_name=rel) as r:
      for k,v in d.get('metrics',{}).items():mlflow.log_metric(k+'.ndcg10',v['all']['ndcg@10'])
      for j,w in enumerate(d.get('windows',[])):
        for k,v in w['metrics'].items():mlflow.log_metric(k+'.ndcg10',v['all']['ndcg@10'],step=j)
      mlflow.log_artifact(str(f));runs[rel]=r.info.run_id
 (a.benchmarks/'mlflow-runs.json').write_text(json.dumps(runs,indent=2));print(runs)
