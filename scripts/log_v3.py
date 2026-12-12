import argparse,json,os
from pathlib import Path
os.environ.setdefault('MLFLOW_ALLOW_FILE_STORE','true');os.environ.setdefault('MLFLOW_DISABLE_AGENT_HINT','1')
import mlflow
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--benchmarks',type=Path,required=True);p.add_argument('--tracking',type=Path,required=True);a=p.parse_args();mlflow.set_tracking_uri(a.tracking.resolve().as_uri());mlflow.set_experiment('neural-recommendation-v3');runs={}
 for d in sorted(a.benchmarks.glob('*-results')):
    for fname in ['validation.json','test.json','seq-test.json','adaptive-test.json']:
        path=d/fname
        if not path.exists():continue
        with mlflow.start_run(run_name=d.name+'-'+fname) as r:
            for j,w in enumerate(json.loads(path.read_text()).get('windows',[])):
                for k,v in w['metrics'].items():mlflow.log_metric(f'{k}.ndcg10',v['all']['ndcg@10'],step=j);mlflow.log_metric(f'{k}.recall100',v['all']['recall@100'],step=j)
            mlflow.log_artifact(str(path));runs[d.name+'/'+fname]=r.info.run_id
 (a.benchmarks/'mlflow-runs.json').write_text(json.dumps(runs,indent=2));print(runs)
