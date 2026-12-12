"""Log V2 training and benchmark results to a local MLflow store."""
import argparse,os,json
from pathlib import Path
os.environ.setdefault('MLFLOW_ALLOW_FILE_STORE','true');os.environ.setdefault('MLFLOW_DISABLE_AGENT_HINT','1')
import mlflow

def main():
 p=argparse.ArgumentParser();p.add_argument('--benchmarks',type=Path,required=True);p.add_argument('--tracking',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();mlflow.set_tracking_uri(a.tracking.resolve().as_uri());mlflow.set_experiment('neural-recommendation-v2');runs={}
 for fname in ['pooled-training.json','sequential-training.json','hard-training.json','recent_ft-training.json','validation.json','final-test.json','systems.json','api-load.json','drift.json']:
    path=a.benchmarks/fname;data=json.loads(path.read_text());
    with mlflow.start_run(run_name=fname.removesuffix('.json')) as run:
      mlflow.log_param('scope','V2 temporal evaluation');
      if 'epochs' in data:
        for ep in data['epochs']:
          mlflow.log_metric('loss',ep['loss'],step=ep['epoch']);mlflow.log_metric('val_ndcg10',ep['validation']['all']['ndcg@10'],step=ep['epoch'])
      for cohort,rep in data.get('reports',{}).items():
        for model,metric in rep['metrics'].items():mlflow.log_metric(f'{cohort}.{model}.ndcg10',metric['all']['ndcg@10']);mlflow.log_metric(f'{cohort}.{model}.recall100',metric['all']['recall@100'])
      for key in ['rps','successful']:
        if key in data:mlflow.log_metric(key,data[key])
      mlflow.log_artifact(str(path));runs[fname]=run.info.run_id
 a.output.write_text(json.dumps({'runs':runs,'scope':'local MLflow experiment store'},indent=2));print(json.dumps(runs,indent=2))
if __name__=='__main__':main()
