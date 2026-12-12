"""Record actual preexisting benchmark artifacts as MLflow experiment runs."""
import argparse,json,os
from pathlib import Path
os.environ.setdefault('MLFLOW_ALLOW_FILE_STORE','true')
os.environ.setdefault('MLFLOW_DISABLE_AGENT_HINT','1')
import mlflow

def main():
 p=argparse.ArgumentParser();p.add_argument('--benchmarks',type=Path,required=True);p.add_argument('--tracking',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.tracking.mkdir(parents=True,exist_ok=True);mlflow.set_tracking_uri(a.tracking.resolve().as_uri());mlflow.set_experiment('neural-recommendation-video-games');runs={}
 for name in ['two-tower-id-dropout-training','two-tower-no-dropout-training','ranker100-val','ranker200-val','final-test','baselines-test','systems','api-load','api-load-initial']:
    path=a.benchmarks/(name+'.json');data=json.loads(path.read_text())
    with mlflow.start_run(run_name=name) as run:
      mlflow.log_param('dataset','Amazon Reviews 2023 Video Games 5-core');mlflow.log_param('scope',name)
      if 'epochs' in data:
        mlflow.log_param('id_dropout',data['id_dropout']);mlflow.log_param('parameters',data['parameters']);mlflow.log_param('train_examples',data['train_examples']);
        for e in data['epochs']:
          mlflow.log_metric('train_loss',e['loss'],step=e['epoch']);mlflow.log_metric('validation_ndcg10',e['validation']['all']['ndcg@10'],step=e['epoch'])
      for model,v in data.get('metrics',{}).items():
        for k,val in v['all'].items():mlflow.log_metric(f'{model}.{k.replace("@","_")}',val)
      for model,v in data.get('models',{}).items():
        for k,val in v['metrics']['all'].items():mlflow.log_metric(f'{model}.{k.replace("@","_")}',val)
      for k in ['rps','successful','wall_seconds']:
        if k in data:mlflow.log_metric(k,data[k])
      if 'client_ms' in data:
        for k,v in data['client_ms'].items():mlflow.log_metric('client_'+k,v)
      mlflow.log_artifact(str(path));runs[name]=run.info.run_id
 a.output.write_text(json.dumps({'tracking':'local file store; benchmark JSONs logged as artifacts, no raw dataset or user identifiers','runs':runs},indent=2));print(json.dumps(runs,indent=2))
if __name__=='__main__':main()
