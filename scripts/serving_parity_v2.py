"""Validate V2 ONNX/FAISS HTTP replay against the offline selected ranker."""
import argparse,json
from pathlib import Path
import numpy as np,torch,requests
from xgboost import XGBRanker
from recsys.train import Features
from recsys.train_v2 import load
from recsys.eval_v2 import build,rank_predict

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--rankers',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--url',default='http://127.0.0.1:8017');a=p.parse_args();torch.set_num_threads(4);f=Features(a.data);m=load(a.model);V=f.item_vectors(m);rows=np.asarray(requests.get(a.url+'/sample',timeout=30).json()['event_indices'][:32]);ids,X,_,_=build(f,m,V,rows,400,True);r=XGBRanker();r.load_model(a.rankers/'neural.json');pred=rank_predict(r,X,ids)[:,:10];actual=[]
 for row in rows:
    resp=requests.post(a.url+'/recommend',json={'event_index':int(row),'k':10},timeout=30);resp.raise_for_status();actual.append([x['item_id'] for x in resp.json()['recommendations']])
 actual=np.asarray(actual);out={'scope':'32 V2 validation replay queries, offline PyTorch/exact candidate ranker vs real HTTP ONNX/FAISS ranker','n':len(rows),'exact_order_matches':int(np.all(actual==pred,axis=1).sum()),'mean_top10_overlap':float(np.mean([len(set(x)&set(y))/10 for x,y in zip(actual,pred)]))};a.output.write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
