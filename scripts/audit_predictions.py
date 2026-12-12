"""Audit raw per-query ranks without publishing user identifiers or item IDs."""
import argparse,gzip,json
from pathlib import Path
import numpy as np
import torch
from xgboost import XGBRanker
from recsys.train import Features
from recsys.ranking import candidates,features,load_model
from recsys.evaluate import metrics

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--ranker',type=Path,required=True);p.add_argument('--expected',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4);f=Features(a.data);m=load_model(a.model);V=f.item_vectors(m);d=f.d;rows=d['test'];Q,C,lanes=candidates(f,m,V,rows,200);X=features(f,V,rows,Q,C,lanes['hybrid_rrf']);r=XGBRanker();r.load_model(a.ranker/'ranker.json');scores=r.predict(X.reshape(-1,X.shape[-1])).reshape(len(rows),-1);scores[lanes['hybrid_rrf']==0]=-np.inf;lanes['xgboost_rerank']=np.take_along_axis(lanes['hybrid_rrf'],np.argsort(-scores,axis=1,kind='stable'),axis=1);target=d['items'][rows];cold=~d['item_seen'][target];expected=json.loads(a.expected.read_text())['metrics'];actual={name:metrics(ids,target,cold) for name,ids in lanes.items()};assert actual==expected,'aggregate mismatch against frozen evaluation';rank={name:np.where((ids==target[:,None]).any(1),(ids==target[:,None]).argmax(1)+1,0) for name,ids in lanes.items()};out={'scope':'rank audit ordered by frozen selection; 0 means target missing from retrieved list; no user IDs/item IDs','rows':[{'query_position':j,'cold_target':bool(cold[j]),**{name:int(v[j]) for name,v in rank.items()}} for j in range(len(rows))]};
 with gzip.open(a.output,'wt',encoding='utf8') as f:json.dump(out,f,separators=(',',':'))
 print('Verified',len(rows),'per-query ranks against frozen aggregates')
if __name__=='__main__':main()
