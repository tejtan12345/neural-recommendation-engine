"""Post-hoc validation-only diagnostic: remove the neural lane and its two features."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from xgboost import XGBRanker
from recsys.train import Features
from recsys.ranking import load_model,candidates,features,rrf
from recsys.evaluate import metrics

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4);f=Features(a.data);model=load_model(a.model);V=f.item_vectors(model);d=f.d
 def get(win):
    rows=d[win];Q,C,lanes=candidates(f,model,V,rows,200);ids=rrf(lanes['content'],lanes['rolling_popularity'],limit=200);X=features(f,V,rows,Q,C,ids)[:,:, [1,2,3,4,5,6,8,9,10]];y=(ids==d['items'][rows,None]).astype(np.float32);return rows,ids,X,y
 _,_,X,y=get('ranker');valid=y.any(1);X=X[valid];y=y[valid];r=XGBRanker(objective='rank:ndcg',n_estimators=100,max_depth=4,learning_rate=.06,n_jobs=4,random_state=2027,tree_method='hist');r.fit(X.reshape(-1,X.shape[-1]),y.reshape(-1),qid=np.repeat(np.arange(len(y)),y.shape[1]),verbose=False);rows,ids,X,y=get('val');s=r.predict(X.reshape(-1,X.shape[-1])).reshape(len(rows),-1);s[ids==0]=-np.inf;pred=np.take_along_axis(ids,np.argsort(-s,axis=1,kind='stable'),axis=1);out={'scope':'post-hoc validation-only diagnostic; not a new test or a model selected for the frozen test','metrics':metrics(pred,d['items'][rows],~d['item_seen'][d['items'][rows]]),'training_queries_with_retrieved_positive':int(valid.sum())};a.output.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
