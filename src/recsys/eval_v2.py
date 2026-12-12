"""Matched V2 retrieval and reranker controls; validation selects before fresh test."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import csr_matrix
from xgboost import XGBRanker
from recsys.train import Features
from recsys.train_v2 import load
from recsys.ranking import candidates,features,rrf,load_model,normalize,rolling
from recsys.evaluate import metrics,retrieve

def ranker_fit(X,ids,y,depth,trees):
    valid=y.any(1);X=X[valid];ids=ids[valid];y=y[valid];mask=ids!=0;group=np.broadcast_to(np.arange(len(y))[:,None],y.shape)[mask];m=XGBRanker(objective='rank:ndcg',n_estimators=trees,max_depth=depth,learning_rate=.06,n_jobs=4,random_state=2028,tree_method='hist');m.fit(X[mask],y[mask],qid=group,verbose=False);return m,int(valid.sum()),int(mask.sum())
def rank_predict(m,X,ids):
    s=m.predict(X.reshape(-1,X.shape[-1])).reshape(ids.shape);s[ids==0]=-np.inf;return np.take_along_axis(ids,np.argsort(-s,axis=1,kind='stable'),axis=1)
def mat(f,V,rows,Q,C,ids,neural):
    # Use chunks to bound memory for 300-item candidate pools.
    x=np.concatenate([features(f,V,rows[j:j+512],Q[j:j+512],C[j:j+512],ids[j:j+512]) for j in range(0,len(rows),512)])
    return x if neural else x[:,:,[1,2,3,4,5,6,8,9,10]]
def all_metrics(d,rows,lanes):
    target=d['items'][rows];cold=~d['item_seen'][target];out={}
    for name,pred in lanes.items():
        out[name]=metrics(pred,target,cold);tail=d['train_pop'][target]<=5;out[name]['long_tail']=metrics(pred[tail],target[tail])['all'];out[name]['head']=metrics(pred[~tail],target[~tail])['all']
    return out
def score_rank(p,target):
    hit=p==target[:,None];rank=np.where(hit.any(1),hit.argmax(1)+1,0);return np.where((rank>0)&(rank<=10),1/np.log2(np.maximum(rank,1)+1),0)
def ci_pair(pred,base,target,seed=2028):
    delta=score_rank(pred,target)-score_rank(base,target);rng=np.random.default_rng(seed);samples=np.array([delta[rng.integers(0,len(delta),size=len(delta))].mean() for _ in range(2000)]);return {'delta_ndcg10':float(delta.mean()),'paired_bootstrap95':np.quantile(samples,[.025,.975]).tolist(),'trials':len(samples),'unit':'one query per user'}
def knn(f,rows):
    d=f.d;mask=(d['split']==0)&(d['counts']>0);i=d['items'][mask];h=d['history'][mask][:,-1];v=np.ones(len(i),np.float32);n=len(d['item_seen']);mat=csr_matrix((v,(h,i)),shape=(n,n));mat=mat.multiply(1/np.maximum(np.asarray(mat.sum(1)),1)).tocsr()
    def score(r):
        h=d['history'][r];scores=np.zeros((len(r),n),np.float32)
        for j in range(3):scores+=mat[h[:,-1-j]].toarray()*(.6**j)
        scores[scores==0]=-np.inf;return scores
    return retrieve(d,rows,score)[0]
def build(f,m,V,rows,limit,with_neural):
    Q,C,lanes=candidates(f,m,V,rows,limit);lanes['transition_knn']=knn(f,rows)
    if with_neural:ids=rrf(lanes['two_tower'],lanes['content'],lanes['rolling_popularity'],lanes['transition_knn'],limit=limit)
    else:ids=rrf(lanes['content'],lanes['rolling_popularity'],lanes['transition_knn'],limit=limit)
    X=mat(f,V,rows,Q,C,ids,with_neural);y=(ids==f.d['items'][rows,None]).astype(np.float32);return ids,X,y,lanes

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--models',type=Path,required=True);p.add_argument('--v1-data',type=Path,required=True);p.add_argument('--v1-model',type=Path,required=True);p.add_argument('--v1-ranker',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--phase',choices=['val','test'],required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);f=Features(a.data);d=f.d;start=time.perf_counter();names=['pooled','sequential','hard','recent_ft'];train_stat={name:json.loads((a.models/name/'training.json').read_text())['best_val_ndcg'] for name in names};selected=max(names,key=train_stat.get);m=load(a.models/selected);V=f.item_vectors(m)
 if a.phase=='val':
    tuning=[];valrows=d['val'];rankrows=d['ranker'];best={}
    for neural in [False,True]:
      label='neural' if neural else 'no_neural';limit=400 if neural else 300;ti,X,y,_=build(f,m,V,rankrows,limit,neural);vi,Z,_,lanes=build(f,m,V,valrows,limit,neural);winner=-1.
      for depth,trees in [(3,80),(4,100),(5,120)]:
        r,n,pairs=ranker_fit(X,ti,y,depth,trees);pr=rank_predict(r,Z,vi);me=metrics(pr,d['items'][valrows],~d['item_seen'][d['items'][valrows]]);nd=me['all']['ndcg@10'];tuning.append({'name':label,'depth':depth,'trees':trees,'ndcg10':nd,'queries':n,'pairs':pairs});print(label,depth,trees,nd,flush=True)
        if nd>winner:winner=nd;r.save_model(a.out/f'{label}.json');best[label]={'ndcg10':nd,'depth':depth,'trees':trees,'metrics':me,'queries':n,'pairs':pairs,'candidate_limit':limit}
    out={'scope':'validation-only grid selection, no final test scores read','model_validation':train_stat,'selected_neural_variant':selected,'ranker_grid':tuning,'best':best,'selected_final':max(best,key=lambda k:best[k]['ndcg10']),'seconds':time.perf_counter()-start};(a.out/'validation.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2),flush=True);return
 config=json.loads((a.out/'validation.json').read_text());assert config['selected_neural_variant']==selected
 loaded={};
 for n in ['neural','no_neural']:
    r=XGBRanker();r.load_model(a.out/f'{n}.json');loaded[n]=r
 f1=Features(a.v1_data);m1=load_model(a.v1_model);v1=f1.item_vectors(m1);r1=XGBRanker();r1.load_model(a.v1_ranker/'ranker.json');reports={};audits={}
 for win in ['test','test_cold_user']:
    rows=d[win];Q,C,lanes=candidates(f,m,V,rows,300);lanes['transition_knn']=knn(f,rows);preds={'rolling_popularity':lanes['rolling_popularity'],'content':lanes['content'],'transition_knn':lanes['transition_knn']}
    for name in names:
        mm=load(a.models/name);vv=f.item_vectors(mm);preds[name]=retrieve(d,rows,lambda ix:f.user_vectors(mm,ix)@vv.T)[0]
    for name,neural in [('neural',True),('no_neural',False)]:
        ids=rrf(lanes['two_tower'],lanes['content'],lanes['rolling_popularity'],lanes['transition_knn'],limit=400) if neural else rrf(lanes['content'],lanes['rolling_popularity'],lanes['transition_knn'],limit=300);X=mat(f,V,rows,Q,C,ids,neural);preds[name+'_ranker']=rank_predict(loaded[name],X,ids)
    q1,c1,l1=candidates(f1,m1,v1,rows,200);ids=l1['hybrid_rrf'];x1=mat(f1,v1,rows,q1,c1,ids,True);preds['v1_two_tower']=l1['two_tower'];preds['v1_ranker']=rank_predict(r1,x1,ids)
    # Report common V2 cold definition for all models; same queries, candidates and labels.
    res=all_metrics(d,rows,preds);target=d['items'][rows];reports[win]={'metrics':res,'paired_ci_neural_vs_no_neural':ci_pair(preds['neural_ranker'],preds['no_neural_ranker'],target),'paired_ci_final_vs_v1':ci_pair(preds[config['selected_final']+'_ranker'],preds['v1_ranker'],target),'paired_ci_final_vs_rolling_pop':ci_pair(preds[config['selected_final']+'_ranker'],preds['rolling_popularity'],target)}
    print(win,{k:round(v['all']['ndcg@10'],6) for k,v in res.items()},flush=True)
    audits[win]=[{ 'query_position':j,'cold_item':bool(~d['item_seen'][target[j]]),**{name:int(np.flatnonzero(pred[j]==target[j])[0]+1) if (pred[j]==target[j]).any() else 0 for name,pred in preds.items()}} for j in range(len(rows))]
 out={'scope':'fresh V2 user-disjoint-from-V1-test queries; same V2 eligibility for matched V1/V2 comparison; separate cold-user cohort; offline evaluation only','selected_neural_variant':selected,'selected_final':config['selected_final'],'reports':reports,'seconds':time.perf_counter()-start};(a.out/'test.json').write_text(json.dumps(out,indent=2));import gzip
 with gzip.open(a.out/'query-ranks.json.gz','wt',encoding='utf8') as z:json.dump(audits,z,separators=(',',':'))
if __name__=='__main__':main()
