"""Causal rolling item statistics, candidate fusion, and XGBoost learning-to-rank."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from xgboost import XGBRanker
from recsys.train import Features
from recsys.model import TwoTower
from recsys.evaluate import retrieve,metrics
DAY=86400000

def load_model(folder):
    ck=torch.load(folder/'model.pt',map_location='cpu',weights_only=True);m=TwoTower(**ck['config']);m.load_state_dict(ck['state']);return m.eval()
def normalize(a):return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)
def rolling(d,rows,ids=None):
    """Counts in the preceding 90/365 days, strictly timestamp < query. If ids absent, return ranked popularity."""
    t=d['timestamps'];it=d['items'];order=np.argsort(t,kind='stable');times=t[order];items=it[order];n=len(d['first_seen']);c90=np.zeros(n,np.int32);c365=np.zeros(n,np.int32);end=lo90=lo365=0
    out=np.empty((len(rows),100),np.int32) if ids is None else np.zeros((*ids.shape,2),np.float32)
    starts=np.searchsorted(d['users'],d['users'][rows]);
    for j in np.argsort(t[rows],kind='stable'):
        row=rows[j];now=t[row];new=np.searchsorted(times,now,side='left');x90=np.searchsorted(times,now-90*DAY,side='left');x365=np.searchsorted(times,now-365*DAY,side='left');np.add.at(c90,items[end:new],1);np.add.at(c365,items[end:new],1);np.add.at(c90,items[lo90:x90],-1);np.add.at(c365,items[lo365:x365],-1);end,lo90,lo365=new,x90,x365
        if ids is None:
            s=c90.astype(np.float32)+.2*c365; s+=(d['train_pop']*.00001);s[d['first_seen']>=now]=-np.inf;s[0]=-np.inf;past=it[starts[j]:row][t[starts[j]:row]<now];s[past]=-np.inf;top=np.argpartition(-s,99)[:100];top=top[np.argsort(-s[top],kind='stable')];out[j]=np.where(np.isfinite(s[top]),top,0)
        else:out[j,:,0]=np.log1p(c90[ids[j]]);out[j,:,1]=np.log1p(c365[ids[j]])
    return out

def rrf(*lanes,k=60,limit=100):
    result=np.zeros((len(lanes[0]),limit),np.int32)
    for j in range(len(result)):
        scores={}
        for lane in lanes:
            for r,i in enumerate(lane[j],1):
                if i:scores[int(i)]=scores.get(int(i),0)+1/(k+r)
        rank=sorted(scores,key=lambda x:(-scores[x],x))[:limit];result[j,:len(rank)]=rank
    return result

def candidates(f,model,V,rows,limit=100):
    d=f.d;Q=f.user_vectors(model,rows);h=d['history'][rows];C=normalize(f.text[h].sum(1));neural,_=retrieve(d,rows,lambda q:f.user_vectors(model,q)@V.T);content,_=retrieve(d,rows,lambda q:normalize(f.text[d['history'][q]].sum(1))@f.text.T);pop=rolling(d,rows);hybrid=rrf(neural,content,pop,limit=limit)
    return Q,C,{'two_tower':neural,'content':content,'rolling_popularity':pop,'hybrid_rrf':hybrid}

def features(f,V,rows,Q,C,ids):
    d=f.d;h=d['history'][rows];cat=f.cat;price=f.raw_price;mask=h!=0;hc=cat[h];hp=price[h];finite=mask&np.isfinite(hp);mean=np.where(finite,hp,0).sum(1)/np.maximum(finite.sum(1),1);p=price[ids];delta=np.where(np.isfinite(p)&(finite.sum(1)[:,None]>0),np.log1p(np.maximum(p,0))-np.log1p(mean[:,None]),0)
    affinity=((cat[ids][:,:,None]==hc[:,None,:])&mask[:,None,:]).sum(2)/np.maximum(mask.sum(1)[:,None],1)
    maxsim=np.einsum('bkd,bhd->bkh',V[ids],V[h[:,-3:]]);maxsim=np.where(h[:,-3:][:,None,:]!=0,maxsim,-1).max(2)
    pop=rolling(d,rows,ids);age=np.clip((d['timestamps'][rows,None]-d['first_seen'][ids])/DAY,0,100000);rank=np.broadcast_to(np.arange(1,ids.shape[1]+1),(len(rows),ids.shape[1]));dot=np.einsum('bd,bkd->bk',Q,V[ids]);content=np.einsum('bd,bkd->bk',C,f.text[ids]);return np.stack([dot,content,pop[:,:,0],pop[:,:,1],np.log1p(d['train_pop'][ids]),affinity,delta,maxsim,np.log1p(age),1/rank,d['item_seen'][ids].astype(float)],axis=2).astype(np.float32)

def evaluate_all(f,model,V,win,ranker=None,limit=100):
    d=f.d;rows=d[win];Q,C,lanes=candidates(f,model,V,rows,limit);X=features(f,V,rows,Q,C,lanes['hybrid_rrf']);target=d['items'][rows];cold=~d['item_seen'][target];y=(lanes['hybrid_rrf']==target[:,None]).astype(np.float32);res={name:metrics(ids,target,cold) for name,ids in lanes.items()}
    if ranker is not None:
        scores=ranker.predict(X.reshape(-1,X.shape[-1])).reshape(len(rows),-1);scores[lanes['hybrid_rrf']==0]=-np.inf;pr=np.take_along_axis(lanes['hybrid_rrf'],np.argsort(-scores,axis=1,kind='stable'),axis=1);res['xgboost_rerank']=metrics(pr,target,cold)
    return res,X,y,lanes

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--window',choices=['val','test'],default='val');p.add_argument('--candidates',type=int,choices=[100,200],default=100);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);f=Features(a.data);m=load_model(a.model);V=f.item_vectors(m);start=time.perf_counter();out={}
    if a.window=='val':
        _,X,y,lanes=evaluate_all(f,m,V,'ranker',limit=a.candidates);valid=y.any(1);X=X[valid];y=y[valid];group=np.repeat(np.arange(len(y)),y.shape[1]);r=XGBRanker(objective='rank:ndcg',n_estimators=100,max_depth=4,learning_rate=.06,n_jobs=4,random_state=2027,tree_method='hist');r.fit(X.reshape(-1,X.shape[-1]),y.reshape(-1),qid=group,verbose=False);r.save_model(a.out/'ranker.json');out['ranker_training_queries_with_retrieved_positive']=int(valid.sum());out['ranker_pairs']=int(y.size)
    else:r=XGBRanker();r.load_model(a.out/'ranker.json')
    res,_,_,_=evaluate_all(f,m,V,a.window,r,a.candidates);out['metrics']=res;out['seconds']=time.perf_counter()-start;out['window']=a.window;out['candidate_limit']=a.candidates;out['scope']='same full eligible catalog; RRF over neural, content and strictly causal rolling popularity top 100; ranker trained only on chronological ranker window queries where retrieved positive exists';(a.out/f'{a.window}.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:(v['all']['ndcg@10'],v['all']['recall@100'],v['cold_items']['ndcg@10']) for k,v in res.items()},indent=2),flush=True)
if __name__=='__main__':main()
