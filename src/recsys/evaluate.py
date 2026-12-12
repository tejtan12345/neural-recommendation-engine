"""Full eligible-catalog ranking; no sampled negatives in evaluation."""
from __future__ import annotations
import numpy as np

def top_candidates(scores,indices,d,k=100):
    """Exact filtering for each request; exclude positives already consumed and unavailable items."""
    scores=np.asarray(scores,dtype=np.float32).copy(); first=d['first_seen'];ts=d['timestamps'];users=d['users'];items=d['items']; starts=np.searchsorted(users,users[indices],side='left')
    scores[first[None,:]>=ts[indices,None]]=-np.inf;scores[:,0]=-np.inf
    for j,(a,b) in enumerate(zip(starts,indices)):
        past=items[a:b][ts[a:b]<ts[b]];scores[j,past]=-np.inf
    n=min(k,scores.shape[1]); pos=np.argpartition(-scores,n-1,axis=1)[:,:n]; val=np.take_along_axis(scores,pos,axis=1); order=np.argsort(-val,axis=1,kind='stable');pos=np.take_along_axis(pos,order,axis=1);val=np.take_along_axis(val,order,axis=1)
    pos[(~np.isfinite(val))]=0
    return pos,val

def metrics(pred,target,cold=None):
    pred=np.asarray(pred); target=np.asarray(target);hits=(pred==target[:,None]); rank=np.where(hits.any(axis=1),hits.argmax(axis=1)+1,0)
    def summary(mask):
        r=rank[mask]; n=len(r)
        if n==0:return {'n':0}
        return {'n':n,'recall@10':float(np.mean((r>0)&(r<=10))),'recall@50':float(np.mean((r>0)&(r<=50))),'recall@100':float(np.mean((r>0)&(r<=100))),'ndcg@10':float(np.mean(np.where((r>0)&(r<=10),1/np.log2(np.maximum(r,1)+1),0))),'mrr@10':float(np.mean(np.where((r>0)&(r<=10),1/np.maximum(r,1),0))),'coverage@10':int(len(np.unique(pred[mask,:10][pred[mask,:10]!=0])))}
    out={'all':summary(np.ones(len(rank),bool))}
    if cold is not None:out.update({'warm_items':summary(~cold),'cold_items':summary(cold)})
    return out

def retrieve(d,idx,score,batch=128,k=100):
    ids=[];vals=[]
    for j in range(0,len(idx),batch):
        rows=idx[j:j+batch];a,b=top_candidates(score(rows),rows,d,k);ids.append(a);vals.append(b)
    return np.concatenate(ids),np.concatenate(vals)
