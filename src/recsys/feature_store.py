"""Causal feature store for replay. Indexes past event times, never target/label data."""
import numpy as np
from recsys.ranking import DAY,rolling

class TemporalIndex:
    def __init__(self,d,rows):
        event_order=np.lexsort((d['timestamps'],d['items'])); sorted_items=d['items'][event_order]; times=d['timestamps'][event_order];self.times=np.split(times,np.searchsorted(sorted_items,np.arange(1,len(d['first_seen']))));pop=rolling(d,rows);self.pop={int(row):p for row,p in zip(rows,pop)}
    def counts(self,ids,now):
        out=np.zeros((len(ids),2),np.float32)
        for j,item in enumerate(ids):
            t=self.times[item];end=np.searchsorted(t,now,side='left');out[j,0]=np.log1p(end-np.searchsorted(t,now-90*DAY,side='left'));out[j,1]=np.log1p(end-np.searchsorted(t,now-365*DAY,side='left'))
        return out

def features_cached(f,V,rows,Q,C,ids,index):
    d=f.d;h=d['history'][rows];cat=f.cat;price=f.raw_price;mask=h!=0;hc=cat[h];hp=price[h];finite=mask&np.isfinite(hp);mean=np.where(finite,hp,0).sum(1)/np.maximum(finite.sum(1),1);p=price[ids];delta=np.where(np.isfinite(p)&(finite.sum(1)[:,None]>0),np.log1p(np.maximum(p,0))-np.log1p(mean[:,None]),0)
    affinity=((cat[ids][:,:,None]==hc[:,None,:])&mask[:,None,:]).sum(2)/np.maximum(mask.sum(1)[:,None],1)
    maxsim=np.einsum('bkd,bhd->bkh',V[ids],V[h[:,-3:]]);maxsim=np.where(h[:,-3:][:,None,:]!=0,maxsim,-1).max(2)
    pop=np.stack([index.counts(row,d['timestamps'][r]) for row,r in zip(ids,rows)]);age=np.clip((d['timestamps'][rows,None]-d['first_seen'][ids])/DAY,0,100000);rank=np.broadcast_to(np.arange(1,ids.shape[1]+1),(len(rows),ids.shape[1]));dot=np.einsum('bd,bkd->bk',Q,V[ids]);content=np.einsum('bd,bkd->bk',C,f.text[ids]);return np.stack([dot,content,pop[:,:,0],pop[:,:,1],np.log1p(d['train_pop'][ids]),affinity,delta,maxsim,np.log1p(age),1/rank,d['item_seen'][ids].astype(float)],axis=2).astype(np.float32)
