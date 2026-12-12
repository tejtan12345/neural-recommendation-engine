"""Popularity, recency, content and implicit ALS baselines."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares
from recsys.evaluate import retrieve,metrics

def norm(a):return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)
def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--window',choices=['val','test'],default='val');a=p.parse_args();d=np.load(a.data/'events.npz');d={k:d[k] for k in d.files};emb=np.load(a.data/'text.npy');train=d['split']==0;nusers=len(d['user_seen']);nitems=len(d['item_seen']);i=d['items'];u=d['users'];t=d['timestamps'];cut=d['cutoffs'][0];counts=d['train_pop'];decayed=np.bincount(i[train],weights=np.exp(-np.log(2)*(cut-t[train])/(365*86400000)),minlength=nitems).astype(np.float32)
 # Train ALS only on positive events before cutoff. All cold item factors zero.
 mat=csr_matrix((np.ones(train.sum(),np.float32),(u[train],i[train])),shape=(nusers,nitems));start=time.perf_counter();als=AlternatingLeastSquares(factors=48,regularization=.1,iterations=12,num_threads=4,random_state=2027);als.fit(mat,show_progress=False);elapsed=time.perf_counter()-start
 V=als.item_factors.astype(np.float32);U=als.user_factors.astype(np.float32);V[~d['item_seen']]=0
 def content(rows):
    h=d['history'][rows];q=norm(emb[h].sum(1));return q@emb.T
 modes={'popularity':lambda rows:np.broadcast_to(counts,(len(rows),nitems)),'time_decay_popularity':lambda rows:np.broadcast_to(decayed,(len(rows),nitems)),'content_minilm_history':content,'implicit_als':lambda rows:U[u[rows]]@V.T}
 result={'scope':'full catalog with per-event availability and all past positive exclusion, one event per warm user, deterministic selection','window':a.window,'als_seconds':elapsed,'models':{}}
 for name,score in modes.items():
    start=time.perf_counter();idx=d[a.window];pred,_=retrieve(d,idx,score);m=metrics(pred,i[idx],~d['item_seen'][i[idx]]);result['models'][name]={'metrics':m,'seconds':time.perf_counter()-start};print(name,m,flush=True)
 a.output.write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
