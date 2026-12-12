"""V2 replay API: causal Transformer ONNX, four candidate lanes, selected ranker."""
import os,time
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import faiss,torch
from scipy.sparse import csr_matrix
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from xgboost import XGBRanker
from threadpoolctl import threadpool_limits
from recsys.train import Features
from recsys.ranking import normalize,rrf
from recsys.evaluate import top_candidates
from recsys.systems import session,run_ort
from recsys.feature_store import TemporalIndex,features_cached

app=FastAPI(title='V2 Sequential Recommendation Replay',version='2.0')
class Query(BaseModel):
    event_index:int=Field(ge=0)
    k:int=Field(default=10,ge=1,le=10)
class Engine:
    def __init__(self,data,model,serving,rankers):
        torch.set_num_threads(2);faiss.omp_set_num_threads(1);self.thread_limits=threadpool_limits(limits=1,user_api='blas');self.f=Features(data);d=self.f.d;self.V=np.load(model/'items.npy');self.neural=faiss.read_index(str(serving/'flat.faiss'));self.content=faiss.IndexFlatIP(384);self.content.add(np.ascontiguousarray(self.f.text[1:]));self.user=session(serving/'user.onnx');self.ranker=XGBRanker();self.ranker.load_model(rankers/'neural.json');self.titles=['']+pd.read_parquet(data/'items.parquet').title.astype(str).tolist();self.allowed=set(d['val'].tolist());self.temporal=TemporalIndex(d,d['val']);mask=(d['split']==0)&(d['counts']>0);i=d['items'][mask];h=d['history'][mask][:,-1];n=len(d['item_seen']);trans=csr_matrix((np.ones(len(i),np.float32),(h,i)),shape=(n,n));self.transition=trans.multiply(1/np.maximum(np.asarray(trans.sum(1)),1)).tocsr()
    def recommend(self,row,k):
        start=time.perf_counter();f=self.f;d=f.d;rows=np.asarray([row]);Q=run_ort(self.user,f.user_args(rows));h=d['history'][rows];C=normalize(f.text[h].sum(1));after_encode=time.perf_counter();ts=d['timestamps'][row];begin=np.searchsorted(d['users'],d['users'][row]);past=d['items'][begin:row][d['timestamps'][begin:row]<ts];fallback=False
        def search(index,vec,V):
            nonlocal fallback
            _,ids=index.search(np.ascontiguousarray(vec),512);ids=ids[0]+1;eligible=ids[(d['first_seen'][ids]<ts)&~np.isin(ids,past)]
            if len(eligible)<100:fallback=True;return top_candidates(vec@V.T,rows,d,100)[0]
            return eligible[:100][None,:]
        neural=search(self.neural,Q,self.V);content=search(self.content,C,f.text);pop=self.temporal.pop[row][None,:];score=np.zeros((1,len(d['item_seen'])),np.float32)
        for j in range(3):score+=self.transition[h[:,-1-j]].toarray()*(.6**j)
        score[score==0]=-np.inf;knn=top_candidates(score,rows,d,100)[0];pool=rrf(neural,content,pop,knn,limit=400);after_retrieve=time.perf_counter();X=features_cached(f,self.V,rows,Q,C,pool,self.temporal);scores=self.ranker.predict(X.reshape(-1,X.shape[-1]));scores[pool[0]==0]=-np.inf;top=np.argsort(-scores,kind='stable')[:k];out=[{'item_id':int(pool[0,i]),'title':self.titles[pool[0,i]],'rank_score':float(scores[i])} for i in top if np.isfinite(scores[i])];end=time.perf_counter();return {'recommendations':out,'as_of_timestamp_ms':int(ts),'exact_fallback':bool(fallback),'timing_ms':{'encode':(after_encode-start)*1000,'retrieve':(after_retrieve-after_encode)*1000,'rerank':(end-after_retrieve)*1000,'total':(end-start)*1000}}
@lru_cache(maxsize=1)
def resources():return Engine(*(Path(os.environ[x]) for x in ('REC_DATA','REC_MODEL','REC_SERVING','REC_RANKER')))
@app.get('/health')
def health():return {'status':'ok','items':len(resources().titles)-1,'scope':'offline V2 validation replay'}
@app.get('/sample')
def sample():return {'event_indices':sorted(resources().allowed)[:200]}
@app.post('/recommend')
def recommend(q:Query):
    s=resources()
    if q.event_index not in s.allowed:raise HTTPException(404,'Only preselected validation replay events are available')
    return s.recommend(q.event_index,q.k)
