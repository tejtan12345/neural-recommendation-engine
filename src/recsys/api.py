"""Offline replay API backed by ONNX and FAISS; not a live customer-facing service."""
import os,time
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import faiss
import torch
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from xgboost import XGBRanker
from recsys.train import Features
from recsys.ranking import normalize,rolling,rrf,features
from recsys.evaluate import top_candidates
from recsys.systems import session,run_ort
from recsys.feature_store import TemporalIndex,features_cached
from threadpoolctl import threadpool_limits

app=FastAPI(title='Neural Recommendation Replay Engine',version='1.0')
class Query(BaseModel):
    event_index:int=Field(ge=0)
    k:int=Field(default=10,ge=1,le=10)
class Engine:
    def __init__(self,data,model,serving,ranker):
        torch.set_num_threads(2);faiss.omp_set_num_threads(1);self.thread_limits=threadpool_limits(limits=1,user_api="blas");self.f=Features(data);self.V=np.load(model/'items.npy');self.index=faiss.read_index(str(serving/'flat.faiss'));self.user=session(serving/'user.onnx');self.ranker=XGBRanker();self.ranker.load_model(ranker/'ranker.json');self.titles=['']+pd.read_parquet(data/'items.parquet').title.astype(str).tolist();self.allowed=set(self.f.d['val'].tolist());self.temporal=TemporalIndex(self.f.d,self.f.d['val']);self.content_index=faiss.IndexFlatIP(self.f.text.shape[1]);self.content_index.add(np.ascontiguousarray(self.f.text[1:]))
    def recommend(self,row,k):
        start=time.perf_counter();f=self.f;d=f.d;rows=np.asarray([row]);Q=run_ort(self.user,f.user_args(rows));h=d['history'][rows];C=normalize(f.text[h].sum(1));after_encode=time.perf_counter();_,ids=self.index.search(np.ascontiguousarray(Q),512);ids=ids[0]+1;first=d['first_seen'];ts=d['timestamps'][row];beg=np.searchsorted(d['users'],d['users'][row]);past=d['items'][beg:row][d['timestamps'][beg:row]<ts];cand=ids[(first[ids]<ts)&~np.isin(ids,past)];fallback=len(cand)<100
        neural=top_candidates(Q@self.V.T,rows,d,100)[0] if fallback else cand[:100][None,:];_,ci=self.content_index.search(np.ascontiguousarray(C),512);ci=ci[0]+1;ci=ci[(first[ci]<ts)&~np.isin(ci,past)];content=top_candidates(C@f.text.T,rows,d,100)[0] if len(ci)<100 else ci[:100][None,:];pop=self.temporal.pop[row][None,:];hybrid=rrf(neural,content,pop,limit=200);after_retrieve=time.perf_counter();X=features_cached(f,self.V,rows,Q,C,hybrid,self.temporal);s=self.ranker.predict(X.reshape(-1,X.shape[-1]));s[hybrid[0]==0]=-np.inf;top=np.argsort(-s,kind='stable')[:k];items=[{'item_id':int(hybrid[0,i]),'title':self.titles[hybrid[0,i]],'rank_score':float(s[i])} for i in top if np.isfinite(s[i])];end=time.perf_counter();return {'recommendations':items,'as_of_timestamp_ms':int(ts),'exact_fallback':bool(fallback),'timing_ms':{'encode':(after_encode-start)*1000,'retrieve':(after_retrieve-after_encode)*1000,'rerank':(end-after_retrieve)*1000,'total':(end-start)*1000}}
@lru_cache(maxsize=1)
def resources():return Engine(*(Path(os.environ[key]) for key in ('REC_DATA','REC_MODEL','REC_SERVING','REC_RANKER')))
@app.get('/health')
def health():return {'status':'ok','items':len(resources().titles)-1,'scope':'offline replay; no live customer accounts'}
@app.get('/sample')
def sample():return {'event_indices':sorted(resources().allowed)[:200]}
@app.post('/recommend')
def recommend(q:Query):
    engine=resources()
    if q.event_index not in engine.allowed:raise HTTPException(404,'Only preselected validation replay events are available')
    return engine.recommend(q.event_index,q.k)
