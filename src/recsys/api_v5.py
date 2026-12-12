"""Local MovieLens recommendations for arbitrary supplied movie-ID histories."""
import os
from pathlib import Path
from functools import lru_cache
import numpy as np,onnxruntime as ort
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
app=FastAPI(title='V5 SASRec Movie Recommendations',version='5.0')
class Request(BaseModel):
    history:list[int]=Field(default_factory=list,max_length=100)
    k:int=Field(default=10,ge=1,le=50)
class Engine:
    def __init__(self,model,catalog):
        d=np.load(catalog,allow_pickle=False);self.seen=d['seen'].astype(bool);self.pop=d['pop'].astype('float32');self.titles=d['titles'];opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1;self.session=ort.InferenceSession(str(model),sess_options=opt,providers=['CPUExecutionProvider'])
    def recommend(self,history,k):
        valid=[x for x in history if 0<x<len(self.seen) and self.seen[x]];ignored=[x for x in history if x not in valid];
        if valid:
            h=np.zeros((1,20),np.int64);v=valid[-20:];h[0,-len(v):]=v;score=self.session.run(None,{'history':h})[0][0];mode='sasrec'
        else:score=self.pop.copy();mode='popularity'
        score[~self.seen]=-np.inf;score[0]=-np.inf;score[np.asarray(valid,dtype=int)]=-np.inf;ids=np.argsort(-score,kind='stable')[:k];return {'mode':mode,'ignored_ids':ignored,'recommendations':[{'movie_id':int(i),'title':str(self.titles[i]),'score':float(score[i])} for i in ids if np.isfinite(score[i])]}
@lru_cache(maxsize=1)
def resources():return Engine(Path(os.environ['REC_MODEL']),Path(os.environ['REC_CATALOG']))
@app.get('/health')
def health():return {'status':'ok','catalog_items':int(resources().seen.sum()),'scope':'local MovieLens conventional-model demo, not production chronological deployment'}
@app.post('/recommend')
def recommend(req:Request):return resources().recommend(req.history,req.k)
