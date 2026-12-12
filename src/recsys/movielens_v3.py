"""Independent MovieLens 1M, positive events, strict global chronology."""
import argparse,zipfile,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from recsys.data import build_history

def prepare(zip_path,out):
    out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        with z.open('ml-1m/ratings.dat') as f:raw=pd.read_csv(f,sep='::',engine='python',names=['user','item','rating','timestamp'])
        with z.open('ml-1m/movies.dat') as f:meta=pd.read_csv(f,sep='::',engine='python',names=['item','title','genres'],encoding='latin1')
    df=raw[raw.rating>=4][['user','item','timestamp']].copy();df.timestamp*=1000;df=df.sort_values(['user','timestamp','item']).reset_index(drop=True);h,c=build_history(df,50);i=df.item.to_numpy();u=df.user.to_numpy();t=df.timestamp.to_numpy();n=int(max(i.max(),meta.item.max()))+1;first=np.full(n,np.iinfo(np.int64).max,np.int64);np.minimum.at(first,i,t);genres=sorted({g for row in meta.genres for g in row.split('|')});content=np.zeros((n,len(genres)),np.float32)
    for row in meta.itertuples():
        for g in row.genres.split('|'):content[row.item,genres.index(g)]=1
    content/=np.maximum(np.linalg.norm(content,axis=1,keepdims=True),1e-8);np.savez_compressed(out/'events.npz',items=i,users=u,timestamps=t,history=h,counts=c,first_seen=first);np.save(out/'content.npy',content);print({'raw':len(raw),'positive':len(df),'users':len(np.unique(u)),'items':len(np.unique(i)),'sha256':hashlib.sha256(zip_path.read_bytes()).hexdigest()})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--zip',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prepare(a.zip,a.out)
