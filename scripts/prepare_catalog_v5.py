"""Prepare local serving catalog (no user IDs) from training positives and public titles."""
import argparse,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from recsys.standard_v4 import split
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--zip',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=np.load(a.data/'events.npz');d={k:z[k] for k in z.files};tr,_,_=split(d);n=len(d['first_seen']);pop=np.bincount(d['items'][tr],minlength=n);titles=np.full(n,'',dtype='<U256');
 with zipfile.ZipFile(a.zip) as f:
    with f.open('ml-1m/movies.dat') as g:m=pd.read_csv(g,sep='::',engine='python',names=['item','title','genres'],encoding='latin1')
 for row in m.itertuples():titles[row.item]=row.title
 np.savez_compressed(a.out,seen=pop>0,pop=pop,titles=titles)
