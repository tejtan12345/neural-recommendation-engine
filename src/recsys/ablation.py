"""Run the predeclared ID-dropout ablation on the common frozen test queries."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from recsys.train import Features
from recsys.ranking import load_model
from recsys.evaluate import retrieve,metrics

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--dropout-model',type=Path,required=True);p.add_argument('--no-dropout-model',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4);f=Features(a.data);d=f.d;ix=d['test'];out={}
 for name,path in [('id_dropout_0.15',a.dropout_model),('id_dropout_0',a.no_dropout_model)]:
    m=load_model(path);V=f.item_vectors(m);pred,_=retrieve(d,ix,lambda r:f.user_vectors(m,r)@V.T);out[name]=metrics(pred,d['items'][ix],~d['item_seen'][d['items'][ix]])
 a.output.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
