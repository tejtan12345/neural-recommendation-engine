"""Export and benchmark the selected causal Transformer using the V1 systems harness."""
import argparse,json
from pathlib import Path
import torch
from recsys.train import Features
from recsys.train_v2 import load
from recsys.systems import export,bench_index

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4);torch.backends.mha.set_fastpath_enabled(False);f=Features(a.data);m=load(a.model);r={'model':'V2 causal Transformer + semantic hard-negative training','onnx':export(f,m,a.out),'faiss':bench_index(f,m,a.out)};(a.out/'systems.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
if __name__=='__main__':main()
