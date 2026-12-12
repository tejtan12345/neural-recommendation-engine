"""Export both trained towers; benchmark ONNX parity and FAISS HNSW approximation."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import faiss
import onnxruntime as ort
from recsys.train import Features
from recsys.ranking import load_model

class UserTower(nn.Module):
    def __init__(self,m):super().__init__();self.m=m
    def forward(self,uid,hid,htext,mask,count):return self.m.user(uid,hid,htext,mask,count)
class ItemTower(nn.Module):
    def __init__(self,m):super().__init__();self.m=m
    def forward(self,iid,cat,text,price):return self.m.item(iid,cat,text,price)
def session(path):
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    return ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
def run_ort(s,args):return s.run(None,{inp.name:t.detach().numpy() for inp,t in zip(s.get_inputs(),args)})[0]
def percentile(x):return {f'p{q}_ms':float(np.percentile(x,q)) for q in (50,95,99)}
def export(f,m,out):
    out.mkdir(parents=True,exist_ok=True);args=f.user_args(f.d['val'][:32]);items=f.item_args(np.arange(1,33));res={}
    for name,mod,inputs,names in [('user',UserTower(m),args,['uid','hid','htext','mask','count']),('item',ItemTower(m),items,['iid','cat','text','price'])]:
        mod.eval();path=out/f'{name}.onnx';torch.onnx.export(mod,inputs,str(path),input_names=names,output_names=['embedding'],dynamic_axes={**{n:{0:'batch'} for n in names},'embedding':{0:'batch'}},opset_version=17,dynamo=False)
        s=session(path);with_torch=mod(*inputs).detach().numpy();with_onnx=run_ort(s,inputs);diff=float(np.max(np.abs(with_torch-with_onnx)));assert diff<1e-5;lat=[]
        for _ in range(100):t=time.perf_counter();run_ort(s,inputs);lat.append((time.perf_counter()-t)*1000)
        res[name]={'max_abs_error':diff,'batch_size':len(with_onnx),'latency':percentile(lat),'bytes':path.stat().st_size}
    return res

def bench_index(f,m,out):
    faiss.omp_set_num_threads(4);V=np.ascontiguousarray(f.item_vectors(m)[1:],np.float32);Q=np.ascontiguousarray(f.user_vectors(m,f.d['val'][:1000]),np.float32);flat=faiss.IndexFlatIP(V.shape[1]);flat.add(V);hnsw=faiss.IndexHNSWFlat(V.shape[1],32,faiss.METRIC_INNER_PRODUCT);hnsw.hnsw.efConstruction=100;start=time.perf_counter();hnsw.add(V);build=time.perf_counter()-start;_,truth=flat.search(Q,100);res={}
    for name,idx in [('flat',flat),('hnsw32',hnsw),('hnsw64',hnsw),('hnsw128',hnsw)]:
        if name.startswith('hnsw'):hnsw.hnsw.efSearch=int(name[4:]);
        pred=[];ms=[]
        for q in Q:
            t=time.perf_counter();_,i=idx.search(q[None,:],100);ms.append((time.perf_counter()-t)*1000);pred.append(i[0])
        recall=np.mean([len(set(a)&set(b))/100 for a,b in zip(pred,truth)]);res[name]={'ann_recall@100':float(recall),'latency':percentile(ms)}
    faiss.write_index(flat,str(out/'flat.faiss'));faiss.write_index(hnsw,str(out/'hnsw.faiss'));return {'items':len(V),'queries':len(Q),'hnsw_build_seconds':build,'scope':'unfiltered static catalog ANN agreement to exact FAISS; not recommendation relevance','results':res}

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4);f=Features(a.data);m=load_model(a.model);report={'onnx':export(f,m,a.out),'faiss':bench_index(f,m,a.out)};(a.out/'systems.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
