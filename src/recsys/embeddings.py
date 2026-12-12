"""Frozen MiniLM title/description embeddings via real ONNX Runtime."""
import argparse,time,json
from pathlib import Path
import numpy as np
import pandas as pd
import onnxruntime as ort
from tokenizers import Tokenizer

def encode(data,model,out,batch=128):
    items=pd.read_parquet(data/'items.parquet');text=(items.title.fillna('')+' '+items.description.fillna('')).tolist(); t=Tokenizer.from_file(str(model/'tokenizer.json'));t.enable_truncation(max_length=40);t.enable_padding(length=40)
    opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.inter_op_num_threads=1;s=ort.InferenceSession(str(model/'model.onnx'),sess_options=opt,providers=['CPUExecutionProvider']);names={v.name for v in s.get_inputs()}; outarr=np.zeros((len(items)+1,384),np.float32);start=time.perf_counter()
    for j in range(0,len(text),batch):
        enc=t.encode_batch(text[j:j+batch]);ids=np.asarray([v.ids for v in enc],np.int64);att=np.asarray([v.attention_mask for v in enc],np.int64);types=np.asarray([v.type_ids for v in enc],np.int64);inputs={'input_ids':ids,'attention_mask':att,'token_type_ids':types};raw=s.run(None,{k:v for k,v in inputs.items() if k in names})[0];vec=(raw*att[:,:,None]).sum(axis=1)/np.maximum(att.sum(axis=1)[:,None],1);vec/=np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1e-9);outarr[j+1:j+1+len(vec)]=vec
        if j%2048==0:print(f'embedded {j+len(vec)}/{len(text)} in {time.perf_counter()-start:.1f}s',flush=True)
    np.save(out,outarr);print(json.dumps({'items':len(items),'seconds':time.perf_counter()-start,'dimension':384}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();encode(a.data,a.model,a.out)
