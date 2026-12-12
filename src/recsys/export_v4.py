"""Export the selected V4 standard-protocol SASRec and measure numeric parity."""
import argparse,json,time
from pathlib import Path
import numpy as np,torch,onnxruntime as ort
from torch import nn
from recsys.model_v4 import SASRec
class Wrapper(nn.Module):
 def __init__(self,m):super().__init__();self.m=m
 def forward(self,history):return self.m.logits(history)
def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--standard',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4);torch.backends.mha.set_fastpath_enabled(False);z=np.load(a.data/'events.npz');m=SASRec(len(z['first_seen']));m.load_state_dict(torch.load(a.standard/'sasrec.pt',weights_only=True));m.eval();h=torch.from_numpy(z['history'][1000:1032,-20:].astype('int64'));w=Wrapper(m).eval();path=a.standard/'sasrec.onnx';torch.onnx.export(w,h,str(path),opset_version=17,input_names=['history'],output_names=['logits'],dynamic_axes={'history':{0:'batch'},'logits':{0:'batch'}},dynamo=False);opt=ort.SessionOptions();opt.intra_op_num_threads=2;s=ort.InferenceSession(str(path),sess_options=opt,providers=['CPUExecutionProvider']);ref=w(h).detach().numpy();actual=s.run(None,{'history':h.numpy()})[0];diff=float(np.max(np.abs(ref-actual)));assert diff<1e-4;times=[]
 for _ in range(100):t=time.perf_counter();s.run(None,{'history':h.numpy()});times.append((time.perf_counter()-t)*1000)
 out={'scope':'raw logits batch32 CPU model inference; not HTTP or ranking latency','max_abs_error':diff,'batch':32,'p50_ms':float(np.percentile(times,50)),'p99_ms':float(np.percentile(times,99)),'bytes':path.stat().st_size};a.out.write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
