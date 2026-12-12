"""Recency fine-tune on latest 120k training targets; use validation to select checkpoint."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from recsys.train import Features
from recsys.train_v2 import load
from recsys.model_v2 import loss
from recsys.evaluate import retrieve,metrics

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--models',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.manual_seed(2029);torch.set_num_threads(4);rng=np.random.default_rng(2029);f=Features(a.data);d=f.d;names=['sequential','hard'];source=max(names,key=lambda x:json.loads((a.models/x/'training.json').read_text())['best_val_ndcg']);m=load(a.models/source);ck=torch.load(a.models/source/'model.pt',map_location='cpu',weights_only=True);idx=np.flatnonzero((d['split']==0)&(d['counts']>0));idx=idx[np.argsort(d['timestamps'][idx],kind='stable')[-120000:]];opt=torch.optim.AdamW(m.parameters(),lr=.0004,weight_decay=1e-4);best=-1.;results=[]
 for epoch in range(2):
    m.train();start=time.perf_counter();order=rng.permutation(idx);losses=[]
    for j in range(0,len(order),512):
        b=order[j:j+512];target=d['items'][b];h=d['history'][b];q=m.user(*f.user_args(b));v=m.item(*f.item_args(target));l=loss(q,v,torch.from_numpy(target),torch.from_numpy(h));opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append(float(l.detach()))
    m.eval();V=f.item_vectors(m);ix=d['val'];pred,_=retrieve(d,ix,lambda r:f.user_vectors(m,r)@V.T);met=metrics(pred,d['items'][ix],~d['item_seen'][d['items'][ix]]);row={'epoch':epoch+1,'loss':float(np.mean(losses)),'seconds':time.perf_counter()-start,'validation':met};results.append(row);print(json.dumps(row),flush=True)
    if met['all']['ndcg@10']>best:best=met['all']['ndcg@10'];torch.save({'config':ck['config'],'state':m.state_dict()},a.out/'model.pt');np.save(a.out/'items.npy',V)
    (a.out/'training.json').write_text(json.dumps({'mode':'recent_ft','source':source,'train_examples':len(idx),'best_val_ndcg':best,'epochs':results,'latest_training_window_only':True,'seed':2029},indent=2))
if __name__=='__main__':main()
