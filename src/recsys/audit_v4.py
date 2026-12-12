"""Audit V3 and V4 on same miniature training batch; no heldout targets."""
import json,torch,numpy as np
from pathlib import Path
from recsys.seq_v3 import SessionTower
from recsys.model_v4 import SASRec,full_loss

def run():
 torch.manual_seed(2040);torch.set_num_threads(4);n=129;h=torch.zeros(64,20,dtype=torch.long);h[:,-1]=torch.arange(1,65);t=torch.arange(65,129);seen=torch.ones(n,dtype=torch.bool);seen[0]=False;txt=torch.randn(n,18);txt[0]=0;out={}
 for kind in ['v3','v4']:
    m=SessionTower(n,18,20) if kind=='v3' else SASRec(n,20,32,0.);opt=torch.optim.AdamW(m.parameters(),lr=.003);losses=[];grads=[]
    for step in range(200):
        m.train();opt.zero_grad();
        if kind=='v3':q=m.user(h,txt,seen);v=m.item(t,txt,seen);loss=torch.nn.functional.cross_entropy(q@v.T/.08,torch.arange(len(t)))
        else:loss=full_loss(m,h,t,seen)
        loss.backward();grads.append(float(torch.nn.utils.clip_grad_norm_(m.parameters(),5)));opt.step();losses.append(float(loss.detach()))
    m.eval()
    with torch.no_grad():
        logits=m.user(h,txt,seen)@m.item(torch.arange(n),txt,seen).T if kind=='v3' else m.logits(h);logits[:,0]=-float('inf');logits[torch.arange(len(h)),h[:,-1]]=-float('inf');pred=logits.topk(10,dim=1).indices;hit=(pred==t[:,None]).any(1).float().mean().item();q=m.user(h,txt,seen) if kind=='v3' else torch.nn.functional.normalize(m(h),dim=1);cos=(q@q.T);sim=(cos.sum()-cos.diag().sum())/(len(q)*(len(q)-1))
    out[kind]={'initial_loss':losses[0],'final_loss':losses[-1],'initial_grad_norm':grads[0],'last_grad_norm':grads[-1],'train_recall10':hit,'mean_offdiag_user_cosine':float(sim),'steps':len(losses)}
 return out
if __name__=='__main__':
 import argparse;p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();x=run();a.out.write_text(json.dumps(x,indent=2));print(x)
