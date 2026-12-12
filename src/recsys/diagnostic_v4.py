"""Real-data matched-budget validation diagnostic, not a test benchmark."""
import argparse,json,torch,numpy as np
from pathlib import Path
from recsys.standard_v4 import split,rank
from recsys.seq_v3 import SessionTower
from recsys.model_v4 import SASRec,full_loss
from recsys.data import stable_selection
from recsys.evaluate import metrics

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(3);z=np.load(a.data/'events.npz');d={k:z[k] for k in z.files};train,val,_=split(d);u=d['users'];i=d['items'];t=d['timestamps'];val=stable_selection(val,u,i,t,2000,'v4-dev');seen=np.bincount(i[train],minlength=len(d['first_seen']))>0;seen[0]=False;st=torch.from_numpy(seen);txt=torch.from_numpy(np.load(a.data/'content.npy'));ix=np.flatnonzero(train&(d['counts']>0));out={}
 for kind in ['v3','v4']:
    torch.manual_seed(2043);rng=np.random.default_rng(2043);m=SessionTower(len(seen),txt.shape[1],20) if kind=='v3' else SASRec(len(seen),20,32,.1);opt=torch.optim.AdamW(m.parameters(),lr=.001);runs=[]
    for ep in range(3):
      m.train();order=rng.choice(ix,30000,replace=False);ls=[];gn=[]
      for j in range(0,len(order),256):
        b=order[j:j+256];h=torch.from_numpy(d['history'][b,-20:].astype('int64'));target=torch.from_numpy(i[b].astype('int64'));opt.zero_grad()
        if kind=='v3':
          q=m.user(h,txt,st);v=m.item(target,txt,st);logits=q@v.T/.08;mask=(target[:,None]==target[None,:])|(h[:,:,None]==target[None,None,:]).any(1);mask&=~torch.eye(len(b),dtype=torch.bool);loss=torch.nn.functional.cross_entropy(logits.masked_fill(mask,-1e9),torch.arange(len(b)))
        else:loss=full_loss(m,h,target,st)
        loss.backward();gn.append(float(torch.nn.utils.clip_grad_norm_(m.parameters(),5)));opt.step();ls.append(float(loss.detach()))
      m.eval();
      with torch.no_grad():V=m.item(torch.arange(len(seen)),txt,st).numpy() if kind=='v3' else None
      def score(rows):
        h=torch.from_numpy(d['history'][rows,-20:].astype('int64'))
        with torch.no_grad():return m.user(h,txt,st).numpy()@V.T if kind=='v3' else m.logits(h).numpy()
      met=metrics(rank(d,val,score,seen),i[val]);probe=order[:1000];tm=metrics(rank(d,probe,score,seen),i[probe]);runs.append({'epoch':ep+1,'loss':float(np.mean(ls)),'gradient_norm':float(np.mean(gn)),'validation':met,'train_probe':tm});print(kind,ep+1,met['all']['ndcg@10'],flush=True)
    out[kind]=runs
 a.out.write_text(json.dumps({'scope':'same train/dev protocol, same 30k sampled targets/epoch, seed, batch size and 32 dimensions; architecture/objective changes bundled; no test scores','runs':out},indent=2))
if __name__=='__main__':main()
