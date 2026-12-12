"""Train only chronological train window; select epochs on fixed validation queries."""
import argparse,json,time,random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from recsys.model import TwoTower,contrastive_loss
from recsys.evaluate import retrieve,metrics

class Features:
    def __init__(self,data):
        z=np.load(data/'events.npz');self.d={k:z[k] for k in z.files};d=self.d
        meta=pd.read_parquet(data/'items.parquet');cats=meta.category.to_numpy();seen=d['item_seen'][1:];vocab={v:i+1 for i,v in enumerate(sorted(set(cats[seen])))};category=np.r_[0,[vocab.get(c,0) for c in cats]];p=meta.price.to_numpy(dtype=np.float32);good=(np.isfinite(p)&seen);mean=float(np.log1p(p[good]).mean()) if good.any() else 0.;std=float(np.log1p(p[good]).std()) if good.any() else 1.;price=np.column_stack([np.where(np.isfinite(p),(np.log1p(p)-mean)/max(std,1e-6),0),~np.isfinite(p)]).astype(np.float32);price=np.vstack([np.zeros((1,2),np.float32),price]);self.raw_price=np.r_[np.nan,p];self.cat=category.astype(np.int64);self.price=price;self.n_categories=len(vocab)+1;self.text=np.load(data/'text.npy');self.iid=np.where(d['item_seen'],np.arange(len(d['item_seen'])),0);self.uid=np.where(d['user_seen'],np.arange(len(d['user_seen'])),0)
        self.t_text=torch.from_numpy(self.text);self.t_cat=torch.from_numpy(self.cat);self.t_price=torch.from_numpy(self.price);self.t_iid=torch.from_numpy(self.iid);self.t_uid=torch.from_numpy(self.uid)
    def user_args(self,rows):
        d=self.d;h=torch.from_numpy(d['history'][rows].astype('int64'));u=self.t_uid[torch.from_numpy(d['users'][rows].astype('int64'))];return u,self.t_iid[h],self.t_text[h],h!=0,torch.from_numpy(d['counts'][rows])
    def item_args(self,ids):
        ids=torch.as_tensor(ids.astype('int64'));return self.t_iid[ids],self.t_cat[ids],self.t_text[ids],self.t_price[ids]
    @torch.no_grad()
    def item_vectors(self,model):
        return np.concatenate([model.item(*self.item_args(np.arange(j,min(j+1024,len(self.iid))))).numpy() for j in range(0,len(self.iid),1024)])
    @torch.no_grad()
    def user_vectors(self,model,rows):return np.concatenate([model.user(*self.user_args(rows[j:j+512])).numpy() for j in range(0,len(rows),512)])

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,default=3);p.add_argument('--dropout',type=float,default=.15);p.add_argument('--batch',type=int,default=512);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.manual_seed(2027);np.random.seed(2027);random.seed(2027);torch.set_num_threads(4);f=Features(a.data);d=f.d;model=TwoTower(len(f.uid),len(f.iid),f.n_categories,a.dropout);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-5);logq=np.log(np.maximum(d['train_pop'],1)/d['train_pop'].sum()).astype(np.float32);tr=np.flatnonzero((d['split']==0)&(d['counts']>0));rng=np.random.default_rng(2027);best=-1;rows=[]
 for epoch in range(a.epochs):
    start=time.perf_counter();model.train();order=rng.permutation(tr);losses=[]
    for j in range(0,len(order),a.batch):
        b=order[j:j+a.batch];target=d['items'][b];u=model.user(*f.user_args(b));v=model.item(*f.item_args(target));loss=contrastive_loss(u,v,torch.from_numpy(target),torch.from_numpy(d['history'][b]),torch.from_numpy(logq[target]));optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();losses.append(float(loss.detach()))
        if j%(a.batch*200)==0:print(epoch+1,j,len(order),round(losses[-1],4),flush=True)
    model.eval();V=f.item_vectors(model);ix=d['val'];pred,_=retrieve(d,ix,lambda rows:f.user_vectors(model,rows)@V.T);m=metrics(pred,d['items'][ix],~d['item_seen'][d['items'][ix]]);row={'epoch':epoch+1,'loss':float(np.mean(losses)),'seconds':time.perf_counter()-start,'validation':m};rows.append(row);print(json.dumps(row),flush=True)
    if m['all']['ndcg@10']>best:
        best=m['all']['ndcg@10'];torch.save({'state':model.state_dict(),'config':{'n_users':len(f.uid),'n_items':len(f.iid),'n_categories':f.n_categories,'id_dropout':a.dropout}},a.out/'model.pt');np.save(a.out/'items.npy',V)
    (a.out/'training.json').write_text(json.dumps({'seed':2027,'epochs':rows,'best_val_ndcg':best,'train_examples':len(tr),'parameters':sum(x.numel() for x in model.parameters()),'id_dropout':a.dropout},indent=2))
if __name__=='__main__':main()
