"""Train V2 development variants; never reads test scores."""
import argparse,json,time,random
from pathlib import Path
import faiss
import numpy as np
import torch
from recsys.train import Features
from recsys.evaluate import retrieve,metrics
from recsys.model_v2 import SequentialTower,loss

def mine(f,path):
    if path.exists():return np.load(path)
    candidates=np.flatnonzero(f.d['item_seen']);vec=np.ascontiguousarray(f.text[candidates]);faiss.omp_set_num_threads(4);index=faiss.IndexHNSWFlat(384,24,faiss.METRIC_INNER_PRODUCT);index.hnsw.efConstruction=64;index.hnsw.efSearch=64;index.add(vec);_,nearest=index.search(vec,33);pool=np.zeros((len(f.iid),32),np.int32)
    for j,item in enumerate(candidates):pool[item]=[v for v in candidates[nearest[j]] if v!=item][:32]
    np.save(path,pool);return pool

def load(path):
    ck=torch.load(path/'model.pt',map_location='cpu',weights_only=True);m=SequentialTower(**ck['config']);m.load_state_dict(ck['state']);return m.eval()
def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,default=3);p.add_argument('--mode',choices=['pooled','sequential','hard'],default='hard');p.add_argument('--batch',type=int,default=512);p.add_argument('--dropout',type=float,default=.35);p.add_argument('--lr',type=float,default=.001);p.add_argument('--hard-pool',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.manual_seed(2028);np.random.seed(2028);random.seed(2028);torch.set_num_threads(4);f=Features(a.data);d=f.d;cfg={'n_users':len(f.uid),'n_items':len(f.iid),'n_categories':f.n_categories,'id_dropout':a.dropout,'user_dropout':.25,'sequence':a.mode!='pooled'};m=SequentialTower(**cfg);opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=1e-4);tr=np.flatnonzero((d['split']==0)&(d['counts']>0));rng=np.random.default_rng(2028);best=-1.;report=[];pool=mine(f,a.hard_pool) if a.mode=='hard' else None;hard_counts=[]
 for epoch in range(a.epochs):
    m.train();start=time.perf_counter();order=rng.permutation(tr);losses=[];valids=0;total=0
    for j in range(0,len(order),a.batch):
        b=order[j:j+a.batch];target=d['items'][b];h=d['history'][b];q=m.user(*f.user_args(b));v=m.item(*f.item_args(target));hn=None;valid=None
        if pool is not None:
            # Sample four content-near train items; exclude same target, recent known positives and not-yet-available candidates.
            neg=pool[target[:,None],rng.integers(0,pool.shape[1],size=(len(b),4))];ok=(neg!=0)&(neg!=target[:,None])&(d['first_seen'][neg]<d['timestamps'][b,None])&~(neg[:,:,None]==h[:,None,:]).any(2);hn=m.item(*f.item_args(neg.reshape(-1))).reshape(len(b),4,-1);valid=torch.from_numpy(ok);valids+=int(ok.sum());total+=ok.size
        l=loss(q,v,torch.from_numpy(target),torch.from_numpy(h),hn,valid);opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append(float(l.detach()))
        if j%(a.batch*250)==0:print(a.mode,epoch+1,j,len(tr),round(losses[-1],4),flush=True)
    m.eval();V=f.item_vectors(m);ix=d['val'];pred,_=retrieve(d,ix,lambda r:f.user_vectors(m,r)@V.T);met=metrics(pred,d['items'][ix],~d['item_seen'][d['items'][ix]]);row={'epoch':epoch+1,'loss':float(np.mean(losses)),'seconds':time.perf_counter()-start,'validation':met,'valid_hard_negatives':valids,'attempted_hard_negatives':total};report.append(row);print(json.dumps(row),flush=True)
    if met['all']['ndcg@10']>best:
        best=met['all']['ndcg@10'];torch.save({'config':cfg,'state':m.state_dict()},a.out/'model.pt');np.save(a.out/'items.npy',V)
    (a.out/'training.json').write_text(json.dumps({'mode':a.mode,'epochs':report,'best_val_ndcg':best,'train_examples':len(tr),'parameters':sum(x.numel() for x in m.parameters()),'config':cfg,'lr':a.lr,'seed':2028},indent=2))
if __name__=='__main__':main()
