"""Corrected SASRec on strictly chronological independent category, fresh user subset."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from recsys.strict_v4 import prepare
from recsys.model_v4 import SASRec
from recsys.eval_v3 import pick,snapshot,cohort
from recsys.evaluate import retrieve,metrics
from recsys.ranking import rolling,rrf
from recsys.eval_v2 import ci_pair

def fit(d,cut,dev=None,epochs=4):
 torch.manual_seed(2044);rng=np.random.default_rng(2044);ix=np.flatnonzero((d['timestamps']<cut)&(d['counts']>0));seen=snapshot(d,cut)['train_pop']>0;pool=np.flatnonzero(seen);m=SASRec(len(seen),20,64,.1);opt=torch.optim.AdamW(m.parameters(),lr=.002);logs=[];best=-1;ck=None
 def pred(rows):
    def score(ix):
        with torch.no_grad():s=m.logits(torch.from_numpy(d['history'][ix,-20:].astype('int64'))).numpy();s[:,~seen]=-np.inf;return s
    return retrieve(d,rows,score)[0]
 for e in range(epochs):
    m.train();order=rng.choice(ix,min(len(ix),80000),replace=False);ls=[];start=time.perf_counter()
    for j in range(0,len(order),512):
        b=order[j:j+512];target=d['items'][b];cand=np.unique(np.r_[target,rng.choice(pool,2048,replace=True)]);h=torch.from_numpy(d['history'][b,-20:].astype('int64'));t=torch.from_numpy(np.searchsorted(cand,target));ci=torch.from_numpy(cand.astype('int64'));opt.zero_grad();logit=m(h)@m.items(ci).T;loss=F.cross_entropy(logit,t);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();ls.append(float(loss.detach()))
    m.eval();entry={'epoch':e+1,'loss':float(np.mean(ls)),'seconds':time.perf_counter()-start}
    if dev is not None:
        result=metrics(pred(dev),d['items'][dev]);entry['validation']=result;nd=result['all']['ndcg@10'];
        if nd>best:best=nd;ck={k:v.clone() for k,v in m.state_dict().items()}
    logs.append(entry);print('strict seq',e+1,entry['loss'],entry.get('validation',{}).get('all',{}).get('ndcg@10'),flush=True)
 if ck:m.load_state_dict(ck)
 return pred,logs,seen

def main():
 p=argparse.ArgumentParser();p.add_argument('--csv',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4);a.out.mkdir(parents=True,exist_ok=True);d,_=prepare(a.csv);t=d['timestamps'];u=d['users'];i=d['items'];s=np.sort(t);c=[int(s[int(len(s)*q)]) for q in [.7,.8,.9,.95]];old1=pick(d,c[2],c[3],[],2000,'v4-strict-one');old2=pick(d,c[3],int(t.max())+1,u[old1],2000,'v4-strict-two');ex=np.unique(np.r_[u[old1],u[old2]]);dev=pick(d,c[0],c[1],[],1500,'v4-strict-seq-val');one=pick(d,c[2],c[3],ex,1500,'v4-strict-seq-one');two=pick(d,c[3],int(t.max())+1,np.unique(np.r_[ex,u[one]]),1500,'v4-strict-seq-two');manifest={'scope':'additional user-disjoint Musical Instruments test; corrected SASRec sampled-catalog objective; static 90% snapshot for both windows','n':[len(one),len(two)],'excluded':len(ex),'selection_sha256':[hashlib.sha256(x.astype('<i8').tobytes()).hexdigest() for x in [dev,one,two]]};(a.out/'manifest.json').write_text(json.dumps(manifest,indent=2));p,logs,_=fit(d,c[0],dev);best=max(logs,key=lambda x:x['validation']['all']['ndcg@10'])['epoch'];(a.out/'freeze.json').write_text(json.dumps({'manifest':manifest,'epochs':best,'development':logs,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2));p,logs,seen=fit(d,c[2],None,best);out=[]
 for rows in [one,two]:
    if not len(rows):continue
    neural=p(rows);pop=rolling(snapshot(d,c[2]),rows);fusion=rrf(pop,pop,neural,limit=100);L={'sasrec':neural,'pop':pop,'fusion':fusion};met=cohort(d,rows,L,seen);out.append({'n':len(rows),'metrics':met,'paired_fusion_vs_pop':ci_pair(fusion,pop,i[rows]),'training':logs});print({k:v['all']['ndcg@10'] for k,v in met.items()},flush=True)
 (a.out/'test.json').write_text(json.dumps({'manifest':manifest,'windows':out},indent=2))
if __name__=='__main__':main()
