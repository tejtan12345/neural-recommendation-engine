"""V5 strict recency-weighted SASRec recovery: validation selects recency, fresh users only."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from recsys.strict_v4 import prepare
from recsys.model_v4 import SASRec
from recsys.eval_v3 import pick,snapshot,cohort
from recsys.evaluate import retrieve,metrics
from recsys.ranking import rolling,rrf
from recsys.eval_v2 import ci_pair
DAY=86400000

def train(d,cut,half,epochs=2):
 torch.manual_seed(2053);rng=np.random.default_rng(2053);ix=np.flatnonzero((d['timestamps']<cut)&(d['counts']>0));seen=snapshot(d,cut)['train_pop']>0;pool=np.flatnonzero(seen);p=None if half==0 else np.exp2(-(cut-d['timestamps'][ix])/(half*DAY));p=None if p is None else p/p.sum();m=SASRec(len(seen),20,64,.1);opt=torch.optim.AdamW(m.parameters(),lr=.002);logs=[]
 for ep in range(epochs):
    m.train();order=rng.choice(ix,min(len(ix),60000),replace=True,p=p);ls=[]
    for j in range(0,len(order),512):
      b=order[j:j+512];t=d['items'][b];cand=np.unique(np.r_[t,rng.choice(pool,2048,replace=True)]);h=torch.from_numpy(d['history'][b,-20:].astype('int64'));y=torch.from_numpy(np.searchsorted(cand,t));ci=torch.from_numpy(cand.astype('int64'));opt.zero_grad();loss=F.cross_entropy(m(h)@m.items(ci).T,y);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();ls.append(float(loss.detach()))
    logs.append(float(np.mean(ls)))
 m.eval()
 def pred(rows):
    def score(ix):
      with torch.no_grad():s=m.logits(torch.from_numpy(d['history'][ix,-20:].astype('int64'))).numpy();s[:,~seen]=-np.inf;return s
    return retrieve(d,rows,score)[0]
 return pred,logs,seen

def main():
 p=argparse.ArgumentParser();p.add_argument('--csv',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4);a.out.mkdir(parents=True,exist_ok=True);d,_=prepare(a.csv);t=d['timestamps'];u=d['users'];i=d['items'];s=np.sort(t);c=[int(s[int(len(s)*q)]) for q in [.7,.8,.9,.95]];a1=pick(d,c[2],c[3],[],2000,'v4-strict-one');a2=pick(d,c[3],int(t.max())+1,u[a1],2000,'v4-strict-two');ex=np.unique(np.r_[u[a1],u[a2]]);b1=pick(d,c[2],c[3],ex,1500,'v4-strict-seq-one');b2=pick(d,c[3],int(t.max())+1,np.unique(np.r_[ex,u[b1]]),1500,'v4-strict-seq-two');ex=np.unique(np.r_[ex,u[b1],u[b2]]);dev=pick(d,c[0],c[1],[],1200,'v5-recent-dev');one=pick(d,c[2],c[3],ex,1200,'v5-recent-one');two=pick(d,c[3],int(t.max())+1,np.unique(np.r_[ex,u[one]]),1200,'v5-recent-two');manifest={'scope':'strict global Musical Instruments; additional previously unassessed users; 90% training snapshot, same two test windows','test_n':[len(one),len(two)],'excluded':len(ex),'selection_sha256':[hashlib.sha256(x.astype('<i8').tobytes()).hexdigest() for x in [dev,one,two]]};(a.out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(manifest,flush=True);trials={}
 for h in [0,365]:
    fn,ls,_=train(d,c[0],h);pr=fn(dev);nd=metrics(pr,i[dev])['all']['ndcg@10'];trials[str(h)]={'ndcg10':nd,'loss':ls};print('dev',h,nd,flush=True)
 choice=max(trials,key=lambda k:trials[k]['ndcg10']);(a.out/'freeze.json').write_text(json.dumps({'manifest':manifest,'trials':trials,'selected':choice,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2));models={h:train(d,c[2],h) for h in [0,365]};out=[]
 for r in [one,two]:
    if not len(r):continue
    p0=models[0][0](r);p1=models[365][0](r);pop=rolling(snapshot(d,c[2]),r);pred=p0 if choice=='0' else p1;fusion=rrf(pop,pop,pred,limit=100);L={'uniform':p0,'recency365':p1,'popularity':pop,'selected_fusion':fusion};met=cohort(d,r,L,models[0][2]);out.append({'n':len(r),'metrics':met,'paired_recency_vs_uniform':ci_pair(p1,p0,i[r]),'paired_fusion_vs_pop':ci_pair(fusion,pop,i[r])});print({k:v['all']['ndcg@10'] for k,v in met.items()},flush=True)
 (a.out/'test.json').write_text(json.dumps({'manifest':manifest,'selected':choice,'windows':out},indent=2))
if __name__=='__main__':main()
