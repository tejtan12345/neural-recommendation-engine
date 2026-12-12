"""Conventional per-user temporal benchmark, separate from strict global V1-V3."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np,torch
from scipy.sparse import csr_matrix
from scipy.linalg import solve
from implicit.als import AlternatingLeastSquares
from recsys.evaluate import metrics
from recsys.data import stable_selection
from recsys.eval_v3 import pick
from recsys.model_v4 import SASRec,full_loss

def split(d):
 u=d['users'];t=d['timestamps'];train=np.ones(len(u),bool);val=[];test=[]
 for user in np.unique(u):
    start=np.searchsorted(u,user);end=np.searchsorted(u,user,side='right');distinct=np.unique(t[start:end]);
    if len(distinct)<5:continue
    a,b=distinct[-2:];v=np.flatnonzero(t[start:end]==a)+start;z=np.flatnonzero(t[start:end]==b)+start;train[start:end]&=t[start:end]<a;val.append(v[0]);test.append(z[0])
 return train,np.array(val),np.array(test)

def rank(d,rows,score,seen,k=100):
 p=[]
 for start in range(0,len(rows),128):
    ix=rows[start:start+128];s=score(ix).copy();s[:,~seen]=-np.inf;s[:,0]=-np.inf
    for j,r in enumerate(ix):
      lo=np.searchsorted(d['users'],d['users'][r]);hist=d['items'][lo:r][d['timestamps'][lo:r]<d['timestamps'][r]];s[j,hist]=-np.inf
    num=min(k,s.shape[1]);top=np.argpartition(-s,num-1,axis=1)[:,:num];v=np.take_along_axis(s,top,1);o=np.argsort(-v,axis=1);p.append(np.take_along_axis(top,o,1))
 return np.concatenate(p)

def train_seq(d,train,seen,dev,epochs=7):
 torch.manual_seed(2041);rng=np.random.default_rng(2041);m=SASRec(len(seen));opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=1e-5);seen_t=torch.from_numpy(seen);rows=np.flatnonzero(train&(d['counts']>0));best=-1;hist=[];ck=None
 def score(ix):
    with torch.no_grad():return m.logits(torch.from_numpy(d['history'][ix,-20:].astype('int64'))).numpy()
 for epoch in range(epochs):
    start=time.perf_counter();m.train();order=rng.choice(rows,min(len(rows),120000),replace=False);ls=[];gs=[]
    for j in range(0,len(order),512):
      b=order[j:j+512];h=torch.from_numpy(d['history'][b,-20:].astype('int64'));t=torch.from_numpy(d['items'][b].astype('int64'));opt.zero_grad();loss=full_loss(m,h,t,seen_t);loss.backward();gs.append(float(torch.nn.utils.clip_grad_norm_(m.parameters(),5)));opt.step();ls.append(float(loss.detach()))
    m.eval();pred=rank(d,dev,score,seen);met=metrics(pred,d['items'][dev]);probe=order[:1000];tr=metrics(rank(d,probe,score,seen),d['items'][probe]);entry={'epoch':epoch+1,'loss':float(np.mean(ls)),'gradient_norm':float(np.mean(gs)),'train_probe':tr,'validation':met,'seconds':time.perf_counter()-start};hist.append(entry);print('SASRec',epoch+1,round(entry['loss'],4),round(met['all']['ndcg@10'],5),flush=True)
    if met['all']['ndcg@10']>best:best=met['all']['ndcg@10'];ck={k:v.clone() for k,v in m.state_dict().items()}
 m.load_state_dict(ck);m.eval();return m,score,hist

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4);a.out.mkdir(parents=True,exist_ok=True);z=np.load(a.data/'events.npz');d={k:z[k] for k in z.files};train,val,test=split(d);u=d['users'];i=d['items'];n=len(d['first_seen']);t=d['timestamps'];s=np.sort(t);cuts=[int(s[int(len(s)*q)]) for q in [.7,.8,.9,.95]];r1=pick(d,cuts[2],cuts[3],[],2500,'v3-test1');r2=pick(d,cuts[3],int(t.max())+1,u[r1],2500,'v3-test2');excluded=np.unique(np.r_[u[r1],u[r2]]);test=test[~np.isin(u[test],excluded)];val=stable_selection(val,u,i,t,2000,'v4-dev');test=stable_selection(test,u,i,t,4000,'v4-test');seen=np.bincount(i[train],minlength=n)>0;seen[0]=False;A=csr_matrix((np.ones(train.sum(),np.float32),(u[train],i[train])),shape=(int(u.max())+1,n));pop=np.asarray(A.sum(0)).ravel();manifest={'scope':'per-user chronological last-two-distinct-timestamps; cross-user future events may be in training; NOT global causal benchmark; V3 test users excluded from V4 evaluation','train_events':int(train.sum()),'validation':len(val),'test':len(test),'excluded_prior_test_users':len(excluded),'test_sha256':hashlib.sha256(test.astype('<i8').tobytes()).hexdigest(),'cold_targets':int((~seen[i[test]]).sum())};(a.out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(manifest,flush=True);scores={'popularity':lambda ix:np.broadcast_to(pop,(len(ix),n)).astype(np.float32)};G=(A.T@A).toarray();dev_report={};weights={}
 for reg in [100.,300.,1000.]:
    M=G.copy();M.flat[::n+1]+=reg;P=solve(M,np.eye(n,dtype=np.float32),assume_a='pos');B=-P/np.diag(P)[None,:];np.fill_diagonal(B,0);pr=rank(d,val,lambda ix:A[u[ix]]@B,seen);m=metrics(pr,i[val]);dev_report[str(reg)]=m;weights[reg]=B;print('EASE',reg,m['all']['ndcg@10'],flush=True)
 best=max(weights,key=lambda reg:dev_report[str(reg)]['all']['ndcg@10']);B=weights[best];scores['ease']=lambda ix:A[u[ix]]@B;als=AlternatingLeastSquares(factors=64,regularization=.05,iterations=25,num_threads=4,random_state=2041);als.fit(A*20,show_progress=False);scores['als']=lambda ix:als.user_factors[u[ix]]@als.item_factors.T;m,sc,history=train_seq(d,train,seen,val);scores['sasrec']=sc;torch.save(m.state_dict(),a.out/'sasrec.pt');(a.out/'freeze.json').write_text(json.dumps({'manifest':manifest,'ease_validation':dev_report,'ease_selected':best,'sasrec_training':history,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2));out={}
 for name,fn in scores.items():
    p=rank(d,test,fn,seen);out[name]=metrics(p,i[test],~seen[i[test]]);print(name,out[name]['all'],flush=True)
 (a.out/'test.json').write_text(json.dumps({'manifest':manifest,'metrics':out},indent=2))
if __name__=='__main__':main()
