"""Validation-trained V5 hybrid reranker; same fresh standard test as tuned SASRec."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,torch
from scipy.sparse import csr_matrix
from scipy.linalg import solve
from xgboost import XGBRanker
from recsys.standard_v4 import split,rank
from recsys.fair_v4 import observed
from recsys.eval_v3 import pick
from recsys.data import stable_selection
from recsys.model_v4 import SASRec
from recsys.ranking import rrf,normalize
from recsys.evaluate import metrics
from recsys.eval_v2 import ci_pair

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--v4',type=Path,required=True);p.add_argument('--tune',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4);a.out.mkdir(parents=True,exist_ok=True);z=np.load(a.data/'events.npz');d={k:z[k] for k in z.files};tr,val,test=split(d);u=d['users'];i=d['items'];t=d['timestamps'];n=len(d['first_seen']);s=np.sort(t);c=[int(s[int(len(s)*q)]) for q in [.7,.8,.9,.95]];r1=pick(d,c[2],c[3],[],2500,'v3-test1');r2=pick(d,c[3],int(t.max())+1,u[r1],2500,'v3-test2');old=stable_selection(test[~np.isin(u[test],np.r_[u[r1],u[r2]])],u,i,t,4000,'v4-test');test=test[~np.isin(u[test],np.r_[u[r1],u[r2],u[old]])];assert hashlib.sha256(test.astype('<i8').tobytes()).hexdigest()==json.loads((a.tune/'manifest.json').read_text())['test_sha256'];val=val[~np.isin(u[val],u[test])];val=stable_selection(val,u,i,t,4000,'v5-ranker');fit,dev=val[:3000],val[3000:];seen=np.bincount(i[tr],minlength=n)>0;A=csr_matrix((np.ones(tr.sum(),np.float32),(u[tr],i[tr])),shape=(int(u.max())+1,n));pop=np.asarray(A.sum(0)).ravel();reg=json.loads((a.v4/'freeze.json').read_text())['ease_selected'];G=(A.T@A).toarray();G.flat[::n+1]+=reg;P=solve(G,np.eye(n,dtype=np.float32),assume_a='pos');B=-P/np.diag(P)[None,:];np.fill_diagonal(B,0);m=SASRec(n);m.load_state_dict(torch.load(a.tune/'sasrec.pt',weights_only=True));m.eval();text=np.load(a.data/'content.npy')
 def build(rows):
    def neural(ix):
        with torch.no_grad():return m.logits(torch.from_numpy(d['history'][ix,-20:].astype('int64'))).numpy()
    def ease(ix):return observed(d,ix,n)@B
    a1=rank(d,rows,neural,seen);a2=rank(d,rows,ease,seen);pool=rrf(a1,a2,limit=200);features=[]
    for j in range(0,len(rows),128):
        ix=rows[j:j+128];ids=pool[j:j+128];ns=np.take_along_axis(neural(ix),ids,1);es=np.take_along_axis(ease(ix),ids,1);q=normalize(text[d['history'][ix,-20:]].sum(1));cs=np.einsum('bd,bkd->bk',q,text[ids]);rr=np.broadcast_to(1/np.arange(1,201),(len(ix),200));features.append(np.stack([ns,es,cs,np.log1p(pop[ids]),rr],2))
    return a1,a2,pool,np.concatenate(features).astype('float32')
 def train_ranker(rows,ids,X,depth,trees):
    y=(ids==i[rows,None]).astype('float32');valid=y.any(1);ids=ids[valid];X=X[valid];y=y[valid];keep=ids!=0;q=np.broadcast_to(np.arange(len(y))[:,None],y.shape)[keep];r=XGBRanker(objective='rank:ndcg',max_depth=depth,n_estimators=trees,learning_rate=.05,n_jobs=4,tree_method='hist',random_state=2052);r.fit(X[keep],y[keep],qid=q,verbose=False);return r
 def rerank(r,ids,X):
    s=r.predict(X.reshape(-1,X.shape[-1])).reshape(ids.shape);s[ids==0]=-np.inf;return np.take_along_axis(ids,np.argsort(-s,axis=1),1)
 _,_,ids,X=build(fit);a1,a2,di,D=build(dev);best=metrics(a1,i[dev])['all']['ndcg@10'];chosen='sasrec';reports=[];best_r=None
 for depth,trees in [(3,80),(4,100),(5,120)]:
    r=train_ranker(fit,ids,X,depth,trees);p=rerank(r,di,D);nd=metrics(p,i[dev])['all']['ndcg@10'];reports.append({'depth':depth,'trees':trees,'ndcg10':nd});print(depth,trees,nd,flush=True)
    if nd>best:best=nd;chosen=f'xgb-{depth}-{trees}';best_r=r
 freeze={'chosen':chosen,'best_dev':best,'dev_trials':reports,'ranker_train':len(fit),'ranker_dev':len(dev),'test':len(test),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};(a.out/'freeze.json').write_text(json.dumps(freeze,indent=2));pa,ea,pi,T=build(test);pred=rerank(best_r,pi,T) if best_r is not None else pa
 if best_r is not None:best_r.save_model(a.out/'ranker.json')
 target=i[test];out={'sasrec':metrics(pa,target),'ease':metrics(ea,target),'selected':metrics(pred,target),'candidate_pool_hit':float((pi==target[:,None]).any(1).mean()),'paired':ci_pair(pred,pa,target),'choice':chosen};(a.out/'test.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
if __name__=='__main__':main()
