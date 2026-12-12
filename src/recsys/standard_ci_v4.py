"""Frozen standard test paired confidence and anonymized rank audit."""
import argparse,json,hashlib,gzip
from pathlib import Path
import numpy as np,torch
from scipy.sparse import csr_matrix
from scipy.linalg import solve
from recsys.standard_v4 import split,rank
from recsys.fair_v4 import observed
from recsys.eval_v3 import pick
from recsys.data import stable_selection
from recsys.model_v4 import SASRec
from recsys.eval_v2 import ci_pair
from recsys.evaluate import metrics

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--standard',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4);z=np.load(a.data/'events.npz');d={k:z[k] for k in z.files};tr,_,test=split(d);u=d['users'];i=d['items'];t=d['timestamps'];n=len(d['first_seen']);s=np.sort(t);c=[int(s[int(len(s)*q)]) for q in [.7,.8,.9,.95]];r1=pick(d,c[2],c[3],[],2500,'v3-test1');r2=pick(d,c[3],int(t.max())+1,u[r1],2500,'v3-test2');test=stable_selection(test[~np.isin(u[test],np.unique(np.r_[u[r1],u[r2]]))],u,i,t,4000,'v4-test');f=json.loads((a.standard/'freeze.json').read_text());assert hashlib.sha256(test.astype('<i8').tobytes()).hexdigest()==f['manifest']['test_sha256'];seen=np.bincount(i[tr],minlength=n)>0;A=csr_matrix((np.ones(tr.sum(),np.float32),(u[tr],i[tr])),shape=(int(u.max())+1,n));G=(A.T@A).toarray();G.flat[::n+1]+=f['ease_selected'];P=solve(G,np.eye(n,dtype=np.float32),assume_a='pos');B=-P/np.diag(P)[None,:];np.fill_diagonal(B,0);m=SASRec(n);m.load_state_dict(torch.load(a.standard/'sasrec.pt',weights_only=True));m.eval()
 def score(ix):
    with torch.no_grad():return m.logits(torch.from_numpy(d['history'][ix,-20:].astype('int64'))).numpy()
 predictions={'sasrec':rank(d,test,score,seen),'ease_observed_history':rank(d,test,lambda ix:observed(d,ix,n)@B,seen)};target=i[test];out={'metrics':{k:metrics(p,target) for k,p in predictions.items()},'paired_sasrec_vs_ease':ci_pair(predictions['sasrec'],predictions['ease_observed_history'],target),'checkpoint_sha256':hashlib.sha256((a.standard/'sasrec.pt').read_bytes()).hexdigest()};a.out.write_text(json.dumps(out,indent=2));ranks={k:np.where((p==target[:,None]).any(1),(p==target[:,None]).argmax(1)+1,0).tolist() for k,p in predictions.items()};
 with gzip.open(a.out.with_suffix('.ranks.json.gz'),'wt') as z:json.dump(ranks,z)
 print(out,flush=True)
if __name__=='__main__':main()
