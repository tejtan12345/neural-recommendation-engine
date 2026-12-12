"""Fair test-time history parity for collaborative baselines, specified before V4 test completion."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.linalg import solve
from implicit.als import AlternatingLeastSquares
from recsys.standard_v4 import split,rank
from recsys.eval_v3 import pick
from recsys.data import stable_selection
from recsys.evaluate import metrics

def observed(d,rows,n):
    indices=[];indptr=[0];u=d['users'];t=d['timestamps'];i=d['items']
    for r in rows:
        lo=np.searchsorted(u,u[r]);values=np.unique(i[lo:r][t[lo:r]<t[r]]);indices.extend(values.tolist());indptr.append(len(indices))
    return csr_matrix((np.ones(len(indices),np.float32),np.array(indices,np.int32),np.array(indptr,np.int32)),shape=(len(rows),n))
def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--standard',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=np.load(a.data/'events.npz');d={k:z[k] for k in z.files};tr,val,test=split(d);u=d['users'];i=d['items'];t=d['timestamps'];n=len(d['first_seen']);s=np.sort(t);cuts=[int(s[int(len(s)*q)]) for q in [.7,.8,.9,.95]];r1=pick(d,cuts[2],cuts[3],[],2500,'v3-test1');r2=pick(d,cuts[3],int(t.max())+1,u[r1],2500,'v3-test2');test=test[~np.isin(u[test],np.unique(np.r_[u[r1],u[r2]]))];test=stable_selection(test,u,i,t,4000,'v4-test');seen=np.bincount(i[tr],minlength=n)>0;A=csr_matrix((np.ones(tr.sum(),np.float32),(u[tr],i[tr])),shape=(int(u.max())+1,n));reg=json.loads((a.standard/'freeze.json').read_text())['ease_selected'];G=(A.T@A).toarray();G.flat[::n+1]+=reg;P=solve(G,np.eye(n,dtype=np.float32),assume_a='pos');B=-P/np.diag(P)[None,:];np.fill_diagonal(B,0);als=AlternatingLeastSquares(factors=64,regularization=.05,iterations=25,num_threads=4,random_state=2041);als.fit(A*20,show_progress=False);fn={'ease_observed_history':lambda r:observed(d,r,n)@B,'als_observed_history':lambda r:als.recalculate_user(np.arange(len(r)),observed(d,r,n)*20)@als.item_factors.T};out={}
 for k,f in fn.items():out[k]=metrics(rank(d,test,f,seen),i[test],~seen[i[test]]);print(k,out[k]['all'],flush=True)
 a.out.write_text(json.dumps({'scope':'same test rows; update EASE/ALS user representation using all observed pre-target history, including prior validation events, just as SASRec receives observed history; fixed trained item model','metrics':out},indent=2))
if __name__=='__main__':main()
