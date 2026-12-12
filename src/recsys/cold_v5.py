"""Cold-item collaborative distillation with warm-only teacher and temporal evaluation."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge
from implicit.als import AlternatingLeastSquares
from recsys.ranking import normalize
from recsys.data import stable_selection
from recsys.eval_v3 import pick
from recsys.evaluate import metrics,top_candidates
from recsys.eval_v2 import ci_pair

def select(d,lo,hi,mask,excluded,cap,seed):
 u=d['users'];i=d['items'];t=d['timestamps'];ix=np.flatnonzero((t>=lo)&(t<hi)&mask[i]&(d['first_seen'][i]<t)&(d['counts']>0)&~np.isin(u,excluded));ix=ix[np.r_[True,u[ix][1:]!=u[ix][:-1]]] if len(ix) else ix;return stable_selection(ix,u,i,t,cap,seed)
def rank_cold(d,rows,fn,cold):
    out=[]
    for j in range(0,len(rows),128):
        ix=rows[j:j+128];s=fn(ix);s[:,~cold]=-np.inf;p,_=top_candidates(s,ix,d,100);out.append(p)
    return np.concatenate(out)
def main():
 p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);w=a.work;z=np.load(w/'prepared/events.npz');d={k:z[k] for k in z.files};v=np.load(w/'v2/prepared/events.npz');u=d['users'];i=d['items'];t=d['timestamps'];s=np.sort(t);cuts=[int(s[int(len(s)*q)]) for q in [.7,.8,.9,.95]];cut=cuts[1];warm=np.bincount(i[t<cut],minlength=len(d['first_seen']))>0;cold=~warm;cold[0]=False;ex=np.unique(np.r_[u[d['test']],u[d['test_cold']],u[v['test']],u[v['test_cold_user']]]);r1=pick(d,cuts[2],cuts[3],ex,2500,'v3-test1');r2=pick(d,cuts[3],int(t.max())+1,np.unique(np.r_[ex,u[r1]]),2500,'v3-test2');ex=np.unique(np.r_[ex,u[r1],u[r2]]);r3=pick(d,cuts[2],cuts[3],ex,1500,'v3b-test1');r4=pick(d,cuts[3],int(t.max())+1,np.unique(np.r_[ex,u[r3]]),1500,'v3b-test2');ex=np.unique(np.r_[ex,u[r3],u[r4]]);dev=select(d,cut,cuts[2],cold,[],2000,'v5-cold-dev');devitems=np.unique(i[dev]);testcold=cold.copy();testcold[devitems]=False;test=select(d,cuts[2],int(t.max())+1,testcold,ex,3000,'v5-cold-test');assert not np.intersect1d(i[test],devitems).size;manifest={'scope':'cold-only retrieval among items never observed before 80% train cutoff; metadata static snapshot; test target item IDs disjoint from dev target IDs; exclude prior V1-V3 test users; actual product availability approximated by first positive review','train_cutoff':cut,'warm_items':int(warm.sum()),'cold_items':int(cold.sum()),'dev_n':len(dev),'test_n':len(test),'test_distinct_items':len(np.unique(i[test])),'excluded_users':len(ex),'test_sha256':hashlib.sha256(test.astype('<i8').tobytes()).hexdigest()};(a.out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(manifest,flush=True);text=np.load(w/'prepared/text.npy');n=len(warm);rows=t<cut;A=csr_matrix((np.ones(rows.sum(),np.float32),(u[rows],i[rows])),shape=(int(u.max())+1,n));als=AlternatingLeastSquares(factors=64,regularization=.1,iterations=20,num_threads=4,random_state=2051);als.fit(A*20,show_progress=False);F=normalize(als.item_factors.copy());F[~warm]=0;reg_results=[];best=-1;selected=None;M=None
 def content_score(ix):
    h=d['history'][ix];q=normalize(text[h].sum(1));return q@text.T
 def collaborative_score(ix,mapped):
    h=d['history'][ix];mask=warm[h];q=normalize((F[h]*mask[:,:,None]).sum(1));return q@mapped.T
 for alpha in [.1,1.,10.,100.]:
    model=Ridge(alpha=alpha,fit_intercept=True);model.fit(text[warm],F[warm]);mapped=normalize(model.predict(text));
    for weight in [0.,.25,.5,.75,1.]:
        def f(ix):return (1-weight)*content_score(ix)+weight*collaborative_score(ix,mapped)
        pred=rank_cold(d,dev,f,cold);nd=metrics(pred,i[dev])['all']['ndcg@10'];reg_results.append({'alpha':alpha,'teacher_weight':weight,'ndcg10':nd})
        if nd>best:best=nd;selected={'alpha':alpha,'weight':weight};M=mapped.copy()
    print('alpha',alpha,'best',best,flush=True)
 (a.out/'freeze.json').write_text(json.dumps({'manifest':manifest,'selected':selected,'dev_trials':reg_results,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2));
 # Compare same restricted candidate universe; exclude validation target items in test ranking.
 base=rank_cold(d,test,content_score,testcold);teacher=rank_cold(d,test,lambda ix:collaborative_score(ix,M),testcold);weight=selected['weight'];hybrid=rank_cold(d,test,lambda ix:(1-weight)*content_score(ix)+weight*collaborative_score(ix,M),testcold);target=i[test];out={'content':metrics(base,target),'distilled_teacher':metrics(teacher,target),'selected_hybrid':metrics(hybrid,target),'paired_hybrid_vs_content':ci_pair(hybrid,base,target)};(a.out/'test.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
if __name__=='__main__':main()
