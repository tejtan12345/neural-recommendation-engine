"""Post-V3 adaptive-fusion experiment, evaluated on additional previously unassessed users."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy.sparse import csr_matrix,diags
from recsys.data import build_history
from recsys.eval_v3 import pick,snapshot,content_lane,transition,predict,cohort
from recsys.collab_v3 import train
from recsys.evaluate import retrieve,metrics
from recsys.ranking import rolling,rrf
from recsys.eval_v2 import ci_pair

def item_cf(d,rows,cut):
    ix=d['timestamps']<cut;u=d['users'][ix];i=d['items'][ix];n=len(d['first_seen']);A=csr_matrix((np.ones(len(i),np.float32),(u,i)),shape=(int(d['users'].max())+1,n));norm=1/np.sqrt(np.maximum(np.asarray(A.sum(0)).ravel(),1));B=(A@diags(norm)).tocsr();C=(B.T@B).tocsr();C.setdiag(0);C.eliminate_zeros()
    def score(r):
        h=d['history'][r,-10:];z=np.zeros((len(r),n),np.float32)
        for j in range(h.shape[1]):z+=C[h[:,-1-j]].toarray()*(.8**j)
        z[z==0]=-np.inf;return z
    return retrieve(d,rows,score)[0]

def lane_set(d,rows,cut,content,cfg):
    e=snapshot(d,cut);pop=rolling(e,rows);con=content_lane(e,rows,content);cf=item_cf(e,rows,cut);trans=transition(e,rows,cut);U,V,_,seen,us=train(e,cut,'lightgcn',**cfg,epochs=6);g=predict(e,rows,U,V,seen,us,content);return {'pop':pop,'content':con,'item_cf':cf,'transition':trans,'lightgcn':g,'pop_cf':rrf(pop,pop,cf,limit=100),'pop_graph':rrf(pop,pop,g,limit=100),'hybrid':rrf(pop,pop,pop,cf,g,con,trans,limit=100),'candidate_pool':rrf(pop,con,cf,trans,g,limit=500)}

def groups(c):return [c==0,(c>=1)&(c<=3),(c>=4)&(c<=10),c>10]

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['amazon','movielens'],required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4);w=a.work;exclude=[]
 if a.dataset=='amazon':
    z=np.load(w/'prepared/events.npz');d={k:z[k] for k in z.files};v=np.load(w/'v2/prepared/events.npz');exclude=np.unique(np.r_[d['users'][d['test']],d['users'][d['test_cold']],v['users'][v['test']],v['users'][v['test_cold_user']]]);content=np.load(w/'prepared/text.npy');d['history'],d['counts']=build_history(pd.DataFrame({'user':d['users'],'item':d['items'],'timestamp':d['timestamps']}),50)
 else:
    z=np.load(w/'v3/movielens/events.npz');d={k:z[k] for k in z.files};content=np.load(w/'v3/movielens/content.npy')
 t=d['timestamps'];s=np.sort(t);cuts=[int(s[int(len(s)*q)]) for q in [.7,.8,.9,.95]];v3r1=pick(d,cuts[2],cuts[3],exclude,2500,'v3-test1');v3r2=pick(d,cuts[3],int(t.max())+1,np.unique(np.r_[np.asarray(exclude,dtype=int),d['users'][v3r1]]),2500,'v3-test2');exclude=np.unique(np.r_[np.asarray(exclude,dtype=int),d['users'][v3r1],d['users'][v3r2]]);val=pick(d,cuts[0],cuts[1],[],1200,'v3b-val');r1=pick(d,cuts[2],cuts[3],exclude,1500,'v3b-test1');r2=pick(d,cuts[3],int(t.max())+1,np.unique(np.r_[exclude,d['users'][r1]]),1500,'v3b-test2');a.out.mkdir(parents=True,exist_ok=True);cfg=json.loads((w/'v3'/('amazon-results' if a.dataset=='amazon' else 'ml-results')/'validation.json').read_text())['selected']['lightgcn'];L=lane_set(d,val,cuts[0],content,cfg);choices=[];valid=[k for k in L if k!='candidate_pool'];target=d['items'][val]
 for mask in groups(d['counts'][val]):
    if mask.sum()<20:choices.append('pop');continue
    score={k:metrics(L[k][mask],target[mask])['all']['ndcg@10'] for k in valid};choices.append(max(valid,key=score.get))
 frozen={'scope':'post-V3 diagnostic; further user-disjoint test; lane choice per history bin solely validation','chosen':choices,'test_n':[len(r1),len(r2)],'excluded_users':len(exclude),'selection_sha256':[hashlib.sha256(x.astype('<i8').tobytes()).hexdigest() for x in [r1,r2]],'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};(a.out/'adaptive-freeze.json').write_text(json.dumps(frozen,indent=2));print(a.dataset,frozen,flush=True);out=[]
 for rows,cut in [(r1,cuts[2]),(r2,cuts[3])]:
    if not len(rows):continue
    L=lane_set(d,rows,cut,content,cfg);pr=np.zeros((len(rows),100),np.int32)
    for mask,name in zip(groups(d['counts'][rows]),choices):pr[mask]=L[name][mask]
    target=d['items'][rows];L['adaptive']=pr;res=cohort(d,rows,L,snapshot(d,cut)['train_pop']>0);out.append({'n':len(rows),'cut':cut,'metrics':res,'pool_hit':float((L['candidate_pool']==target[:,None]).any(1).mean()),'paired_adaptive_vs_pop':ci_pair(pr,L['pop'],target)});print(a.dataset,cut,{k:round(v['all']['ndcg@10'],5) for k,v in res.items()},flush=True);(a.out/'adaptive-test.json').write_text(json.dumps({'freeze':frozen,'windows':out},indent=2))
if __name__=='__main__':main()
