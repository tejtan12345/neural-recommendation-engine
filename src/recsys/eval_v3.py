"""V3 prequential evaluation; comparable static/retrained models and independent dataset."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import optuna
from scipy.sparse import csr_matrix
from recsys.data import build_history,stable_selection
from recsys.collab_v3 import train
from recsys.evaluate import retrieve,metrics
from recsys.ranking import rolling,rrf,normalize
from recsys.eval_v2 import ci_pair

def snapshot(d,cut):
    e=d.copy();ix=d['timestamps']<cut;e['train_pop']=np.bincount(d['items'][ix],minlength=len(d['first_seen'])).astype(np.float32);return e

def pick(d,lo,hi,exclude,n,tag):
    t=d['timestamps'];u=d['users'];i=d['items'];ix=np.flatnonzero((t>=lo)&(t<hi)&(d['first_seen'][i]<t)&~np.isin(u,exclude));ix=ix[np.r_[True,u[ix][1:]!=u[ix][:-1]]] if len(ix) else ix
    return stable_selection(ix,u,i,t,n,tag)

def predict(d,rows,U,V,seen,us,content):
    def score(ix):
        h=d['history'][ix];w=(h!=0);q=U[d['users'][ix]];session=(V[h]*w[:,:,None]).sum(1)/np.maximum(w.sum(1)[:,None],1);q=np.where(us[d['users'][ix],None],q+.5*session,session);s=q@V.T;s[:,~seen]=-np.inf;return s
    return retrieve(d,rows,score,k=100)[0]

def content_lane(d,rows,content):
    def fn(ix):
        h=d['history'][ix];q=normalize(content[h].sum(1));return q@content.T
    return retrieve(d,rows,fn,k=100)[0]

def transition(d,rows,cut):
    m=(d['timestamps']<cut)&(d['counts']>0);h=d['history'][m,-1];i=d['items'][m];n=len(d['first_seen']);a=csr_matrix((np.ones(len(i),np.float32),(h,i)),shape=(n,n));a=a.multiply(1/np.maximum(np.asarray(a.sum(1)),1)).tocsr()
    def fn(ix):
        h=d['history'][ix];z=np.zeros((len(ix),n),np.float32)
        for j in range(min(5,h.shape[1])):z+=a[h[:,-1-j]].toarray()*(.7**j)
        z[z==0]=-np.inf;return z
    return retrieve(d,rows,fn,k=100)[0]

def cohort(d,rows,lanes,seen):
    target=d['items'][rows];c=d['counts'][rows];out={}
    for name,p in lanes.items():
        x=metrics(p,target,~seen[target]);x['history']={k:metrics(p[v],target[v])['all'] for k,v in [('zero',c==0),('1-3',(c>=1)&(c<=3)),('4-10',(c>=4)&(c<=10)),('11+',c>10)]};out[name]=x
    return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['amazon','movielens'],required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4);a.out.mkdir(parents=True,exist_ok=True);w=a.work;start=time.perf_counter();exclude=[]
 if a.dataset=='amazon':
    z=np.load(w/'prepared/events.npz');d={k:z[k] for k in z.files};v=np.load(w/'v2/prepared/events.npz');exclude=np.unique(np.r_[d['users'][d['test']],d['users'][d['test_cold']],v['users'][v['test']],v['users'][v['test_cold_user']]]);content=np.load(w/'prepared/text.npy');h,c=build_history(pd.DataFrame({'user':d['users'],'item':d['items'],'timestamp':d['timestamps']}),50);d['history']=h;d['counts']=c
 else:
    z=np.load(w/'v3/movielens/events.npz');d={k:z[k] for k in z.files};content=np.load(w/'v3/movielens/content.npy')
 t=d['timestamps'];s=np.sort(t);cuts=[int(s[int(len(s)*q)]) for q in [.7,.8,.9,.95]];val=pick(d,cuts[0],cuts[1],[],1200,'v3-val');r1=pick(d,cuts[2],cuts[3],exclude,2500,'v3-test1');r2=pick(d,cuts[3],int(t.max())+1,np.unique(np.r_[np.asarray(exclude,dtype=int),d['users'][r1]]),2500,'v3-test2');assert not set(d['users'][r1])&set(d['users'][r2]);manifest={'cuts':cuts,'val':len(val),'test_windows':[len(r1),len(r2)],'excluded_prior_test_users':len(exclude),'selection_sha256':[hashlib.sha256(x.astype('<i8').tobytes()).hexdigest() for x in [val,r1,r2]]};(a.out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(a.dataset,manifest,flush=True)
 dev=snapshot(d,cuts[0]);trials=[];configs={}
 for kind in ['bpr','lightgcn']:
    def objective(trial):
        dim=trial.suggest_categorical('dim',[32,64]);lr=trial.suggest_categorical('lr',[.01,.035]);U,V,info,seen,us=train(dev,cuts[0],kind,dim,lr,4);pred=predict(dev,val,U,V,seen,us,content);m=metrics(pred,d['items'][val]);trials.append({'kind':kind,'params':trial.params,'training':info,'val':m});print(kind,trial.params,m['all']['ndcg@10'],flush=True);return m['all']['ndcg@10']
    study=optuna.create_study(direction='maximize',sampler=optuna.samplers.GridSampler({'dim':[32,64],'lr':[.01,.035]}));study.optimize(objective,n_trials=4);configs[kind]=study.best_params
 (a.out/'validation.json').write_text(json.dumps({'trials':trials,'selected':configs},indent=2));(a.out/'freeze.json').write_text(json.dumps({'manifest':manifest,'validation_selected':configs,'source_sha256':{str(x.name):hashlib.sha256(x.read_bytes()).hexdigest() for x in Path(__file__).parent.glob('*v3.py')}},indent=2));reports=[];static={}
 for kind,cfg in configs.items():static[kind]=train(snapshot(d,cuts[1]),cuts[1],kind,**cfg,epochs=6)
 for rows,cut in [(r1,cuts[2]),(r2,cuts[3])]:
    e=snapshot(d,cut);seen=e['train_pop']>0;lanes={'causal_popularity':rolling(e,rows),'content_history':content_lane(e,rows,content),'transition':transition(e,rows,cut)};training={}
    for kind,cfg in configs.items():
        U,V,info,ss,us=static[kind];lanes[kind+'_static']=predict(e,rows,U,V,ss,us,content);U,V,info,ss,us=train(e,cut,kind,**cfg,epochs=6);lanes[kind+'_refreshed']=predict(e,rows,U,V,ss,us,content);training[kind]=info
    lanes['non_neural_fusion']=rrf(lanes['causal_popularity'],lanes['content_history'],lanes['transition'],limit=300);lanes['adaptive_union']=rrf(lanes['causal_popularity'],lanes['causal_popularity'],lanes['content_history'],lanes['transition'],lanes['bpr_refreshed'],lanes['lightgcn_refreshed'],limit=500);m=cohort(e,rows,lanes,seen);report={'cutoff':cut,'n':len(rows),'metrics':m,'training':training,'paired_lightgcn_refresh_vs_static':ci_pair(lanes['lightgcn_refreshed'],lanes['lightgcn_static'],d['items'][rows]),'paired_fusion_vs_pop':ci_pair(lanes['adaptive_union'],lanes['causal_popularity'],d['items'][rows])};reports.append(report);print('window',cut,{k:round(v['all']['ndcg@10'],5) for k,v in m.items()},flush=True);(a.out/'test.json').write_text(json.dumps({'dataset':a.dataset,'manifest':manifest,'selected':configs,'windows':reports,'seconds':time.perf_counter()-start},indent=2))
if __name__=='__main__':main()
