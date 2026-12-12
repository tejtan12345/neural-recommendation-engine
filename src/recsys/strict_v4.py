"""Independent Amazon Musical Instruments, global chronological strict replay."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares
from recsys.data import build_history
from recsys.eval_v3 import pick,snapshot,cohort
from recsys.evaluate import retrieve,metrics
from recsys.ranking import rolling,rrf
from recsys.adaptive_v3 import item_cf,groups
from recsys.eval_v2 import ci_pair

def prepare(path):
    raw=pd.read_csv(path);f=raw.loc[raw.rating>=4,['user_id','parent_asin','timestamp']].sort_values(['timestamp','user_id','parent_asin']).drop_duplicates(['user_id','parent_asin']);f['user']=pd.factorize(f.user_id,sort=True)[0]+1;f['item']=pd.factorize(f.parent_asin,sort=True)[0]+1;f=f.sort_values(['user','timestamp','item']).reset_index(drop=True);h,c=build_history(f,50);u=f.user.to_numpy();i=f.item.to_numpy();t=f.timestamp.to_numpy();first=np.full(i.max()+1,np.iinfo(np.int64).max,np.int64);np.minimum.at(first,i,t);return {'users':u,'items':i,'timestamps':t,'first_seen':first,'history':h,'counts':c},len(raw)

def fit(d,cut):
    torch.manual_seed(2042);rng=np.random.default_rng(2042);mask=d['timestamps']<cut;u=d['users'][mask];i=d['items'][mask];n=len(d['first_seen']);A=csr_matrix((np.ones(len(i),np.float32),(u,i)),shape=(int(d['users'].max())+1,n));seen=np.asarray(A.sum(0)).ravel()>0;us=np.asarray(A.sum(1)).ravel()>0;pool=np.flatnonzero(seen);als=AlternatingLeastSquares(factors=48,regularization=.1,iterations=15,num_threads=4,random_state=2042);als.fit(A*20,show_progress=False);U=nn.Embedding(A.shape[0],48);V=nn.Embedding(n,48);nn.init.normal_(U.weight,std=.05);nn.init.normal_(V.weight,std=.05);opt=torch.optim.Adam([*U.parameters(),*V.parameters()],lr=.01);losses=[];updates=0
    for ep in range(6):
      order=rng.permutation(len(u));ls=[]
      for j in range(0,len(order),4096):
        ix=order[j:j+4096];a=u[ix];b=i[ix];neg=rng.choice(pool,len(ix));valid=np.asarray(A[a,neg]).ravel()==0
        for _ in range(8):
          if valid.all():break
          neg[~valid]=rng.choice(pool,(~valid).sum());valid=np.asarray(A[a,neg]).ravel()==0
        a,b,c=map(lambda v:torch.from_numpy(v[valid].astype('int64')),(a,b,neg));av,bv,cv=U(a),V(b),V(c);loss=F.softplus(-(av*(bv-cv)).sum(1)).mean()+.0001*(av.square().mean()+bv.square().mean()+cv.square().mean());opt.zero_grad();loss.backward();opt.step();ls.append(float(loss.detach()));updates+=1
      losses.append(float(np.mean(ls)))
    return {'als':(als.user_factors,als.item_factors),'bpr':(U.weight.detach().numpy(),V.weight.detach().numpy()),'seen':seen,'users':us,'info':{'events':len(u),'bpr_loss':losses,'bpr_updates':updates}}

def lane(d,rows,cut,model):
    out={};seen=model['seen'];us=model['users']
    for name in ['als','bpr']:
      U,V=model[name]
      def score(ix):
        h=d['history'][ix,-10:];m=(h!=0)&seen[h];session=(V[h]*m[:,:,None]).sum(1)/np.maximum(m.sum(1)[:,None],1);q=np.where(us[d['users'][ix],None],U[d['users'][ix]]+.25*session,session);s=q@V.T;s[:,~seen]=-np.inf;return s
      out[name]=retrieve(d,rows,score)[0]
    return out

def lanes(d,rows,cut,m):
    pop=rolling(snapshot(d,cut),rows);cf=item_cf(d,rows,cut);x=lane(d,rows,cut,m);return {'popularity':pop,'item_cf':cf,**x,'pop_als':rrf(pop,pop,x['als'],limit=100),'pop_bpr':rrf(pop,pop,x['bpr'],limit=100),'candidate_pool':rrf(pop,cf,x['als'],x['bpr'],limit=400)}
def main():
 p=argparse.ArgumentParser();p.add_argument('--csv',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4);a.out.mkdir(parents=True,exist_ok=True);d,raw=prepare(a.csv);t=d['timestamps'];u=d['users'];i=d['items'];s=np.sort(t);cuts=[int(s[int(len(s)*q)]) for q in [.7,.8,.9,.95]];val=pick(d,cuts[0],cuts[1],[],1500,'v4-strict-val');one=pick(d,cuts[2],cuts[3],[],2000,'v4-strict-one');two=pick(d,cuts[3],int(t.max())+1,u[one],2000,'v4-strict-two');manifest={'scope':'independent Amazon Musical Instruments; strict global positive chronology; first positive observation availability; 5-core selection bias','raw':raw,'positive':len(t),'users':int(u.max()),'items':int(i.max()),'cutoffs':cuts,'val':len(val),'test':[len(one),len(two)],'data_sha256':hashlib.sha256(a.csv.read_bytes()).hexdigest(),'selection_sha256':[hashlib.sha256(x.astype('<i8').tobytes()).hexdigest() for x in [val,one,two]]};(a.out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(manifest,flush=True);m=fit(d,cuts[0]);L=lanes(d,val,cuts[0],m);choices=[];dev={}
 for g in groups(d['counts'][val]):
    result={k:metrics(p[g],i[val][g])['all'].get('ndcg@10',0) for k,p in L.items() if k!='candidate_pool'};choices.append(max(result,key=result.get) if g.sum()>=30 else 'popularity');dev[str(int(g.sum()))]=result
 (a.out/'freeze.json').write_text(json.dumps({'manifest':manifest,'chosen':choices,'dev':dev,'training':m['info'],'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2));print('chosen',choices,flush=True);static=fit(d,cuts[1]);reports=[]
 for rows,cut in [(one,cuts[2]),(two,cuts[3])]:
    m=fit(d,cut);L=lanes(d,rows,cut,m);old=lane(d,rows,cut,static);L.update({k+'_static':v for k,v in old.items()});p=np.zeros((len(rows),100),np.int32)
    for g,k in zip(groups(d['counts'][rows]),choices):p[g]=L[k][g]
    L['adaptive']=p;met=cohort(d,rows,L,m['seen']);out={'n':len(rows),'cut':cut,'metrics':met,'pool_hit':float((L['candidate_pool']==i[rows,None]).any(1).mean()),'paired_adaptive_vs_pop':ci_pair(p,L['popularity'],i[rows]),'training':m['info']};reports.append(out);print(cut,{k:round(v['all']['ndcg@10'],5) for k,v in met.items()},flush=True);(a.out/'test.json').write_text(json.dumps({'manifest':manifest,'windows':reports},indent=2))
if __name__=='__main__':main()
