"""V3 history-only Transformer with content-aware item IDs, length ablation and chronological refresh."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
from recsys.data import build_history
from recsys.eval_v3 import pick,snapshot,cohort
from recsys.evaluate import retrieve,metrics
from recsys.collab_v3 import sample_triples

class SessionTower(nn.Module):
    def __init__(self,n,features,length,dim=32):
        super().__init__();self.ids=nn.Embedding(n,dim,padding_idx=0);self.content=nn.Linear(features,dim,bias=False);self.pos=nn.Embedding(length,dim);self.attn=nn.TransformerEncoder(nn.TransformerEncoderLayer(dim,4,dim*2,.1,batch_first=True,norm_first=True),1,enable_nested_tensor=False);self.register_buffer('mask',torch.triu(torch.ones(length,length,dtype=torch.bool),1),persistent=False)
    def item(self,ids,text,seen):
        idx=ids.masked_fill(~seen[ids],0)
        if self.training:idx=idx.masked_fill(torch.rand_like(idx,dtype=torch.float)<.4,0)
        return F.normalize(self.ids(idx)+self.content(text[ids]),dim=-1)
    def user(self,h,text,seen):
        x=self.item(h,text,seen)*(h!=0).unsqueeze(-1);x=x+self.pos(torch.arange(h.shape[1]))*(h!=0).unsqueeze(-1);return F.normalize(self.attn(x,mask=self.mask)[...,-1,:],dim=-1)

def fit(d,content,cut,length,epochs=3):
    torch.manual_seed(2031);rng=np.random.default_rng(2031);idx=np.flatnonzero((d['timestamps']<cut)&(d['counts']>0));seen=np.bincount(d['items'][idx],minlength=len(d['first_seen']))>0;seen_t=torch.from_numpy(seen);txt=torch.from_numpy(content);m=SessionTower(len(seen),content.shape[1],length);opt=torch.optim.AdamW(m.parameters(),lr=.001);losses=[]
    for ep in range(epochs):
        m.train();ls=[];rows=rng.choice(idx,min(30000,len(idx)),replace=False)
        for j in range(0,len(rows),256):
            b=rows[j:j+256];h=d['history'][b,-length:];target=d['items'][b];batch=torch.from_numpy(h.astype('int64'));ii=torch.from_numpy(target.astype('int64'));u=m.user(batch,txt,seen_t);v=m.item(ii,txt,seen_t);logits=u@v.T/.08;mask=(ii[:,None]==ii[None,:])|(batch[:,:,None]==ii[None,None,:]).any(1);mask&=~torch.eye(len(b),dtype=torch.bool);loss=F.cross_entropy(logits.masked_fill(mask,-1e9),torch.arange(len(b)));opt.zero_grad();loss.backward();opt.step();ls.append(float(loss.detach()))
        losses.append(float(np.mean(ls)))
    m.eval();return m,txt,seen_t,{'loss':losses,'epochs':epochs,'targets_per_epoch':min(30000,len(idx)),'history_length':length}

def predict(d,rows,model,txt,seen,length):
    with torch.no_grad():V=model.item(torch.arange(len(seen)),txt,seen).numpy()
    def score(ix):
        with torch.no_grad():q=model.user(torch.from_numpy(d['history'][ix,-length:].astype('int64')),txt,seen).numpy()
        return q@V.T
    return retrieve(d,rows,score)[0]

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['amazon','movielens'],required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(3);a.out.mkdir(parents=True,exist_ok=True);w=a.work;exclude=[]
 if a.dataset=='amazon':
    z=np.load(w/'prepared/events.npz');d={k:z[k] for k in z.files};v=np.load(w/'v2/prepared/events.npz');exclude=np.unique(np.r_[d['users'][d['test']],d['users'][d['test_cold']],v['users'][v['test']],v['users'][v['test_cold_user']]]);content=np.load(w/'prepared/text.npy');d['history'],d['counts']=build_history(pd.DataFrame({'user':d['users'],'item':d['items'],'timestamp':d['timestamps']}),50)
 else:
    z=np.load(w/'v3/movielens/events.npz');d={k:z[k] for k in z.files};content=np.load(w/'v3/movielens/content.npy')
 t=d['timestamps'];s=np.sort(t);cuts=[int(s[int(len(s)*q)]) for q in [.7,.8,.9,.95]];val=pick(d,cuts[0],cuts[1],[],1200,'v3-val');r1=pick(d,cuts[2],cuts[3],exclude,2500,'v3-test1');r2=pick(d,cuts[3],int(t.max())+1,np.unique(np.r_[np.asarray(exclude,dtype=int),d['users'][r1]]),2500,'v3-test2');trials=[]
 for length in [20,50]:
    m,txt,seen,info=fit(d,content,cuts[0],length);pr=predict(d,val,m,txt,seen,length);me=metrics(pr,d['items'][val]);trials.append({'length':length,'training':info,'validation':me});print(a.dataset,length,me['all']['ndcg@10'],flush=True)
 best=max(trials,key=lambda x:x['validation']['all']['ndcg@10'])['length'];(a.out/'seq-freeze.json').write_text(json.dumps({'selected_length':best,'trials':trials,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2));reports=[]
 for rows,cut in [(r1,cuts[2]),(r2,cuts[3])]:
    m,txt,seen,info=fit(d,content,cut,best);pr=predict(d,rows,m,txt,seen,best);me=cohort(d,rows,{'session_transformer':pr},seen.numpy());reports.append({'cutoff':cut,'n':len(rows),'metrics':me,'training':info});print(a.dataset,cut,me['session_transformer']['all'],flush=True);(a.out/'seq-test.json').write_text(json.dumps({'selected_length':best,'windows':reports},indent=2))
if __name__=='__main__':main()
