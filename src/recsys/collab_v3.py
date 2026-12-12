"""V3 BPR and LightGCN train-only graph; timestamp-aware negative sampling."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.sparse import coo_matrix

class Collaborative(nn.Module):
    def __init__(self,users,items,dim=32,layers=0):
        super().__init__();self.users=users;self.items=items;self.layers=layers;self.emb=nn.Embedding(users+items,dim);nn.init.normal_(self.emb.weight,std=.1)
    def vectors(self,adj=None):
        h=self.emb.weight;all_h=[h]
        for _ in range(self.layers):h=torch.sparse.mm(adj,h);all_h.append(h)
        z=torch.stack(all_h).mean(0);return z[:self.users],z[self.users:]

def graph(u,i,nu,ni):
    x=np.r_[u,nu+i];y=np.r_[nu+i,u];n=nu+ni;degree=np.bincount(x,minlength=n);val=1/np.sqrt(degree[x]*degree[y]);return torch.sparse_coo_tensor(torch.from_numpy(np.vstack([x,y]).astype(np.int64)),torch.from_numpy(val.astype(np.float32)),(n,n)).coalesce()

def sample_triples(d,idx,count,rng):
    ix=rng.choice(idx,size=count,replace=count>len(idx));u=d['users'][ix];p=d['items'][ix];t=d['timestamps'][ix];h=d['history'][ix];ni=len(d['first_seen']);neg=rng.integers(1,ni,size=count);valid=np.zeros(count,bool)
    for _ in range(30):
        valid=(d['first_seen'][neg]<t)&(neg!=p)&~(h==neg[:,None]).any(1)
        if valid.all():break
        neg[~valid]=rng.integers(1,ni,size=(~valid).sum())
    return u[valid],p[valid],neg[valid]

def train(d,cut,kind,dim=32,lr=.015,epochs=6,seed=2030):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);u=d['users'];i=d['items'];idx=np.flatnonzero(d['timestamps']<cut);nu=int(u.max())+1;ni=len(d['first_seen']);m=Collaborative(nu,ni,dim,2 if kind=='lightgcn' else 0);adj=graph(u[idx],i[idx],nu,ni) if m.layers else None;opt=torch.optim.Adam(m.parameters(),lr=lr);losses=[];n_samples=0
    for e in range(epochs * (12 if kind=='bpr' else 4)):
        a,b,c=sample_triples(d,idx,min(len(idx),8192 if kind=='bpr' else 45000),rng);n_samples+=len(a);av,bv,cv=map(torch.from_numpy,(a.astype('int64'),b.astype('int64'),c.astype('int64')));opt.zero_grad();U,V=m.vectors(adj);x=(U[av]*(V[bv]-V[cv])).sum(1);loss=F.softplus(-x).mean()+1e-4*(m.emb.weight.square().mean());loss.backward();opt.step();losses.append(float(loss.detach()))
    with torch.no_grad():U,V=m.vectors(adj);U=U.numpy().copy();V=V.numpy().copy()
    us=np.bincount(u[idx],minlength=nu)>0;seen=np.bincount(i[idx],minlength=ni)>0;U[~us]=0;V[~seen]=0
    return U,V,{'loss':losses,'samples':n_samples,'train_events':len(idx),'parameters':sum(p.numel() for p in m.parameters()),'kind':kind,'dim':dim,'lr':lr,'epochs':epochs},seen,us
