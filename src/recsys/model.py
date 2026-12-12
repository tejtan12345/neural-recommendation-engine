"""Custom PyTorch two-tower recommender. No pretrained recommendation weights."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

class TwoTower(nn.Module):
    def __init__(self,n_users,n_items,n_categories,id_dropout=.15,dim=64):
        super().__init__();self.id_dropout=id_dropout
        self.user_ids=nn.Embedding(n_users,32,padding_idx=0);self.item_ids=nn.Embedding(n_items,32,padding_idx=0);self.categories=nn.Embedding(n_categories,16,padding_idx=0)
        self.text_proj=nn.Linear(384,64,bias=False)
        self.user_net=nn.Sequential(nn.Linear(32+32+64+1,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,dim))
        self.item_net=nn.Sequential(nn.Linear(32+16+64+2,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,dim))
    def user(self,uid,hid,htext,mask,count):
        den=mask.sum(1,keepdim=True).clamp(min=1);hist=(self.item_ids(hid)*mask.unsqueeze(-1)).sum(1)/den
        text=self.text_proj((htext*mask.unsqueeze(-1)).sum(1)/den)
        x=torch.cat((self.user_ids(uid),hist,text,torch.log1p(count.float()).unsqueeze(1)/5),1)
        return F.normalize(self.user_net(x),dim=1)
    def item(self,iid,cat,text,price):
        if self.training and self.id_dropout:
            iid=iid.masked_fill(torch.rand_like(iid,dtype=torch.float)<self.id_dropout,0)
        z=torch.cat((self.item_ids(iid),self.categories(cat),self.text_proj(text),price),1)
        return F.normalize(self.item_net(z),dim=1)

def contrastive_loss(u,v,targets,history,logq,temperature=.08):
    logits=u@v.T/temperature-logq.unsqueeze(0)
    same=targets[:,None]==targets[None,:];known=(history[:,:,None]==targets[None,None,:]).any(1)
    ignore=(same|known)&~torch.eye(len(targets),dtype=torch.bool,device=targets.device)
    logits=logits.masked_fill(ignore,-1e9)
    return F.cross_entropy(logits,torch.arange(len(targets),device=targets.device))
