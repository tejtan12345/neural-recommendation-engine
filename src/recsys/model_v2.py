"""SASRec-inspired causal sequence encoder with content-aware two-tower retrieval."""
import torch
from torch import nn
from torch.nn import functional as F

class SequentialTower(nn.Module):
    def __init__(self,n_users,n_items,n_categories,id_dropout=.35,user_dropout=.25,sequence=True,dim=64):
        super().__init__();self.id_dropout=id_dropout;self.user_dropout=user_dropout;self.sequence=sequence;self.item_ids=nn.Embedding(n_items,dim,padding_idx=0);self.user_ids=nn.Embedding(n_users,32,padding_idx=0);self.categories=nn.Embedding(n_categories,16,padding_idx=0);self.text=nn.Sequential(nn.Linear(384,dim),nn.LayerNorm(dim));self.position=nn.Embedding(10,dim)
        self.item_net=nn.Sequential(nn.Linear(2*dim+16+2,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,dim));layer=nn.TransformerEncoderLayer(dim,4,dim_feedforward=128,dropout=.1,activation='gelu',batch_first=True,norm_first=True);self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False) if sequence else None
        self.user_net=nn.Sequential(nn.Linear(dim+32+1,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,dim));self.register_buffer('causal',torch.triu(torch.ones(10,10,dtype=torch.bool),diagonal=1),persistent=False)
    def user(self,uid,hid,htext,mask,count):
        if self.training:
            uid=uid.masked_fill(torch.rand_like(uid,dtype=torch.float)<self.user_dropout,0);hid=hid.masked_fill(torch.rand_like(hid,dtype=torch.float)<self.id_dropout,0)
        token=self.item_ids(hid)+self.text(htext);token=token*mask.unsqueeze(-1)
        if self.encoder is not None:
            token=token+self.position(torch.arange(token.shape[1],device=token.device))[None,:,:]*mask.unsqueeze(-1);seq=self.encoder(token,mask=self.causal[:token.shape[1],:token.shape[1]]);h=seq[:,-1]
        else:h=token.sum(1)/mask.sum(1,keepdim=True).clamp(min=1)
        return F.normalize(self.user_net(torch.cat([h,self.user_ids(uid),torch.log1p(count.float()).unsqueeze(1)/5],1)),dim=1)
    def item(self,iid,cat,text,price):
        if self.training:iid=iid.masked_fill(torch.rand_like(iid,dtype=torch.float)<self.id_dropout,0)
        return F.normalize(self.item_net(torch.cat([self.item_ids(iid),self.categories(cat),self.text(text),price],1)),dim=1)

def loss(u,v,targets,history,hard_vectors=None,hard_valid=None,temp=.09):
    logits=u@v.T/temp;same=targets[:,None]==targets[None,:];known=(history[:,:,None]==targets[None,None,:]).any(1);mask=(same|known)&~torch.eye(len(targets),dtype=torch.bool,device=targets.device);logits=logits.masked_fill(mask,-1e9)
    if hard_vectors is not None:
        h=torch.einsum('bd,bkd->bk',u,hard_vectors)/temp;h=h.masked_fill(~hard_valid,-1e9);logits=torch.cat([logits,h],1)
    return F.cross_entropy(logits,torch.arange(len(u),device=u.device))
