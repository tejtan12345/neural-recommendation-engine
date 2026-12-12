"""Controlled V4 neural recovery: small initialization, raw tied logits, full catalog masking."""
import torch
from torch import nn
from torch.nn import functional as F

class SASRec(nn.Module):
    def __init__(self,n,length=20,dim=64,dropout=.1):
        super().__init__();self.items=nn.Embedding(n,dim,padding_idx=0);self.pos=nn.Embedding(length,dim);self.norm=nn.LayerNorm(dim);self.drop=nn.Dropout(dropout);self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(dim,4,dim*2,dropout,batch_first=True,norm_first=True),1,enable_nested_tensor=False);self.register_buffer('mask',torch.triu(torch.ones(length,length,dtype=torch.bool),1),persistent=False);nn.init.normal_(self.items.weight,std=.02);nn.init.normal_(self.pos.weight,std=.02);self.items.weight.data[0].zero_()
    def forward(self,h):
        x=self.items(h)+self.pos(torch.arange(h.shape[1]));x=x.masked_fill((h==0).unsqueeze(-1),0);return self.norm(self.encoder(self.drop(x),mask=self.mask)[...,-1,:])
    def logits(self,h):return self(h)@self.items.weight.T

def full_loss(model,h,t,seen):
    logits=model.logits(h);logits=logits.masked_fill(~seen[None,:],-1e9);return F.cross_entropy(logits,t)
