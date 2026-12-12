"""Descriptive temporal drift report. No evaluation scores or model selection here."""
import argparse,json
from pathlib import Path
import numpy as np

def js(a,b):
    a=a/a.sum();b=b/b.sum();m=(a+b)/2
    def kl(p,q):
        ix=p>0;return float((p[ix]*np.log2(p[ix]/q[ix])).sum())
    return (kl(a,m)+kl(b,m))/2
def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();d=np.load(a.data/'events.npz');i=d['items'];s=d['split'];n=len(d['item_seen']);train=np.bincount(i[s==0],minlength=n).astype(float);out={}
 for window,name in [(0,'train'),(1,'ranker'),(2,'validation'),(3,'test_period')]:
    x=i[s==window];count=np.bincount(x,minlength=n).astype(float);out[name]={'events':len(x),'unique_items':int((count>0).sum()),'cold_item_event_fraction':float((~d['item_seen'][x]).mean()),'item_frequency_js_divergence_bits_vs_train':js(train,count)}
 a.output.write_text(json.dumps({'scope':'offline monitoring, item-frequency Jensen-Shannon divergence and cold event cohort drift; not an online monitoring service','windows':out},indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
