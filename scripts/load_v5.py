"""Real loopback HTTP smoke and concurrent load test for arbitrary history API."""
import argparse,time,json,concurrent.futures
from pathlib import Path
import numpy as np,requests
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--url',default='http://127.0.0.1:8018');a=p.parse_args();z=np.load(a.data/'events.npz');h=z['history'];ix=np.flatnonzero(z['counts']>=5)[::max(1,len(h)//150)][:100];requests.get(a.url+'/health',timeout=30).raise_for_status();sample=requests.post(a.url+'/recommend',json={'history':[1,260,1196,1210],'k':10},timeout=30);sample.raise_for_status();cold=requests.post(a.url+'/recommend',json={'history':[],'k':10},timeout=30);cold.raise_for_status();assert cold.json()['mode']=='popularity';
 def call(r):
    hist=[int(i) for i in h[r,-20:] if i];t=time.perf_counter();resp=requests.post(a.url+'/recommend',json={'history':hist,'k':10},timeout=30);ms=(time.perf_counter()-t)*1000;resp.raise_for_status();j=resp.json();ids=[x['movie_id'] for x in j['recommendations']];assert not set(ids)&set(hist);return ms,len(ids),j['mode']
 t=time.perf_counter()
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(call,ix))
 wall=time.perf_counter()-t;out={'scope':'local HTTP, arbitrary MovieLens history inputs, ONNX raw neural inference plus ranking, no response cache','n':len(rows),'workers':4,'success':len(rows),'ten_results':sum(r[1]==10 for r in rows),'rps':len(rows)/wall,'client_p50_ms':float(np.percentile([r[0] for r in rows],50)),'client_p99_ms':float(np.percentile([r[0] for r in rows],99)),'example':sample.json(),'empty_history_mode':cold.json()['mode']};a.output.write_text(json.dumps(out,indent=2));print(out)
