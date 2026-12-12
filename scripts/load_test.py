"""Actual loopback HTTP client load test; no model/server mocked."""
import argparse,concurrent.futures,json,time
from pathlib import Path
import numpy as np
import requests

def main():
 p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:8016');p.add_argument('--output',type=Path,required=True);p.add_argument('--requests',type=int,default=100);p.add_argument('--workers',type=int,default=4);a=p.parse_args();ids=requests.get(a.url+'/sample',timeout=60).json()['event_indices'];warm=requests.post(a.url+'/recommend',json={'event_index':ids[0]},timeout=60);warm.raise_for_status()
 def call(i):
    t=time.perf_counter();r=requests.post(a.url+'/recommend',json={'event_index':ids[i%len(ids)],'k':10},timeout=90);ms=(time.perf_counter()-t)*1000;r.raise_for_status();j=r.json();return {'client_ms':ms,'server_ms':j['timing_ms']['total'],'count':len(j['recommendations']),'exact_fallback':j['exact_fallback']}
 start=time.perf_counter()
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(call,range(a.requests)))
 wall=time.perf_counter()-start;report={'scope':'local loopback replay recommendation API; warm process, no response cache, includes ONNX + FAISS + causal rolling stats + XGBoost','requests':a.requests,'workers':a.workers,'successful':len(rows),'ten_results':sum(r['count']==10 for r in rows),'exact_fallbacks':sum(r['exact_fallback'] for r in rows),'rps':len(rows)/wall,'wall_seconds':wall,'client_ms':{f'p{i}':float(np.percentile([r['client_ms'] for r in rows],i)) for i in (50,95,99)},'server_ms':{f'p{i}':float(np.percentile([r['server_ms'] for r in rows],i)) for i in (50,95,99)},'rows':rows};a.output.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
if __name__=='__main__':main()
