"""Verify V2 source and optional trained artifact integrity; preserve the original V1 lock."""
import argparse,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--work',type=Path);a=p.parse_args();lock=json.loads((ROOT/'benchmarks/v2/test-lock.json').read_text())
 for root,entries in [(ROOT,lock['sources'])]+([(a.work,lock['artifacts'])] if a.work else []):
    for k,v in entries.items():assert digest(root/k)==v,k
    print('V2 verified',len(entries),'hashes')
 if a.work:
    import numpy as np
    x=np.load(a.work/'prepared/events.npz');v=np.load(a.work/'v2/prepared/events.npz');old=set(x['users'][x['test']])|set(x['users'][x['test_cold']]);assert not old&set(v['users'][v['test']]);assert not old&set(v['users'][v['test_cold_user']]);assert not set(v['users'][v['test']])&set(v['users'][v['test_cold_user']]);s=v['split'];t=v['timestamps'];assert all(t[s==i].max()<t[s==i+1].min() for i in range(3));manifest=json.loads((ROOT/'benchmarks/v2/split-manifest.json').read_text());
    for k,h in manifest['selection_sha256'].items():assert hashlib.sha256(v[k].astype('<i8').tobytes()).hexdigest()==h,k
    print('V2 verified chronology, test selection hashes, and zero V1/V2 test user overlap')
if __name__=='__main__':main()
