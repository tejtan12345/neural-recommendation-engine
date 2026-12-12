"""Verify released source hashes and, optionally, the prepared local data/model artifacts."""
import argparse,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path);a=p.parse_args();lock=json.loads((ROOT/'benchmarks/test-lock.json').read_text());rules=[(ROOT,lock['source_sha256'])];
    if a.work:rules.append((a.work,lock['trained_artifact_sha256']))
    for base,hashes in rules:
        for name,expected in hashes.items():
            if digest(base/name)!=expected:raise SystemExit(f'Hash mismatch: {name}')
        print(f'Verified {len(hashes)} hashes')
    if a.work:
        import numpy as np
        z=np.load(a.work/'prepared/events.npz');s=z['split'];t=z['timestamps'];assert all(t[s==i].max()<t[s==i+1].min() for i in range(3));manifest=json.loads((ROOT/'benchmarks/split-manifest.json').read_text());
        for name,expected in manifest['selection_sha256'].items():assert hashlib.sha256(z[name].astype('<i8').tobytes()).hexdigest()==expected
        print('Verified all chronological splits and query selection hashes')
if __name__=='__main__':main()
