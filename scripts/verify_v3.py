import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    for d in (ROOT/'benchmarks/v3').glob('*-results'):
        f=json.loads((d/'freeze.json').read_text());
        for k,v in f['source_sha256'].items():assert hashlib.sha256((ROOT/'src/recsys'/k).read_bytes()).hexdigest()==v,k
        for name,code in [('seq-freeze.json','seq_v3.py'),('adaptive-freeze.json','adaptive_v3.py')]:
            f=json.loads((d/name).read_text());assert hashlib.sha256((ROOT/'src/recsys'/code).read_bytes()).hexdigest()==f['source_sha256' if name.startswith('seq') else 'code_sha256'],code
        print(d.name,'V3 source hashes verified')
if __name__=='__main__':main()
