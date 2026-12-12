import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
 for f,code in [('standard','standard_v4.py'),('strict','strict_v4.py'),('strict-seq','strict_seq_v4.py')]:
    x=json.loads((ROOT/'benchmarks/v4'/f/'freeze.json').read_text());assert hashlib.sha256((ROOT/'src/recsys'/code).read_bytes()).hexdigest()==x['source_sha256'],code
    print(f,'V4 frozen source verified')
