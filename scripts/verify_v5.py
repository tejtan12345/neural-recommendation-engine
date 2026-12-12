import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
 for folder,code in [('tune','tune_v5.py'),('cold','cold_v5.py'),('rerank','rerank_v5.py'),('recency','recency_v5.py')]:
    f=json.loads((ROOT/'benchmarks/v5'/folder/'freeze.json').read_text());assert hashlib.sha256((ROOT/'src/recsys'/code).read_bytes()).hexdigest()==f['source_sha256'],code
    print(folder,'V5 frozen source verified')
