"""Download the real Amazon Reviews 2023 Video Games 5-core IDs and item metadata."""
import argparse, hashlib, json
from pathlib import Path
import requests
REV='2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e'
BASE=f'https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/{REV}'
ASSETS={'interactions.csv':f'{BASE}/benchmark/5core/rating_only/Video_Games.csv','metadata.jsonl':f'{BASE}/raw/meta_categories/meta_Video_Games.jsonl'}
MODEL='https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
def fetch(url,path,expected=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        temp=path.with_suffix(path.suffix+'.partial')
        with requests.get(url,stream=True,timeout=(20,180)) as r:
            r.raise_for_status()
            with temp.open('wb') as f:
                for chunk in r.iter_content(1024*1024):f.write(chunk)
        temp.replace(path)
    with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    if expected and digest!=expected:raise ValueError(f'checksum mismatch for {path}')
    print(path.name,path.stat().st_size,digest,flush=True)
    return {'url':url,'bytes':path.stat().st_size,'sha256':digest}
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--model',action='store_true');p.add_argument('--lock',type=Path);a=p.parse_args();lock=json.loads(a.lock.read_text()) if a.lock else {}
    assets=dict(ASSETS)
    if a.model:assets.update({'minilm/tokenizer.json':MODEL+'/tokenizer.json','minilm/model.onnx':MODEL+'/onnx/model.onnx'})
    record={k:fetch(u,a.data/k,lock.get(k,{}).get('sha256')) for k,u in assets.items()}
    (a.data/'asset-manifest.json').write_text(json.dumps(record,indent=2))
if __name__=='__main__':main()
