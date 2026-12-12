import argparse,hashlib
from pathlib import Path
import requests
URL='https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e/benchmark/5core/rating_only/Musical_Instruments.csv'
SHA='e68320657122371f11839c3be69de0d0543bacebb0b1ede26d645724df19f87e'
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True)
 if not a.out.exists():
  r=requests.get(URL,timeout=180);r.raise_for_status();a.out.write_bytes(r.content)
 assert hashlib.sha256(a.out.read_bytes()).hexdigest()==SHA;print('Verified Amazon Musical Instruments 5-core CSV')
