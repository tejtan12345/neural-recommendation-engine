import argparse,hashlib
from pathlib import Path
import requests
URL='https://files.grouplens.org/datasets/movielens/ml-1m.zip'
SHA='a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20'
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True)
 if not a.out.exists():
    r=requests.get(URL,timeout=120);r.raise_for_status();a.out.write_bytes(r.content)
 assert hashlib.sha256(a.out.read_bytes()).hexdigest()==SHA,'MovieLens archive mismatch';print('Verified MovieLens 1M SHA-256')
