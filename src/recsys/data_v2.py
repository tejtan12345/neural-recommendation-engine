"""A later train window and fresh, user-disjoint evaluation. V1 artifacts are not modified."""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
from recsys.data import stable_selection,SEED

def main():
 p=argparse.ArgumentParser();p.add_argument('--v1',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);z=np.load(a.v1/'events.npz');d={k:z[k] for k in z.files};t=d['timestamps'];u=d['users'];i=d['items'];s=np.sort(t);cut=np.asarray([int(s[int(len(s)*f)]) for f in (.8,.85,.9)]);split=np.searchsorted(cut,t,side='right').astype('int8');train=split==0;seen=np.bincount(i[train],minlength=len(d['item_seen']))>0;us=np.bincount(u[train],minlength=len(d['user_seen']))>0;old_test_users=set(u[d['test']].tolist())|set(u[d['test_cold']].tolist());exclude=np.isin(u,list(old_test_users));d.update({'split':split,'cutoffs':cut,'item_seen':seen,'user_seen':us,'train_pop':np.bincount(i[train],minlength=len(seen)).astype('float32')});eligible={};selected={}
 for name,window,warm,cap in [('ranker',1,True,5000),('val',2,True,3000),('test',3,True,5000),('test_cold_user',3,False,2000)]:
    ix=np.flatnonzero((split==window)&(d['counts']>0)&(d['first_seen'][i]<t)&(us[u]==warm)&(~exclude if window==3 else True));ix=ix[np.r_[True,u[ix][1:]!=u[ix][:-1]]] if len(ix) else ix;eligible[name]=len(ix);selected[name]=stable_selection(ix,u,i,t,cap,f'v2:{SEED}:{name}')
 # No V1 test users are permitted; verify before training.
 assert not set(u[selected['test']])&old_test_users and not set(u[selected['test_cold_user']])&old_test_users
 d.update(selected);np.savez_compressed(a.out/'events.npz',**d);shutil.copy2(a.v1/'items.parquet',a.out/'items.parquet');shutil.copy2(a.v1/'text.npy',a.out/'text.npy');manifest={'scope':'80/5/5/10 global chronological split; no users assessed in V1 main/cold test samples; warm-user and separate cold-user cohorts; same V1 dataset, not a new external dataset','cutoffs_ms':cut.tolist(),'split_counts':{str(j):int((split==j).sum()) for j in range(4)},'eligible':eligible,'selected':{k:len(v) for k,v in selected.items()},'cold_items':{k:int((~seen[i[v]]).sum()) for k,v in selected.items()},'v1_test_user_exclusions':len(old_test_users),'train_items':int(seen.sum()),'train_users':int(us.sum()),'selection_sha256':{k:hashlib.sha256(v.astype('<i8').tobytes()).hexdigest() for k,v in selected.items()}};(a.out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2),flush=True)
if __name__=='__main__':main()
