"""Chronological data preparation. Catalog availability is first observed interaction, not actual launch."""
from __future__ import annotations
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
import pandas as pd
HISTORY=10
SEED=2027

def cutoffs(ts):
    s=np.sort(np.asarray(ts,dtype=np.int64)); return [int(s[int(len(s)*f)]) for f in (.70,.80,.90)]

def build_history(events, history=HISTORY):
    """Events grouped by user then by time; timestamps tied never enter each other's histories."""
    n=len(events); a=np.zeros((n,history),np.int32); counts=np.zeros(n,np.int32)
    users=events.user.to_numpy(); items=events.item.to_numpy(); ts=events.timestamp.to_numpy(); pos=0; past=[]; current=-1
    while pos<n:
        if users[pos]!=current:past=[];current=users[pos]
        end=pos+1
        while end<n and users[end]==current and ts[end]==ts[pos]:end+=1
        recent=past[-history:];a[pos:end,history-len(recent):]=recent;counts[pos:end]=len(past)
        past.extend(int(i) for i in items[pos:end]);pos=end
    return a,counts

def stable_selection(indices,users,items,ts,n,seed):
    keys=[hashlib.sha256(f'{seed}:{int(users[i])}:{int(items[i])}:{int(ts[i])}'.encode()).digest() for i in indices]
    order=sorted(range(len(indices)),key=lambda x:keys[x]);return indices[np.asarray(order[:n],dtype=int)]

def metadata(path,ids):
    wanted=set(ids);out={}
    with path.open(encoding='utf8') as f:
        for line in f:
            row=json.loads(line); k=row.get('parent_asin')
            if k not in wanted:continue
            cat=row.get('categories') or []; cat=cat[-1] if cat else row.get('main_category') or 'unknown'
            title=str(row.get('title') or '')[:300]; description=' '.join(str(x) for x in (row.get('description') or [])[:2])[:300]
            try:price=float(row.get('price'));price=price if np.isfinite(price) and price>=0 else np.nan
            except (ValueError,TypeError):price=np.nan
            out[k]=(title,description,str(cat),price)
    return pd.DataFrame([(k,*(out.get(k,('','','unknown',np.nan)))) for k in ids],columns=['asin','title','description','category','price'])

def prepare(path,out):
    out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    raw=pd.read_csv(path/'interactions.csv',dtype={'user_id':'string','parent_asin':'string','rating':'float32','timestamp':'int64'}); nraw=len(raw)
    df=raw.loc[raw.rating>=4,['user_id','parent_asin','timestamp']].sort_values(['timestamp','user_id','parent_asin'],kind='stable').drop_duplicates(['user_id','parent_asin']); del raw
    thresholds=cutoffs(df.timestamp); ids=sorted(df.parent_asin.unique());users_all=sorted(df.user_id.unique()); maps={a:i+1 for i,a in enumerate(ids)};um={a:i+1 for i,a in enumerate(users_all)}
    df['item']=df.parent_asin.map(maps).astype('int32');df['user']=df.user_id.map(um).astype('int32');df['split']=np.searchsorted(thresholds,df.timestamp.to_numpy(),side='right').astype('int8')
    df=df.sort_values(['user','timestamp','item'],kind='stable').reset_index(drop=True);h,c=build_history(df)
    u=df.user.to_numpy();i=df.item.to_numpy();t=df.timestamp.to_numpy();s=df.split.to_numpy(); train=s==0
    first=np.full(len(ids)+1,np.iinfo(np.int64).max,np.int64);np.minimum.at(first,i,t)
    seen=np.bincount(i[train],minlength=len(ids)+1)>0; user_seen=np.bincount(u[train],minlength=len(users_all)+1)>0
    train_pop=np.bincount(i[train],minlength=len(ids)+1).astype(np.float32)
    arrays={'users':u,'items':i,'timestamps':t,'split':s,'history':h,'counts':c,'first_seen':first,'item_seen':seen,'user_seen':user_seen,'train_pop':train_pop,'cutoffs':np.asarray(thresholds)}
    selections={};eligible_counts={}
    for window,name,cap in [(1,'ranker',5000),(2,'val',3000),(3,'test',5000)]:
        ix=np.flatnonzero((s==window)&(c>0)&user_seen[u]&(first[i]<t))
        # Earliest evaluable event per user, with no future labels in history. Hash sample fixed before training.
        ix=ix[np.r_[True,u[ix][1:]!=u[ix][:-1]]] if len(ix) else ix
        eligible_counts[name]=len(ix);selections[name]=stable_selection(ix,u,i,t,cap,f'{SEED}:{name}')
        cold=ix[~seen[i[ix]]];selections[name+'_cold']=stable_selection(cold,u,i,t,1500,f'{SEED}:{name}:cold')
    arrays.update(selections);np.savez_compressed(out/'events.npz',**arrays)
    df[['user','item','timestamp','split']].to_parquet(out/'interactions.parquet',index=False)
    meta=metadata(path/'metadata.jsonl',ids);meta.insert(0,'item',np.arange(1,len(meta)+1));meta.to_parquet(out/'items.parquet',index=False)
    summary={'raw_interactions':nraw,'positive_unique_interactions':len(df),'users':len(users_all),'items':len(ids),'metadata_covered':int((meta.title!='').sum()),'train_items':int(seen.sum()),'train_users':int(user_seen.sum()),'cutoffs_ms':thresholds,'split_counts':{name:int((s==j).sum()) for j,name in enumerate(['train','ranker','val','test'])},'eligible_one_per_user':eligible_counts,'selected':{k:len(v) for k,v in selections.items()},'selected_cold':{k:int((~seen[i[v]]).sum()) for k,v in selections.items()},'selection_sha256':{k:hashlib.sha256(v.astype('<i8').tobytes()).hexdigest() for k,v in selections.items()},'seconds':time.perf_counter()-start,'limitations':['Publisher 5-core cohort selected on full period (selection bias).','Metadata is 2023 snapshot; historical state and true item launch times unavailable.','Only rating >=4; deduplicate first user-item event.','Availability proxy first observed positive strictly before target; exclude first-observation events.','Warm-user evaluation; user and item IDs known for indexing only; embedding IDs unseen at train mapped to UNK.']}
    (out/'split-manifest.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prepare(a.data,a.out)
