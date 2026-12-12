"""V5 warm-start tuning on validation ONLY; fresh standard test users."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np,torch,optuna
from recsys.standard_v4 import split,rank
from recsys.model_v4 import SASRec,full_loss
from recsys.eval_v3 import pick
from recsys.data import stable_selection
from recsys.evaluate import metrics
from recsys.eval_v2 import ci_pair

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--v4',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);z=np.load(a.data/'events.npz');d={k:z[k] for k in z.files};tr,val,test=split(d);u=d['users'];i=d['items'];t=d['timestamps'];n=len(d['first_seen']);s=np.sort(t);c=[int(s[int(len(s)*q)]) for q in [.7,.8,.9,.95]];r1=pick(d,c[2],c[3],[],2500,'v3-test1');r2=pick(d,c[3],int(t.max())+1,u[r1],2500,'v3-test2');old=stable_selection(test[~np.isin(u[test],np.r_[u[r1],u[r2]])],u,i,t,4000,'v4-test');assert hashlib.sha256(old.astype('<i8').tobytes()).hexdigest()==json.loads((a.v4/'freeze.json').read_text())['manifest']['test_sha256'];ex=np.unique(np.r_[u[r1],u[r2],u[old]]);test=test[~np.isin(u[test],ex)];val=stable_selection(val,u,i,t,2000,'v4-dev');seen=np.bincount(i[tr],minlength=n)>0;seen[0]=False;seen_t=torch.from_numpy(seen);rows=np.flatnonzero(tr&(d['counts']>0));base=SASRec(n);base.load_state_dict(torch.load(a.v4/'sasrec.pt',weights_only=True));base.eval();manifest={'scope':'same conventional per-user timing as V4; fresh users excluded from V3/V4 tests; no global temporal claim','test_n':len(test),'excluded_users':len(ex),'test_sha256':hashlib.sha256(test.astype('<i8').tobytes()).hexdigest(),'validation_n':len(val)};(a.out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(manifest,flush=True)
 def score(m,ix):
    with torch.no_grad():return m.logits(torch.from_numpy(d['history'][ix,-20:].astype('int64'))).numpy()
 def evaluate(m,ix):return rank(d,ix,lambda r:score(m,r),seen)
 baseline=metrics(evaluate(base,val),i[val])['all']['ndcg@10'];best=baseline;selected='v4';beststate={k:v.clone() for k,v in base.state_dict().items()};reports=[]
 def objective(trial):
    nonlocal best,selected,beststate
    lr=trial.suggest_categorical('lr',[.0003,.001]);wd=trial.suggest_categorical('weight_decay',[.00001,.0001]);torch.manual_seed(2050);rng=np.random.default_rng(2050);m=SASRec(n);m.load_state_dict(base.state_dict());opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=wd);hist=[]
    for e in range(2):
      m.train();order=rng.choice(rows,min(80000,len(rows)),replace=False);ls=[]
      for j in range(0,len(order),512):
        b=order[j:j+512];h=torch.from_numpy(d['history'][b,-20:].astype('int64'));target=torch.from_numpy(i[b].astype('int64'));opt.zero_grad();loss=full_loss(m,h,target,seen_t);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();ls.append(float(loss.detach()))
      m.eval();nd=metrics(evaluate(m,val),i[val])['all']['ndcg@10'];hist.append({'epoch':e+1,'loss':float(np.mean(ls)),'ndcg10':nd});print(trial.number,e+1,nd,flush=True)
      if nd>best:best=nd;selected=f'trial{trial.number}-epoch{e+1}';beststate={k:v.clone() for k,v in m.state_dict().items()}
    reports.append({'params':trial.params,'history':hist});return max(x['ndcg10'] for x in hist)
 study=optuna.create_study(direction='maximize',sampler=optuna.samplers.GridSampler({'lr':[.0003,.001],'weight_decay':[.00001,.0001]},seed=2050));study.optimize(objective,n_trials=4);m=SASRec(n);m.load_state_dict(beststate);m.eval();torch.save(beststate,a.out/'sasrec.pt');(a.out/'freeze.json').write_text(json.dumps({'manifest':manifest,'v4_val':baseline,'selected':selected,'best_val':best,'trials':reports,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2));a1=evaluate(base,test);a2=evaluate(m,test);target=i[test];out={'v4':metrics(a1,target),'v5':metrics(a2,target),'paired':ci_pair(a2,a1,target),'selected':selected};(a.out/'test.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
if __name__=='__main__':main()
