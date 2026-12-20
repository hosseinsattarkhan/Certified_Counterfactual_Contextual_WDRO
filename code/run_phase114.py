"""Run from 05_Implementation. Each completed policy/seed is checkpointed."""
import argparse, csv, json, time, traceback, random, os
from pathlib import Path
import numpy as np
import phase111, phase19
from phase113 import Adaptive, _original
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from scipy.optimize import linprog

class Experiment(Adaptive):
    def search_at(self,target,z0):
        T=self.pieces(target); seen={}; outer=0
        while True:
            best=None
            for a in T:
                A=[[1,1,0,0],[1,0,-1,0],[-1,0,-1,0],[0,1,0,-1],[0,-1,0,-1]]
                b=[1,z0[0],-z0[0],z0[1],-z0[1]]
                for L in seen.values():
                    for l in L: A.append([*(a[1:]-l[1:]),0,0]); b.append(.05-a[0]+l[0])
                outer+=1; r=linprog([0,0,1,1],A_ub=A,b_ub=b,bounds=(0,None),method='highs')
                if r.status not in (0,2): raise RuntimeError(r.message)
                if r.success and (best is None or r.fun<best.fun): best=r
            if best is None:return None,None,outer,len(seen)
            z=best.x[:2]; v,x=self.sep(z,True)
            if min(T@np.r_[1,z])-v<=.0500002:return float(best.fun),z,outer,len(seen)
            if tuple(x) in seen:raise RuntimeError('Repeated violating competitor')
            seen[tuple(x)]=self.pieces(x)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--sizes',nargs='+',type=int,default=[30,50,100]);p.add_argument('--scenarios',nargs='+',type=int,default=[5,10]);p.add_argument('--seeds',type=int,default=10);p.add_argument('--requests',type=int,default=10);p.add_argument('--budgets',nargs='+',type=int,default=[4,12,32]);p.add_argument('--limit',type=float,default=0,help='seconds per MILP; zero means no time limit');p.add_argument('--quick',action='store_true');p.add_argument('--retry-errors',action='store_true');p.add_argument('--out',default='phase114_local');a=p.parse_args()
    def solve(*args,**kw):
        opts=dict(kw.get('options',{}));opts.pop('time_limit',None)
        if a.limit>0:opts['time_limit']=a.limit
        kw['options']=opts;return _original(*args,**kw)
    phase111.milp=phase19.milp=solve
    root=Path(__file__).resolve().parents[1]/'results'; out=root/a.out;out.mkdir(parents=True,exist_ok=True)
    config=vars(a).copy();config.pop('retry_errors'); cfg=out/'config.json'
    if cfg.exists() and json.loads(cfg.read_text())!=config:raise SystemExit('Use a new --out for changed settings')
    cfg.write_text(json.dumps(config,indent=2)); D=np.load(root/'phase112_training.npz'); X,y=D['X'],D['y']
    scaled=lambda m:make_pipeline(StandardScaler(),m)
    models={**{f'ridge_{v}':scaled(Ridge(alpha=v)) for v in [.01,1,100]},**{f'svr_{v}':scaled(SVR(C=v)) for v in [1,10,100]},**{f'tree_{v}':DecisionTreeRegressor(max_depth=v,random_state=0) for v in [3,8]},**{f'rf_{v}':RandomForestRegressor(n_estimators=v,max_depth=8,random_state=0,n_jobs=1) for v in [50,200]},**{f'extra_{v}':ExtraTreesRegressor(n_estimators=v,max_depth=8,random_state=0,n_jobs=1) for v in [50,200]},**{f'gb_{v}':GradientBoostingRegressor(n_estimators=100,learning_rate=v,random_state=0) for v in [.03,.1]},'hist':HistGradientBoostingRegressor(random_state=0),'knn':scaled(KNeighborsRegressor(5)),**{f'mlp_{v}':scaled(MLPRegressor(hidden_layer_sizes=(v,),max_iter=2000,random_state=0)) for v in [16,64]}}
    if a.quick:models={k:models[k] for k in ['ridge_100','tree_3']}
    training={}
    for k,m in models.items():t=time.perf_counter();m.fit(X,y);training[k]=time.perf_counter()-t
    (out/'training_seconds.json').write_text(json.dumps(training,indent=2))
    policies=[('all',0)]+[(k,b) for k in ['recent','random','score',*models] for b in a.budgets]
    path=out/'runs.jsonl'; done={}
    if path.exists():
        for line in path.read_text().splitlines():
            try:r=json.loads(line);done[tuple(r['key'])]=r
            except json.JSONDecodeError:pass
    def save(r):
        with path.open('a') as f:f.write(json.dumps(r,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
        done[tuple(r['key'])]=r;print(r,flush=True)
    for n in a.sizes:
      for S in a.scenarios:
       for seed in range(1000,1000+a.seeds):
        m=max(5,n//4);g=np.random.default_rng(seed);contexts=[np.array([.7,.2])]+list(g.dirichlet([1,1,1],size=max(0,a.requests-1))[:,:2]); order=policies[1:].copy();random.Random(seed).shuffle(order)
        for policy,k in [policies[0],*order]:
         key=(n,S,seed,policy,k)
         if key in done and (done[key]['status']=='ok' or not a.retry_errors):continue
         try:
          M=Experiment(seed,n,m,S);M.policy=policy;M.k=k;M.model=models.get(policy);t=time.perf_counter();target=M.sep(np.zeros(2))[1];setup=time.perf_counter()-t; M.calls=0;M.master=0; rows=[];t=time.perf_counter()
          for z0 in contexts:
           d,z,o,b=M.search_at(target,z0);rows.append(dict(distance=d,z=None if z is None else z.tolist(),outer=o,rivals=b));M.samples.clear()
          elapsed=time.perf_counter()-t; lp=M.calls;milp=M.master
          ref=done.get((n,S,seed,'all',0)); match=None
          if ref and ref['status']=='ok':match=all((x['distance'] is None and y['distance'] is None) or (x['distance'] is not None and y['distance'] is not None and abs(x['distance']-y['distance'])<=1e-6) for x,y in zip(rows,ref['requests']))
          save(dict(key=key,status='ok',seconds=elapsed,setup_seconds=setup,lp=lp,milp=milp,match=match,requests=rows))
         except Exception as e:save(dict(key=key,status='error',error=repr(e),traceback=traceback.format_exc()))
    print('Finished:',path)
if __name__=='__main__':main()
