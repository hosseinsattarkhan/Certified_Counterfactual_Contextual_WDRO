import numpy as np,pandas as pd,time
from phase111 import Solver
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from pathlib import Path
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import phase111
_original=phase111.milp
def limited(*a,**kw):
 kw["options"]={**kw.get("options",{}),"time_limit":120};return _original(*a,**kw)
phase111.milp=limited
class Adaptive(Solver):
 def __init__(self,*args):super().__init__(*args);self.archive=[{} for _ in range(self.S)];self.policy='all';self.k=8;self.model=None;self.samples=[];self.last=np.zeros(self.n)
 def qvals(self,x):
  key=tuple(x)
  if key not in self.qcache:
   v=[]
   for s in range(self.S):
    q,a,b=self.oracle(x,s);v.append(q);self.archive[s][key]=(a,b)
   self.qcache[key]=np.array(v)
  for s in range(self.S):
   a,b=self.archive[s][key]
   if not any(abs(a-aa)<1e-9 and np.max(abs(b-bb))<1e-9 for aa,bb in self.bank[s]):self.bank[s].append((a,b))
  return self.qcache[key]
 def sep(self,z,reuse=True):
  self.bank=[[] for _ in range(self.S)]; candidates=[]
  for s,bank in enumerate(self.archive):
   entries=list(bank.items()); F=np.array([[self.n,self.S,s/self.S,a,b@self.last,np.linalg.norm(b),np.mean(np.abs(np.array(key)-self.last)),(self.a+self.B@z)[s],len(bank)] for key,(a,b) in entries])
   if not entries:continue
   if self.policy=='all':idx=np.arange(len(entries))
   elif self.policy=='recent':idx=np.arange(max(0,len(entries)-self.k),len(entries))
   elif self.policy=='random':idx=np.random.default_rng(42).permutation(len(entries))[:self.k]
   elif self.policy=='score':idx=np.argsort(F[:,3]+F[:,4])[-self.k:]
   else:idx=np.argsort(self.model.predict(F))[-self.k:]
   self.bank[s]=[entries[i][1] for i in idx];candidates.extend((s,a,b,f) for (key,(a,b)),f in zip(entries,F))
  v,x=super().sep(z,True);q=self.qvals(x)
  for s,a,b,f in candidates:self.samples.append((f,max(0.,q[s]-a-b@x)))
  self.last=x;return v,x
 def pieces(self,x):return super().pieces(x)
def run():
 rows=[];train=[];root=Path(__file__).resolve().parents[1]/'results';t0=time.perf_counter()
 D=np.load(root/'phase112_training.npz');X,y=D['X'],D['y']
 models={**{f'ridge{a}':make_pipeline(StandardScaler(),Ridge(alpha=a)) for a in [.01,10,100]},**{f'svr{c}':make_pipeline(StandardScaler(),SVR(C=c)) for c in [1,10]},**{f'gb{lr}':GradientBoostingRegressor(n_estimators=60,learning_rate=lr,max_depth=2,random_state=0) for lr in [.05,.1]},'knn':make_pipeline(StandardScaler(),KNeighborsRegressor(5)),'mlp16':make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(16,),max_iter=500,random_state=0)),'extra100':ExtraTreesRegressor(n_estimators=100,max_depth=8,random_state=0),'rf100':RandomForestRegressor(n_estimators=100,max_depth=8,random_state=0)}
 for m in models.values():m.fit(X,y)
 print('training',len(y),time.perf_counter()-t0,flush=True)
 for n,m,S in [(20,6,5),(30,7,6),(40,8,7)]:
  for seed in [41]:
   base=Solver(seed,n,m,S);target=base.direct2(np.zeros(2))[1];ref=None
   for policy,k in [('all',0)]+[(p,k) for p in ['recent','random','score',*models] for k in [4,12]]:
    M=Adaptive(seed,n,m,S);M.policy=policy;M.k=k;M.model=models.get(policy);t=time.perf_counter();d,z,o,s,b=M.search(target,'reuse');elapsed=time.perf_counter()-t
    if policy=='all':ref=d
    assert (d is None and ref is None) or (d is not None and ref is not None and abs(d-ref)<1e-6),(policy,k,d,ref)
    calls=M.calls;masters=M.master
    if z is not None:assert min(M.pieces(target)@np.r_[1,z])-M.direct2(z)[0]<=.050001
    rows.append(dict(n=n,S=S,seed=seed,policy=policy,k=k,distance=d,seconds=elapsed,lp=calls,milp=masters,outer=o,rivals=b));pd.DataFrame(rows).to_csv(root/'phase113.csv',index=False)
   print(n,seed,flush=True)
if __name__=='__main__':run()
