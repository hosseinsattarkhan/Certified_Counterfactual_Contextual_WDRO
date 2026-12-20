"""Certified rival prediction: never discard cuts; ML only orders cached rivals."""
import numpy as np, time, csv
from pathlib import Path
from scipy.optimize import linprog
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from phase111 import Solver
class Next(Solver):
 def __init__(self,*args):
  super().__init__(*args); self.history=[]; self.rivals={}; self.skips=0
 def search_next(self,target,z0,policy):
  T=self.pieces(target); seen={}; outer=0
  while True:
   best=None
   for a in T:
    A=[[1,1,0,0],[1,0,-1,0],[-1,0,-1,0],[0,1,0,-1],[0,-1,0,-1]]; b=[1,z0[0],-z0[0],z0[1],-z0[1]]
    for L in seen.values():
     for l in L:A.append([*(a[1:]-l[1:]),0,0]);b.append(.05-a[0]+l[0])
    outer+=1;r=linprog([0,0,1,1],A_ub=A,b_ub=b,bounds=(0,None),method='highs')
    if r.status not in (0,2):raise RuntimeError(r.message)
    if r.success and (best is None or r.fun<best.fun):best=r
   if best is None:return None,outer
   z=best.x[:2]; u=np.r_[1,z]; t=min(T@u); keys=list(self.rivals); order=[]
   if policy=='exact_rank':order=sorted(keys,key=lambda k:min(self.rivals[k]@u))
   if policy=='recent':order=keys[::-1]
   if policy in ('knn','tree') and self.history:
    X,y=zip(*self.history); model=KNeighborsClassifier(n_neighbors=min(3,len(y))) if policy=='knn' else DecisionTreeClassifier(max_depth=4,random_state=0)
    model.fit(X,y); order=[keys[int(i)] for i in model.classes_[np.argsort(-model.predict_proba([z])[0])]]
   chosen=None
   for k in order:
    if k not in seen and t-min(self.rivals[k]@u)>.0500002:chosen=k;self.skips+=1;break
   if chosen is None:
    v,x=self.sep(z,True)
    if t-v<=.0500002:return float(best.fun),outer
    chosen=tuple(x)
    if chosen not in self.rivals:self.rivals[chosen]=self.pieces(x)
    self.history.append((z.copy(),list(self.rivals).index(chosen)))
   if chosen in seen:raise RuntimeError('repeated rival')
   seen[chosen]=self.rivals[chosen]
def main():
 rows=[]
 for seed in range(3):
  ref=None
  for policy in ['baseline','recent','exact_rank','knn','tree']:
   M=Next(seed,8,5,4);target=M.sep(np.zeros(2))[1];M.calls=M.master=0;g=np.random.default_rng(seed);t=time.perf_counter();ds=[];outer=0
   for z in g.dirichlet([1,1,1],size=8)[:,:2]:
    d,o=M.search_next(target,z,policy);ds.append(d);outer+=o
   if ref is None:ref=ds
   assert all((a is None and b is None) or (a is not None and b is not None and abs(a-b)<1e-6) for a,b in zip(ds,ref))
   rows.append(dict(seed=seed,policy=policy,seconds=time.perf_counter()-t,lp=M.calls,milp=M.master,outer=outer,skips=M.skips,match=True));print(rows[-1],flush=True)
 p=Path(__file__).resolve().parents[1]/'results/phase115.csv'
 with p.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
