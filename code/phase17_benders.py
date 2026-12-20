import numpy as np, csv, time
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from pathlib import Path
# Two scenarios, unit transport distance; worst probability endpoints.
class Model:
 def __init__(self,seed,n,m):
  g=np.random.default_rng(seed); self.n=n; self.m=m; self.cap=g.uniform(3,8,n); self.c=g.uniform(2,8,n); self.cost=g.uniform(.2,3,(m,n)); self.dem=g.uniform(1,4,(2,m)); self.A=np.zeros((n+m,m*n+m));
  for i in range(m):
   self.A[n+i,i*n:(i+1)*n]=1; self.A[n+i,m*n+i]=1
  for j in range(n): self.A[j,j:m*n:n]=1
  self.q=np.r_[self.cost.ravel(),np.full(m,10.)]; self.calls=0
 def oracle(self,x,s):
  self.calls+=1; r=linprog(self.q,A_ub=self.A[:self.n],b_ub=self.cap*x,A_eq=self.A[self.n:],b_eq=self.dem[s],bounds=(0,None),method='highs'); assert r.success
  a=r.eqlin.marginals@self.dem[s]; b=r.ineqlin.marginals*self.cap; assert abs(a+b@x-r.fun)<1e-6; return r.fun,a,b
 def weights(self,z): return [max(0,z-.1),min(1,z+.1)]
 def solve(self,z,bank):
  n=self.n; ws=self.weights(z)
  for it in range(500):
   rows=[]; rhs=[]
   for s in range(2):
    for a,b in bank[s]:
     row=np.zeros(n+3); row[:n]=b;row[n+s]=-1;rows.append(row);rhs.append(-a)
   for p in ws:
    row=np.zeros(n+3);row[n:n+2]=[1-p,p];row[-1]=-1;rows.append(row);rhs.append(0)
   r=milp(np.r_[self.c,0,0,1],integrality=np.r_[np.ones(n),0,0,0],bounds=Bounds(np.zeros(n+3),np.r_[np.ones(n),np.full(3,np.inf)]),constraints=LinearConstraint(rows,-np.inf,rhs),options={'mip_rel_gap':0,'presolve':False}); assert r.success
   x=np.rint(r.x[:n]); vals=[]
   for s in range(2):
    v,a,b=self.oracle(x,s);vals.append(v)
    if v>r.x[n+s]+1e-7:bank[s].append((a,b))
   ub=self.c@x+max((1-p)*vals[0]+p*vals[1] for p in ws)
   if ub-r.fun<1e-5:return ub,x,it+1
  raise RuntimeError('iteration limit')
 def direct(self,z):
  n=self.n;k=len(self.q); N=n+2*k+1; rows=[]; lo=[];hi=[]
  for s in range(2):
   for j in range(n+self.m):
    row=np.zeros(N);row[n+s*k:n+(s+1)*k]=self.A[j]
    if j<n:row[j]=-self.cap[j];l=-np.inf;h=0
    else:l=h=self.dem[s,j-n]
    rows.append(row);lo.append(l);hi.append(h)
  for p in self.weights(z):
   row=np.r_[np.zeros(n),(1-p)*self.q,p*self.q,-1];rows.append(row);lo.append(-np.inf);hi.append(0)
  r=milp(np.r_[self.c,np.zeros(2*k),1],integrality=np.r_[np.ones(n),np.zeros(2*k+1)],bounds=Bounds(np.zeros(N),np.r_[np.ones(n),np.full(2*k+1,np.inf)]),constraints=LinearConstraint(rows,lo,hi),options={'mip_rel_gap':0,'presolve':False});assert r.success;return r.fun
if __name__=='__main__':
 out=[]
 for n,m in [(6,5),(12,10)]:
  for seed in range(4):
   model=Model(seed,n,m); zs=np.linspace(.05,.95,7); ref=[model.direct(z) for z in zs]
   for reuse in [False,True]:
    bank=[[],[]]; model.calls=0;t=time.perf_counter(); its=0;err=0
    for z,v in zip(zs,ref):
     if not reuse:bank=[[],[]]
     val,x,i=model.solve(z,bank);its+=i;err=max(err,abs(val-v));# retain discrepancy for audit
    out.append(dict(n=n,m=m,seed=seed,reuse=reuse,lp_calls=model.calls,iterations=its,seconds=time.perf_counter()-t,max_error=err))
 path=Path(__file__).resolve().parents[1]/'results/phase17_benders.csv'
 with path.open('w') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
 print(out)
