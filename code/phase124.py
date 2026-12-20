"""Integrated partial rival certificates; exact fallback; resumable paired benchmark."""
import argparse,json,time,itertools
from pathlib import Path
import numpy as np
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from sklearn.linear_model import Ridge
from phase111 import Solver
from phase117 import robust
class Certified(Solver):
 def __init__(self,*args):
  super().__init__(*args);self.rivals={};self.partial={};self.data=[];self.skips=0;self.outer=0
 def sep(self,z,reuse=True):
  if not reuse:self.bank=[[] for _ in range(self.S)]
  n,S=self.n,self.S;N=n+2*S+1;w=self.a+self.B@z
  for _ in range(500):
   A=[];b=[]
   for s in range(S):
    for a,v in self.bank[s]:
     row=np.zeros(N);row[:n]=v;row[n+s]=-1;A.append(row);b.append(-a)
   for i,j in itertools.product(range(S),repeat=2):
    row=np.zeros(N);row[n+j]=1;row[n+S]=-self.d[i,j];row[n+S+1+i]=-1;A.append(row);b.append(0)
   self.master+=1;r=milp(np.r_[self.c,np.zeros(S),self.r,w],integrality=np.r_[np.ones(n),np.zeros(N-n)],bounds=Bounds(np.zeros(N),np.r_[np.ones(n),np.full(N-n,np.inf)]),constraints=LinearConstraint(A,-np.inf,b),options={'presolve':False,'mip_rel_gap':0});assert r.success
   x=np.rint(r.x[:n]);q=self.qvals(x);v=min(self.pieces(x)@np.r_[1,z]);
   if v-r.fun<1e-7:
    self.last_forward_lb=float(r.mip_dual_bound);return v,x
   # cached decisions may need cuts restored in cold mode
   if not reuse:
    for s in range(S):
     if q[s]>r.x[n+s]+1e-8:
      _,a,b=self.oracle(x,s);self.bank[s].append((a,b))
  raise RuntimeError('limit')
 def lines_q(self,x,q):
  ls={0.}
  for i,j,k in itertools.product(range(self.S),repeat=3):
   d=self.d[i,j]-self.d[i,k]
   if d and (v:=(q[j]-q[k])/d)>0:ls.add(v)
  return np.array([np.r_[self.c@x+self.r*l+self.a@a,self.B.T@a] for l in sorted(ls) for a in [np.max(q[None,:]-l*self.d,axis=1)]])
 def screen(self,k,z,t):
  x=np.array(k);u,done=self.partial.setdefault(k,(10*self.dem.sum(axis=1),set()));l=np.array([max([0.]+[a+b@x for a,b in bank]) for bank in self.bank]);
  if np.any(l>u+1e-8):raise RuntimeError("inconsistent scenario bounds")
  if np.any(l>u):return None,0
  count=0
  for s in list(np.argsort(-(u-l)))+[None]:
   if self.c@x+robust(self,u,z)<t-.0500003:return self.lines_q(x,u),count
   if self.c@x+robust(self,l,z)>=t-.05+1e-7 or s is None:return None,count
   if s in done:continue
   q,a,b=self.oracle(x,s);u[s]=l[s]=q;done.add(s);self.bank[s].append((a,b));count+=1
  return None,count
 def search_new(self,target,z0,policy,allx=False):
  T=self.pieces(target);seen={}
  if allx:
   for k in itertools.product([0.,1.],repeat=self.n):seen[k]=self.pieces(np.array(k))
  for _ in range(1000):
   best=None
   for a in T:
    A=[[1,1,0,0],[1,0,-1,0],[-1,0,-1,0],[0,1,0,-1],[0,-1,0,-1]];b=[1,z0[0],-z0[0],z0[1],-z0[1]]
    for L in seen.values():
     for l in L:A.append([*(a[1:]-l[1:]),0,0]);b.append(.05-a[0]+l[0])
    self.outer+=1;r=linprog([0,0,1,1],A_ub=A,b_ub=b,bounds=(0,None),method='highs')
    if r.status not in (0,2):raise RuntimeError(r.message)
    if r.success and (best is None or r.fun<best.fun):best=r
   if best is None:return dict(status="infeasible_numerical",branches=len(T))
   z=best.x[:2];u=np.r_[1,z];t=min(T@u)
   if allx:raise ValueError("use independent reference instead")
   keys=list(self.rivals)[::-1] if policy!='base' else []
   def feat(k):return np.r_[z,np.mean(k),self.c@k/self.n,np.abs(np.array(k)-target).mean()]
   if policy=='exact_rank':keys.sort(key=lambda k:min(self.rivals[k]@u))
   if policy in ('learn','cost','pair') and len(self.data)>=8:
    X,y=map(np.asarray,zip(*self.data))
    if policy=='pair':
     i,j=np.where(y[:,None]>y[None,:]);i,j=i[-512:],j[-512:]
     model=Ridge().fit(X[i]-X[j],y[i]-y[j]) if len(i) else Ridge().fit(X,y)
    else:model=Ridge().fit(X,y)
    if keys:
     scores=model.predict(np.array([feat(k) for k in keys]));keys=[keys[i] for i in np.argsort(-scores,kind='stable')]
   hit=False
   for k in keys:
    # exact cached rivals: no LP required; partial screening useful only for uncached candidates
    L=self.rivals[k];ok=t-min(L@u)>.0500003
    self.data.append((feat(k),float(ok)));self.data=self.data[-256:]
    if ok and k not in seen:seen[k]=L;self.skips+=1;hit=True;break
   if hit:continue
   if policy in ('screen','learn','exact_rank','pair','cost'):
    # feasible one-bit neighbors of the target; never used to accept
    candidates=[tuple(np.where(np.arange(self.n)==j,1-target,target)) for j in range(min(self.n,4))]
    for k in candidates:
     if k in seen:continue
     L,c=self.screen(k,z,t)
     if L is not None:seen[k]=L;self.skips+=1;hit=True;break
   if hit:continue
   v,x=self.sep(z,True)
   if t-v<=.0500002:
    lower=self.last_forward_lb
    residual=max(0.,float(-min(z)),float(sum(z)-1),float(np.max(np.asarray(best.ineqlin.residual)*-1)))
    return dict(status="numerical_candidate",context=z.tolist(),distance=float(np.abs(z-z0).sum()),inverse_relaxation_objective=float(best.fun),forward_lower_bound=lower,forward_upper_bound=float(v),target_value=float(t),regret_upper=float(t-lower),residual=residual,epsilon=.05,passes_regret=bool(t-lower<=.0500003))
   k=tuple(x);L=self.pieces(x)
   if k in seen and np.array_equal(seen[k],L):raise RuntimeError('repeated exact rival')
   seen[k]=L;self.rivals[k]=L
  raise RuntimeError('inverse iteration limit')

if __name__=='__main__':
 from phase122 import model,reference
 from fractions import Fraction as F
 rows=[]
 for seed,S in itertools.product(range(3),[3,4]):
  M=model(seed,S,F(1,10));M.__class__=Certified
  target=M.sep(np.zeros(2))[1]
  for z in [(F(1,5),F(3,5)),(F(3,5),F(1,5))]:
   ref=reference(M,target.astype(int),z,F(1,10),F(1,20))
   for policy in ['base','screen','learn']:
    a=M.search_new(target,np.array(z,float),policy);a.update(seed=seed,S=S,policy=policy,reference=None if ref is None else float(ref))
    assert (ref is None and a['status']=='infeasible_numerical') or (ref is not None and abs(a['distance']-float(ref))<1e-6 and a['passes_regret'] and a['residual']<1e-7),a
    rows.append(a)
 Path(__file__).resolve().parents[1].joinpath('results/phase124.json').write_text(json.dumps(rows,indent=2))
 print(len(rows),sum(a['status']=='numerical_candidate' for a in rows))
