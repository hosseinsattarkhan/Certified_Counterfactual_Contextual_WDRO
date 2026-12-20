import numpy as np, csv,time
from scipy.optimize import linprog
from phase17_benders import Model
from pathlib import Path
# Exact piecewise-affine regret for two scenarios, finite binary decisions.
def intersect(lo,hi,a,b):
 if abs(b)<1e-12:return (lo,hi) if a<=1e-9 else None
 if b>0:hi=min(hi,-a/b)
 else:lo=max(lo,-a/b)
 return (lo,hi) if lo<=hi+1e-10 else None

def solve(model,target,z0,eps,order):
 # Cache actual LP recourse values; evaluate competitors lazily.
 cache={}; calls=0
 def coeff(i,l,h):
  nonlocal calls
  if i not in cache:
   x=xs[i];cache[i]=[model.oracle(x,s)[0] for s in range(2)];calls+=2
  q=cache[i]; d=q[1]-q[0]; p=lambda z: min(1,z+.1) if d>=0 else max(0,z-.1)
  b=d*(p(h)-p(l))/(h-l);return model.c@xs[i]+q[0]+d*p(l)-b*l,b
 xs=((np.arange(2**model.n)[:,None]>>np.arange(model.n))&1).astype(float)
 intervals=[]; comparisons=0
 for l,h in [(0,.1),(.1,.9),(.9,1)]:
  a,b=coeff(target,l,h); region=(l,h)
  for i in order:
   c,d=coeff(int(i),l,h);comparisons+=1
   region=intersect(*region,a-c-eps,b-d)
   if region is None:break
  if region is not None:intervals.append(region)
 best=min((min(max(z0,l),h) for l,h in intervals),key=lambda z:abs(z-z0),default=None)
 return best,calls,comparisons

def run():
 rows=[]
 for n,m in [(5,4),(7,5)]:
  for seed in range(5):
   model=Model(seed,n,m); N=2**n; z0=.5; eps=.05
   _,x,_=model.solve(.05,[[],[]]);target=int(x@ (2**np.arange(n))) if seed%2==0 else int(np.random.default_rng(seed).integers(N))
   # Training: one exact Benders solution at each of three separate contexts.
   model.calls=0;t=time.perf_counter();bank=[[],[]]; votes=[]
   for z in [.15,.45,.85]:
    _,x,_=model.solve(z,bank);votes.append(int(x@(2**np.arange(n))))
   traincalls=model.calls;traintime=time.perf_counter()-t
   orders={'fixed':list(range(N)),'learned':sorted(range(N),key=lambda i:-votes.count(i))}
   ref=None
   for name,order in orders.items():
    t=time.perf_counter();best,calls,comp=solve(model,target,z0,eps,order);elapsed=time.perf_counter()-t
    if name=='fixed':ref=best
    assert (best is None and ref is None) or (best is not None and ref is not None and abs(best-ref)<1e-8)
    rows.append(dict(n=n,m=m,seed=seed,target=target,method=name,z=best,distance=None if best is None else abs(best-z0),lp_calls=calls,comparisons=comp,training_lp=traincalls if name=='learned' else 0,seconds=elapsed+(traintime if name=='learned' else 0)))
 p=Path(__file__).resolve().parents[1]/'results/phase18.csv'
 with p.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 for name in orders:
  rr=[r for r in rows if r['method']==name];print(name,{k:sum(r[k] for r in rr) for k in ['lp_calls','comparisons','training_lp','seconds']},'feasible',sum(r['z'] is not None for r in rr))
if __name__=='__main__':run()
