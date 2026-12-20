"""Paired facility-location benchmark: regional screening of discovered rivals only.
Exact rational verification of stored affine coefficients, not of underlying LP solutions.
"""
import argparse,json,time,itertools
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from phase119 import Integrated
from phase134 import margin
from fractions import Fraction as F

def run(n,S,seed,requests,policy):
 start=time.perf_counter(); M=Integrated(seed,n,min(8,n),S); target=M.sep(np.zeros(2))[1]; T=M.pieces(target); bank={}; removed=set(); prep=0.; rows=[]; outer=0
 setup=time.perf_counter()-start
 def add(x):
  nonlocal prep
  k=tuple(x)
  if k in bank:return
  L=M.pieces(x);bank[k]=L
  if policy=='regional':
   s=time.perf_counter();v=margin([tuple(map(F,a)) for a in T],[tuple(map(F,a)) for a in L]);prep+=time.perf_counter()-s
   if v<=F(1,20)-F(1,1000000):removed.add(k)
 # Common candidate pool, independently generated in each arm.
 start=time.perf_counter()
 for z in ([0.,0.],[1.,0.],[0.,1.]):add(M.sep(np.array(z))[1])
 for j in range(min(n,8)):add(np.where(np.arange(n)==j,1-target,target))
 initial=time.perf_counter()-start
 for z0 in np.random.default_rng(seed+777).dirichlet([1,1,1],size=requests)[:,:2]:
  s=time.perf_counter();before=prep;calls=M.calls;masters=M.master;old=outer
  for iteration in range(1000):
   best=None
   for a in T:
    A=[[1,1,0,0],[1,0,-1,0],[-1,0,-1,0],[0,1,0,-1],[0,-1,0,-1]];b=[1,z0[0],-z0[0],z0[1],-z0[1]]
    for k,L in bank.items():
     if k in removed:continue
     for l in L:A.append([*(a[1:]-l[1:]),0,0]);b.append(.05-a[0]+l[0])
    outer+=1;r=linprog([0,0,1,1],A_ub=A,b_ub=b,bounds=(0,None),method='highs')
    if r.status not in (0,2):raise RuntimeError(r.message)
    if r.success and (best is None or r.fun<best.fun):best=r
   if best is None:distance=None;regret=None;break
   z=best.x[:2];v,x=M.sep(z);regret=float(min(T@np.r_[1,z])-v)
   if regret<=.0500002:distance=float(best.fun);break
   if tuple(x) in bank:raise RuntimeError('repeated rival')
   add(x)
  else:raise RuntimeError('iteration cap')
  rows.append(dict(distance=distance,regret=regret,seconds=time.perf_counter()-s,certificate_seconds=prep-before,lp=M.calls-calls,milp=M.master-masters,outer=outer-old,bank=len(bank),removed=len(removed)))
 return dict(n=n,S=S,seed=seed,policy=policy,setup=setup,initial=initial,initial_certificate=prep-sum(r['certificate_seconds'] for r in rows),rows=rows,status='ok')

def main():
 p=argparse.ArgumentParser();p.add_argument('--sizes',nargs='+',type=int,default=[4,6]);p.add_argument('--scenarios',nargs='+',type=int,default=[3,4]);p.add_argument('--seeds',type=int,default=2);p.add_argument('--requests',type=int,default=5);p.add_argument('--out',default='../results/phase137.jsonl');a=p.parse_args();path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
 done={(r['n'],r['S'],r['seed'],r['policy']) for r in map(json.loads,path.read_text().splitlines()) if r['status']=='ok'} if path.exists() else set()
 for n,S,seed in itertools.product(a.sizes,a.scenarios,range(1370,1370+a.seeds)):
  policies=['base','regional'];np.random.default_rng(seed+n+S).shuffle(policies)
  for policy in policies:
   if (n,S,seed,policy) in done:continue
   try:r=run(n,S,seed,a.requests,policy)
   except Exception as e:r=dict(n=n,S=S,seed=seed,policy=policy,status=repr(e))
   with path.open('a') as f:f.write(json.dumps(r)+'\n')
   print(n,S,seed,policy,r['status'],flush=True)
if __name__=='__main__':main()
