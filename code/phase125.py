"""Exact rational inverse reference with explicit branch minima and witness audit."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json,numpy as np
from phase124 import Certified
from phase122 import clip
from phase120_independent import flow

def lines(M,r):
 d=[[F(abs(i-j),M.S-1) for j in range(M.S)] for i in range(M.S)]
 out={}
 for x in product([0,1],repeat=M.n):
  q=[F(int(flow(M,x,s))) for s in range(M.S)]
  ls={F(0)}|{(q[j]-q[k])/(d[i][j]-d[i][k]) for i,j,k in product(range(M.S),repeat=3) if d[i][j]!=d[i][k] and (q[j]-q[k])/(d[i][j]-d[i][k])>0}
  out[x]=[(F(int(M.c@x))+r*l+a[0],a[-1]-a[0],a[1]-a[0]) for l in sorted(ls) for a in [[max(q[j]-l*d[i][j] for j in range(M.S)) for i in range(M.S)]]]
 return out

def value(L,z):return min(a+b*z[0]+c*z[1] for a,b,c in L)
def certificate(L,target,z0,eps):
 branches=[];best=None
 for t in L[target]:
  P=[(F(0),F(0)),(F(1),F(0)),(F(0),F(1))]
  for R in L.values():
   for l in R:
    P=clip(P,t[1]-l[1],t[2]-l[2],eps-t[0]+l[0])
    if not P:break
   if not P:break
  candidates=[]
  for s1,s2 in product([-1,1],repeat=2):
   for z in clip(clip(P,-s1,0,-s1*z0[0]),0,-s2,-s2*z0[1]):
    candidates.append((sum(abs(a-b) for a,b in zip(z,z0)),z))
  b=min(candidates) if candidates else None
  branches.append(None if b is None else str(b[0]))
  if b is not None and (best is None or b<best):best=b
 return best,branches

def main():
 rows=[]
 for n,seed,S in product([4,6],range(2),[3,4]):
  M=Certified(seed,n,3,S);M.cap=np.ceil(M.cap).astype(int);M.c=np.ceil(M.c).astype(int);M.cost=np.ceil(M.cost).astype(int);M.dem=np.ceil(M.dem).astype(int);M.q=np.r_[M.cost.ravel(),[10]*M.m];M.r=.1
  L=lines(M,F(1,10));target=min(L,key=lambda x:value(L[x],(F(0),F(0))))
  for z0 in [(F(1,5),F(3,5)),(F(3,5),F(1,5))]:
   best,branches=certificate(L,target,z0,F(1,20));a=M.search_new(np.array(target),np.array(z0,float),'screen');row=dict(n=n,seed=seed,S=S,target=target,z0=list(map(str,z0)),branch_minima=branches,numerical=a)
   if best is None:assert a['status']=='infeasible_numerical'
   else:
    dist,z=best;reg=value(L[target],z)-min(value(l,z) for l in L.values());assert reg<=F(1,20);assert abs(float(dist)-a['distance'])<1e-6
    zn=tuple(F(str(v)) for v in a['context']);rn=value(L[target],zn)-min(value(l,zn) for l in L.values());row.update(exact_distance=str(dist),exact_context=list(map(str,z)),exact_regret=str(reg),numerical_regret_exact=str(rn),numerical_strict_valid=rn<=F(1,20) and min(zn)>=0 and sum(zn)<=1)
   rows.append(row)
 p=Path(__file__).resolve().parents[1]/'results/phase125.json';p.write_text(json.dumps(rows,indent=2));print(len(rows),sum('exact_distance' in r for r in rows),sum(r.get('numerical_strict_valid',False) for r in rows))
if __name__=='__main__':main()
