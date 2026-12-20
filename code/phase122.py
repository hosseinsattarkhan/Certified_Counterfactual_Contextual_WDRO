"""Independent integer network flow + exact rational polygon clipping reference."""
from fractions import Fraction as F
import itertools as it,json
from pathlib import Path
import numpy as np
from phase119 import Integrated
from phase120_independent import flow

def clip(P,a,b,c):
 R=[]
 for u,v in zip(P,P[1:]+P[:1]):
  h=a*u[0]+b*u[1]-c;k=a*v[0]+b*v[1]-c
  if h<=0:R.append(u)
  if (h<0<k) or (k<0<h):R.append(tuple(u[i]+h/(h-k)*(v[i]-u[i]) for i in range(2)))
 return R

def reference(M,target,z0,r,eps):
 lines={}
 for x in it.product([0,1],repeat=M.n):
  q=list(map(F,[flow(M,x,s) for s in range(M.S)]));d=[[F(abs(i-j),M.S-1) for j in range(M.S)] for i in range(M.S)]
  ls={F(0)}|{(q[j]-q[k])/(d[i][j]-d[i][k]) for i,j,k in it.product(range(M.S),repeat=3) if d[i][j]!=d[i][k] and (q[j]-q[k])/(d[i][j]-d[i][k])>0}
  L=[]
  for l in ls:
   a=[max(q[j]-l*d[i][j] for j in range(M.S)) for i in range(M.S)]
   L.append((F(int(M.c@x))+r*l+a[0],a[-1]-a[0],a[1]-a[0]))
  lines[x]=L
 best=None
 for t in lines[tuple(target)]:
  P=[(F(0),F(0)),(F(1),F(0)),(F(0),F(1))]
  for L in lines.values():
   for l in L:
    P=clip(P,t[1]-l[1],t[2]-l[2],eps-t[0]+l[0])
    if not P:break
   if not P:break
  for s1,s2 in it.product([-1,1],repeat=2):
   R=clip(clip(P,-s1,0,-s1*z0[0]),0,-s2,-s2*z0[1]);
   for z in R:
    v=sum(abs(z[i]-z0[i]) for i in range(2));best=v if best is None else min(best,v)
 return best

def model(seed,S,r):
 M=Integrated(seed,4,3,S);M.cap=np.ceil(M.cap).astype(int);M.c=np.ceil(M.c).astype(int);M.cost=np.ceil(M.cost).astype(int);M.dem=np.ceil(M.dem).astype(int);M.q=np.r_[M.cost.ravel(),[10]*M.m];M.r=float(r);return M

def main():
 rows=[]
 for seed,S in it.product(range(3),[3,4]):
  target=model(seed,S,F(1,10)).sep(np.zeros(2))[1]
  for r,z in it.product([F(0),F(1,10),F(3,10)],[(F(1,5),F(3,5)),(F(3,5),F(1,5))]):
   M=model(seed,S,r);ref=reference(M,target.astype(int),z,r,F(1,20)); vals={p:M.search_new(target,np.array(z,float),p) for p in ['base','screen','learn']};assert all((v is None and ref is None) or (v is not None and ref is not None and abs(v-float(ref))<1e-6) for v in vals.values()),(seed,S,r,z,ref,vals)
   rows.append(dict(seed=seed,S=S,radius=float(r),context=list(map(float,z)),target=target.tolist(),reference=None if ref is None else float(ref),**vals))
 p=Path(__file__).resolve().parents[1]/'results/phase122.json';p.write_text(json.dumps(rows,indent=2));print(len(rows),sum(x['reference'] is None for x in rows),max(abs(x[p]-x['reference']) for x in rows if x['reference'] is not None for p in ['base','screen','learn']))
if __name__=='__main__':main()
