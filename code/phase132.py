from phase125 import F,certificate,value
from phase127 import cg
from phase129 import primal
from itertools import product
from pathlib import Path
import numpy as np,json,time
rows=[]
for n,seed in product([10,30,50,100],[132,133]):
 rng=np.random.default_rng(seed+n); X={0:0}
 for a,c in zip(rng.integers(1,9,n),rng.integers(2,20,n)):
  Y=dict(X)
  for k,v in X.items(): Y[k+int(a)]=min(Y.get(k+int(a),10**9),v+int(c))
  X=Y
 Q={k:[F(3*max(0,y-k)) for y in [n*4//5,n*3//2,n*5//2]] for k in X}
 d=[[F(abs(i-j),2) for j in range(3)] for i in range(3)]
 for r in [F(0),F(1,10),F(3,10)]:
  L={}
  for k,v in Q.items():
   ls={F(0)}|{(v[j]-v[l])/(d[i][j]-d[i][l]) for i,j,l in product(range(3),repeat=3) if d[i][j]!=d[i][l] and (v[j]-v[l])/(d[i][j]-d[i][l])>0}
   L[k]=[(X[k]+r*lam+a[0],a[2]-a[0],a[1]-a[0]) for lam in sorted(ls) for a in [[max(v[j]-lam*d[i][j] for j in range(3)) for i in range(3)]]]
  targets={min(L,key=lambda k:value(L[k],z)) for z in [(F(0),F(0)),(F(1),F(0)),(F(0),F(1))]}
  for t,z0,e in product(sorted(targets),[(F(1,5),F(3,5)),(F(3,5),F(1,5))],[F(0),F(1,20)]):
   s=time.perf_counter();a,tr=cg(L,t,z0,e);ct=time.perf_counter()-s;s=time.perf_counter();b,_=certificate(L,t,z0,e);rt=time.perf_counter()-s;assert a==b or (a and b and a[0]==b[0]);reg=None
   if a:
    z=a[1];w=[1-sum(z),z[1],z[0]];v={k:X[k]+primal(Q[k],w,r) for k in X};reg=v[t]-min(v.values());assert reg<=e
   rows.append(dict(n=n,seed=seed,r=str(r),target=t,eps=str(e),z0=list(map(str,z0)),states=len(X),distance=None if a is None else str(a[0]),witness=None if a is None else list(map(str,a[1])),regret=None if reg is None else str(reg),iterations=len(tr),cg_seconds=ct,reference_seconds=rt))
 print(n,seed,len(rows),flush=True)
(Path(__file__).resolve().parents[1]/'results/phase132.json').write_text(json.dumps(rows,indent=2))
