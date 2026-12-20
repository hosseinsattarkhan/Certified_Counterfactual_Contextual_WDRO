"""Structured capacity scaling, exact regional screening; portable CLI."""
from phase134 import margin
from phase125 import F,certificate,value
from itertools import product
import argparse,json,time,numpy as np
from pathlib import Path

def run(n,seed):
 rng=np.random.default_rng(seed+n); X={0:0}; start=time.perf_counter()
 for a,c in zip(rng.integers(1,9,n),rng.integers(2,20,n)):
  Y=dict(X)
  for k,v in X.items(): Y[k+int(a)]=min(Y.get(k+int(a),10**12),v+int(c))
  X=Y
 d=[[F(abs(i-j),2) for j in range(3)] for i in range(3)];r=F(1,10);L={}
 for k,c in X.items():
  q=[F(3*max(0,y-k)) for y in [n*4//5,n*3//2,n*5//2]]
  ls={F(0)}|{(q[j]-q[l])/(d[i][j]-d[i][l]) for i,j,l in product(range(3),repeat=3) if d[i][j]!=d[i][l] and (q[j]-q[l])/(d[i][j]-d[i][l])>0}
  L[k]=[(c+r*lam+a[0],a[2]-a[0],a[1]-a[0]) for lam in sorted(ls) for a in [[max(q[j]-lam*d[i][j] for j in range(3)) for i in range(3)]]]
 setup=time.perf_counter()-start;t=min(L,key=lambda k:value(L[k],(F(0),F(0))));start=time.perf_counter();m={k:margin(L[t],v) for k,v in L.items()};prep=time.perf_counter()-start
 rows=[]
 for eps,z in product([F(0),F(1,20)],[(F(1,5),F(3,5)),(F(3,5),F(1,5))]):
  R={k:v for k,v in L.items() if k==t or m[k]>eps};s=time.perf_counter();a,_=certificate(L,t,z,eps);full=time.perf_counter()-s;s=time.perf_counter();b,_=certificate(R,t,z,eps);reduced=time.perf_counter()-s
  assert (a is None)==(b is None) and (a is None or a[0]==b[0]);assert b is None or value(L[t],b[1])-min(value(v,b[1]) for v in L.values())<=eps
  rows.append(dict(n=n,seed=seed,states=len(L),removed=len(L)-len(R),eps=str(eps),z=list(map(str,z)),distance=None if b is None else str(b[0]),full=full,reduced=reduced,prep=prep/4,setup=setup/4))
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--sizes',nargs='+',type=int,default=[30,100,250,500]);p.add_argument('--seeds',nargs='+',type=int,default=[136,137]);p.add_argument('--out',default='../results/phase136.jsonl');a=p.parse_args()
 with open(a.out,'a') as f:
  for n,s in product(a.sizes,a.seeds):
   for row in run(n,s): f.write(json.dumps(row)+'\n');f.flush()
   print(n,s,flush=True)
