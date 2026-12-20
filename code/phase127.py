"""Exact rational constraint generation vs exhaustive polygon reference."""
from phase125 import F,lines,value,certificate,Certified
from itertools import product
import numpy as np,json,time
from pathlib import Path

def cg(L,t,z0,eps):
 active={t:L[t]}; trace=[]
 while True:
  b,_=certificate(active,t,z0,eps)
  if b is None:return None,trace
  d,z=b; rival=min(L,key=lambda x:value(L[x],z)); regret=value(L[t],z)-value(L[rival],z)
  trace.append(dict(distance=str(d),context=list(map(str,z)),regret=str(regret),rival=rival,active=len(active)))
  if regret<=eps:return b,trace
  assert rival not in active
  active[rival]=L[rival]

def main():
 rows=[]
 for n,seed,S in product([4,6,8],range(4,6),[3,4]):
  M=Certified(seed,n,3,S);M.cap=np.ceil(M.cap).astype(int);M.c=np.ceil(M.c).astype(int);M.cost=np.ceil(M.cost).astype(int);M.dem=np.ceil(M.dem).astype(int);M.q=np.r_[M.cost.ravel(),[10]*M.m]
  L=lines(M,F(1,10));t=min(L,key=lambda x:value(L[x],(F(0),F(0))))
  for z0,eps in product([(F(1,5),F(3,5)),(F(3,5),F(1,5))],[F(0),F(1,20)]):
   a=time.perf_counter();b,trace=cg(L,t,z0,eps);elapsed=time.perf_counter()-a
   a=time.perf_counter();ref,_=certificate(L,t,z0,eps);ref_time=time.perf_counter()-a
   assert (b is None)==(ref is None) and (b is None or b[0]==ref[0]);assert len(trace)<=len(L)
   rows.append(dict(n=n,seed=seed,S=S,epsilon=str(eps),z0=list(map(str,z0)),target=t,feasible=b is not None,distance=None if b is None else str(b[0]),trace=trace,decisions=len(L),cg_seconds=elapsed,reference_seconds=ref_time))
 p=Path(__file__).resolve().parents[1]/'results/phase127.json';p.write_text(json.dumps(rows,indent=2));print(len(rows),sum(r['feasible'] for r in rows),max(len(r['trace']) for r in rows),sum(r['cg_seconds'] for r in rows),sum(r['reference_seconds'] for r in rows))
if __name__=='__main__':main()
