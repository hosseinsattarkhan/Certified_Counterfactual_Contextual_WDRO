"""Held-out exact factorial sensitivity, fixed targets, setup timing."""
from phase127 import cg
from phase125 import F,lines,value,certificate,Certified
from itertools import product
import numpy as np,json,time
from pathlib import Path

def main():
 rows=[]; setups=[]
 for n,seed,S in product([4,6],[6,7],[3,4]):
  M=Certified(seed,n,3,S)
  for k in ['cap','c','cost','dem']: setattr(M,k,np.ceil(getattr(M,k)).astype(int))
  M.q=np.r_[M.cost.ravel(),[10]*M.m]
  target=None
  for r in [F(0),F(1,10),F(3,10),F(1,2)]:
   a=time.perf_counter();L=lines(M,r);setup=time.perf_counter()-a
   if target is None: target=min(L,key=lambda x:value(L[x],(F(0),F(0))))
   setups.append(dict(n=n,seed=seed,S=S,r=str(r),seconds=setup))
   for z0,e in product([(F(1,5),F(3,5)),(F(3,5),F(1,5))],[F(0),F(1,20),F(1,2),F(2)]):
    a=time.perf_counter();b,trace=cg(L,target,z0,e);ct=time.perf_counter()-a
    a=time.perf_counter();ref,_=certificate(L,target,z0,e);rt=time.perf_counter()-a
    assert (b is None)==(ref is None) and (b is None or b[0]==ref[0])
    reg=None if b is None else value(L[target],b[1])-min(value(l,b[1]) for l in L.values())
    assert reg is None or reg<=e
    rows.append(dict(n=n,seed=seed,S=S,r=str(r),epsilon=str(e),z0=list(map(str,z0)),target=target,distance=None if b is None else str(b[0]),context=None if b is None else list(map(str,b[1])),regret=None if reg is None else str(reg),cg_seconds=ct,reference_seconds=rt,iterations=len(trace)))
 for i in range(0,len(rows),4):
  ds=[float('inf') if x['distance'] is None else F(x['distance']) for x in rows[i:i+4]]
  assert all(a>=b for a,b in zip(ds,ds[1:]))
 p=Path(__file__).resolve().parents[1]/'results/phase128.json';p.write_text(json.dumps(dict(rows=rows,setups=setups),indent=2))
 print(len(rows),sum(x['distance'] is not None for x in rows),sum(x['seconds'] for x in setups),sum(x['cg_seconds'] for x in rows),sum(x['reference_seconds'] for x in rows),max(x['iterations'] for x in rows))
if __name__=='__main__':main()
