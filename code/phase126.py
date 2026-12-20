"""Exact small-instance repair and independent replay; not scalable certification."""
from phase125 import F,lines,value,certificate,Certified
from itertools import product
import numpy as np,json
from pathlib import Path

def main():
 rows=[]
 for n,seed,S in product([4,6],range(2,4),[3,4]):
  M=Certified(seed,n,3,S);M.cap=np.ceil(M.cap).astype(int);M.c=np.ceil(M.c).astype(int);M.cost=np.ceil(M.cost).astype(int);M.dem=np.ceil(M.dem).astype(int);M.q=np.r_[M.cost.ravel(),[10]*M.m];M.r=.1
  L=lines(M,F(1,10));target=min(L,key=lambda x:value(L[x],(F(0),F(0))))
  for z0 in [(F(1,5),F(3,5)),(F(3,5),F(1,5))]:
   a=M.search_new(np.array(target),np.array(z0,float),'screen');best,branches=certificate(L,target,z0,F(1,20));row=dict(n=n,seed=seed,S=S,target=target,z0=list(map(str,z0)),numerical=a,branch_minima=branches)
   if best is None: assert a['status']=='infeasible_numerical';row['status']='exact_infeasible'
   else:
    dist,z=best;reg=value(L[target],z)-min(value(l,z) for l in L.values());assert reg<=F(1,20) and min(z)>=0 and sum(z)<=1
    zn=tuple(F(str(v)) for v in a['context']);rn=value(L[target],zn)-min(value(l,zn) for l in L.values());valid=rn<=F(1,20) and min(zn)>=0 and sum(zn)<=1
    row.update(status='exact_replacement',original_valid=valid,context=list(map(str,z)),distance=str(dist),regret=str(reg),distance_error=abs(float(dist)-a['distance']),original_regret=str(rn));assert row['distance_error']<1e-6
   rows.append(row)
 p=Path(__file__).resolve().parents[1]/'results/phase126.json';p.write_text(json.dumps(rows,indent=2));print(len(rows),sum(r['status']=='exact_replacement' for r in rows),sum(r.get('original_valid',False) for r in rows),max(r.get('distance_error',0) for r in rows))
if __name__=='__main__':main()
