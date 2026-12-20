"""Independent primal transport LP checks and fixed-target factorial sensitivity."""
import itertools as it,json
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from phase122 import model,reference
from phase120_independent import flow

def main():
 rows=[]; errors=[]; forward=[]
 for seed,S in it.product(range(2),[3,4]):
  M=model(seed,S,F(1,10));target=M.sep(np.zeros(2))[1].astype(int)
  xs=list(it.product([0,1],repeat=M.n));qs={x:np.array([flow(M,x,s) for s in range(S)]) for x in xs}
  A=np.kron(np.eye(S),np.ones((1,S)))
  for r in map(F,['0','.1','.3']):
   M=model(seed,S,r)
   for z in [(F(0),F(0)),(F(1,5),F(3,5)),(F(3,5),F(1,5))]:
    zz=np.array(z,float);w=M.a+M.B@zz;vals=[]
    for x,q in qs.items():
     p=linprog(-np.tile(q,S),A_ub=M.d.reshape(1,-1),b_ub=[float(r)],A_eq=A,b_eq=w,bounds=(0,None),method='highs');assert p.success
     v=M.c@x-p.fun; vals.append(v);errors.append(abs(v-min(M.lines_q(np.array(x),q)@np.r_[1,zz])))
    v,_=M.sep(zz);forward.append(abs(v-min(vals)))
   for z in [(F(1,5),F(3,5)),(F(3,5),F(1,5))]:
    prev=None
    for eps in map(F,['0','.05','.5','2']):
     d=reference(M,target,z,r,eps)
     if prev is not None:assert d is not None and d<=prev
     prev=d
     rows.append(dict(seed=seed,S=S,radius=float(r),epsilon=float(eps),context=list(map(float,z)),target=target.tolist(),distance=None if d is None else float(d)))
 assert max(errors+forward)<1e-6
 out=dict(transport_checks=len(errors),max_transport_error=max(errors),forward_checks=len(forward),max_forward_error=max(forward),sensitivity=rows)
 p=Path(__file__).resolve().parents[1]/'results/phase123.json';p.write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k!='sensitivity'},len(rows),sum(x['distance'] is None for x in rows))
if __name__=='__main__':main()
