from phase19 import Multi,val
from scipy.optimize import linprog
import numpy as np
from pathlib import Path
import csv
rows=[]
for n,m,S in [(4,3,3),(6,4,4),(9,5,5)]:
 for seed in range(5):
  M=Multi(seed,n,m,S);g=np.random.default_rng(seed+700)
  for k in range(5):
   x=g.integers(0,2,n);L=M.lines(x);q=np.array([M.oracle(x,s)[0] for s in range(S)])
   for z in np.linspace(0,1,11):
    r=linprog(-np.tile(q,S),A_ub=M.d.reshape(1,-1),b_ub=[M.r],A_eq=np.kron(np.eye(S),np.ones((1,S))),b_eq=M.a+M.b*z,bounds=(0,None),method='highs');assert r.success
    error=abs(val(L,z)-(M.c@x-r.fun));assert error<1e-7;rows.append(dict(n=n,S=S,seed=seed,draw=k,z=z,error=error))
p=Path(__file__).resolve().parents[1]/'results/phase19_primal_validation.csv'
with p.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(len(rows),max(r['error'] for r in rows))
