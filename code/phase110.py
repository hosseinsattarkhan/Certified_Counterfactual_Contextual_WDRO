import numpy as np,itertools,csv,time
from scipy.optimize import linprog
from phase19 import Multi
from pathlib import Path
# Two-dimensional affine nominal weights; full decision reference on small instances.
def run():
 rows=[]
 for n,m,S in [(4,3,3),(6,4,4)]:
  for seed in range(5):
   M=Multi(seed,n,m,S); B=np.column_stack([np.eye(S)[-1]-M.a,np.eye(S)[1]-M.a]); X=list(itertools.product([0.,1.],repeat=n)); Q=np.array([[M.oracle(np.array(x),s)[0] for s in range(S)] for x in X]); L=[]
   for x,q in zip(X,Q):
    ls={0.}
    for i,j,k in itertools.product(range(S),repeat=3):
     den=M.d[i,j]-M.d[i,k]
     if den and (l:=(q[j]-q[k])/den)>0:ls.add(l)
    L.append(np.array([np.r_[M.c@x+M.r*l+M.a@al,B.T@al] for l in ls for al in [np.max(q[None,:]-l*M.d,axis=1)]]))
   target=np.argmin([min(l[:,0]) for l in L]) if seed!=4 else 0; T=L[target];z0=np.array([.7,.2]);ref=None
   for mode in ['full','cg','warm']:
    t=time.perf_counter();seen=set(range(len(X))) if mode=='full' else set();calls=0;outer=0
    def values(z):return np.array([min(l[:,0]+l[:,1:]@z) for l in L])
    if mode=='warm':seen.update(np.argmin(values(z)) for z in [np.zeros(2),np.eye(2)[0],np.eye(2)[1]]);calls+=3
    while True:
     best=None
     for a in T:
      A=[[1,1,0,0],[1,0,-1,0],[-1,0,-1,0],[0,1,0,-1],[0,-1,0,-1]];b=[1,z0[0],-z0[0],z0[1],-z0[1]]
      for j in sorted(seen):
       for l in L[j]:A.append([*(a[1:]-l[1:]),0,0]);b.append(.05-a[0]+l[0])
      outer+=1;r=linprog([0,0,1,1],A_ub=A,b_ub=b,bounds=(0,None),method='highs')
      if r.success and (best is None or r.fun<best.fun):best=r
      elif not r.success:assert r.status==2
     if best is None:d=None;break
     z=best.x[:2];v=values(z);calls+=1;j=np.argmin(v)
     if v[target]-v[j]<=.0500001:d=best.fun;break
     assert j not in seen;seen.add(j)
    if mode=='full':ref=d
    assert (d is None and ref is None) or (d is not None and ref is not None and abs(d-ref)<1e-6)
    rows.append(dict(n=n,S=S,seed=seed,mode=mode,distance=d,rivals=len(seen),outer_lp=outer,separations=calls,seconds=time.perf_counter()-t,precomputed_recourse_lp=len(X)*S))
 p=Path(__file__).resolve().parents[1]/'results/phase110.csv'
 with p.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
