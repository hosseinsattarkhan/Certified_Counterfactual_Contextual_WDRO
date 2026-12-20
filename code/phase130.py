"""Empirical strike-duration contingency capacity case; independent CBC forward MILP."""
from phase125 import F,value,certificate
from phase127 import cg
from phase129 import primal
from itertools import product
from pathlib import Path
import numpy as np, statsmodels.api as sm, casadi as ca,json
from scipy.optimize import milp,Bounds,LinearConstraint
root=Path(__file__).resolve().parents[1]
df=sm.datasets.strikes.load_pandas().data
(df).to_csv(root/'data/strikes.csv',index=False)
# Observed durations grouped by empirical production-shock terciles; fixed support of rounded group medians.
groups=np.array_split(df.sort_values('iprod',kind='stable').duration.to_numpy(),3)
q=sorted(int(np.median(g)) for g in groups); print('support',q)
# Three capacity contracts, illustrative costs in normalized units.
cap=[10,20,40]; cost=[12,25,55]; penalty=3; X=list(product([0,1],repeat=3)); S=3
d=[[F(abs(i-j),2) for j in range(S)] for i in range(S)]
Q={x:[F(penalty*max(0,y-sum(a*b for a,b in zip(cap,x)))) for y in q] for x in X}
def lines(r):
 out={}
 for x,v in Q.items():
  ls={F(0)}|{(v[j]-v[k])/(d[i][j]-d[i][k]) for i,j,k in product(range(S),repeat=3) if d[i][j]!=d[i][k] and (v[j]-v[k])/(d[i][j]-d[i][k])>0}
  out[x]=[(F(sum(a*b for a,b in zip(cost,x)))+r*l+a[0],a[2]-a[0],a[1]-a[0]) for l in sorted(ls) for a in [[max(v[j]-l*d[i][j] for j in range(S)) for i in range(S)]]]
 return out
# x, shortage per scenario, lambda, alpha per source; direct robust dual MILP
N=10; A=[]; b=[]
for j in range(S):
 a=np.zeros(N);a[:3]=-np.array(cap);a[3+j]=-1;A.append(a);b.append(-q[j])
for i,j in product(range(S),repeat=2):
 a=np.zeros(N);a[3+j]=penalty;a[6]=-float(d[i][j]);a[7+i]=-1;A.append(a);b.append(0)
A=np.array(A); b=np.array(b); ub=np.r_[np.ones(3),np.full(7,np.inf)]
solver=ca.conic('cbc_case','cbc',{'a':ca.Sparsity.dense(len(b),N)},{'discrete':[True]*3+[False]*7})
rows=[]; checks=[]
for r in map(F,['0','0.1','0.3']):
 L=lines(r)
 for z in [(F(0),F(0)),(F(1),F(0)),(F(0),F(1)),(F(1,3),F(1,3)),(F(1,5),F(3,5))]:
  w=[1-sum(z),z[1],z[0]]; obj=np.r_[cost,[0]*3,float(r),list(map(float,w))]; ref=min(value(l,z) for l in L.values());
  c=solver(a=ca.DM(A),g=obj,lba=np.full(len(b),-np.inf),uba=b,lbx=np.zeros(N),ubx=ub); h=milp(obj,integrality=[1]*3+[0]*7,bounds=Bounds(np.zeros(N),ub),constraints=LinearConstraint(A,-np.inf,b),options={'mip_rel_gap':0}); assert solver.stats()['success'] and h.success
  cv=float(c['cost']); assert abs(cv-float(ref))<1e-6 and abs(h.fun-float(ref))<1e-6
  checks.append(dict(radius=str(r),context=list(map(str,z)),cbc=cv,highs=h.fun,exact=str(ref)))
 for t,z0,e in product(X,[(F(1,3),F(1,3)),(F(1,5),F(3,5))],map(F,['0','1','5'])):
  ans,tr=cg(L,t,z0,e); ref,_=certificate(L,t,z0,e);assert (ans is None)==(ref is None) and (ans is None or ans[0]==ref[0]); row=dict(radius=str(r),target=t,context=list(map(str,z0)),epsilon=str(e),distance=None)
  if ans:
   dist,z=ans;w=[1-sum(z),z[1],z[0]];v={x:sum(a*b for a,b in zip(cost,x))+primal(qx,w,r) for x,qx in Q.items()};reg=v[t]-min(v.values());assert reg<=e;row.update(distance=str(dist),witness=list(map(str,z)),regret=str(reg))
  rows.append(row)
(root/'results/phase130.json').write_text(json.dumps(dict(support=q,forward=checks,inverse=rows),indent=2));print('SUMMARY',len(checks),len(rows),sum(x['distance'] is not None for x in rows),max(abs(x['cbc']-float(F(x['exact']))) for x in checks))
