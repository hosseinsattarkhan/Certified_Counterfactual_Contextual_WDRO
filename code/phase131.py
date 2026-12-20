"""Grouped held-out empirical contextual capacity case; independent CBC/HiGHS."""
from phase125 import F,value,certificate
from phase127 import cg
from phase129 import primal
from itertools import product
from pathlib import Path
import numpy as np,pandas as pd,casadi as ca,json,time
from scipy.optimize import milp,Bounds,LinearConstraint
from sklearn.model_selection import GroupKFold
root=Path(__file__).resolve().parents[1]
df=pd.read_csv(root/'data/strikes.csv'); X=list(product([0,1],repeat=3)); cap=[10,20,40]; cost=[12,25,55]; radii=list(map(F,['0','.1','.3'])); rows=[]; inv=[]; checks=[]
for fold,(tr,te) in enumerate(GroupKFold(5).split(df,groups=df.iprod)):
 train=df.iloc[tr]; test=df.iloc[te]; cuts=np.quantile(train.duration,[1/3,2/3]); shock=np.quantile(train.iprod,[1/3,2/3]); bins=np.searchsorted(cuts,train.duration,side='right'); groups=np.searchsorted(shock,train.iprod,side='right'); q=[int(np.median(train.duration[bins==j])) for j in range(3)]; assert all(q[j]<q[j+1] for j in range(2)); W=[]
 for g in range(3):
  counts=np.bincount(bins[groups==g],minlength=3)+1; W.append([F(int(v),int(sum(counts))) for v in counts])
 Q={x:[F(3*max(0,y-sum(a*b for a,b in zip(cap,x)))) for y in q] for x in X}; C={x:sum(a*b for a,b in zip(cost,x)) for x in X}; d=[[F(abs(i-j),2) for j in range(3)] for i in range(3)]
 for r in radii:
  L={}
  for x,v in Q.items():
   ls={F(0)}|{(v[j]-v[k])/(d[i][j]-d[i][k]) for i,j,k in product(range(3),repeat=3) if d[i][j]!=d[i][k] and (v[j]-v[k])/(d[i][j]-d[i][k])>0}; L[x]=[]
   for l in ls:
    a=[max(v[j]-l*d[i][j] for j in range(3)) for i in range(3)]; b=[sum(wi*ai for wi,ai in zip(w,a)) for w in W]; L[x].append((C[x]+r*l+b[0],b[2]-b[0],b[1]-b[0]))
  for idx,t in test.iterrows():
   g=int(np.searchsorted(shock,t.iprod,side='right')); w=W[g]; z=[(F(0),F(0)),(F(0),F(1)),(F(1),F(0))][g]; vals={x:C[x]+primal(Q[x],w,r) for x in X}; assert all(vals[x]==value(L[x],z) for x in X); x=min(X,key=vals.get); realized=C[x]+3*max(0,t.duration-sum(a*b for a,b in zip(cap,x))); rows.append(dict(fold=fold,index=int(idx),radius=str(r),group=g,decision=x,realized=float(realized),predicted=float(vals[x]),duration=float(t.duration),support=q,weights=list(map(str,w))))
  for target,z0 in product(X,[(F(0),F(0)),(F(1),F(0)),(F(0),F(1))]):
   a,_=cg(L,target,z0,F(1)); b,_=certificate(L,target,z0,F(1)); assert (a is None)==(b is None) and (a is None or a[0]==b[0]); reg=None
   if a:
    z=a[1]; w=[(1-sum(z))*W[0][j]+z[0]*W[2][j]+z[1]*W[1][j] for j in range(3)]; v={x:C[x]+primal(Q[x],w,r) for x in X}; reg=v[target]-min(v.values()); assert reg<=1
   inv.append(dict(fold=fold,radius=str(r),target=target,z0=list(map(str,z0)),distance=None if a is None else str(a[0]),witness=None if a is None else list(map(str,a[1])),regret=None if reg is None else str(reg)))
# Larger synthetic capacity-contract forward MILP, no enumeration; distinct solvers.
for n in [10,30,50,100]:
 rng=np.random.default_rng(131+n); caps=rng.integers(1,9,n); costs=rng.integers(2,20,n); S=3; q=[int(n*.8),int(n*1.5),int(n*2.5)]; N=n+7; A=[]; b=[]
 for j in range(S):
  a=np.zeros(N);a[:n]=-caps;a[n+j]=-1;A.append(a);b.append(-q[j])
 for i,j in product(range(S),repeat=2):
  a=np.zeros(N);a[n+j]=3;a[n+3]=-abs(i-j)/2;a[n+4+i]=-1;A.append(a);b.append(0)
 A=np.array(A); b=np.array(b); ub=np.r_[np.ones(n),np.full(7,np.inf)]; solver=ca.conic('cbc'+str(n),'cbc',{'a':ca.Sparsity.dense(len(b),N)},{'discrete':[True]*n+[False]*7,'print_time':False})
 for r,w in product([0,.1,.3],[[.2,.3,.5],[.6,.3,.1]]):
  obj=np.r_[costs,[0]*3,r,w]; t=time.perf_counter(); c=solver(a=ca.DM(A),g=obj,lba=np.full(len(b),-np.inf),uba=b,lbx=np.zeros(N),ubx=ub); ct=time.perf_counter()-t; t=time.perf_counter(); h=milp(obj,integrality=[1]*n+[0]*7,bounds=Bounds(np.zeros(N),ub),constraints=LinearConstraint(A,-np.inf,b),options={'mip_rel_gap':0}); ht=time.perf_counter()-t; assert solver.stats()['success'] and h.success; cv=float(c['cost']); assert abs(cv-h.fun)<1e-5; checks.append(dict(n=n,radius=r,weights=w,cbc=cv,highs=h.fun,cbc_seconds=ct,highs_seconds=ht))
(root/'results/phase131.json').write_text(json.dumps(dict(oos=rows,inverse=inv,forward=checks),indent=2)); print('OOS',len(rows),'inverse',len(inv),sum(a['distance'] is not None for a in inv),'forward',len(checks),max(abs(a['cbc']-a['highs']) for a in checks));print(pd.DataFrame(rows).groupby('radius').realized.agg(['mean','max']));print(pd.DataFrame(inv).groupby('radius').distance.count())
