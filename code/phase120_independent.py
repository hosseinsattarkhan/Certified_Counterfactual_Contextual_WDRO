"""Independent network simplex recourse and rational interval CE; synthetic emergency depot case."""
from fractions import Fraction as F
import itertools,csv
from pathlib import Path
import networkx as nx
import numpy as np
from phase17_benders import Model

def instance():
 m=Model(0,4,3);m.cap=np.array([8,7,9,6]);m.c=np.array([8,7,10,6]);m.cost=np.array([[1,4,3,5],[4,1,3,2],[5,3,1,2]]);m.dem=np.array([[2,3,2],[7,6,5]]);m.q=np.r_[m.cost.ravel(),[10]*3];return m

def flow(m,x,s):
 g=nx.DiGraph();D=int(sum(m.dem[s]));g.add_node('source',demand=-D)
 for i in range(m.m):g.add_node(('c',i),demand=int(m.dem[s,i]));g.add_edge('source',('c',i),capacity=D,weight=10)
 for j in range(m.n):
  g.add_edge('source',('f',j),capacity=int(m.cap[j]*x[j]),weight=0)
  for i in range(m.m):g.add_edge(('f',j),('c',i),capacity=D,weight=int(m.cost[i,j]))
 return nx.network_simplex(g)[0]

def line(c,q,r,z):
 d=q[1]-q[0]; a,b=(F(1),F(0)) if d>=0 and z+r>=1 else ((r,F(1)) if d>=0 else ((F(0),F(0)) if z-r<=0 else (-r,F(1))))
 return F(c+q[0])+d*a,d*b

def ce(costs,target,z0,r,eps):
 best=None
 for lo,hi in zip(sorted({F(0),r,1-r,F(1)}),sorted({F(0),r,1-r,F(1)})[1:]):
  mid=(lo+hi)/2; a,b=line(*costs[target],r,mid)
  for c,q in costs.values():
   u,v=line(c,q,r,mid); A=b-v; B=eps-a+u
   if A>0:hi=min(hi,B/A)
   elif A<0:lo=max(lo,B/A)
   elif B<0:lo,hi=F(1),F(0);break
  if lo<=hi:
   z=min(hi,max(lo,z0));d=abs(z-z0)
   if best is None or d<best[0]:best=(d,z)
 return best

def main():
 m=instance(); costs={};err=0
 for x in itertools.product([0,1],repeat=m.n):
  q=[flow(m,x,s) for s in range(2)]; ref=[m.oracle(np.array(x),s)[0] for s in range(2)];err=max(err,max(abs(a-b) for a,b in zip(q,ref)));costs[x]=(int(m.c@x),q)
 assert err<1e-8
 rows=[];fwd=0
 for r,eps,z0 in itertools.product(map(F,['0','.1','.25','.4']),map(F,['0','.05','1','3']),map(F,['.2','.5','.8'])):
  def value(x,z):a,b=line(*costs[x],r,z);return a+b*z
  target=min(costs,key=lambda x:value(x,F(0)))
  ans=ce(costs,target,z0,r,eps)
  if ans:
   d,z=ans;reg=value(target,z)-min(value(x,z) for x in costs);assert reg<=eps
  else:d=z=reg=None
  rows.append(dict(radius=float(r),epsilon=float(eps),factual=float(z0),target=str(target),distance=None if d is None else float(d),context=None if z is None else float(z),regret=None if reg is None else float(reg)))
 # independent forward checks at original radius using existing Benders
 for z in map(F,['0','.1','.3','.5','.7','.9','1']):
  v,x,_=m.solve(float(z),[[],[]]);ref=min(sum([a,b*z]) for c,q in costs.values() for a,b in [line(c,q,F('.1'),z)]);assert abs(v-float(ref))<1e-5;fwd+=1
 p=Path(__file__).resolve().parents[1]/'results';
 with (p/'phase120_sensitivity.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 (p/'phase120_validation.txt').write_text(f'32 recourse comparisons; max error {err}; {fwd} forward comparisons; {len(rows)} exact rational inverse sensitivity cases; feasible {sum(r["distance"] is not None for r in rows)}. Synthetic case, not external data.\n')
 print((p/'phase120_validation.txt').read_text())
if __name__=='__main__':main()
