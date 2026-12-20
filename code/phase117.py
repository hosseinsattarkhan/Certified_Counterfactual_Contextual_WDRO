import numpy as np,time,csv,itertools
from pathlib import Path
from phase111 import Solver
from sklearn.linear_model import Ridge

def robust(M,q,z):
 ls={0.}
 for i,j,k in itertools.product(range(M.S),repeat=3):
  d=M.d[i,j]-M.d[i,k]
  if d and (v:=(q[j]-q[k])/d)>0:ls.add(v)
 w=M.a+M.B@z
 return min(M.r*l+w@np.max(q[None,:]-l*M.d,axis=1) for l in ls)
def check(M,x,z,t,partial):
 u=10*M.dem.sum(axis=1)
 l=np.array([max([0.]+[a+b@x for a,b in bank]) for bank in M.bank])
 for count,s in enumerate(list(np.argsort(-(u-l)))+[None]):
  if partial and M.c@x+robust(M,l,z)>=t-.05+1e-7:return False,count
  if partial and M.c@x+robust(M,u,z)<t-.05-1e-7:return True,count
  if s is None:return M.c@x+robust(M,u,z)<t-.05,count
  q,a,b=M.oracle(x,s);l[s]=u[s]=q;M.bank[s].append((a,b))
def run():
 rows=[]
 for n,S in [(12,5),(30,5),(50,7)]:
  for seed in range(2):
   g=np.random.default_rng(seed+800); contexts=g.dirichlet([1,1,1],size=8)[:,:2]; xs=(g.random((8,12,n))<.25).astype(float); target=(g.random(n)<.3).astype(float);ref=None
   for policy in ['exact','screen','rank','cost','bandit']:
    M=Solver(seed,n,8,S);T=M.pieces(target);M.calls=0;labels=[];data=[];A=[np.eye(4),np.eye(4)];b=[np.zeros(4),np.zeros(4)];actions=[0,0];hits=[];start=time.perf_counter()
    for z,bank in zip(contexts,xs):
     t=min(T@np.r_[1,z]);f=np.array([[1,x.mean(),M.c@x/n,np.abs(x-target).mean()] for x in bank]);order=np.arange(len(bank))
     if len(data)>=12 and policy in ['rank','cost']:
      X,y,c=map(np.asarray,zip(*data))
      if policy=='cost':order=np.argsort(-Ridge().fit(X,y/(1+c)).predict(f))
      else:
       j=np.arange(0,len(y)-1,2);k=j+1;mask=y[j]!=y[k];j=j[mask];k=k[mask]
       if len(j):order=np.argsort(-Ridge().fit(X[j]-X[k],y[j]-y[k]).predict(f))
     out={};first=0
     for i in order:
      v=f[i];a=int(policy!='exact')
      if policy=='bandit':a=int(np.argmax([v@np.linalg.solve(A[k],b[k])+.5*np.sqrt(v@np.linalg.solve(A[k],v)) for k in range(2)]))
      st=time.perf_counter();y,c=check(M,bank[i],z,t,a);dt=time.perf_counter()-st;actions[a]+=1
      if policy=='bandit':A[a]+=np.outer(v,v);b[a]-=v*dt*1000
      data.append((v,int(y),c));out[i]=y
      if not first and y:first=len(out)
     labels.extend(out[i] for i in range(len(bank)));hits.append(first or 12)
    if ref is None:ref=labels
    rows.append(dict(n=n,S=S,seed=seed,policy=policy,checks=len(labels),lp=M.calls,seconds=time.perf_counter()-start,mismatch=sum(a!=b for a,b in zip(ref,labels)),first_hit_mean=np.mean(hits),exact_actions=actions[0],screen_actions=actions[1]));print(rows[-1],flush=True)
    with (Path(__file__).resolve().parents[1]/'results/phase117.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
