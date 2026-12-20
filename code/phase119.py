"""Integrated partial rival certificates; exact fallback; resumable paired benchmark."""
import argparse,json,time,itertools
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from sklearn.linear_model import Ridge
from phase111 import Solver
from phase117 import robust
class Integrated(Solver):
 def __init__(self,*args):
  super().__init__(*args);self.rivals={};self.partial={};self.data=[];self.skips=0;self.outer=0
 def lines_q(self,x,q):
  ls={0.}
  for i,j,k in itertools.product(range(self.S),repeat=3):
   d=self.d[i,j]-self.d[i,k]
   if d and (v:=(q[j]-q[k])/d)>0:ls.add(v)
  return np.array([np.r_[self.c@x+self.r*l+self.a@a,self.B.T@a] for l in sorted(ls) for a in [np.max(q[None,:]-l*self.d,axis=1)]])
 def screen(self,k,z,t):
  x=np.array(k);u,done=self.partial.setdefault(k,(10*self.dem.sum(axis=1),set()));l=np.array([max([0.]+[a+b@x for a,b in bank]) for bank in self.bank]);l=np.minimum(l,u);count=0
  for s in list(np.argsort(-(u-l)))+[None]:
   if self.c@x+robust(self,u,z)<t-.0500003:return self.lines_q(x,u),count
   if self.c@x+robust(self,l,z)>=t-.05+1e-7 or s is None:return None,count
   if s in done:continue
   q,a,b=self.oracle(x,s);u[s]=l[s]=q;done.add(s);self.bank[s].append((a,b));count+=1
  return None,count
 def search_new(self,target,z0,policy,allx=False):
  T=self.pieces(target);seen={}
  if allx:
   for k in itertools.product([0.,1.],repeat=self.n):seen[k]=self.pieces(np.array(k))
  for _ in range(1000):
   best=None
   for a in T:
    A=[[1,1,0,0],[1,0,-1,0],[-1,0,-1,0],[0,1,0,-1],[0,-1,0,-1]];b=[1,z0[0],-z0[0],z0[1],-z0[1]]
    for L in seen.values():
     for l in L:A.append([*(a[1:]-l[1:]),0,0]);b.append(.05-a[0]+l[0])
    self.outer+=1;r=linprog([0,0,1,1],A_ub=A,b_ub=b,bounds=(0,None),method='highs')
    if r.status not in (0,2):raise RuntimeError(r.message)
    if r.success and (best is None or r.fun<best.fun):best=r
   if best is None:return None
   z=best.x[:2];u=np.r_[1,z];t=min(T@u)
   if allx:return float(best.fun)
   keys=list(self.rivals)[::-1] if policy!='base' else []
   def feat(k):return np.r_[z,np.mean(k),self.c@k/self.n,np.abs(np.array(k)-target).mean()]
   if policy=='exact_rank':keys.sort(key=lambda k:min(self.rivals[k]@u))
   if policy in ('learn','cost','pair') and len(self.data)>=8:
    X,y=map(np.asarray,zip(*self.data))
    if policy=='pair':
     i,j=np.where(y[:,None]>y[None,:]);i,j=i[-512:],j[-512:]
     model=Ridge().fit(X[i]-X[j],y[i]-y[j]) if len(i) else Ridge().fit(X,y)
    else:model=Ridge().fit(X,y)
    if keys:
     scores=model.predict(np.array([feat(k) for k in keys]));keys=[keys[i] for i in np.argsort(-scores,kind='stable')]
   hit=False
   for k in keys:
    # exact cached rivals: no LP required; partial screening useful only for uncached candidates
    L=self.rivals[k];ok=t-min(L@u)>.0500003
    self.data.append((feat(k),float(ok)));self.data=self.data[-256:]
    if ok and k not in seen:seen[k]=L;self.skips+=1;hit=True;break
   if hit:continue
   if policy in ('screen','learn','exact_rank','pair','cost'):
    # feasible one-bit neighbors of the target; never used to accept
    candidates=[tuple(np.where(np.arange(self.n)==j,1-target,target)) for j in range(min(self.n,4))]
    for k in candidates:
     if k in seen:continue
     L,c=self.screen(k,z,t)
     if L is not None:seen[k]=L;self.skips+=1;hit=True;break
   if hit:continue
   v,x=self.sep(z,True)
   if t-v<=.0500002:return float(best.fun)
   k=tuple(x);L=self.pieces(x)
   if k in seen and np.array_equal(seen[k],L):raise RuntimeError('repeated exact rival')
   seen[k]=L;self.rivals[k]=L
  raise RuntimeError('inverse iteration limit')
def main():
 p=argparse.ArgumentParser();p.add_argument('--sizes',nargs='+',type=int,default=[8,12]);p.add_argument('--seeds',type=int,default=2);p.add_argument('--repeats',type=int,default=2);p.add_argument('--requests',type=int,default=6);p.add_argument('--out',default='phase119.jsonl');a=p.parse_args();path=Path(__file__).resolve().parents[1]/'results'/a.out
 done={}
 if path.exists():
  for line in path.read_text().splitlines():
   r=json.loads(line);done[(r['n'],r['seed'],r['repeat'],r['policy'])]=r
 for n,seed,rep in itertools.product(a.sizes,range(2000,2000+a.seeds),range(a.repeats)):
  policies=['base','screen','exact_rank','learn','pair'];np.random.default_rng(seed+rep*10000+n).shuffle(policies)
  for policy in policies:
   key=(n,seed,rep,policy)
   if key in done:continue
   M=Integrated(seed,n,min(8,n),5);g=np.random.default_rng(seed+1200);start=time.perf_counter();ds=[]
   try:
    target=M.sep(np.zeros(2))[1];setup=time.perf_counter()-start;M.calls=M.master=0;start=time.perf_counter()
    for z in g.dirichlet([1,1,1],size=a.requests)[:,:2]:ds.append(M.search_new(target,z,policy))
    status='ok'
   except Exception as e:status=repr(e);setup=locals().get('setup',0)
   r=dict(n=n,seed=seed,repeat=rep,policy=policy,status=status,distances=ds,lp=M.calls,milp=M.master,outer=M.outer,skips=M.skips,seconds=time.perf_counter()-start,setup_seconds=setup)
   with path.open('a') as f:f.write(json.dumps(r)+'\n')
   done[key]=r;print(r,flush=True)
if __name__=='__main__':main()
