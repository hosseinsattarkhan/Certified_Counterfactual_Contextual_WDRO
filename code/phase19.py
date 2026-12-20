import numpy as np, csv,time,itertools
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from phase17_benders import Model
from pathlib import Path
class Multi(Model):
 def __init__(self,seed,n,m,S):
  super().__init__(seed,n,m); g=np.random.default_rng(seed+100);self.S=S;self.dem=g.uniform(1,4,(S,m))*np.linspace(.35,2.4,S)[:,None];self.a=np.eye(S)[0];self.b=np.eye(S)[-1]-self.a;self.d=abs(np.arange(S)[:,None]-np.arange(S))/(S-1);self.r=.12;self.cache={};self.solves=0
 def lines(self,x):
  key=tuple(x)
  if key in self.cache:return self.cache[key]
  q=np.array([self.oracle(x,s)[0] for s in range(self.S)]); ls={0.}
  for i,j,k in itertools.product(range(self.S),repeat=3):
   den=self.d[i,j]-self.d[i,k]
   if abs(den)>1e-12:
    l=(q[j]-q[k])/den
    if l>0:ls.add(l)
  L=[]
  for l in ls:
   al=np.max(q[None,:]-l*self.d,axis=1);L.append([self.c@x+self.r*l+self.a@al,self.b@al])
  self.cache[key]=np.array(L);return self.cache[key]
 def separate(self,z):
  self.solves+=1;n=self.n;S=self.S;k=len(self.q);N=n+S*k+1+S; rows=[];lo=[];hi=[]
  for s in range(S):
   for j in range(n+self.m):
    row=np.zeros(N);row[n+s*k:n+(s+1)*k]=self.A[j]
    if j<n:row[j]=-self.cap[j];l=-np.inf;h=0
    else:l=h=self.dem[s,j-n]
    rows.append(row);lo.append(l);hi.append(h)
  for i,j in itertools.product(range(S),repeat=2):
   row=np.zeros(N);row[n+j*k:n+(j+1)*k]=self.q;row[n+S*k]=-self.d[i,j];row[n+S*k+1+i]=-1;rows.append(row);lo.append(-np.inf);hi.append(0)
  obj=np.r_[self.c,np.zeros(S*k),self.r,self.a+self.b*z];r=milp(obj,integrality=np.r_[np.ones(n),np.zeros(N-n)],bounds=Bounds(np.r_[np.zeros(n+S*k+1),np.full(S,-np.inf)],np.r_[np.ones(n),np.full(N-n,np.inf)]),constraints=LinearConstraint(rows,lo,hi),options={'presolve':False,'mip_rel_gap':0});assert r.success,r.message
  return r.fun,np.rint(r.x[:n])
def val(L,z):return min(L[:,0]+L[:,1]*z)
def regions(T):
 out=[]
 for a,b in T:
  R=clip((0.,1.),T[:,0]-a,T[:,1]-b,reverse=True)
  if R is not None:out.append((R,a,b))
 return out
def clip(R,A,B,reverse=False):
 l,h=R
 for a,b in zip(A,B):
  if reverse:a,b=-a,-b
  if abs(b)<1e-10:
   if a>1e-8:return None
  elif b>0:h=min(h,-a/b)
  else:l=max(l,-a/b)
  if l>h+1e-9:return None
 return l,max(l,h)
def search(M,target,z0,eps,warm=False,full=False):
 T=M.lines(target); R=regions(T); seen=set(); calls=0
 def add(x):
  nonlocal R
  key=tuple(x)
  if key in seen:return
  seen.add(key);L=M.lines(x);new=[]
  for r,a,b in R:
   rr=clip(r,a-L[:,0]-eps,b-L[:,1]);
   if rr is not None:new.append((rr,a,b))
  R=new
 if full:
  for x in itertools.product([0.,1.],repeat=M.n):add(np.array(x))
 elif warm:
  for z in [0.,1.]:add(M.separate(z)[1])
 while R:
  z=min((min(max(z0,l),h) for (l,h),a,b in R),key=lambda z:abs(z-z0))
  if full:return z,len(seen)
  v,x=M.separate(z);calls+=1
  if val(T,z)-v<=eps+1e-7:return z,len(seen)
  assert tuple(x) not in seen,'numerical repeat';add(x)
 return None,len(seen)
def run():
 rows=[]
 for n,m,S in [(4,3,3),(6,4,4),(9,5,5)]:
  for seed in range(5):
   M=Multi(seed,n,m,S);target=M.separate(0)[1] if seed!=4 else np.zeros(n);ref=None
   for method in (['full','cold','warm'] if n<9 else ['cold','warm']):
    M.cache={};M.calls=M.solves=0;t=time.perf_counter();z,k=search(M,target,.85,.05,warm=method=='warm',full=method=='full');elapsed=time.perf_counter()-t
    if method in ('full','cold') and (method=='full' or n==9):ref=z
    assert (z is None and ref is None) or (z is not None and ref is not None and abs(abs(z-.85)-abs(ref-.85))<1e-6)
    regret=None
    if z is not None:regret=val(M.lines(target),z)-M.separate(z)[0];assert regret<=.050001
    rows.append(dict(n=n,m=m,S=S,seed=seed,method=method,z=z,regret=regret,competitors=k,lp=M.calls,milp=M.solves,seconds=elapsed));print(rows[-1],flush=True)
 p=Path(__file__).resolve().parents[1]/'results/phase19.csv'
 with p.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
