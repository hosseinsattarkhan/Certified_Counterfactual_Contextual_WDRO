import numpy as np,itertools,time,csv
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from phase19 import Multi
from pathlib import Path
class Solver(Multi):
 def __init__(self,*args):
  super().__init__(*args); self.B=np.column_stack([np.eye(self.S)[-1]-self.a,np.eye(self.S)[1]-self.a]);self.bank=[[] for _ in range(self.S)];self.qcache={};self.master=0
 def qvals(self,x):
  key=tuple(x)
  if key not in self.qcache:
   v=[]
   for s in range(self.S):
    q,a,b=self.oracle(x,s);v.append(q);self.bank[s].append((a,b))
   self.qcache[key]=np.array(v)
  return self.qcache[key]
 def pieces(self,x):
  q=self.qvals(x);ls={0.}
  for i,j,k in itertools.product(range(self.S),repeat=3):
   den=self.d[i,j]-self.d[i,k]
   if den and (l:=(q[j]-q[k])/den)>0:ls.add(l)
  return np.array([np.r_[self.c@x+self.r*l+self.a@a,self.B.T@a] for l in sorted(ls) for a in [np.max(q[None,:]-l*self.d,axis=1)]])
 def sep(self,z,reuse=True):
  if not reuse:self.bank=[[] for _ in range(self.S)]
  n,S=self.n,self.S;N=n+2*S+1;w=self.a+self.B@z
  for _ in range(500):
   A=[];b=[]
   for s in range(S):
    for a,v in self.bank[s]:
     row=np.zeros(N);row[:n]=v;row[n+s]=-1;A.append(row);b.append(-a)
   for i,j in itertools.product(range(S),repeat=2):
    row=np.zeros(N);row[n+j]=1;row[n+S]=-self.d[i,j];row[n+S+1+i]=-1;A.append(row);b.append(0)
   self.master+=1;r=milp(np.r_[self.c,np.zeros(S),self.r,w],integrality=np.r_[np.ones(n),np.zeros(N-n)],bounds=Bounds(np.zeros(N),np.r_[np.ones(n),np.full(N-n,np.inf)]),constraints=LinearConstraint(A,-np.inf,b),options={'presolve':False,'mip_rel_gap':0});assert r.success
   x=np.rint(r.x[:n]);q=self.qvals(x);v=min(self.pieces(x)@np.r_[1,z]);
   if v-r.fun<1e-7:return v,x
   # cached decisions may need cuts restored in cold mode
   if not reuse:
    for s in range(S):
     if q[s]>r.x[n+s]+1e-8:
      _,a,b=self.oracle(x,s);self.bank[s].append((a,b))
  raise RuntimeError('limit')
 def direct2(self,z):
  old=self.b;self.b=self.B@z
  try:return self.separate(1.)
  finally:self.b=old
 def search(self,target,mode):
  T=self.pieces(target);seen={};z0=np.array([.7,.2]);outer=0;sep=0
  if mode=='full':
   for x in itertools.product([0.,1.],repeat=self.n):seen[x]=self.pieces(np.array(x))
  while True:
   best=None
   for a in T:
    A=[[1,1,0,0],[1,0,-1,0],[-1,0,-1,0],[0,1,0,-1],[0,-1,0,-1]];b=[1,.7,-.7,.2,-.2]
    for L in seen.values():
     for l in L:A.append([*(a[1:]-l[1:]),0,0]);b.append(.05-a[0]+l[0])
    outer+=1;r=linprog([0,0,1,1],A_ub=A,b_ub=b,bounds=(0,None),method='highs');assert r.success or r.status==2
    if r.success and (best is None or r.fun<best.fun):best=r
   if best is None:return None,None,outer,sep,len(seen)
   z=best.x[:2]
   if mode=='full':return best.fun,z,outer,sep,len(seen)
   v,x=self.sep(z,mode!='cold');sep+=1
   if min(T@np.r_[1,z])-v<=.0500002:return best.fun,z,outer,sep,len(seen)
   assert tuple(x) not in seen;seen[tuple(x)]=self.pieces(x)
def run():
 rows=[]
 for n,m,S in [(4,3,3),(6,4,4),(10,6,5)]:
  for seed in range(3):
   base=Solver(seed,n,m,S);target=base.direct2(np.zeros(2))[1] if seed!=2 else np.zeros(n);ref=None
   for mode in (['full','reuse','cold'] if n<10 else ['reuse','cold']):
    M=Solver(seed,n,m,S);t=time.perf_counter();d,z,o,s,k=M.search(target,mode);elapsed=time.perf_counter()-t;calls=M.calls;masters=M.master
    if mode in ['full'] or (n==10 and mode=='reuse'):ref=d
    assert (d is None and ref is None) or (d is not None and ref is not None and abs(d-ref)<1e-6)
    if z is not None:assert min(M.pieces(target)@np.r_[1,z])-M.direct2(z)[0]<=.050001
    rows.append(dict(n=n,S=S,seed=seed,mode=mode,distance=d,recourse_lp=calls,master_milp=masters,outer_lp=o,separations=s,rivals=k,seconds=elapsed));print(rows[-1],flush=True)
 p=Path(__file__).resolve().parents[1]/'results/phase111.csv'
 with p.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
