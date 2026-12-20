"""Targeted diagnostic reruns; preserve original benchmark and tolerances."""
import argparse, json, time, traceback, sys
from pathlib import Path
import numpy as np
import scipy
import phase137, phase111, phase17_benders

# Record solver failures and the last forward iterations without altering solver options.
def wrap_solver(fn, name):
 def wrapped(*a, **kw):
  r=fn(*a, **kw)
  if not r.success:
   print(json.dumps(dict(event=name,status=int(r.status),message=str(r.message))),flush=True)
  return r
 return wrapped
phase111.milp=wrap_solver(phase111.milp,'master_milp')
phase17_benders.linprog=wrap_solver(phase17_benders.linprog,'recourse_lp')

# Capture original exception frame locals, including the final Benders gap.
def details(exc):
 out=[]; tb=exc.__traceback__
 while tb:
  f=tb.tb_frame; loc=f.f_locals; d=dict(file=Path(f.f_code.co_filename).name,line=tb.tb_lineno,function=f.f_code.co_name)
  for k in ('_','s','iteration','v','a','z','z0'):
   if k in loc:
    val=loc[k]
    if isinstance(val,(int,float,np.number)):d[k]=float(val)
    elif k in ('z','z0') and isinstance(val,np.ndarray):d[k]=val.tolist()
  r=loc.get('r')
  if hasattr(r,'status'):
   d.update(solver_status=int(r.status),solver_message=str(r.message),objective=r.fun)
   if isinstance(loc.get('v'),(float,np.number)) and r.fun is not None:d['gap']=float(loc['v']-r.fun)
   if all(k in loc for k in ('a','b','x')) and np.isscalar(loc['a']) and r.fun is not None:d['cut_residual']=float(loc['a']+loc['b']@loc['x']-r.fun)
  out.append(d);tb=tb.tb_next
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--requests',type=int,default=50);a=p.parse_args();path=Path(a.out)
 cases=[(4,3,1370)] if a.smoke else [(50,5,1374),(100,5,1372),(100,10,1372)]
 done=set()
 if path.exists():
  for line in path.read_text().splitlines():
   r=json.loads(line);done.add((r['n'],r['S'],r['seed'],r['policy'],r['requests']))
 for n,S,seed in cases:
  policies=['base','regional'];np.random.default_rng(seed+n+S).shuffle(policies)
  for policy in policies:
   if (n,S,seed,policy,a.requests) in done:continue
   print('START',n,S,seed,policy,flush=True);start=time.perf_counter()
   try:r=phase137.run(n,S,seed,a.requests,policy)
   except Exception as e:r=dict(n=n,S=S,seed=seed,policy=policy,status=repr(e),traceback=traceback.format_exc(),frames=details(e))
   r.update(requests=a.requests,elapsed=time.perf_counter()-start,scipy=scipy.__version__,numpy=np.__version__,python=sys.version)
   with path.open('a',encoding='utf8') as f:f.write(json.dumps(r)+'\n')
   print('END',n,S,seed,policy,r['status'],flush=True)
if __name__=='__main__':main()
