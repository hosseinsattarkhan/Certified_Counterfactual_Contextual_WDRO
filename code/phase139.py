"""Targeted numerical recovery; unchanged Benders stopping tolerance."""
import argparse,json,time,traceback,sys
from pathlib import Path
import numpy as np
import scipy
import phase111,phase137
original=phase111.milp
stats={}
def checked_milp(*args,**kwargs):
    opts=dict(kwargs.pop('options',{})); opts.update(mip_feasibility_tolerance=1e-9)
    for presolve in (False,True):
        stats['attempts']=stats.get('attempts',0)+1
        r=original(*args,**kwargs,options=dict(opts,presolve=presolve))
        if r.success and r.x is not None:
            x=r.x; c=np.asarray(args[0]); con=kwargs['constraints']; b=kwargs['bounds']; integ=np.asarray(kwargs['integrality'])!=0
            residual=max(0.,float(np.max(con.A@x-con.ub)),float(np.max(con.lb-con.A@x)),float(np.max(b.lb-x)),float(np.max(x-b.ub)),float(np.max(np.abs(x[integ]-np.rint(x[integ])))))
            dual=getattr(r,'mip_dual_bound',None)
            if residual<=1e-8 and dual is not None and np.isfinite(dual) and abs(float(c@x)-r.fun)<=1e-8 and -1e-8<=r.fun-dual<=1e-8:
                # Use solver-reported lower bound, not incumbent objective, in Benders gap.
                r.fun=min(r.fun,dual)
                if presolve:stats['fallback_success']=stats.get('fallback_success',0)+1
                return r
        stats['rejected']=stats.get('rejected',0)+1
        print('MASTER RETRY',presolve,r.status,r.message,flush=True)
    raise RuntimeError('master failed numerical checks after both attempts')
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--requests',type=int,default=50);p.add_argument('--smoke',action='store_true');a=p.parse_args();path=Path(a.out)
    done={(r['n'],r['S'],r['seed'],r['policy'],r['requests']) for r in map(json.loads,path.read_text().splitlines()) if r['status']=='ok'} if path.exists() else set()
    phase111.milp=checked_milp
    for n,S,seed in ([(4,3,1370)] if a.smoke else [(50,5,1374),(100,5,1372),(100,10,1372)]):
        policies=['base','regional'];np.random.default_rng(seed+n+S).shuffle(policies)
        for policy in policies:
            if (n,S,seed,policy,a.requests) in done:continue
            stats.clear();start=time.perf_counter();print('START',n,S,seed,policy,flush=True)
            try:r=phase137.run(n,S,seed,a.requests,policy)
            except Exception as e:r=dict(n=n,S=S,seed=seed,policy=policy,status=repr(e),traceback=traceback.format_exc())
            r.update(requests=a.requests,elapsed=time.perf_counter()-start,master_checks=dict(stats),scipy=scipy.__version__,numpy=np.__version__,python=sys.version)
            with path.open('a',encoding='utf8') as f:f.write(json.dumps(r)+'\n')
            print('END',n,S,seed,policy,r['status'],flush=True)
if __name__=='__main__':main()
