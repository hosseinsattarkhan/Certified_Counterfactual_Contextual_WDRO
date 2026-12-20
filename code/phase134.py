"""Regional rival redundancy: exact rational active-cell maximization; LP cross-check."""
from phase125 import F,lines,value,certificate,Certified,clip
from itertools import product
from pathlib import Path
from scipy.optimize import linprog
import numpy as np,json,time

def margin(T,R):
    best=None
    for a,b,c in T:
        P=[(F(0),F(0)),(F(1),F(0)),(F(0),F(1))]
        for d,e,f in T:
            P=clip(P,b-e,c-f,d-a)
        for d,e,f in R:
            for z in P:
                v=a-d+(b-e)*z[0]+(c-f)*z[1]
                best=v if best is None else max(best,v)
    return best

def lp_margin(T,R):
    vals=[]
    for d,e,f in R:
        res=linprog([0,0,-1],A_ub=[[1,1,0]]+[[float(e-b),float(f-c),1] for a,b,c in T],b_ub=[1]+[float(a-d) for a,b,c in T],bounds=[(0,None),(0,None),(None,None)],method='highs')
        assert res.success
        vals.append(-res.fun)
    return max(vals)

def main():
    rows=[]; checks=0; err=0
    for n,S,seed in product([4,6],[3,4],[134,135]):
        M=Certified(seed,n,3,S)
        for k in ['cap','c','cost','dem']:setattr(M,k,np.ceil(getattr(M,k)).astype(int))
        M.q=np.r_[M.cost.ravel(),[10]*M.m]
        for r in [F(0),F(1,10),F(3,10)]:
            L=lines(M,r);t=min(L,key=lambda x:value(L[x],(F(0),F(0))))
            start=time.perf_counter(); margins={x:margin(L[t],R) for x,R in L.items()};prep=time.perf_counter()-start
            for x,R in L.items():
                v=lp_margin(L[t],R);err=max(err,abs(v-float(margins[x])));assert abs(v-float(margins[x]))<1e-7;checks+=1
            for eps,z0 in product([F(0),F(1,20),F(2)],[(F(1,5),F(3,5)),(F(3,5),F(1,5))]):
                reduced={x:R for x,R in L.items() if margins[x]>eps or x==t}
                start=time.perf_counter();a,_=certificate(L,t,z0,eps);full=time.perf_counter()-start
                start=time.perf_counter();b,_=certificate(reduced,t,z0,eps);small=time.perf_counter()-start
                assert (a is None)==(b is None) and (a is None or a[0]==b[0]);assert b is None or value(L[t],b[1])-min(value(R,b[1]) for R in L.values())<=eps
                rows.append(dict(n=n,S=S,seed=seed,r=str(r),eps=str(eps),z0=list(map(str,z0)),rivals=len(L)-1,removed=len(L)-len(reduced),distance=None if b is None else str(b[0]),preprocess_seconds=prep,full_seconds=full,reduced_seconds=small))
    out=dict(lp_checks=checks,max_error=err,rows=rows);(Path(__file__).resolve().parents[1]/'results/phase134.json').write_text(json.dumps(out,indent=2));print(len(rows),checks,err,sum(x['removed'] for x in rows),sum(x['rivals'] for x in rows),sum(x['full_seconds'] for x in rows),sum(x['reduced_seconds'] for x in rows),sum(x['preprocess_seconds'] for x in rows)/6)
if __name__=='__main__':main()
