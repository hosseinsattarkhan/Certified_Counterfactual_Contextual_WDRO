"""Diversified fixed targets; independent primal transport via concave hull allocation."""
from phase127 import cg
from phase125 import F,lines,value,certificate,Certified
from phase120_independent import flow
from itertools import product
import numpy as np,json,time
from pathlib import Path

def primal(q,w,r):
    # Each source's attainable (distance,reward) upper concave envelope.
    seg=[]; v=F(0)
    for i,wi in enumerate(w):
        pts={}
        for j,y in enumerate(q):
            d=F(abs(i-j),len(q)-1);pts[d]=max(pts.get(d,y),y)
        hull=[]
        for x,y in sorted(pts.items()):
            while len(hull)>=2 and (hull[-1][1]-hull[-2][1])*(x-hull[-1][0]) <= (y-hull[-1][1])*(hull[-1][0]-hull[-2][0]):hull.pop()
            hull.append((x,y))
        v+=wi*hull[0][1]
        for (a,b),(c,d) in zip(hull,hull[1:]):
            if d>b:seg.append(((d-b)/(c-a),wi*(c-a)))
    for slope,cap in sorted(seg,reverse=True):
        used=min(r,cap);v+=slope*used;r-=used
    return v

def main():
    rows=[];checks=0
    for n,seed,S in product([4,6],[8,9],[3,4]):
        M=Certified(seed,n,3,S)
        for k in ['cap','c','cost','dem']:setattr(M,k,np.ceil(getattr(M,k)).astype(int))
        M.q=np.r_[M.cost.ravel(),[10]*M.m]
        Q={x:[F(int(flow(M,x,s))) for s in range(S)] for x in product([0,1],repeat=n)}
        anchor=lines(M,F(1,10)); targets={min(anchor,key=lambda x:value(anchor[x],z)) for z in [(F(0),F(0)),(F(1),F(0)),(F(0),F(1))]}
        for r in [F(0),F(1,10),F(3,10)]:
            L=lines(M,r)
            for z in [(F(1,5),F(3,5)),(F(3,5),F(1,5)),(F(0),F(0))]:
                w=[F(0)]*S;w[0]=1-sum(z);w[-1]=z[0];w[1]=z[1]
                for x,q in Q.items():
                    assert F(int(M.c@x))+primal(q,w,r)==value(L[x],z);checks+=1
            for t,z0,e in product(sorted(targets),[(F(1,5),F(3,5)),(F(3,5),F(1,5))],[F(0),F(1,20),F(2)]):
                a=time.perf_counter();b,trace=cg(L,t,z0,e);ct=time.perf_counter()-a
                a=time.perf_counter();ref,_=certificate(L,t,z0,e);rt=time.perf_counter()-a
                assert (b is None)==(ref is None) and (b is None or b[0]==ref[0])
                if b:
                    z=b[1];w=[F(0)]*S;w[0]=1-sum(z);w[-1]=z[0];w[1]=z[1]
                    vals={x:F(int(M.c@x))+primal(q,w,r) for x,q in Q.items()};reg=vals[t]-min(vals.values());assert reg<=e
                else:reg=None
                rows.append(dict(n=n,seed=seed,S=S,r=str(r),target=t,z0=list(map(str,z0)),epsilon=str(e),distance=None if b is None else str(b[0]),regret=None if reg is None else str(reg),cg_seconds=ct,reference_seconds=rt))
    p=Path(__file__).resolve().parents[1]/'results/phase129.json';p.write_text(json.dumps(dict(primal_checks=checks,rows=rows),indent=2));print(len(rows),checks,sum(x['distance'] is not None for x in rows))
    for r in ['0','1/10','3/10']:
        a=[x for x in rows if x['r']==r];print(r,len(a),sum(x['distance'] is not None for x in a))
if __name__=='__main__':main()
