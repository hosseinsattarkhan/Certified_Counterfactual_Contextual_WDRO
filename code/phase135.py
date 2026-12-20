"""Exact verification of rationalized regional LP dual certificates on simplex."""
from phase134 import margin, Certified, lines, F, product
from scipy.optimize import linprog
import numpy as np,json
from pathlib import Path

def verify(T,R):
    out=[]
    for d,e,f in R:
        # simplex inequalities -z1<=0,-z2<=0,z1+z2<=1
        A=np.array([[0,0,1]+[0]*len(T),[0,0,0]+[1]*len(T),[-1,0,1]+[float(e-b) for a,b,c in T],[0,-1,1]+[float(f-c) for a,b,c in T]])
        # only last three equalities; objective mu3 + beta*(a-d)
        res=linprog([0,0,1]+[float(a-d) for a,b,c in T],A_eq=A[1:],b_eq=[1,0,0],bounds=(0,None),method='highs')
        assert res.success
        beta=[F(float(v)).limit_denominator(10**8) for v in res.x[3:]]
        assert sum(beta)==1 and min(beta)>=0
        # repair stationarity exactly using simplex support function
        p=sum(v*(b-e) for v,(a,b,c) in zip(beta,T));q=sum(v*(c-f) for v,(a,b,c) in zip(beta,T))
        m=max(F(0),p,q); mu=[m-p,m-q,m]
        u=m+sum(v*(a-d) for v,(a,b,c) in zip(beta,T))
        out.append(dict(beta=list(map(str,beta)),mu=list(map(str,mu)),upper=str(u)))
    return out

def main():
    rows=[]
    for n,S,seed in product([4,6],[3,4],[136,137]):
        M=Certified(seed,n,3,S)
        for k in ['cap','c','cost','dem']:setattr(M,k,np.ceil(getattr(M,k)).astype(int))
        M.q=np.r_[M.cost.ravel(),[10]*M.m]
        for r in [F(0),F(1,10),F(3,10)]:
            L=lines(M,r);t=min(L,key=lambda x:min(a for a,b,c in L[x]))
            for x,R in L.items():
                cert=verify(L[t],R);u=max(F(c['upper']) for c in cert);m=margin(L[t],R);assert u>=m
                rows.append(dict(n=n,S=S,seed=seed,r=str(r),target=list(t),rival=list(x),margin=str(m),upper=str(u),T=[[str(v) for v in a] for a in L[t]],R=[[str(v) for v in a] for a in R],cert=cert))
    p=Path(__file__).resolve().parents[1]/'results/phase135.json';p.write_text(json.dumps(rows));print(len(rows),sum(len(x['cert']) for x in rows),sum(x['margin']==x['upper'] for x in rows),max(float(F(x['upper'])-F(x['margin'])) for x in rows))
if __name__=='__main__':main()
