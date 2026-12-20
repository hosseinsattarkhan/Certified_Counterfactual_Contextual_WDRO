"""Exact finite-union geometry for the 3-contract illustrative instance (Section 3/8)."""
from fractions import Fraction as F
from itertools import product
import numpy as np
from scipy.optimize import linprog

CAP=[10,20,40]; COST=[12,25,55]; PEN=3; Q_SUPPORT=[16,28,37]
X=list(product([0,1],repeat=3)); S=3
D=[[F(abs(i-j),2) for j in range(S)] for i in range(S)]

def lines(r):
    out={}
    for x in X:
        v=[F(PEN*max(0,y-sum(a*b for a,b in zip(CAP,x)))) for y in Q_SUPPORT]
        ls={F(0)}|{(v[j]-v[k])/(D[i][j]-D[i][k]) for i,j,k in product(range(S),repeat=3)
                   if D[i][j]!=D[i][k] and (v[j]-v[k])/(D[i][j]-D[i][k])>0}
        L=[]
        for l in sorted(ls):
            a=[max(v[j]-l*D[i][j] for j in range(S)) for i in range(S)]
            L.append((F(sum(c*b for c,b in zip(COST,x)))+r*l+a[0], a[2]-a[0], a[1]-a[0]))
        out[x]=L
    return out

def value(L,z): return min(a+b*z[0]+c*z[1] for a,b,c in L)

def min_dist(L,t,z0,eps):
    """Minimum L1 distance over target branches (float LP); returns (dist,z) or None."""
    best=None
    for (a,b,c) in L[t]:
        A=[[1,1,0,0],[1,0,-1,0],[-1,0,-1,0],[0,1,0,-1],[0,-1,0,-1]]; rhs=[1,z0[0],-z0[0],z0[1],-z0[1]]
        for x,Lx in L.items():
            for (a2,b2,c2) in Lx:
                A.append([float(b-b2),float(c-c2),0,0]); rhs.append(float(eps-(a-a2)))
        r=linprog([0,0,1,1],A_ub=A,b_ub=rhs,bounds=(0,None),method='highs')
        if r.status==0 and (best is None or r.fun<best[0]-1e-12): best=(float(r.fun),r.x[:2].copy())
    return best
