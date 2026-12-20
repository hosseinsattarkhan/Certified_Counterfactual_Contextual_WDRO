"""Solver-free verification of exported regional upper certificates."""
import json
from fractions import Fraction as F
from pathlib import Path
rows=json.loads((Path(__file__).resolve().parents[1]/'results/phase135.json').read_text())
count=0
for row in rows:
 T=[list(map(F,a)) for a in row['T']]; R=[list(map(F,a)) for a in row['R']]; assert len(R)==len(row['cert'])
 for (d,e,f),c in zip(R,row['cert']):
  b=list(map(F,c['beta'])); m=list(map(F,c['mu'])); assert len(b)==len(T) and len(m)==3 and min(b+m)>=0 and sum(b)==1
  assert -m[0]+m[2]==sum(v*(a[1]-e) for v,a in zip(b,T)); assert -m[1]+m[2]==sum(v*(a[2]-f) for v,a in zip(b,T))
  assert F(c['upper'])==m[2]+sum(v*(a[0]-d) for v,a in zip(b,T)); count+=1
 assert F(row['upper'])==max(F(c['upper']) for c in row['cert'])
print(f'Verified {count} branch certificates across {len(rows)} comparisons')
