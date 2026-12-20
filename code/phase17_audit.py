from phase17_benders import Model
import numpy as np
m=Model(3,12,10); z=.8
v,x,i=m.solve(z,[[],[]]); best=float('inf');bx=None
for k in range(2**m.n):
 y=np.array([(k>>j)&1 for j in range(m.n)]); q=[m.oracle(y,s)[0] for s in range(2)]; t=m.c@y+max((1-p)*q[0]+p*q[1] for p in m.weights(z))
 if t<best:best=t;bx=y
print('Benders',v,'Direct',m.direct(z),'Enumeration',best,'x',x,'enumerated x',bx)
