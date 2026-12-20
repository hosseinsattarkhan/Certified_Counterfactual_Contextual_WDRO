# Cost-aware policy: predict net time benefit of retaining the shared bank.
import numpy as np,csv,time
from sklearn.tree import DecisionTreeRegressor
from phase111 import Solver
from pathlib import Path
rows=[]
for seed in range(10,22):
 n,m,S=6,4,4
 base=Solver(seed,n,m,S);target=base.direct2(np.zeros(2))[1]
 for mode in ['cold','reuse']:
  M=Solver(seed,n,m,S);t=time.perf_counter();d,*_=M.search(target,mode);elapsed=time.perf_counter()-t
  rows.append(dict(seed=seed,mode=mode,seconds=elapsed,distance=d,lp=M.calls,feature=float(np.mean(M.c/M.cap))))
for a,b in zip(rows[::2],rows[1::2]):assert abs(a['distance']-b['distance'])<1e-6
train=rows[:16];test=rows[16:];X=[[a['feature']] for a in train[::2]];y=[a['seconds']-b['seconds'] for a,b in zip(train[::2],train[1::2])];t=time.perf_counter();model=DecisionTreeRegressor(max_depth=2,random_state=0).fit(X,y);fit=time.perf_counter()-t
for a,b in zip(test[::2],test[1::2]):
 t=time.perf_counter();pred=model.predict([[a['feature']]])[0];over=time.perf_counter()-t
 a['predicted_gain']=pred;a['selected']='reuse' if pred>0 else 'cold';a['policy_seconds']=(b if pred>0 else a)['seconds']+over;a['fit_seconds']=fit
p=Path(__file__).resolve().parents[1]/'results/phase111_learning.csv';fields=list(dict.fromkeys(k for r in rows for k in r))
with p.open('w') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
print('fit',fit,'train cost',sum(a['seconds'] for a in train),'test cold',sum(a['seconds'] for a in test[::2]),'reuse',sum(a['seconds'] for a in test[1::2]),'policy',sum(a['policy_seconds'] for a in test[::2]),'choices',[a['selected'] for a in test[::2]])
