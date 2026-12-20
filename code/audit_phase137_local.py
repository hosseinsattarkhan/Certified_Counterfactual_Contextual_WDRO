import json,csv,sys,math,statistics
from pathlib import Path
from scipy.stats import wilcoxon
p=Path(sys.argv[1]);r=[json.loads(l) for l in p.read_text().splitlines()];d={(x['n'],x['S'],x['seed'],x['policy']):x for x in r};assert len(d)==len(r)
a=[];diff=[];reg=[]
for k,x in d.items():
 if k[-1]!='base' or x['status']!='ok':continue
 y=d[(*k[:3],'regional')];assert y['status']=='ok';assert len(x['rows'])==len(y['rows'])==50
 for i,j in zip(x['rows'],y['rows']):
  assert (i['distance'] is None)==(j['distance'] is None)
  if i['distance'] is not None:diff.append(abs(i['distance']-j['distance']));reg.extend([i['regret'],j['regret']])
 for q in [1,5,10,25,50]:
  t=lambda z:z['setup']+z['initial']+sum(i['seconds'] for i in z['rows'][:q]);a.append(dict(n=k[0],S=k[1],seed=k[2],q=q,base=t(x),regional=t(y),ratio=t(y)/t(x)))
for q in [1,5,10,25,50]:
 b=[x for x in a if x['q']==q];print(q,sum(x['base'] for x in b),sum(x['regional'] for x in b),sum(x['ratio']<1 for x in b))
b=[x for x in a if x['q']==50];print('Wilcoxon',wilcoxon([math.log(x['ratio']) for x in b]));print('seed sensitivity',wilcoxon([statistics.mean(math.log(x['ratio']) for x in b if x['seed']==s) for s in sorted({x['seed'] for x in b})]));print('max distance discrepancy',max(diff),'max regret',max(reg));print('failed',[x for x in r if x['status']!='ok'])
