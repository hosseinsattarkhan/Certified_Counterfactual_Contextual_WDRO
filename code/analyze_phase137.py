import json,sys,csv
from pathlib import Path
p=Path(sys.argv[1]); d={}
for line in p.read_text().splitlines():
 r=json.loads(line);d[r['n'],r['S'],r['seed'],r['policy']]=r
out=[]
for k,a in d.items():
 if k[-1]!='base' or a['status']!='ok':continue
 b=d.get((*k[:3],'regional'),{})
 if b.get('status')!='ok':continue
 for q in [1,5,10,25,50]:
  if min(len(a['rows']),len(b['rows']))<q:continue
  x,y=a['rows'][:q],b['rows'][:q]
  match=all((i['distance'] is None and j['distance'] is None) or (i['distance'] is not None and j['distance'] is not None and abs(i['distance']-j['distance'])<=1e-6) for i,j in zip(x,y))
  t=lambda r:r['setup']+r['initial']+sum(i['seconds'] for i in r['rows'][:q])
  out.append(dict(n=k[0],S=k[1],seed=k[2],requests=q,match=match,base=t(a),regional=t(b),ratio=t(b)/t(a),removed=y[-1]['removed'],bank=y[-1]['bank']))
if out:
 with p.with_suffix('.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
print('Paired prefixes:',len(out),'mismatches:',sum(not r['match'] for r in out),'failed blocks:',sum(r['status']!='ok' for r in d.values()))
