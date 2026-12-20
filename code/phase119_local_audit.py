import pandas as pd,numpy as np,zipfile,hashlib
from scipy.stats import wilcoxon
from pathlib import Path
p=Path('/mnt/data'); x=pd.read_json(p/'phase119_local.jsonl',lines=True);x['total']=x.seconds+x.setup_seconds
s=x.groupby('policy')[['lp','milp','outer','skips','seconds','setup_seconds','total']].sum(); a=x.groupby(['n','seed','policy']).total.mean().unstack(); rows=[]
# seed-cluster sensitivity: same seed reused across sizes
for m in ['learn','pair','screen']:
 for b in ['base','screen','exact_rank']:
  if m==b:continue
  v=np.log(a[m]/a[b]); c=v.groupby('seed').mean();rows.append(dict(method=m,reference=b,wins=int((v<0).sum()),ratio=float(np.exp(v.mean())),p_instance=wilcoxon(v).pvalue,p_seed_cluster=wilcoxon(c).pvalue))
t=pd.DataFrame(rows);print(t.to_string(index=False));print('finite',all(np.isfinite(v).all() for v in x.distances));print('repeat consistency',all(len({tuple(d) for d in g.distances})==1 for _,g in x.groupby(['n','seed'])));print('manifest sample')
z=zipfile.ZipFile(p/'Research_Project_5_Phase_1_19.zip');d={n:z.read(n) for n in z.namelist() if not n.endswith('/')};root='Research_Project_5/'; print(d[root+'MANIFEST_SHA256.txt'][:250]);
report='''# Phase 1.19 local validation
225 unique successful blocks, 2250 finite distances, 45 paired blocks per policy. All distances agree exactly with base and across repeats. 15 size-seed instances, but only five distinct seed IDs reused across sizes. Timings include setup in total; repeated requests and timings are not independent samples. No independent solver validation. Five scenarios and at most eight customers per source code. Target is constructed by forward solve at zero context.\n\n'''+s.to_string()+'\n\n'+t.to_string(index=False)+'''\n\nPairwise ranking is fastest in aggregate including setup (0.30% faster than exact ranking, 0.53% faster than deterministic screening), not statistically established. Ridge is slower than both. All four screening policies have identical aggregate recourse LP and MILP counts. Retain negative findings; no claim of independent learning superiority. Screening is the supported computational contribution. Stop broad tuning; prioritize independent validation and novelty audit. No new experiments run in this audit.\n'''
for name,content in {'08_Results/phase119_local.jsonl':(p/'phase119_local.jsonl').read_bytes(),'08_Results/phase119_local_summary.csv':s.to_csv().encode(),'08_Results/phase119_local_paired.csv':t.to_csv(index=False).encode(),'08_Results/phase119_local_audit.py':Path(__file__).read_bytes(),'09_Manuscript/Computational_Experiments/Phase_1_19_Local.md':report.encode(),'00_Project_Management/Decision_Log/Phase_1_19_Local.md':report.encode()}.items():d[root+name]=content
d[root+'PROJECT_HISTORY_AND_HANDOVER.txt']+=('\n\n'+report).encode();manifest=root+'MANIFEST_SHA256.txt';d[manifest]=''.join(f'{hashlib.sha256(v).hexdigest()}  {k[len(root):]}\n' for k,v in sorted(d.items()) if k!=manifest).encode();out=p/'Research_Project_5_Phase_1_19_Local_Validated.zip';
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as f:
 for k,v in d.items():f.writestr(k,v)
with zipfile.ZipFile(out) as f:print(out,len(f.namelist()),f.testzip())
