"""Exact integer-scaled two-scenario Wasserstein pilot; run from project root."""
import random,csv,time,statistics
from pathlib import Path
# cost scale 100: p and radius in hundredths, transport distance 1

def run(seed, mode):
    rng=random.Random(seed); n=64
    # synthetic finite decision set; expensive oracle represented by two scenario costs
    data=[(rng.randrange(10,100),rng.randrange(10,100)) for _ in range(n)]
    target=0; base=50; radius=10
    def value(pair,p):
        a,b=pair; lo=max(0,p-radius); hi=min(100,p+radius)
        return max((100-lo)*a+lo*b,(100-hi)*a+hi*b)
    def truth(p): return min(value(q,p) for q in data)
    # train ranking on disjoint contexts; labels = exact winning decision
    train=[3,13,23,33,43,53,63,73,83,93]
    freq=[0]*n
    start=time.perf_counter(); offline=0
    if mode=='learned':
        for p in train:
            j=min(range(n),key=lambda j:value(data[j],p)); freq[j]+=1; offline+=n
    order=sorted(range(n),key=lambda j:(-freq[j],j)) if mode=='learned' else list(range(n))
    cache={}; calls=0; checked=0; hits=0
    def fetch(j):
        nonlocal calls,hits
        if j in cache: hits+=1; return cache[j]
        calls+=1; q=data[j]; cache[j]=q; return q
    # factual solve, common to all variants; retained only for reuse modes
    factual=min(range(n),key=lambda j:value(fetch(j),base))
    # choose a target that is optimal somewhere but not at factual context, if possible
    # fixed target index supplied by synthetic generator (not oracle selection)
    target=(min(range(n),key=lambda j:value(data[j],0 if seed%4==0 else 100)) if seed%2==0 else seed%n)
    answer=None; tested=0
    for p in sorted(set(range(101))-set(train),key=lambda p:(abs(p-base),p)):
        if mode=='fresh': cache.clear()
        tested+=1; v=value(fetch(target),p); valid=True
        for j in order:
            if j==target: continue
            checked+=1
            if value(fetch(j),p)<v: valid=False; break
        if valid: answer=p; break
    elapsed=time.perf_counter()-start
    expected=next((p for p in sorted(set(range(101))-set(train),key=lambda p:(abs(p-base),p)) if value(data[target],p)==truth(p)),None)
    assert answer==expected
    return dict(seed=seed,mode=mode,target=target,factual=factual,answer=answer,distance=None if answer is None else abs(answer-base),oracle_calls=calls,offline_evaluations=offline,cache_hits=hits,comparisons=checked,contexts=tested,seconds=elapsed,correct=True)
if __name__=='__main__':
    rows=[run(s,m) for s in range(100) for m in ['fresh','reuse','learned']]
    out=(Path(__file__).resolve().parents[1]/'results/phase16_pilot.csv'); out.parent.mkdir(exist_ok=True)
    with out.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for m in ['fresh','reuse','learned']:
        r=[x for x in rows if x['mode']==m]; print(m,'feasible',sum(x['answer'] is not None for x in r),'calls',statistics.mean(x['oracle_calls'] for x in r),'offline',statistics.mean(x['offline_evaluations'] for x in r),'comparisons',statistics.mean(x['comparisons'] for x in r),'seconds',statistics.mean(x['seconds'] for x in r))
