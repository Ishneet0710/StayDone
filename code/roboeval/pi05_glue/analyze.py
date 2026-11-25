import json,glob,sys,collections
import numpy as np
run=sys.argv[1] if len(sys.argv)>1 else '/mnt/nas/ishneet/qplan/roboeval/runs/g2'
eps=[json.loads(l) for f in sorted(glob.glob(run+'/p*/episodes.jsonl')) for l in open(f)]
eps=[e for e in eps if 'cont' in e]
by=collections.defaultdict(list)
for e in eps: by[e['family']].append(e)
def runs(s):
    m=0;c=0
    for x in s:
        c=c+1 if x else 0; m=max(m,c)
    return m
rows=[];per={}
def stat(L):
    n=len(L); r=h=he=fl=ever=fail=0; ud=[]
    for e in L:
        c=e['cont']; s=[int(x) for x in c['succ']]; N=c['norm_steps']; E=c['max_steps']
        reached=any(s[:N]); r+=reached
        hN=len(s)>=N and s[N-1]==1; hE=len(s)>=E and s[E-1]==1
        h+=hN; he+=hE
        ever+=any(s); fail+=e['termination'] in('fail','unhealthy')
        if any(s) and runs(s)<10: fl+=1
        if reached and not hE: ud.append(e)
    return dict(n=n,reached=r/n,holdN=h/n,holdE=he/n,undoN=(r-h)/n,undoE=(r-he)/n,ever=ever/n,flicker=fl,fail=fail,undo_eps=ud)
print(f"{'task':26s}{'n':>4s}{'reach':>7s}{'holdN':>7s}{'holdE':>7s}{'undoN':>7s}{'undoE':>7s}{'ever':>6s}{'flick':>6s}{'fail':>5s}")
for fam in list(by)+['ALL']:
    L=eps if fam=='ALL' else by[fam]
    d=stat(L)
    print(f"{fam:26s}{d['n']:4d}{d['reached']*100:7.1f}{d['holdN']*100:7.1f}{d['holdE']*100:7.1f}{d['undoN']*100:7.1f}{d['undoE']*100:7.1f}{d['ever']*100:6.1f}{d['flicker']:6d}{d['fail']:5d}")
    per[fam]={k:v for k,v in d.items() if k!='undo_eps'}
    per[fam]['undo_episodes']=[(e['family'],e['seed'],e['cont']['first_success']) for e in d['undo_eps']]
json.dump(per,open(run+'/analysis.json','w'),indent=1)
