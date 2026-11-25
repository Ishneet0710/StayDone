import numpy as np,glob,collections,json
R='/mnt/nas/ishneet/qplan/roboeval/runs/r2/'
def stop_idx(s,k=10):
    c=0
    for i,x in enumerate(s):
        c=c+1 if x else 0
        if c>=k: return i+1   # number of steps executed when the stop condition is met
    return None
def load(d):
    o={}
    for f in glob.glob(R+d+'/*.npz'):
        tag=f.split('/')[-1][:-4]; fam,seed,_=tag.rsplit('_',2); o[(fam,int(seed))]=np.load(f)
    return o
H=load('B_hold_trace'); N=load('B_nohold_trace')
tot=collections.defaultdict(lambda:collections.Counter())
names={'StackTwoBlocks':['bottom_off_table','top_not_on_bottom','top_touching_table','gripper_holding'],
 'PickSingleBookFromTable':['book_below_0.77','book_on_counter','book_on_floor','no_gripper_holding'],
 'LiftPot':['cab1','cab2','too_low','rot_bad','left_not_holding','right_not_holding'],'CubeHandover':['recv_hold','giver_hold','table','init']}
brk=collections.defaultdict(collections.Counter)
for fam in ['StackTwoBlocks','CubeHandover','PickSingleBookFromTable','LiftPot']:
    t=tot[fam]
    for (f,seed),z in H.items():
        if f!=fam: continue
        s=z['succ']; si=stop_idx(s); t['hold_n']+=1
        if si is None: t['hold_nostop']+=1; continue
        t['hold_stop']+=1
        if len(s)>=si+100:
            e=s[si+100-1]; t['hold_end_succ']+=int(e); t['hold_all_steps_ok']+=int(s[si:si+100].all()); t['hold_frac_sum']+=s[si:si+100].mean()
            if not e:
                j=si+int(np.argmax(s[si:si+100]==0)); c=z['clauses'][j]
                if fam=='CubeHandover': ig=c[3]; rh,lh,tab=c[0],c[1],c[2]; rec,giv=(rh,lh) if ig==1 else (lh,rh); v=[n for n,x in [('receiver_not_holding',not rec),('giver_holding',giv),('cube_on_table',tab)] if x]
                else: v=[n for n,x in zip(names[fam],c) if x]
                brk[fam][tuple(v)]+=1
        else: t['hold_short']+=1
    for (f,seed),z in N.items():
        if f!=fam: continue
        s=z['succ']; si=stop_idx(s); t['nohold_n']+=1
        if si is None: t['nohold_nostop']+=1; continue
        t['nohold_stop']+=1
        if len(s)>=si+100: t['nohold_end_succ']+=int(s[si+100-1]); t['nohold_cnt']+=1; t['nohold_frac_sum']+=s[si:si+100].mean()
        else: t['nohold_short']+=1
print(f"{'task':26s} {'hold: stopped/n':>16s} {'hold end-succ':>14s} {'all100 ok':>10s} | {'nohold: stopped/n':>18s} {'end-succ at s*+100':>19s} (short runs excluded)")
A=collections.Counter()
for fam,t in tot.items():
    print(f"{fam:26s} {t['hold_stop']:>8d}/{t['hold_n']:<7d} {t['hold_end_succ']:>6d}/{t['hold_stop']-t['hold_short']:<7d} {t['hold_all_steps_ok']:>10d} | {t['nohold_stop']:>9d}/{t['nohold_n']:<8d} {t['nohold_end_succ']:>9d}/{t['nohold_cnt']:<9d}")
    A.update(t)
print(f"{'ALL':26s} {A['hold_stop']:>8d}/{A['hold_n']:<7d} {A['hold_end_succ']:>6d}/{A['hold_stop']-A['hold_short']:<7d} {A['hold_all_steps_ok']:>10d} | {A['nohold_stop']:>9d}/{A['nohold_n']:<8d} {A['nohold_end_succ']:>9d}/{A['nohold_cnt']:<9d}")
print('hold-phase first-loss clauses of broken holds:'); [print(' ',f,dict(c)) for f,c in brk.items()]
json.dump({f:dict(t) for f,t in tot.items()},open(R+'analysisB.json','w'),indent=1)
