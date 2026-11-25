import numpy as np,glob,collections,json,sys
D=sys.argv[1] if len(sys.argv)>1 else '/mnt/nas/ishneet/qplan/roboeval/runs/r2/A_trace'
rows=collections.defaultdict(list)
def pos_idx(fam): return {'StackTwoBlocks':(3,6),'CubeHandover':(0,3),'PickSingleBookFromTable':(0,3),'LiftPot':(0,3)}[fam]
for f in sorted(glob.glob(D+'/*.npz')):
    tag=f.split('/')[-1][:-4]; fam=tag.rsplit('_',2)[0]
    if fam not in ('StackTwoBlocks','CubeHandover','PickSingleBookFromTable','LiftPot'): continue
    z=np.load(f); s=z['succ']; c=z['clauses']; op=z['objpos']; T=len(s)
    if not s.any(): rows[fam].append(dict(tag=tag,never=True)); continue
    fs=int(np.argmax(s))
    lost=np.where(s[fs:]==0)[0]
    r=dict(tag=tag,never=False,fs=fs,T=T,end=int(s[-1]),flicker=bool(s[fs:fs+10].min()==0) if True else False)
    if len(lost)==0: r['lost']=False; rows[fam].append(r); continue
    l=fs+int(lost[0]); r['lost']=True; r['l']=l; r['regain']=bool(s[l:].any()); r['regain_gap']=int(np.argmax(s[l:])) if r['regain'] else None
    cl=c[l]
    if fam=='StackTwoBlocks':
        names=['bottom_off_table','top_not_on_bottom','top_touching_table','gripper_holding']; viol=[n for n,v in zip(names,cl) if v]
        obj=any(cl[:3]); 
    elif fam=='CubeHandover':
        rh,lh,tab,ig=cl; recv_hold,give_hold=(rh,lh) if ig==1 else (lh,rh)
        viol=[n for n,v in [('receiver_not_holding',not recv_hold),('giver_holding',give_hold),('cube_on_table',tab)] if v]; obj=bool(tab)
    elif fam=='PickSingleBookFromTable':
        names=['book_below_0.77','book_on_counter','book_on_floor','no_gripper_holding']; viol=[n for n,v in zip(names,cl) if v]; obj=any(cl[:3])
    else:
        names=['pot_on_cabinet1','pot_on_cabinet2','pot_too_low','pot_rotation_bad','left_not_holding','right_not_holding']; viol=[n for n,v in zip(names,cl) if v]; obj=any(cl[:4])
    a,b=pos_idx(fam); disp=float(np.linalg.norm(op[l,a:b]-op[fs,a:b]))
    r.update(viol=viol,obj_moved=bool(obj),disp=disp); rows[fam].append(r)
out={}
for fam,L in rows.items():
    n=len(L); reached=[r for r in L if not r['never']]; lost=[r for r in reached if r['lost']]
    print(f"\n== {fam}: n={n} reached={len(reached)} lost_success_at_some_point={len(lost)} (end holds {sum(r['end'] for r in reached)})")
    cnt=collections.Counter(tuple(r['viol']) for r in lost)
    for k,v in cnt.most_common(): print('   first-loss violated clauses',list(k),v)
    mv=[r for r in lost if r['obj_moved']]; go=[r for r in lost if not r['obj_moved']]
    print(f"   object-moved: {len(mv)}   grasp-only: {len(go)}")
    if go: print('   grasp-only: median object displacement since first success %.3f m; median steps first-success->loss %s'%(np.median([r['disp'] for r in go]),np.median([r['l']-r['fs'] for r in go])))
    if mv: print('   moved: median displacement %.3f m; median steps %s'%(np.median([r['disp'] for r in mv]),np.median([r['l']-r['fs'] for r in mv])))
    print(f"   regain success after first loss: {sum(r['regain'] for r in lost)}/{len(lost)};  success at end of horizon: {sum(r['end'] for r in lost)}/{len(lost)}")
    print('   grasp-only examples (tag, first-success step, loss step, frames saved at steps):',[(r['tag'],r['fs']+1,r['l']+1,[ (r['l']+1)//10*10,((r['l']+1)//10+1)*10]) for r in go[:4]])
    out[fam]=dict(n=n,reached=len(reached),lost=len(lost),obj_moved=len(mv),grasp_only=len(go),patterns={'|'.join(k):v for k,v in cnt.items()},
                  regain=sum(r['regain'] for r in lost),end_hold=sum(r['end'] for r in lost))
json.dump(out,open(D+'/../analysisA.json','w'),indent=1)
print('\n== split by object displacement between first success and first loss (>=2cm = physically moved)')
for fam,L in rows.items():
    lost=[r for r in L if not r.get('never') and r.get('lost')]
    big=[r for r in lost if r['disp']>=0.02]; small=[r for r in lost if r['disp']<0.02]
    gap=[r['regain_gap'] for r in lost if r['regain']]
    print(f"{fam}: lost {len(lost)}; moved>=2cm {len(big)}; in place (<2cm) {len(small)} (of which grasp clause only: {sum(not r['obj_moved'] for r in small)}, object-contact clause: {sum(r['obj_moved'] for r in small)}); median steps until success regained {np.median(gap) if gap else None}; regain within 10 steps {sum(g<=10 for g in gap)}")
