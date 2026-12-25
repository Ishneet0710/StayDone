"""Generate the comparison and illustrative hold frames without modifying the source recordings."""
import argparse
from pathlib import Path
import json
import numpy as np
from matplotlib import pyplot as plt


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--runs",type=Path,required=True)
    a=ap.parse_args()
    here=Path(__file__).resolve().parent
    out=here/"results"
    scores=json.loads((out/"comparison.json").read_text())["tables"]
    run=a.runs/("sd850-settle-"+(here/"settle.id").read_text().strip())
    c="#15354A"
    teal="#007263"
    grey="#536B79"
    bg="#FCFCF8"
    plt.rcParams.update({"text.color":c,"font.family":"DejaVu Sans"})
    fig=plt.figure(figsize=(11.5,8.5),facecolor=bg)
    fig.text(.05,.951,"STAYDONE     /     ROBOEVAL DEVELOPMENT     /     64 STARTS",color=teal,size=10,weight="bold")
    fig.text(.05,.895,"When is a release enough?",fontsize=24,weight="bold")
    fig.text(.05,.857,"The task-specific rule kept 58 goals after five seconds. The historical timers kept 48.",size=13)
    ax=fig.add_axes([.065,.571,.88,.212],facecolor=bg)
    tasks=["CubeHandover","StackTwoBlocks","PickSingleBookFromTable","LiftTray"]
    alternatives=[("deadline","Deadline","#94A8AE"),("timer","Task timer","#416388"),
                  ("guarded","Release on every task","#BB6936"),("fixed","Release or timer by task",teal)]
    for j,(name,label,color) in enumerate(alternatives):
        x=np.arange(4)+(j-1.5)*.196
        y=[scores[name][task]["success"] for task in tasks]
        ax.bar(x,y,width=.175,color=color,label=label)
        for xi,yi in zip(x,y):
            ax.text(xi,yi+.35,str(yi),ha="center",size=10,weight="bold",color=color)
    ax.set_xticks(range(4),["Handover","Stacking","Book pickup","Tray lifting"],size=11)
    ax.set_yticks([0,8,16])
    ax.set_xlim(-.5,3.5)
    ax.set_ylim(0,18)
    ax.set_axisbelow(True)
    ax.yaxis.grid(color="#DDE5E2")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,colors=c)
    ax.legend(ncol=4,loc="lower center",bbox_to_anchor=(.5,1.01),frameon=False,fontsize=10,handlelength=1.3)
    fig.text(.05,.486,"Two stacks passed at release. Only one lasted.",fontsize=16,weight="bold")
    fig.text(.05,.452,"Same controller and hold procedure. Both scenes had a positive simulator predicate at the stop.",size=11,color=grey)
    for col,title in enumerate(["At release","After 0.25 s","After 5 s"]):
        fig.text(.15+col*.242,.409,title,fontsize=10,weight="bold",ha="center")
    for row,(seed,expected,desc) in enumerate([(8500000,False,"Tipped"),(8500002,True,"Retained")]):
        tag=f"StackTwoBlocks_{seed}_r0"
        truth=json.loads((run/"settle.json").read_text())["records"][tag]
        assert truth["end"]==expected
        with np.load(run/"frames"/(tag+".npz")) as f:
            for col,t in enumerate([0,5,100]):
                ax=fig.add_axes([.032+col*.242,.247-row*.158,.236,.151])
                # Identical central crop on the original head-camera views for readability.
                im=f["head"][np.where(f["t"]==t)[0][0]].transpose(1,2,0)
                ax.imshow(im[83:175,43:213],interpolation="nearest")
                ax.set_axis_off()
        fig.text(.766,.327-row*.158,desc,fontsize=15,weight="bold",color=teal if expected else "#A44822")
        fig.text(.766,.297-row*.158,f"Scene {seed}  /  step {truth['step']}",fontsize=10,color=grey)
    fig.text(.05,.048,"One frozen policy, 16 starts per task. The bottom rows show selected simulator examples, cropped identically.",fontsize=9,color=grey)
    fig.savefig(out/"release.png",dpi=170,facecolor=bg)
    plt.close(fig)


if __name__=="__main__":
    main()
