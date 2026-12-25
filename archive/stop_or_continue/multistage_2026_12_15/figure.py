"""Draw the development results from the saved numerical summaries."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

data=Path(__file__).resolve().parent/"results"
pol=json.loads((data/"compare.json").read_text())["groups"]
extra=json.loads((data/"override.json").read_text())["groups"]
settle=json.loads((data/"settling.json").read_text())["winner"]
ink="#162c44"
blue="#205aa6"
orange="#ba4d28"
teal="#00786c"
grey="#51677b"
plt.rcParams.update({"font.size":10.5,"font.family":"DejaVu Sans","text.color":ink,
                     "axes.labelcolor":grey,"xtick.color":grey,"ytick.color":ink})
fig,(a,b)=plt.subplots(1,2,figsize=(12.8,5.1),gridspec_kw={"width_ratios":[1.06,1]})
fig.subplots_adjust(top=.72,left=.205,right=.954,bottom=.233,wspace=.27)
fig.text(.028,.91,"StayDone    /    Timing and completion on 64 fresh RoboEval starts",weight="bold",fontsize=17)
fig.text(.028,.834,"One learned policy    •    16 starts per task    •    20 Hz control    •    Success measured after a five-second hold",color=grey)
a.set_title("Goals retained after the hold",loc="left",fontsize=12,pad=13,weight="bold")
rows=[("Release or task timer",pol,"first_guard_or_task_timer",teal),
      ("Release or 40% of budget",pol,"cap_4",teal),
      ("Historical task timer",pol,"historical",grey),
      ("Release or step 120",pol,"first_guard_or_120",grey),
      ("Deadline",pol,"deadline",grey),
      ("Held-out task, three views",extra,"omitted_advantage",blue),
      ("Held-out task, head view",pol,"omitted_advantage",blue)]
for i,(label,d,k,color) in enumerate(rows):
    x=d["all"]["table"][k]["success"]
    a.barh(i,x,color=color,height=.56)
    a.text(x+1,i,str(x),va="center",weight="bold",color=color)
a.set_yticks(range(len(rows)),[r[0] for r in rows])
a.set_xticks(range(0,65,16))
a.set_xlim(0,64)
a.set_ylim(len(rows)-.5,-.5)
a.set_xlabel("Successful starts out of 64")
b.set_title("What changed after stopping motion?",loc="left",fontsize=12,pad=13,weight="bold")
for task,color,label in [("StackSingleBookShelf",teal,"Shelving"),("StackTwoBlocks",orange,"Stacking")]:
    y=settle[task]["achieved"]
    b.step(np.arange(21)/20,y[:21],where="post",color=color,lw=2.6)
    b.text(.73,y[20]+.4,label,color=color,weight="bold")
    b.scatter([0],[y[0]],s=32,color=color,zorder=3)
b.set_xlabel("Seconds into the hold after release or the 40% cap")
b.set_ylim(6.5,18.2)
b.set_xlim(-.03,1.01)
b.set_yticks([8,10,12,14,16])
b.set_ylabel("Simulator successes out of 16")
b.xaxis.set_major_locator(MultipleLocator(.25))
for ax in (a,b):
    ax.grid(axis="x" if ax==a else "y",color="#dee6eb",lw=.9)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
    for s in ax.spines.values():
        s.set_visible(False)
fig.text(.028,.064,"The two learned methods use different stopping options. The right panel shows simulator labels, which neither model could observe.",color=grey,fontsize=10)
fig.savefig(data/"comparison.png",dpi=155)
