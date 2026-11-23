"""Row "frozen" = the unmodified policy through the same (uncompiled) runner, so every row is compared on identical
code; the 63.4% reference came from the repo eval with torch.compile (numerics flip a few marginal instances).
Run the reward-filtered fine-tuning rows: `aoft_rows.py train` trains them one after another (torchrun, 4 GPUs
with >= 40 GB free), `aoft_rows.py eval` evaluates each finished checkpoint on the 347 held-out instances with the
standard protocol (plain 10-step, seed 42, init state 0, clean prompt, stop at success, 700-step cap). Both resumable.

  source env_plus.sh; export QPLAN_CLEAN_PROMPT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  nohup python scripts/aoft_rows.py train >> /mnt/nas/ishneet/logs/aoft_rows_train.log 2>&1 &
  nohup python scripts/aoft_rows.py eval  >> /mnt/nas/ishneet/logs/aoft_rows_eval.log 2>&1 &
"""
import json, os, subprocess, sys, time
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from oracle_rounds import Phase, gpu_mem_free, log, per_axis, summarize  # noqa: E402
from qplan.episodes import DATA_ROOT  # noqa: E402

ROWS = os.environ["QPLAN_ROWS"].split(",") if os.environ.get("QPLAN_ROWS") else ["oracle", "unfiltered", "robometer_4b", "topreward_32b", "yesno_8b", "random", "yesno_hard"]   # priority order
FILT = DATA_ROOT / "rollouts/fresh_fixedH/filters"
CK = DATA_ROOT / "aoft_ckpts"
STEPS = 3000
RESERVED = set()   # PA-RL finished 21 Nov ~19:00; all GPUs available


def ckpt(row):
    return CK / row / f"action_expert_step{STEPS}.pt"


def train():
    """Launch every row whose filter exists as soon as 2 GPUs with >= 40 GB free are available (2 GPUs x batch 32 =
    global batch 64, same as 4 x 16); several rows train concurrently. Stops on any failure."""
    running, fails = {}, {}
    while True:
        for row, (p, gs) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[row]
            if rc != 0 or not ckpt(row).exists():
                fails[row] = fails.get(row, 0) + 1
                log(f"train {row} FAILED rc={rc} (attempt {fails[row]}); will retry when GPUs free")
                if fails[row] >= 3:
                    log(f"train {row} gave up after 3 failures")
                continue
            log(f"train {row} done")
        todo = [r for r in ROWS if not ckpt(r).exists() and r not in running and fails.get(r, 0) < 3]
        if not todo and not running:
            log("all rows trained"); return
        busy = {g for _, gs in running.values() for g in gs}
        free = [g for mb, g in sorted(((mb, g) for g, mb in gpu_mem_free().items()), reverse=True)
                if mb >= 40000 and g not in busy and g not in RESERVED]
        for row in todo:
            if len(free) < 2:
                break
            if not (FILT / f"{row}.json").exists():
                continue
            gs, free = free[:2], free[2:]
            filt = ["--filter", "all"] if row == "unfiltered" else ["--filter", "learned", "--reward_file", str(FILT / f"{row}.json")]
            cmd = ["torchrun", "--nproc_per_node", "2", "--master_port", str(29700 + ROWS.index(row)),
                   str(CODE / "scripts/aoft_train.py"), "--runs", "fresh_fixedH", *filt, "--steps", str(STEPS),
                   "--bs", "32", "--lr", "1e-5", "--save_every", str(STEPS), "--out", str(CK / row)]
            log(f"train {row} on GPUs {gs}: {' '.join(cmd)}")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, gs)))
            lf = open(f"/mnt/nas/ishneet/logs/aoft_train_{row}.log", "a")
            running[row] = (subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT), gs)
            time.sleep(60)   # let it allocate before the next free-memory reading
        time.sleep(120)


def evaluate():
    class A:  # Phase settings
        exp = "aoft"; workers_per_gpu = 3; need_mb = 16000; exclude_gpus = RESERVED; max_failures = 40; max_gpus = 8
    split = json.loads((DATA_ROOT / "splits/liberoplus_split.json").read_text())
    jobs = [f"{r['suite']},{r['task_id']},0" for r in split["heldout"]]
    res_f = CK / "heldout_results.json"
    res = json.loads(res_f.read_text()) if res_f.exists() else {"frozen_fastwam": split["frozen_fastwam_clean"]["heldout"]}
    while True:
        todo = [r for r in ["frozen"] + ROWS if r not in res]
        if not todo:
            log("all rows evaluated"); return
        any_ckpt = any(ckpt(r).exists() for r in ROWS)   # let the first trainings grab GPUs before evals start
        ready = [r for r in todo if (r == "frozen" and any_ckpt) or ckpt(r).exists()]
        if not ready:
            time.sleep(300); continue
        row = ready[0]
        run = f"aoft_eval_{row}"
        wa = ["--mode", "plain", "--N", "1", "--flow_steps", "10", "--fixed_seed", "42", "--init_state", "zero",
              "--no_text_encoder", "--no_video"] + ([] if row == "frozen" else ["--action_expert_ckpt", str(ckpt(row))])
        Phase(f"eval_{row}", CK / "eval_jobs" / row, run, jobs, wa, A).drain()
        s = summarize(run); s["per_axis"] = per_axis(run, split)
        res[row] = s; res_f.write_text(json.dumps(res, indent=1))
        log(f"HELD-OUT {row}: {s['successes']}/{s['n']} = {100*s['rate']:.1f}% (frozen 63.4%) per-axis {s['per_axis']}")


if __name__ == "__main__":
    {"train": train, "eval": evaluate}[sys.argv[1]]()
