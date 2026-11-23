"""ENGINE 2 driver: pi0.5 portability pilot. Stages are idempotent; each waits for a free GPU (never starves engine 1:
needs >= need_mb free on a GPU, re-checked twice 60 s apart).  Usage:  python pi05_driver.py STAGE [STAGE...]
 smoke        server + 5 held-out eval eps + 4 train rollouts (timing, memory), convert, 200-step LoRA smoke
 rollouts     1059 fixed-horizon train rollouts (3/instance) + frozen held-out eval (347) on one shared server
 score        Robometer-4B on the 3 trials
 filter       index + oracle labels + top-50%-per-task filter (Robometer) + convert to LeRobot
 train        LoRA fine-tune on the kept set
 eval_robometer  held-out eval of the fine-tuned checkpoint
Logs: /mnt/nas/ishneet/logs/pi05_*.log
"""
import json, os, subprocess, sys, time
from pathlib import Path
Q = Path("/mnt/nas/ishneet/qplan"); OP = Q / "third_party/openpi"; DATA = Q / "data"; LOGS = Path("/mnt/nas/ishneet/logs")
CKPT0 = Q / "third_party/openpi_assets/openpi-assets/checkpoints/pi05_libero"
SC = Q / "qplan_code/scripts"
BASE_ENV = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN="1", UV_CACHE_DIR="/mnt/nas/ishneet/uv-cache",
                HF_HOME="/mnt/nas/ishneet/home-caches/hf", OPENPI_DATA_HOME=str(Q / "third_party/openpi_assets"),
                OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false",
                HF_LEROBOT_HOME="/dev/shm/qplan_lerobot")
SIM_PY = "source /mnt/nas/ishneet/qplan/env_plus.sh >/dev/null; export QPLAN_CLEAN_PROMPT=1 PYTHONPATH=$PYTHONPATH:/mnt/nas/ishneet/qplan/third_party/openpi/packages/openpi-client/src:/mnt/nas/ishneet/qplan/third_party/pi05_client_deps; "
OPV = f"source {OP}/.venv/bin/activate; cd {OP}; "
LEAVE = 4500   # MiB headroom left on a GPU


def log(m): print(f"[{time.strftime('%m-%d %H:%M:%S', time.gmtime())}] {m}", flush=True)
def free():
    o = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return {int(a): int(b) for a, b in (l.split(",") for l in o.strip().splitlines())}
def used(g):
    o = subprocess.run(["nvidia-smi", "-i", str(g), "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return int(o.strip())
def wait_gpu(need_mb, exclude=()):
    log(f"waiting for a GPU with >= {need_mb+LEAVE} MiB free")
    prev = None
    while True:
        f = {g: m for g, m in free().items() if m >= need_mb + LEAVE and g not in exclude}
        if f and prev in f:
            return prev
        prev = max(f, key=f.get) if f else None
        time.sleep(60)
def sh(cmd, env=None, logf=None, wait=True):
    lf = open(logf, "a") if logf else None
    p = subprocess.Popen(["bash", "-c", cmd], env=env or BASE_ENV, stdout=lf, stderr=subprocess.STDOUT)
    if wait:
        rc = p.wait(); return rc
    return p
def kill(p):
    try: p.terminate(); p.wait(timeout=30)
    except Exception: p.kill()

def start_server(gpu, port, config, ckpt_dir, frac):
    cmd = (OPV + f"CUDA_VISIBLE_DEVICES={gpu} XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION={frac} "
           f"python scripts/serve_policy.py --port {port} policy:checkpoint --policy.config {config} --policy.dir {ckpt_dir}")
    return sh(cmd, logf=LOGS / f"pi05_server_{port}.log", wait=False)

def client(gpu, port, mode, run, split, worker, extra=""):
    cmd = SIM_PY + f"CUDA_VISIBLE_DEVICES={gpu} python {SC}/pi05_rollout.py --mode {mode} --run {run} --split {split} --port {port} --worker {worker} {extra}"
    return sh(cmd, logf=LOGS / f"pi05_client_{run}_w{worker}.log", wait=False)

def n_done(run): return len(list((DATA / "rollouts" / run / "done").glob("*"))) if (DATA / "rollouts" / run / "done").exists() else 0

def serve_and_run(jobspecs, config, ckpt_dir, port, frac=0.2, need=14000, tag=""):
    """jobspecs: list of (mode, run, split, nworkers, extra, expected_n). Runs until every run has expected_n done (<=3 passes)."""
    if all(n_done(r) >= e for _, r, _, _, _, e in jobspecs):
        log(f"{tag}: already complete"); return
    gpu = wait_gpu(need)
    log(f"{tag}: server on GPU {gpu} port {port}")
    srv = start_server(gpu, port, config, ckpt_dir, frac)
    t0 = time.time()
    try:
        for attempt in range(3):
            ps, w = [], 0
            for mode, run, split, nw, extra, e in jobspecs:
                if n_done(run) >= e: continue
                for _ in range(nw):
                    ps.append(client(gpu, port, mode, run, split, w, extra)); w += 1
            for p in ps: p.wait()
            if all(n_done(r) >= e for _, r, _, _, _, e in jobspecs): break
            log(f"{tag}: pass {attempt} incomplete, retrying")
        log(f"{tag}: done in {(time.time()-t0)/60:.1f} min; GPU {gpu} used now {used(gpu)} MiB (server+clients)")
    finally:
        kill(srv)

def convert(run, keep, name, limit=0):
    rc = sh(OPV + f"python {SC}/pi05_to_lerobot.py --run {run} --keep {keep} --name {name}" + (f" --limit {limit}" if limit else ""),
            logf=LOGS / f"pi05_convert_{name.split('/')[-1]}.log")
    assert rc == 0, "convert failed"

def train(name_repo, exp, steps, bs, need, extra=""):
    gpu = wait_gpu(need)
    frac = round((free()[gpu] - LEAVE) / 49140, 2)
    log(f"train {exp} on GPU {gpu} (mem fraction {frac})")
    cmd = (OPV + f"CUDA_VISIBLE_DEVICES={gpu} XLA_PYTHON_CLIENT_MEM_FRACTION={frac} python scripts/train.py pi05_libero_lora_qplan "
           f"--exp-name={exp} --data.repo-id={name_repo} --num-train-steps={steps} --batch-size={bs} --log-interval=20 "
           f"--save-interval={steps} --no-wandb-enabled --overwrite {extra}")
    t0 = time.time(); rc = sh(cmd, logf=LOGS / f"pi05_train_{exp}.log"); log(f"train {exp} rc={rc} {(time.time()-t0)/60:.1f} min")
    return rc

def wait_file(p):
    while not Path(p).exists(): time.sleep(60)

def stage_smoke_infer():
    serve_and_run([("eval", "pi05_smoke_eval", "heldout", 1, "--limit 5", 5), ("rollout", "pi05_smoke_roll", "train", 2, "--limit 2 --trials 2", 4)],
                  "pi05_libero", CKPT0, 8190, tag="smoke")
    keys = {json.loads(l)["key"]: True for f in (DATA / "rollouts/pi05_smoke_roll").glob("episodes_w*.jsonl") for l in open(f)}
    (DATA / "rollouts/pi05_smoke_roll/keep_all.json").write_text(json.dumps(keys))
    convert("pi05_smoke_roll", DATA / "rollouts/pi05_smoke_roll/keep_all.json", "qplan/pi05_smoke")

def stage_smoke_train():
    wait_file(Path("/dev/shm/qplan_lerobot/qplan/pi05_smoke/.qplan_done"))
    time.sleep(30)
    train("qplan/pi05_smoke", "smoke", 200, 32, need=28000)

def stage_rollouts():
    serve_and_run([("rollout", "pi05_fixedH", "train", 4, "--trials 3", 1059), ("eval", "pi05_eval_frozen", "heldout", 2, "", 347)],
                  "pi05_libero", CKPT0, 8191, tag="rollouts+frozen eval")

def stage_score():
    for k in range(3):
        out = DATA / f"rollouts/pi05_fixedH/reward_scores/trial{k}/robometer_4b/jobs"
        if out.exists() and len(list(out.glob("full_*.json"))) >= 353: continue
        gpu = wait_gpu(16000)
        env = dict(BASE_ENV, RP_BASE=str(DATA / f"rollouts/pi05_fixedH/panel/trial{k}"), RP_OUT=str(DATA / f"rollouts/pi05_fixedH/reward_scores/trial{k}"))
        sh(f"source /mnt/nas/ishneet/qplan/reward_panel/env.sh; cd /mnt/nas/ishneet/qplan/reward_panel/code; source /mnt/nas/ishneet/qplan/robometer_env/bin/activate; "
           f"CUDA_VISIBLE_DEVICES={gpu} python run_model.py robometer_4b 0 1 full", env=env, logf=LOGS / f"pi05_score_trial{k}.log")

def stage_filter():
    PYF = "source /mnt/nas/ishneet/qplan/env.sh >/dev/null; "
    assert sh(PYF + f"python {SC}/pi05_make_panel_index.py pi05_fixedH", logf=LOGS / "pi05_filter.log") == 0
    assert sh(PYF + f"python {SC}/pi05_make_filters.py", logf=LOGS / "pi05_filter.log") == 0
    convert("pi05_fixedH", DATA / "rollouts/pi05_fixedH/filters/robometer_4b.json", "qplan/pi05_robometer")

def stage_train():
    wait_file(Path("/dev/shm/qplan_lerobot/qplan/pi05_robometer/.qplan_done"))
    if train("qplan/pi05_robometer", "robometer", 3000, 32, need=28000) != 0: raise SystemExit("train failed")

def stage_eval_robometer():
    d = OP / "checkpoints/pi05_libero_lora_qplan/robometer/3000"
    assert d.exists(), d
    serve_and_run([("eval", "pi05_eval_robometer", "heldout", 3, "", 347)], "pi05_libero_lora_qplan", d, 8192, tag="eval robometer")

if __name__ == "__main__":
    for s in sys.argv[1:]:
        log(f"== stage {s}"); globals()[f"stage_{s}"](); log(f"== stage {s} done")
