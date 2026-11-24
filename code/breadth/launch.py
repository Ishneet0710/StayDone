"""Launch servers + sim clients for one policy over a set of GPUs, wait, kill own servers by PID.
  python launch.py --policy pi05 --gpus 0,1,2,3,4,5 --clients 6 [--suites libero_spatial] [--tasks 0,1] [--trials 5] [--out DIR] [--label X]
Resumable (finished episodes are skipped).  Logs: /mnt/nas/ishneet/qplan/breadth/logs/<label>_*.log ; marker <out>/<label>/DONE when finished.
Only touches the GPUs passed in --gpus.  Never uses pkill; kills only PIDs it started."""
import argparse, os, socket, subprocess, sys, time
from pathlib import Path
B = Path("/mnt/nas/ishneet/qplan/breadth"); LOGS = B / "logs"; CODE = B / "code"
OP = "/mnt/nas/ishneet/qplan/third_party/openpi"
ASSETS = "/mnt/nas/ishneet/qplan/third_party/openpi_assets/openpi-assets/checkpoints"
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
ENV = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HOME="/mnt/nas/ishneet/home-caches/hf", UV_CACHE_DIR="/mnt/nas/ishneet/uv-cache",
           OPENPI_DATA_HOME="/mnt/nas/ishneet/qplan/third_party/openpi_assets", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
           OPENBLAS_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")


def port_open(p):
    try:
        socket.create_connection(("127.0.0.1", p), timeout=2).close(); return True
    except OSError:
        return False


def bg(cmd, log):
    return subprocess.Popen(["bash", "-c", cmd], env=ENV, stdout=open(log, "a"), stderr=subprocess.STDOUT)


def server_cmd(policy, gpu, port, suite, frac):
    if policy in ("pi05", "pi0fast"):
        cfg = {"pi05": "pi05_libero", "pi0fast": "pi0_fast_libero"}[policy]
        return (f"source {OP}/.venv/bin/activate; cd {OP}; CUDA_VISIBLE_DEVICES={gpu} XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION={frac} "
                f"python scripts/serve_policy.py --port {port} policy:checkpoint --policy.config {cfg} --policy.dir {ASSETS}/{cfg}")
    if policy == "oft":
        return (f"source /mnt/nas/ishneet/envs/oft/bin/activate; cd {CODE}; CUDA_VISIBLE_DEVICES={gpu} MUJOCO_GL=egl "
                f"python oft_server.py --suite {suite} --port {port}")
    raise ValueError(policy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True); ap.add_argument("--gpus", required=True)
    ap.add_argument("--clients", type=int, default=6, help="sim clients per GPU")
    ap.add_argument("--suites", default=",".join(SUITES)); ap.add_argument("--tasks", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--trials", type=int, default=50); ap.add_argument("--out", default=str(B / "results"))
    ap.add_argument("--label", default=""); ap.add_argument("--frac", default="0.3", help="XLA mem fraction (openpi servers)")
    ap.add_argument("--base_port", type=int, default=8100)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--offset_frac", type=float, default=0.0)
    a = ap.parse_args()
    label = a.label or a.policy
    gpus = [int(g) for g in a.gpus.split(",")]; suites = a.suites.split(",")
    # unit = (gpu, suites it serves); OFT has one checkpoint per suite -> a GPU serves one suite; others serve all suites
    if a.policy == "oft":
        # weight suites by steps/episode so GPUs are used evenly
        w = {"libero_spatial": 420, "libero_object": 480, "libero_goal": 500, "libero_10": 720}
        alloc = {s: [] for s in suites}
        load = {s: 0.0 for s in suites}
        for g in gpus:
            s = max(suites, key=lambda s: float('inf') if not alloc[s] else w[s] / len(alloc[s]))
            alloc[s].append(g)
        units = [(g, [s], alloc[s].index(g), len(alloc[s])) for s in suites for g in alloc[s]]
    elif a.policy == "fastwam":
        units = [(g, suites, i, len(gpus)) for i, g in enumerate(gpus)]
    else:
        units = [(g, suites, i, len(gpus)) for i, g in enumerate(gpus)]
    servers, clients = [], []
    for g, ss, gi, gn in units:
        port = a.base_port + g
        if a.policy != "fastwam":
            servers.append((port, bg(server_cmd(a.policy, g, port, ss[0], a.frac), LOGS / f"{label}_server_gpu{g}.log")))
    for port, p in servers:
        t0 = time.time()
        while not port_open(port):
            if p.poll() is not None: sys.exit(f"server on port {port} died, see logs")
            if time.time() - t0 > 1800: sys.exit("server start timeout")
            time.sleep(5)
    for g, ss, gi, gn in units:
        port = a.base_port + g; nc = a.clients
        for c in range(nc):
            cmd = (f"source {CODE}/env_sim.sh; CUDA_VISIBLE_DEVICES={g} python {CODE}/nobreak_run.py --policy {a.policy} --port {port} --suites {','.join(ss)} "
                   f"--tasks {a.tasks} --trials {a.trials} --out {a.out} --label {label} --shard {gi * nc + c} --num_shards {gn * nc}{' --reverse' if a.reverse else ''} --offset_frac {a.offset_frac}")
            clients.append(bg(cmd, LOGS / f"{label}_client_gpu{g}_c{c}.log"))
    print(f"launched {len(servers)} servers, {len(clients)} clients", flush=True)
    for p in clients: p.wait()
    for _, p in servers:
        p.terminate()
    (Path(a.out) / label).mkdir(parents=True, exist_ok=True); (Path(a.out) / label / "DONE").touch()
    print("all clients finished", flush=True)


if __name__ == "__main__":
    main()
