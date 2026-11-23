"""One LoRA row: wait for filter -> convert (executed per-step actions, next-10 chunk) -> LoRA train -> held-out eval.
  python pi05_rows.py oracle | robometer_4b      (GPU lock serialises GPU choice between concurrent rows)"""
import fcntl, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pi05_driver as D
row = sys.argv[1]; exp = {"oracle": "oracle", "robometer_4b": "robometer", "random": "random"}[row]; name = f"qplan/pi05_{exp}"
port = {"oracle": 8196, "robometer_4b": 8197, "random": 8199}[row]
filt = D.DATA / f"rollouts/pi05_fixedH/filters/{row}.json"
D.wait_file(filt)
done = Path(f"/dev/shm/qplan_lerobot/{name}/.qplan_done")
if not done.exists():
    D.convert("pi05_fixedH", filt, name)
ck = D.OP / f"checkpoints/pi05_libero_lora_qplan/{exp}/1499"  # [lead fix] openpi saves the last step as 1499
if not ck.exists():
    lock = open("/tmp/pi05_gpu.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        gpu = D.wait_gpu(28000)
        frac = round((D.free()[gpu] - D.LEAVE) / 49140, 2)
        D.log(f"train {exp} on GPU {gpu} frac {frac}")
        cmd = (D.OPV + f"CUDA_VISIBLE_DEVICES={gpu} XLA_PYTHON_CLIENT_MEM_FRACTION={frac} python scripts/train.py pi05_libero_lora_qplan "
               f"--exp-name={exp} --data.repo-id={name} --num-train-steps=1500 --batch-size=32 --log-interval=20 --save-interval=1500 "
               f"--no-wandb-enabled --overwrite")
        p = D.sh(cmd, logf=D.LOGS / f"pi05_train_{exp}.log", wait=False); time.sleep(240)   # let it allocate before releasing the lock
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
    rc = p.wait(); D.log(f"train {exp} rc={rc}"); assert rc == 0 and ck.exists()
D.serve_and_run([("eval", f"pi05_eval_{exp}", "heldout", 5, "", 347)], "pi05_libero_lora_qplan", ck, port, tag=f"eval {exp}")
D.log(f"{exp} eval done")
