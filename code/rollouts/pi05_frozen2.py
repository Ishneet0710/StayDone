"""After both LoRA rows' evals: one more frozen pi0.5 held-out eval (unseeded noise -> run-to-run noise), then the flips table."""
import subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pi05_driver as D
while not (D.n_done("pi05_eval_oracle") >= 347 and D.n_done("pi05_eval_robometer") >= 347):
    time.sleep(120)
D.serve_and_run([("eval", "pi05_eval_frozen2", "heldout", 5, "", 347)], "pi05_libero", D.CKPT0, 8198, tag="frozen eval 2")
subprocess.run(["python3", str(D.SC / "pi05_flips.py")])
