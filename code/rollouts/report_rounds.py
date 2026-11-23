"""Render the oracle-round results (held-out success per eval round, train-rollout success, Q diagnostics) into
MORNING_REPORT.md between the ROUNDS-TABLE markers. Safe to run repeatedly (used by a 10-min background loop)."""
import json
import time
from pathlib import Path

QP = Path("/mnt/nas/ishneet/qplan")
MR = QP / "MORNING_REPORT.md"
START, END = "<!-- ROUNDS-TABLE START -->", "<!-- ROUNDS-TABLE END -->"


def pct(x):
    return f"{100*x['rate']:.1f}% ({x['successes']}/{x['n']})" if x else "—"


def main():
    lines = [START, f"*Auto-updated {time.strftime('%H:%M UTC', time.gmtime())} from data/rounds/oracle_*/results.json*", "",
             "| Arm | Round | Train-rollout success | Held-out success | Q val-demo acc vs random chunk |",
             "|---|---|---|---|---|"]
    chk = QP / "data/rounds/heldout_check/results.json"
    r0 = json.loads(chk.read_text()) if chk.exists() else {}
    for arm, key0 in (("oracle_argmax", "argmax"), ("oracle_qw001", "qw001"), ("oracle_qw1", "qw1")):
        f = QP / f"data/rounds/{arm}/results.json"
        if not f.exists():
            continue
        res = json.loads(f.read_text())["rounds"]
        lines.append(f"| {arm} | 0 (offline Q) | — | {pct(r0.get(key0))} | — |")
        for r in range(1, 6):
            tr, ev, q = res.get(f"train_r{r}"), res.get(f"eval_r{r}"), res.get(f"q_r{r}")
            if not (tr or ev or q):
                continue
            acc = f"{q['val_demo']['acc_demo_gt_uniform']:.2f}" if q else "—"
            lines.append(f"| {arm} | {r} | {pct(tr)} | {pct(ev)} | {acc} |")
    lines += ["", "Reference: frozen FastWAM (10-step) held-out 63.4%; mean of 16 3-step samples 59.7%.", END]
    s = MR.read_text()
    block = "\n".join(lines)
    if START in s:
        a, b = s.index(START), s.index(END) + len(END)
        s = s[:a] + block + s[b:]
    else:
        s = s.rstrip() + "\n\n**Oracle rounds (live):**\n\n" + block + "\n"
    MR.write_text(s)


if __name__ == "__main__":
    main()
