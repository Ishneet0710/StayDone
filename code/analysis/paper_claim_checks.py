"""Descriptive checks from published aggregate tables and the StayDone manuscript.

Run with Python 3.10+. Comments identify the source tables for each comparison.
No rollout, training data or test-set file is opened. Rounded inputs yield approximate results.
"""
from statistics import mean


def gap(a, b):
    return mean(x - y for x, y in zip(a, b, strict=True))


def main():
    # RobotDLSS v2, Table A4. Sum the per-instruction successes within each block task.
    print("RobotDLSS, native task weighting by real attempts")
    for model, proposed, swap in [
        ("DP", [6, 13, 13], [2, 9, 11]),
        ("pi0.5", [23, 11, 15], [19, 9, 12]),
    ]:
        n = 30 + 16 + 16
        print(f"  {model}: {sum(proposed)}/{n} vs {sum(swap)}/{n}, "
              f"{100 * (sum(proposed) - sum(swap)) / n:+.2f} points")

    # PROVE v1, Table 3. On ties, two binary judges earn identical agreement.
    print("PROVE, human support on disagreements and net support per evaluation")
    wins, losses, total = 8280, 397, 4 * 6500
    print(f"  {wins / (wins+losses):.2%} conditional, {(wins-losses)/total:.2%} net across all")

    # OmniAct v2, Table 5. Use the two arms supported by MolmoAct2.
    print("OmniAct vs MolmoAct2, changes in successful executions by arm")
    for arm, x, y in [("Franka", 14, 14), ("OpenYAM", 13, 7)]:
        print(f"  {arm}: {x-y:+d} of 20")

    # Force2Act v2, Table 2. Convert reported percentages to compatible integer counts.
    print("Force2Act vs ACP, micro and macro success")
    ns = [150, 30, 50, 50, 25]
    for label, scores in [("Force2Act", [93.3, 100, 98, 96, 76]), ("ACP", [64, 50, 100, 100, 96])]:
        hits = [round(n * s / 100) for n, s in zip(ns, scores, strict=True)]
        rates = [h / n for h, n in zip(hits, ns, strict=True)]
        assert all(abs(r * 100 - s) <= .051 for r, s in zip(rates, scores, strict=True))
        print(f"  {label}: micro {sum(hits)/sum(ns):.2%}, macro {mean(rates):.2%}, "
              f"macro without pivot {mean(rates[1:]):.2%}")

    # BiCAT v1, Table 2. Each task has 100 rollouts. Strongest single baseline per group.
    print("BiCAT, point gain and relative reduction in failure rate")
    for group, base, proposed, other in [
        ("single", "NAC", [100, 92], [99, 90]),
        ("loose", "NAC", [66, 85, 81, 44], [47, 87, 57, 15]),
        ("tight", "ActionCodec", [88, 47, 41, 49], [72, 25, 6, 37]),
    ]:
        delta = gap(proposed, other)
        print(f"  {group} vs {base}: {mean(proposed):.2f} vs {mean(other):.2f}, "
              f"{delta:+.2f} points, relative error reduction {delta/(100-mean(other)):.1%}")

    # StayDone, paper/main.tex tab:judge, tab:controller-ablation, tab:roboeval.
    # A = fixed timer + stronger zero-shot judge. B = same timer + continued verifier.
    # C = full controller. All three allow up to three attempts. Contrasts are ordered.
    print("StayDone: B-A (judge), C-B (stop), C-A (combined) in points")
    for name, a, b, c in [
        ("LIBERO-Plus Fast-WAM", 52.4, 56.3, 57.7),
        ("LIBERO-Plus pi0.5", 78.3, 81.2, 82.0),
        ("RoboEval winner", 87.8, 93.0, 97.3),
        ("RoboEval Rho", 70.3, 75.6, 76.3),
    ]:
        print(f"  {name}: {b-a:+.1f}, {c-b:+.1f}, {c-a:+.1f}")

    # StayDone appendix tab:grid. For each cell the listed rival is fixed by name.
    # Read each tuple as (rival judge with timer, rival with learned stop,
    # StayDone judge with timer, StayDone judge with learned stop).
    print("LIBERO-Plus reverse order, switch stop first and judge second")
    for name, timer_rival, stop_rival, timer_ours, stop_ours in [
        ("Fast-WAM TOPReward", 52.4, 53.7, 56.3, 57.7),
        ("pi0.5 Robometer success", 78.3, 78.0, 81.2, 82.0),
        ("Fast-WAM fitted TOPReward", 53.5, 56.8, 56.3, 57.7),
        ("pi0.5 fitted Robometer", 77.7, 82.0, 81.2, 82.0),
    ]:
        judge_at_timer = timer_ours - timer_rival
        judge_at_stop = stop_ours - stop_rival
        print(f"  {name}: stop {stop_rival-timer_rival:+.1f}, judge {judge_at_stop:+.1f}, "
              f"judge at timer {judge_at_timer:+.1f}, "
              f"change in judge advantage {judge_at_stop - judge_at_timer:+.1f}")

    # StayDone tab:roboeval-tasks. Drop the same two tasks from each policy.
    print("StayDone vs timer + zero-shot judge, full and excluding stacking and handover")
    for label, a, c in [
        ("winner", [100, 100, 67.7, 96, 65.3, 100, 84, 89.3], [100, 98, 94.3, 98.7, 97.7, 100, 91.3, 98]),
        ("Rho", [74, 92.7, 39.3, 81.7, 68, 62, 82.7, 62], [82.3, 88, 43, 85.3, 87.3, 62.7, 95.3, 66.3]),
    ]:
        d = [y - x for x, y in zip(a, c, strict=True)]
        rest = [x for i, x in enumerate(d) if i not in (2, 4)]
        print(f"  {label}: {mean(d):+.2f} -> {mean(rest):+.2f} points, "
              f"fraction of net gain from removed tasks {(d[2]+d[4])/sum(d):.1%}")


if __name__ == "__main__":
    main()
