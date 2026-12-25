"""Illustrate the number of independent paired starts needed for a two-sided exact sign test."""

import csv

import numpy as np
from scipy.stats import binom

from roboeval_release import ROOT


def power(n, discordance, gain, alpha=.05):
    """Average over the unknown number of discordant pairs under an i.i.d. alternative."""
    if not 0 < discordance <= 1 or abs(gain) > discordance or n < 1 or not 0 < alpha < 1:
        raise ValueError("Invalid paired outcome model")
    wins_if_discordant = .5 * (1 + gain / discordance)
    d = np.arange(n + 1)
    k = binom.ppf(alpha / 2, d, .5).astype(int)
    # Reject for at most k wins or at least d-k wins, with exact tail probability <= alpha/2.
    k -= (binom.cdf(k, d, .5) > alpha/2).astype(int)
    reject = binom.cdf(k, d, wins_if_discordant) + binom.sf(d-k-1, d, wins_if_discordant)
    return float(binom.pmf(d, n, discordance) @ reject)


def table():
    with (ROOT / "paired_power.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["discordance", "gain", "power_32", "power_64", "power_128",
                         "first_n_on_grid_at_80pct", "power_at_n"])
        for discordance in (.10, .20, .30):
            for gain in (.05, .10):
                n = next(i for i in range(20, 2001, 20) if power(i, discordance, gain) >= .80)
                row = [discordance, gain, *(round(power(i, discordance, gain), 4) for i in (32, 64, 128)),
                       n, round(power(n, discordance, gain), 4)]
                print(row)
                writer.writerow(row)


if __name__ == "__main__":
    table()
