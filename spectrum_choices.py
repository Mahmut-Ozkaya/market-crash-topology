"""Which step of the spectrum calculation decides the 2000 and 2008 trends?

Low-frequency power can be computed with or without removing a straight line,
with or without tapering the ends, and up to different cut-offs. The paper
doesn't say. This runs every combination.  python spectrum_choices.py
"""
import numpy as np
import pandas as pd

from crash_topology import CRASHES, ROLLING, l1_norm, load_prices, trends

CUTOFFS = {"50+ days": 10, "20+ days": 25, "8+ days": 62, "all": 250}


def power(series, line, taper):
    v = np.lib.stride_tricks.sliding_window_view(series.to_numpy(), ROLLING)
    x = v - v.mean(axis=1, keepdims=True)
    if line:
        t = np.arange(ROLLING) - (ROLLING - 1) / 2
        x = x - np.outer(x @ t / (t @ t), t)
    if taper:
        m = ROLLING // 10
        w = 0.5 * (1 - np.cos(np.pi * np.arange(1, 2 * m, 2) / (2 * m)))
        x = x * np.concatenate([w, np.ones(ROLLING - 2 * m), w[::-1]])
    p = np.abs(np.fft.rfft(x, axis=1)[:, 1:]) ** 2 / ROLLING
    return {f"{name}{', lowest skipped' if skip else ''}": pd.Series(p[:, skip:top].mean(axis=1), series.index[ROLLING - 1:])
            for name, top in CUTOFFS.items() for skip in (0, 1)}


def main():
    returns = np.log(load_prices()).diff().dropna()
    x, rows = returns.to_numpy(), []
    for size in (50, 100):
        s = pd.Series([l1_norm(x[e - size:e]) for e in range(size, len(x) + 1)], returns.index[size - 1:])
        for line in (False, True):
            for taper in (False, True):
                for cut, p in power(s, line, taper).items():
                    tau = trends(p)
                    row = {"cloud": size, "line removed": line, "tapered": taper, "cycles": cut}
                    for crash, date in CRASHES.items():
                        row[crash] = tau[tau.index < date].iloc[-1]
                    rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv("results/spectrum_choices.csv", index=False)
    for crash in CRASHES:
        print(f"\n{crash}: Kendall's tau")
        print(out.pivot(index=["cloud", "line removed", "tapered"], columns="cycles", values=crash).round(2).to_string())


if __name__ == "__main__":
    main()
