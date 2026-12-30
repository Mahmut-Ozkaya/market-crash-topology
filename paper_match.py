"""The 2000 and 2008 trend tests with the paper's cited statistics.

Gidea & Katz follow Guttal et al. (2016), whose public code averages R's
spectrum() over the 2nd to 62nd frequencies of a 500-day window (cycles of
about 8 days or longer). This copies that calculation.  python paper_match.py
"""
import numpy as np
import pandas as pd
from ripser import ripser

from crash_topology import CRASHES, LEAD, ROLLING, load_prices, trends
from robustness import ordinary_mask, rescale


def r_spectrum(windows):
    """R's spec.pgram defaults: remove a straight line, taper 10% of each end."""
    n = windows.shape[1]
    t = np.arange(n) - (n - 1) / 2
    x = windows - windows.mean(axis=1, keepdims=True)
    x = x - np.outer(x @ t / (t @ t), t)
    m = int(n * 0.1)
    w = 0.5 * (1 - np.cos(np.pi * np.arange(1, 2 * m, 2) / (2 * m)))
    x = x * np.concatenate([w, np.ones(n - 2 * m), w[::-1]])
    return np.abs(np.fft.rfft(x, axis=1)[:, 1:]) ** 2 / n


def guttal_power(series):
    v = np.lib.stride_tricks.sliding_window_view(series.to_numpy(), ROLLING)
    return pd.Series(r_spectrum(v)[:, 1:ROLLING // 8].mean(axis=1), series.index[ROLLING - 1:])


def variance(series):
    return series.rolling(ROLLING).var().dropna()


def smooth_residual(series, bandwidth=25):
    """Remove a moving average (R's box kernel), as Guttal et al. do for prices."""
    return series - series.rolling(bandwidth, center=True, min_periods=1).mean()


def cloud_norms(points):
    d = ripser(points, maxdim=1)["dgms"][1]
    if len(d) == 0:
        return [0.0] * 4
    grid = np.linspace(0, d.max(), 500)
    tents = np.maximum(0, np.minimum(grid - d[:, [0]], d[:, [1]] - grid))
    top, step = tents.max(axis=0), grid[1]
    return [(((d[:, 1] - d[:, 0]) / 2) ** 2).sum(), np.sqrt((tents ** 2).sum() * step),
            top.sum() * step, np.sqrt((top ** 2).sum() * step)]


def main():
    returns = np.log(load_prices()).diff().dropna()
    x, rows = returns.to_numpy(), []
    names = ["L1", "L2", "L1, first layer only", "L2, first layer only"]
    for size in (50, 100):
        ends = range(size, len(x) + 1)
        index = returns.index[size - 1:]
        raw = pd.DataFrame([cloud_norms(x[e - size:e]) for e in ends], index, names)
        scaled = pd.DataFrame([cloud_norms(rescale(x[e - size:e])) for e in ends], index, names)
        signals = {f"topology {k}": raw[k] for k in names}
        signals |= {f"rescaled {k}": scaled[k] for k in names}
        signals["volatility"] = pd.Series([x[e - size:e].std(axis=0).mean() for e in ends], index)
        for name, s in signals.items():
            for prep, data in [("none", s), ("smoothed trend removed", smooth_residual(s))]:
                for stat, f in [("power", guttal_power), ("variance", variance)]:
                    tau = trends(f(data))
                    ordinary = tau[ordinary_mask(tau.index, LEAD)]
                    for crash, date in CRASHES.items():
                        i = tau.index.searchsorted(pd.Timestamp(date))
                        near = tau.iloc[i - 11:i + 10]
                        rows.append({"cloud": size, "signal": name, "detrend": prep, "stat": stat,
                                     "crash": crash, "tau": tau.iloc[i - 1],
                                     "ordinary_as_high": (ordinary >= tau.iloc[i - 1]).mean(),
                                     "tau_min_10d": near.min(), "tau_max_10d": near.max()})
    out = pd.DataFrame(rows)
    out.to_csv("results/paper_match.csv", index=False)
    out["show"] = out.tau.map("{:.2f}".format) + " (" + (100 * out.ordinary_as_high).map("{:.0f}%)".format)
    for crash in CRASHES:
        print(f"\n{crash}: tau (share of ordinary periods as high)")
        print(out[out.crash == crash].pivot(index=["cloud", "signal"], columns=["detrend", "stat"],
                                            values="show").to_string())
    main_rows = out[(out.stat == "power") & (out.detrend == "none") & (out.cloud == 50)]
    print("\nMoving the end date by up to 10 days either way:")
    print(main_rows[["signal", "crash", "tau", "tau_min_10d", "tau_max_10d"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
