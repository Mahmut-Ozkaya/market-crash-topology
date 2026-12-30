"""Do the 2000 and 2008 results depend on choices the paper leaves open?

Run after crash_topology.py, in the same folder:  python robustness.py
Every version in the grid is reported, whatever it shows. Takes about 10 minutes.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from ripser import ripser
from scipy.signal import detrend

from crash_topology import (CRASHES, LEAD, ROLLING, chance_rank, load_prices,
                            random_twin, rescale, trends)

CLOUD_SIZES = [50, 100]            # days per cloud, both used in the paper
CUTOFFS = [25, 50, 100, 250]       # "low frequency" = cycles at least this long
TWIN_STEP = 10                     # run the twin test on every 10th window


def norms(points):
    """L1 and L2 norms of the H1 persistence landscape."""
    d = ripser(points, maxdim=1)["dgms"][1]
    if len(d) == 0:
        return 0.0, 0.0
    grid = np.linspace(d.min(), d.max(), 600)
    tents = np.maximum(0, np.minimum(grid - d[:, [0]], d[:, [1]] - grid))
    # Re-sorting the tents into layers doesn't change these sums.
    return (float((((d[:, 1] - d[:, 0]) / 2) ** 2).sum()),
            float(np.sqrt((tents ** 2).sum() * (grid[1] - grid[0]))))


def measure(prices, size):
    """Every signal for one cloud size."""
    returns = np.log(prices).diff().dropna()
    x, rng, rows = returns.to_numpy(), np.random.default_rng(size), []
    for end in range(size, len(x) + 1):
        w = x[end - size:end]
        l1, l2 = norms(w)
        r1, r2 = norms(rescale(w))
        test = (end - size) % TWIN_STEP == 0
        rows.append({"topology L1": l1, "topology L2": l2,
                     "rescaled L1": r1, "rescaled L2": r2,
                     "volatility": w.std(axis=0).mean(),
                     "correlation": np.corrcoef(w.T)[np.triu_indices(4, 1)].mean(),
                     "rank": chance_rank(w, rng) if test else np.nan,
                     "control": chance_rank(random_twin(w, rng), rng) if test else np.nan})
    return pd.DataFrame(rows, index=returns.index[size - 1:])


def statistics(series):
    """Rolling variance, and slow power for each cut-off with and without
    removing a straight-line trend first."""
    v = np.lib.stride_tricks.sliding_window_view(series.to_numpy(), ROLLING)
    index = series.index[ROLLING - 1:]
    out = {"variance": pd.Series(v.var(axis=1), index)}
    freq = np.fft.rfftfreq(ROLLING)
    for label, data in [("", v - v.mean(axis=1, keepdims=True)),
                        (", detrended", detrend(v, axis=1))]:
        power = np.abs(np.fft.rfft(data, axis=1)) ** 2 / ROLLING
        for days in CUTOFFS:
            slow = (freq > 0) & (freq <= 1 / days)
            out[f"power {days}+ days{label}"] = pd.Series(power[:, slow].mean(axis=1), index)
    return out


def ordinary_mask(index, reach, crashes=CRASHES):
    """False for stretches that overlap the run-up to, or follow, a crash."""
    ok = np.ones(len(index), dtype=bool)
    for date in crashes.values():
        i = index.searchsorted(pd.Timestamp(date))
        ok[max(0, i - reach):i + reach] = False
    return ok


def trend_grid(signals, size, crashes=CRASHES):
    rows = []
    for name in ["topology L1", "topology L2", "rescaled L1", "rescaled L2", "volatility"]:
        for stat, series in statistics(signals[name]).items():
            tau = trends(series)
            ordinary = tau[ordinary_mask(tau.index, LEAD, crashes)]
            for crash, date in crashes.items():
                t = tau[tau.index < date].iloc[-1]
                rows.append({"cloud": size, "signal": name, "statistic": stat, "crash": crash,
                             "tau": t, "ordinary_as_high": (ordinary >= t).mean()})
    return rows


def twin_rows(signals, size, crashes=CRASHES):
    ranks = signals[["rank", "control"]].dropna()
    k = LEAD // TWIN_STEP
    smooth = ranks["rank"].rolling(k).mean().dropna()
    ordinary = smooth[ordinary_mask(smooth.index, k, crashes)]
    rows = []
    for crash, date in crashes.items():
        before = ranks[ranks.index < date].iloc[-k:]
        rows.append({"cloud": size, "crash": crash, "real": before["rank"].mean(),
                     "control": before["control"].mean(),
                     "all_real": ranks["rank"].mean(), "all_control": ranks["control"].mean(),
                     "ordinary_as_high": (ordinary >= before["rank"].mean()).mean()})
    return rows


def summarise(grid):
    return grid.groupby(["crash", "signal"]).agg(
        versions=("tau", "size"), lowest=("tau", "min"), median=("tau", "median"),
        highest=("tau", "max"), unusual=("ordinary_as_high", lambda s: (s <= 0.05).sum()))


def measure_all(prices):
    with ProcessPoolExecutor(2) as pool:
        return dict(zip(CLOUD_SIZES, pool.map(measure, [prices] * 2, CLOUD_SIZES)))


def main():
    results = measure_all(load_prices())
    trend_rows, twins = [], []
    for size, signals in results.items():
        signals.to_csv(f"results/robustness_signals_{size}.csv")
        trend_rows += trend_grid(signals, size)
        twins += twin_rows(signals, size)
        rho = signals[["rescaled L1", "volatility", "correlation"]].corr("spearman")
        print(f"\n{size}-day clouds, Spearman correlations:\n{rho.round(2).to_string()}")
        for crash, date in CRASHES.items():
            c = signals["correlation"]
            print(f"  Mean correlation between indices, {LEAD} days before {crash}: "
                  f"{c[c.index < date].iloc[-LEAD:].mean():.2f} (all days {c.mean():.2f})")
    grid, twins = pd.DataFrame(trend_rows), pd.DataFrame(twins)
    grid.to_csv("results/robustness_trends.csv", index=False)
    twins.to_csv("results/robustness_twins.csv", index=False)

    print("\nTrend tests, summed over every version:")
    print(summarise(grid).round(2).to_string())
    print("\nTwin test:")
    print(twins.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
