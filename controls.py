"""The paper's trend test, with normal times and random histories as controls.

  1. Normal times: the same test at the start of every year, crash or not.
  2. Random histories: replace every day's move with one of the same size (after
     removing correlation) in a random direction. Volatility, correlation and
     timing stay about the same, but any special shape is destroyed. If these
     histories give the same trend, the trend isn't about shape.

Needs data/prices_US.csv and data/prices_ASX.csv from covid.py.  python controls.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # much faster for many tiny matrices

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from covid import MARKETS, load
from crash_topology import LEAD, ROLLING, l1_norm, rescale, trends, whiten
from paper_match import guttal_power
from robustness import ordinary_mask

HISTORIES = 200


def tau_before(signal, i):
    """Trend over the LEAD days before position i of a signal."""
    part = signal.iloc[i - LEAD - ROLLING + 1:i]
    return trends(guttal_power(part)).iloc[-1]


def random_history(args):
    """Tau before position i when every day's direction is random."""
    x, index, size, i, seed = args
    u = np.random.default_rng(seed).normal(size=x.shape)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    values = []
    for k in range(i - LEAD - ROLLING + 1, i):
        w, d = x[k:k + size], u[k:k + size]
        length = np.linalg.norm(whiten(w), axis=1, keepdims=True)
        values.append(l1_norm((d * length) @ np.linalg.cholesky(np.cov(w.T)).T))
    return trends(guttal_power(pd.Series(values))).iloc[-1]


def main():
    rows, yearly, histories = [], [], []
    with ProcessPoolExecutor(2) as pool:
        for market, sizes in [("US", (50, 100)), ("ASX", (50,))]:
            prices = load(market).dropna()
            if market == "ASX":
                prices = prices.loc["2013-07-26":]  # earlier rows are weekly
            returns = np.log(prices).diff().dropna()
            x = returns.to_numpy()
            for size in sizes:
                index = returns.index[size - 1:]
                ends = range(size, len(x) + 1)
                signals = {
                    "topology": pd.Series([l1_norm(x[e - size:e]) for e in ends], index),
                    "rescaled": pd.Series([l1_norm(rescale(x[e - size:e])) for e in ends], index),
                    "volatility": pd.Series([x[e - size:e].std(axis=0).mean() for e in ends], index)}
                tau = {k: trends(guttal_power(s)) for k, s in signals.items()}
                crashes = {c: d for c, d in MARKETS[market]["crashes"].items()
                           if index.searchsorted(pd.Timestamp(d)) >= LEAD + ROLLING}
                ok = ordinary_mask(tau["topology"].index, LEAD, crashes)
                for crash, date in crashes.items():
                    row = {"market": market, "cloud": size, "crash": crash}
                    for k, t in tau.items():
                        value = t[t.index < date].iloc[-1]
                        row[k] = value
                        row[k + " ordinary"] = (t[ok] >= value).mean()
                    i = index.searchsorted(pd.Timestamp(date))
                    assert abs(tau_before(signals["topology"], i) - row["topology"]) < 1e-9
                    jobs = [(x, index, size, i, seed) for seed in range(HISTORIES if size == 50 else 60)]
                    fake = np.array(list(pool.map(random_history, jobs, chunksize=5)))
                    histories += [{"market": market, "cloud": size, "crash": crash, "tau": f} for f in fake]
                    row["random median"] = np.median(fake)
                    row["random as high"] = (fake >= row["topology"]).mean()
                    rows.append(row)
                    print(pd.Series(row).to_string(), "\n", flush=True)
                t = tau["topology"]
                for year in range(t.index[0].year + 1, t.index[-1].year + 1):
                    before = t[t.index < f"{year}-01-01"]
                    yearly.append({"market": market, "cloud": size, "year": year, "tau": before.iloc[-1]})
    pd.DataFrame(rows).to_csv("results/controls_crashes.csv", index=False)
    pd.DataFrame(histories).to_csv("results/controls_random.csv", index=False)
    yearly = pd.DataFrame(yearly)
    yearly.to_csv("results/controls_yearly.csv", index=False)
    print(yearly.pivot(index="year", columns=["market", "cloud"], values="tau").round(2).to_string())


if __name__ == "__main__":
    main()
