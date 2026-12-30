"""How sure can we be that the signal doesn't warn?  python how_sure.py

Run more_crashes.py first. Fixed on 30 Dec 2026, before any result here was seen:
  1. Windows  The 17 falls from more_crashes.py again, with every combination of
              cloud (30, 50 or 100 days), statistic window (250 or 500 days) and
              trend window (125 or 250 days). All 12 are reported. For each we
              ask how many random histories the real trend beats. Shape would
              have to beat 65% on average in most versions to change my mind.
  2. Planted  Hide a growing ring in random histories, so that a warning really
              is there, and see how often the original test (50, 500, 250) ranks
              it above the ordinary random histories.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import contextlib
import io
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, norm

from crash_topology import l1_norm, whiten
from more_crashes import MARKETS, load, usable
from paper_match import r_spectrum

CLOUDS = {30: 60, 50: 60, 100: 30}  # days per cloud: random histories per fall
ROLLINGS, LEADS = (250, 500), (125, 250)
LONGEST = max(ROLLINGS) + max(LEADS) - 1
PLANTED, REPEATS = (0.5, 1.0), 8


def taus(signal):
    """The trend for every pair of statistic window and trend window."""
    out = {}
    for rolling in ROLLINGS:
        v = np.lib.stride_tricks.sliding_window_view(np.asarray(signal), rolling)
        power = r_spectrum(v)[:, 1:rolling // 8].mean(axis=1)
        for lead in LEADS:
            out[rolling, lead] = kendalltau(np.arange(lead), power[-lead:])[0]
    return out


def real(args):
    x, size = args
    return taus([l1_norm(x[k:k + size]) for k in range(len(x) - size + 1)])


def fake(args):
    """A random history. If planted > 0, a growing share of the last 250 days
    (up to that share) is moved onto a ring."""
    x, size, seed, planted = args
    rng = np.random.default_rng(seed)
    u = rng.normal(size=x.shape)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    plane = np.linalg.qr(rng.normal(size=(4, 2)))[0]
    angle = rng.uniform(0, 2 * np.pi, len(x))
    ring = 2 * np.column_stack([np.cos(angle), np.sin(angle)]) @ plane.T
    share = planted * np.clip((np.arange(len(x)) - (len(x) - 250)) / 250, 0, 1)
    on_ring = rng.random(len(x)) < share
    values = []
    for k in range(len(x) - size + 1):
        w = x[k:k + size]
        white = u[k:k + size] * np.linalg.norm(whiten(w), axis=1, keepdims=True)
        white = np.where(on_ring[k:k + size, None], ring[k:k + size], white)
        values.append(l1_norm(white @ np.linalg.cholesky(np.cov(w.T)).T))
    return taus(values)


def main():
    falls = []
    for market in MARKETS:
        with contextlib.redirect_stdout(io.StringIO()):
            prices = usable(load(market), market)
        returns = np.log(prices).diff().dropna()
        table = pd.read_csv(f"results/more_crashes_{market}.csv", parse_dates=["date"])
        falls += [(market, d, t, returns.loc[:d].to_numpy())
                  for d, t in table[table.kind == "crash"][["date", "tau"]].itertuples(index=False)]
    rows, nulls = [], {}
    with ProcessPoolExecutor(min(4, os.cpu_count() or 2)) as pool:
        for size, histories in CLOUDS.items():
            blocks = [x[-(LONGEST + size - 1):] for *_, x in falls]
            assert all(len(b) == LONGEST + size - 1 for b in blocks)
            measured = list(pool.map(real, [(b, size) for b in blocks]))
            jobs = [(b, size, s, 0) for b in blocks for s in range(histories)]
            random = list(pool.map(fake, jobs, chunksize=4))
            for i, (market, date, known, _) in enumerate(falls):
                group = random[i * histories:(i + 1) * histories]
                if size == 50:
                    assert abs(measured[i][500, 250] - known) < 1e-6, (market, date)
                    nulls[i] = np.array([g[500, 250] for g in group])
                for pair, t in measured[i].items():
                    f = np.array([g[pair] for g in group])
                    rows.append({"market": market, "date": date.date(), "cloud": size, "statistic": pair[0],
                                 "trend": pair[1], "tau": t, "rank": (f < t).mean() + (f == t).mean() / 2})
            print(f"{size}-day clouds done", flush=True)
            pd.DataFrame(rows).to_csv("results/how_sure_windows.csv", index=False)
        blocks = [x[-(LONGEST + 49):] for *_, x in falls]
        planted = []
        for level in PLANTED:
            jobs = [(b, 50, 10_000 + s, level) for b in blocks for s in range(REPEATS)]
            for j, g in enumerate(pool.map(fake, jobs, chunksize=4)):
                i = j // REPEATS
                planted.append({"level": level, "fall": i, "repeat": j % REPEATS, "tau": g[500, 250],
                                "rank": (nulls[i] < g[500, 250]).mean()})
        planted = pd.DataFrame(planted)
        planted.to_csv("results/how_sure_planted.csv", index=False)
    rows = pd.DataFrame(rows)
    print("\n1. Share of random histories beaten, averaged over", len(falls), "falls")
    print(rows.pivot_table(index="cloud", columns=["statistic", "trend"], values="rank").round(2).to_string())
    print("\n2. The same share when a growing ring is planted")
    print(planted.groupby("level")["rank"].mean().round(2).to_string())
    tests = planted.groupby(["level", "repeat"])["rank"].mean()
    print("Lowest and highest set of 17:", tests.groupby("level").agg(["min", "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
