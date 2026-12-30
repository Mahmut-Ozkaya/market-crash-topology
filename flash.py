"""Flash crashes: the same method with minutes in place of days.

  python flash.py              downloads one-minute 2025 prices from Binance's public data
  python flash.py --synthetic  self-test, no download

Fixed on 30 Dec 2026, before any result was seen:
  Data     BTC, ETH, BNB and XRP in US dollars (USDT), every minute of 2025.
  Method   Unchanged: 50-minute clouds, a 500-minute rolling statistic, and the
           trend over the 250 minutes before the event.
  Events   The 10 biggest 30-minute falls in Bitcoin, at least 3 days apart. Each
           event starts where its 30 minutes start, and only earlier minutes are used.
  Normal   For each event, 10 random other days at the same time of day, none
           within a day of an event.
  Topology warns if (A) trends before events are higher than in normal times
  (one-sided Mann-Whitney p < 0.05) AND (B) they beat random histories with the
  same volatility and correlation (average rank above 0.65).
  Prediction  No warning. Most flash crashes are set off by sudden news.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # much faster for many tiny matrices

import argparse
import io
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from controls import random_history
from crash_topology import LEAD, ROLLING, l1_norm, trends
from paper_match import guttal_power

COINS = ["BTC", "ETH", "BNB", "XRP"]
MONTHS = [f"2025-{m:02d}" for m in range(1, 13)]
URL = "https://data.binance.vision/data/spot/monthly/klines/{0}USDT/1m/{0}USDT-1m-{1}.zip"
CLOUD, FALL, EVENTS, NORMAL, HISTORIES = 50, 30, 10, 10, 40
NEEDED = CLOUD + ROLLING + LEAD


def load(path=Path("data/prices_minutes.csv.gz")):
    """One-minute closes. Only the closes are kept, so the file stays small."""
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    columns = {}
    for coin in COINS:
        parts = []
        for month in MONTHS:
            print(f"  downloading {coin} {month}", end="\r", flush=True)
            with urllib.request.urlopen(URL.format(coin, month), timeout=60) as r:
                archive = zipfile.ZipFile(io.BytesIO(r.read()))
            raw = pd.read_csv(archive.open(archive.namelist()[0]), header=None, usecols=[0, 4])
            raw = raw[pd.to_numeric(raw[0], errors="coerce").notna()].astype(float)
            # Spot files switched from milliseconds to microseconds in 2025.
            micro = raw[0].iloc[0] > 1e14
            time = pd.to_datetime(raw[0].astype("int64"), unit="us" if micro else "ms")
            parts.append(pd.Series(raw[4].to_numpy(), time))
        columns[coin] = pd.concat(parts)
    prices = pd.DataFrame(columns).sort_index()
    prices.to_csv(path)
    print(f"  saved {path}, {path.stat().st_size / 1e6:.0f} MB      ")
    return prices


def synthetic(seed=0):
    """Minutes with bursts of volatility, plus 10 sudden falls with no warning."""
    rng = np.random.default_rng(seed)
    n = 120 * 1440
    log_vol = np.zeros(n)
    for t in range(1, n):
        log_vol[t] = 0.99 * log_vol[t - 1] + 0.08 * rng.normal()
    chol = np.linalg.cholesky(np.full((4, 4), 0.7) + 0.3 * np.eye(4))
    r = 0.0005 * np.exp(log_vol)[:, None] * (rng.normal(size=(n, 4)) @ chol.T)
    for day in range(8, 118, 11):
        start = day * 1440 + int(rng.integers(1440))
        r[start:start + FALL] -= 0.12 / FALL
    index = pd.date_range("2025-01-01", periods=n, freq="min")
    return pd.DataFrame(100 * np.exp(r.cumsum(axis=0)), index, COINS)


def find_events(price):
    """Start times of the biggest falls, at least 3 days apart."""
    fall = np.log(price.shift(-FALL) / price).dropna().sort_values()
    events = []
    for time in fall.index:
        if time - price.index[0] > pd.Timedelta(minutes=NEEDED + 10) and \
                all(abs(time - e) >= pd.Timedelta(days=3) for e in events):
            events.append(time)
        if len(events) == EVENTS:
            break
    return events, [np.expm1(fall[e]) for e in events]


def normal_times(events, index, rng):
    days = pd.date_range(index[0].normalize() + pd.Timedelta(days=2), index[-1].normalize())
    chosen = []
    for event in events:
        clock = event - event.normalize()
        options = [d + clock for d in days
                   if all(abs(d + clock - e) > pd.Timedelta(days=1) for e in events)
                   and d + clock <= index[-1]]
        chosen += [options[i] for i in rng.choice(len(options), NORMAL, replace=False)]
    return chosen


def tau_at(x):
    """Trend at the end of a block of NEEDED returns."""
    norms = pd.Series([l1_norm(x[e - CLOUD:e]) for e in range(CLOUD, len(x) + 1)])
    return trends(guttal_power(norms)).iloc[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    fake = parser.parse_args().synthetic
    tag = "_synthetic" if fake else ""
    raw = synthetic() if fake else load()
    full = pd.date_range(raw.index[0], raw.index[-1], freq="min")
    missing = 1 - len(raw.dropna()) / len(full)
    prices = raw.reindex(full).ffill()  # a missing minute counts as no change
    print(f"{len(prices)} minutes, {full[0]} to {full[-1]}, missing {missing:.2%}")
    returns = np.log(prices).diff().iloc[1:]
    x, index = returns.to_numpy(), returns.index

    events, falls = find_events(prices["BTC"])
    normal = normal_times(events, index, np.random.default_rng(0))

    def block(time):
        # Returns up to and including the event's start minute, before the fall.
        i = index.searchsorted(time, side="right")
        return x[i - NEEDED + 1:i]

    print("Measuring...", flush=True)
    with ProcessPoolExecutor(min(4, os.cpu_count() or 2)) as pool:
        event_tau = list(pool.map(tau_at, map(block, events)))
        normal_tau = np.array(list(pool.map(tau_at, map(block, normal), chunksize=5)))
        jobs = []
        for time in events:
            b = block(time)
            jobs += [(b, None, CLOUD, len(b) - CLOUD + 1, seed) for seed in range(HISTORIES)]
        random_tau = np.array(list(pool.map(random_history, jobs, chunksize=5)))
    random_tau = random_tau.reshape(len(events), HISTORIES)
    table = pd.DataFrame({"start (UTC)": events, "BTC fall": falls, "tau": event_tau,
                          "random median": np.median(random_tau, axis=1),
                          "rank": (random_tau < np.array(event_tau)[:, None]).mean(axis=1),
                          "normal as high": [(normal_tau >= t).mean() for t in event_tau]})
    table.to_csv(f"results/flash_events{tag}.csv", index=False)
    pd.DataFrame({"time": normal, "tau": normal_tau}).to_csv(f"results/flash_normal{tag}.csv", index=False)
    print(table.to_string(index=False, float_format="{:.3f}".format))
    p = mannwhitneyu(event_tau, normal_tau, alternative="greater").pvalue
    rank = table["rank"].mean()
    print(f"\nMedian tau: events {np.median(event_tau):.2f}, normal times {np.median(normal_tau):.2f}")
    print(f"A. Events higher than normal times: p = {p:.3f} -> {'yes' if p < 0.05 else 'no'}")
    print(f"B. Average rank against random histories: {rank:.2f} -> {'yes' if rank > 0.65 else 'no'}")
    print("=> TOPOLOGY WARNS" if p < 0.05 and rank > 0.65 else "=> NO WARNING")

    fig, ax = plt.subplots(figsize=(7, 4.6), constrained_layout=True)
    rng = np.random.default_rng(1)
    groups = [(normal_tau, "Normal times", "#555555"), (np.array(event_tau), "Before a\nflash crash", "#d6246e"),
              (random_tau.ravel(), "Random histories\nof the crashes", "#b9b9b9")]
    for i, (values, _, colour) in enumerate(groups):
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(values)), values, s=26, color=colour, alpha=0.7)
        ax.plot([i - 0.3, i + 0.3], [np.median(values)] * 2, color="black", lw=2)
    ax.set_xticks(range(3), [g[1] for g in groups])
    ax.set(ylabel="Trend before the event (Kendall's tau)", ylim=(-1.05, 1.05),
           title="Flash crashes" + (" (SIMULATED)" if fake else "") + ". Line = median")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(f"images/flash{tag}.png", dpi=150)
    print(f"Saved images/flash{tag}.png")


if __name__ == "__main__":
    main()
