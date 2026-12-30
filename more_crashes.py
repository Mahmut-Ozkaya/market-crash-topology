"""More crashes, more countries: does the topology trend rise before big falls?

  python more_crashes.py              all four markets (downloads what is missing)
  python more_crashes.py US           one market
  python more_crashes.py --synthetic  self-test, no download

Fixed on 30 Dec 2026, before any result here was seen:
  Markets  US      S&P 500, Dow Jones, NASDAQ, Russell 2000 (data/prices_US.csv)
           China   the first four companies in a fixed list with clean data
           Asia    Japan, Hong Kong, South Korea, Taiwan
           Europe  UK, Germany, France, Switzerland
  Crashes  Chosen by a rule, not by hand: the biggest 30-day falls in the average
           of the four series, at least 250 trading days apart, at least 15% deep,
           five at most. Only days up to the start of a fall are used.
  Method   Unchanged: 50-day clouds, the 500-day statistic, the 250-day trend.
  Normal   Every 125 trading days, leaving out 250 days either side of a crash.
  Topology warns if (A) trends before crashes are higher than at normal times in
  the same market (one-sided permutation test, p < 0.05) AND (B) they beat random
  histories with the same volatility and correlation (average rank above 0.65).
  The verdict pools China, Asia and Europe. The US is reported separately,
  because I had already seen its results for 2000, 2008 and 2020.
  Prediction  No warning.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # much faster for many tiny matrices

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from controls import random_history
from crash_topology import LEAD, ROLLING, l1_norm, synthetic_prices, trends
from paper_match import guttal_power

END = "2026-12-01"
MARKETS = {
    "US": {"start": "1992-01-01", "tickers": {
        "^GSPC": "S&P 500", "^DJI": "Dow Jones", "^IXIC": "NASDAQ", "^RUT": "Russell 2000"}},
    "China": {"start": "2010-01-01", "tickers": {
        "600036.SS": "China Merchants Bank", "600519.SS": "Kweichow Moutai",
        "600028.SS": "Sinopec", "600276.SS": "Hengrui Pharma", "600585.SS": "Conch Cement",
        "600104.SS": "SAIC Motor", "601398.SS": "ICBC", "600887.SS": "Yili"}},
    "Asia": {"start": "1997-07-01", "tickers": {
        "^N225": "Japan", "^HSI": "Hong Kong", "^KS11": "South Korea", "^TWII": "Taiwan"}},
    "Europe": {"start": "1990-11-15", "tickers": {
        "^FTSE": "UK", "^GDAXI": "Germany", "^FCHI": "France", "^SSMI": "Switzerland"}},
}
CLOUD, FALL, DEPTH, MOST, HISTORIES = 50, 30, 0.15, 5, 100
NEEDED = CLOUD + ROLLING + LEAD


def load(market):
    """Daily closes, adjusted for splits and dividends, kept in data/prices_<market>.csv."""
    spec, path = MARKETS[market], Path(f"data/prices_{market}.csv")
    if not path.exists():
        import yfinance as yf
        print(f"{market}: downloading...", flush=True)
        raw = yf.download(list(spec["tickers"]), start=spec["start"], end=END,
                          auto_adjust=True, progress=False)["Close"]
        if raw.dropna(how="all").empty:
            raise SystemExit(f"{market}: nothing was downloaded. Try again later.")
        raw.reindex(columns=list(spec["tickers"])).rename(columns=spec["tickers"]).to_csv(path)
    return pd.read_csv(path, index_col=0, parse_dates=True)


def usable(raw, market):
    """Keep the first four series with clean data, and say why others are dropped."""
    raw, good = raw.dropna(how="all"), []
    print(f"\n{market} data")
    for name in raw:
        s = raw[name].dropna()
        if len(s) < NEEDED:
            print(f"  {name}: dropped, too little data")
            continue
        r = np.log(s).diff().dropna()
        flat = r.eq(0)
        run = int(flat.groupby((~flat).cumsum()).sum().max())
        gap = s.index.to_series().diff().dt.days.max()
        late = (s.index[0] - raw.index[0]).days
        bad = [text for test, text in [
            (late > 60, f"starts {late} days late"), (gap > 16, f"a {gap:.0f}-day gap"),
            (run >= 10, f"unchanged for {run} days in a row"),
            (r.abs().max() > 0.35, f"a one-day move of {np.expm1(r).abs().max():.0%}")] if test]
        print(f"  {name}: {'dropped, ' + ', '.join(bad) if bad else 'ok'}")
        if not bad:
            good.append(name)
    if len(good) < 4:
        print(f"  {market} SKIPPED: fewer than four clean series")
        return None
    prices = raw[good[:4]].dropna()
    print(f"  Used: {', '.join(good[:4])}. {len(prices)} days, "
          f"{prices.index[0].date()} to {prices.index[-1].date()}")
    return prices


def find_crashes(average):
    """Positions where the biggest falls start (the last close before the fall)."""
    level = average.cumsum().to_numpy()
    fall = level[FALL:] - level[:-FALL]
    chosen = []
    for i in np.argsort(fall):
        if np.expm1(fall[i]) > -DEPTH or len(chosen) == MOST:
            break
        if i >= NEEDED and all(abs(i - j) >= LEAD for j in chosen):
            chosen.append(int(i))
    chosen.sort()
    return chosen, [float(np.expm1(fall[i])) for i in chosen]


def run_market(market, raw, tag, pool):
    prices = usable(raw, market)
    if prices is None:
        return None
    returns = np.log(prices).diff().dropna()
    x, index = returns.to_numpy(), returns.index
    crashes, falls = find_crashes(returns.mean(axis=1))
    print(f"  {len(crashes)} crashes found. Measuring...", flush=True)
    norms = pd.Series(list(pool.map(l1_norm, [x[e - CLOUD:e] for e in range(CLOUD, len(x) + 1)],
                                    chunksize=100)), index[CLOUD - 1:])
    tau = trends(guttal_power(norms)).reindex(index)
    normal = [i for i in range(NEEDED, len(x), LEAD // 2) if all(abs(i - c) > LEAD for c in crashes)]
    rows = []
    for i, fall in zip(crashes, falls):
        # random_history stops just before position k of the signal, so k is one past day i.
        k = i - CLOUD + 2
        fake = np.array(list(pool.map(random_history, [(x, None, CLOUD, k, s) for s in range(HISTORIES)],
                                      chunksize=5)))
        t = tau.iloc[i]
        rows.append({"market": market, "kind": "crash", "date": index[i].date(), "fall": fall, "tau": t,
                     "normal as high": np.mean([tau.iloc[j] >= t for j in normal]),
                     "random median": np.median(fake), "rank": np.mean(fake < t)})
    rows += [{"market": market, "kind": "normal", "date": index[i].date(), "tau": tau.iloc[i]} for i in normal]
    table = pd.DataFrame(rows)
    table.to_csv(f"results/more_crashes_{market}{tag}.csv", index=False)
    print(table[table.kind == "crash"].drop(columns="kind").to_string(index=False, float_format="{:.2f}".format))
    print(f"  Median trend at {len(normal)} normal times: {table[table.kind == 'normal'].tau.median():.2f}")
    return table


def permutation_p(table, rounds=20000):
    """Shuffle which dates are crashes, but only within each market."""
    rng = np.random.default_rng(0)
    real, shuffled = 0.0, np.zeros(rounds)
    for _, g in table.groupby("market"):
        tau, n = g.tau.to_numpy(), int((g.kind == "crash").sum())
        real += tau[(g.kind == "crash").to_numpy()].sum()
        shuffled += np.array([rng.choice(tau, n, replace=False).sum() for _ in range(rounds)])
    return (1 + (shuffled >= real - 1e-12).sum()) / (1 + rounds)


def verdict(table, name):
    crash = table[table.kind == "crash"]
    p, rank = permutation_p(table), crash["rank"].mean()
    print(f"\n{name}: {len(crash)} crashes, median trend {crash.tau.median():.2f} "
          f"(normal times {table[table.kind == 'normal'].tau.median():.2f})")
    print(f"  A. Higher than normal times: p = {p:.3f} -> {'yes' if p < 0.05 else 'no'}")
    print(f"  B. Average rank against random histories: {rank:.2f} -> {'yes' if rank > 0.65 else 'no'}")
    print("  => TOPOLOGY WARNS" if p < 0.05 and rank > 0.65 else "  => NO WARNING")


def plot(tables, path, note):
    fig, ax = plt.subplots(figsize=(max(7, 2.2 + 2.3 * len(tables)), 5), constrained_layout=True)
    rng = np.random.default_rng(0)
    for i, (market, t) in enumerate(tables.items()):
        n, c = t[t.kind == "normal"], t[t.kind == "crash"].sort_values("tau")
        ax.scatter(i - 0.22 + rng.uniform(-0.09, 0.09, len(n)), n.tau, s=20, color="#8a8a8a", alpha=0.7,
                   label="Normal times" if i == 0 else None)
        ax.plot([i - 0.35, i - 0.09], [n.tau.median()] * 2, color="black", lw=2,
                label="Median of normal times" if i == 0 else None)
        ax.scatter([i + 0.06] * len(c), c.tau, s=60, color="#d6246e", marker="D",
                   label="Before a crash" if i == 0 else None)
        y = c.tau.to_numpy().copy()  # nudge the labels apart
        for k in range(1, len(y)):
            y[k] = max(y[k], y[k - 1] + 0.085)
        y -= max(0, y[-1] - 1.0) if len(y) else 0
        for k in range(len(y) - 2, -1, -1):
            y[k] = min(y[k], y[k + 1] - 0.085)
        for yy, d in zip(y, c.date):
            ax.text(i + 0.13, yy, pd.Timestamp(d).strftime("%b %Y"), va="center", fontsize=10)
    ax.axhline(0, color="#bbbbbb", lw=0.8, zorder=0)
    ax.set_xticks(range(len(tables)), list(tables))
    ax.set(xlim=(-0.5, len(tables) - 0.4), ylim=(-1.15, 1.1), ylabel="Trend before the date (Kendall's tau)")
    ax.set_title("Trend before the biggest falls, and at normal times" + note, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncols=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("markets", nargs="*", help="US, China, Asia, Europe (default: all)")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    if set(args.markets) - set(MARKETS):
        parser.error(f"choose from {', '.join(MARKETS)}")
    tag, tables = "_synthetic" if args.synthetic else "", {}
    with ProcessPoolExecutor(min(4, os.cpu_count() or 2)) as pool:
        for seed, market in enumerate(args.markets or MARKETS):
            raw = synthetic_prices(seed=20 + seed, plant_loop=False) if args.synthetic else load(market)
            table = run_market(market, raw, tag, pool)
            if table is not None:
                tables[market] = table
    if "US" in tables:
        verdict(tables["US"], "US")
    new = [t for m, t in tables.items() if m != "US"]
    if new:
        verdict(pd.concat(new), " + ".join(m for m in tables if m != "US"))
    if tables:
        plot(tables, f"images/more_crashes{tag}.png", " (SIMULATED)" if tag else "")
        print(f"\nSaved images/more_crashes{tag}.png and the tables")


if __name__ == "__main__":
    main()
