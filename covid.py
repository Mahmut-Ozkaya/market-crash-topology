"""Step 3: does it warn of the 2020 COVID crash, in the US and in Australia?

Run in the same folder as the other scripts:  python covid.py
Self-test, no download:                       python covid.py --synthetic

Fixed on 30 Dec 2026, before any 2020 or ASX result was seen:
  Settings    Exactly those in robustness.py. Nothing is retuned.
  Crash date  The last record close: 19 Feb 2020 (S&P 500), 20 Feb 2020 (ASX 200).
              Signals use only days before it.
  ASX data    Four sector indices of the S&P/ASX 200, chosen for being different
              kinds of business. If one has bad data the script stops; it does
              not swap in another.
  Topology warns if, before the crash,
    A. the topology trend is unusual (as high in 5% or fewer of ordinary
       periods) in more than half of its 36 versions, AND
    B. the same is true after rescaling, AND
    C. the twin rank is unusual for both 50-day and 100-day clouds.
  A alone means a warning that could just be volatility or correlation.
  Prediction  No warning. COVID came from outside the market, so prices had
              little reason to show it months ahead.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from crash_topology import TICKERS, synthetic_prices
from robustness import measure_all, summarise, trend_grid, twin_rows

END = "2021-07-01"
MARKETS = {
    "US": {"tickers": TICKERS, "start": "1992-01-01",
           "crashes": {"Dot-com": "2000-03-10", "Lehman": "2008-09-15", "COVID": "2020-02-19"}},
    "ASX": {"tickers": {"^AXFJ": "Financials", "^AXMJ": "Materials",
                        "^AXHJ": "Health Care", "^AXEJ": "Energy"},
            "start": "2000-04-01",
            "crashes": {"Lehman": "2008-09-15", "COVID": "2020-02-20"}},
}
NEEDED = 860  # days before a crash: 100-day cloud + 500-day statistic + 250-day trend, and a few spare


def load(market):
    """Daily closes, downloaded once and kept in data/prices_<market>.csv."""
    spec, path = MARKETS[market], Path(f"data/prices_{market}.csv")
    if not path.exists():
        import yfinance as yf
        raw = yf.download(list(spec["tickers"]), start=spec["start"], end=END,
                          auto_adjust=False, progress=False)["Close"]
        if raw.dropna(how="all").empty:
            raise SystemExit(f"{market}: nothing was downloaded. Try again later.")
        raw.reindex(columns=list(spec["tickers"])).rename(columns=spec["tickers"]).to_csv(path)
    return pd.read_csv(path, index_col=0, parse_dates=True)


def check(raw, market):
    """Print the quality of the data and stop if it isn't usable."""
    raw = raw.dropna(how="all")
    prices = raw.dropna()
    problems = []
    print(f"\n{market} data")
    for name in raw:
        s = raw[name].dropna()
        if s.empty:
            problems.append(f"{name} has no data")
            continue
        r = np.log(s).diff().dropna()
        flat = r.eq(0)
        run = int(flat.groupby((~flat).cumsum()).sum().max())
        missing = raw.loc[s.index[0]:, name].isna().mean()
        print(f"  {name:13s} from {s.index[0].date()}, missing {missing:.1%}, "
              f"longest unchanged run {run} days, biggest move {np.expm1(r).abs().max():.0%}")
        if missing > 0.05:
            problems.append(f"{name} is missing {missing:.0%} of days")
        if run >= 10:
            problems.append(f"{name} is stuck for {run} days in a row")
        if r.abs().max() > 0.35:
            problems.append(f"{name} has a one-day move of {np.expm1(r).abs().max():.0%}")
    if len(prices):
        gap = prices.index.to_series().diff().dt.days.max()
        print(f"  Used: {len(prices)} days, {prices.index[0].date()} to "
              f"{prices.index[-1].date()}, longest gap {gap:.0f} days")
        if gap > 14:
            problems.append(f"there is a {gap:.0f}-day gap")
    crashes = {}
    for crash, date in MARKETS[market]["crashes"].items():
        if (prices.index < date).sum() >= NEEDED:
            crashes[crash] = date
        else:
            print(f"  {crash}: not enough earlier data, so it is left out")
    if "COVID" not in crashes:
        problems.append("there isn't enough data before COVID")
    if problems:
        print(f"  {market} SKIPPED: " + "; ".join(problems))
        return None, None
    return prices, crashes


def verdict(grid, twins):
    """Apply the rule fixed at the top of this file."""
    g = grid[grid.crash == "COVID"]
    unusual = g.ordinary_as_high <= 0.05

    def share(prefix):
        return unusual[g.signal.str.startswith(prefix)].mean()

    a, b = share("topology") > 0.5, share("rescaled") > 0.5
    c = (twins[twins.crash == "COVID"].ordinary_as_high <= 0.05).all()
    print(f"  A. Topology unusual in {share('topology'):.0%} of versions: {'yes' if a else 'no'}")
    print(f"  B. After rescaling, {share('rescaled'):.0%}: {'yes' if b else 'no'}")
    print(f"  C. Twin rank unusual at both cloud sizes: {'yes' if c else 'no'}")
    print(f"  For comparison, volatility unusual in {share('volatility'):.0%}")
    if a and b and c:
        return "TOPOLOGY WARNS"
    return "warning, but it could be volatility or correlation" if a else "NO WARNING"


def plot(results, path, note):
    fig, axes = plt.subplots(3, len(results), figsize=(6.5 * len(results), 8), sharex="col",
                             squeeze=False, constrained_layout=True)
    panels = [("topology L1", "Topology signal (L1 norm)", "#d6246e"),
              ("rescaled L1", "Topology signal after rescaling", "#d6246e"),
              ("volatility", "Volatility, 50 days", "#555555")]
    for column, (market, (signals, crashes)) in zip(axes.T, results.items()):
        s = signals[50].loc["2016":]
        for ax, (key, title, colour) in zip(column, panels):
            ax.plot(s[key], color=colour, lw=1)
            ax.axvline(pd.Timestamp(crashes["COVID"]), color="black", lw=1, ls="--")
            ax.set_title(f"{market}: {title}{note}", loc="left", fontsize=11)
            ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="self-test on simulated prices")
    synthetic = parser.parse_args().synthetic
    tag = "_synthetic" if synthetic else ""
    results = {}
    for i, market in enumerate(MARKETS):
        if synthetic:
            raw = synthetic_prices(seed=10 + i, plant_loop=False)
            raw.index = pd.bdate_range(end="2021-06-30", periods=len(raw))
        else:
            raw = load(market)
        prices, crashes = check(raw, market)
        if prices is None:
            continue
        print("  Measuring, about 6 to 8 minutes...", flush=True)
        signals = measure_all(prices)
        trends, twins = [], []
        for size, s in signals.items():
            s.to_csv(f"results/covid_signals_{market}_{size}{tag}.csv")
            trends += trend_grid(s, size, crashes)
            twins += twin_rows(s, size, crashes)
        trends, twins = pd.DataFrame(trends), pd.DataFrame(twins)
        trends.to_csv(f"results/covid_trends_{market}{tag}.csv", index=False)
        twins.to_csv(f"results/covid_twins_{market}{tag}.csv", index=False)
        print(f"\n{market}, every version of the trend test:")
        print(summarise(trends).round(2).to_string())
        print(f"\n{market}, twin test:")
        print(twins.round(2).to_string(index=False))
        print(f"\n{market}, before COVID:")
        print(f"  => {verdict(trends, twins)}", flush=True)
        results[market] = (signals, crashes)
    if results:
        plot(results, f"images/covid{tag}.png", " (SIMULATED)" if synthetic else "")
        print(f"\nSaved images/covid{tag}.png and the tables")


if __name__ == "__main__":
    main()
