"""The shape of a market crash, step 2: the 2000 and 2008 crashes in four US indices.

Setup:      pip install numpy pandas scipy matplotlib ripser yfinance
Real data:  python crash_topology.py
Self-test:  python crash_topology.py --synthetic
            (a simulated market with a loop planted in 2007-08; no download)

Based on Gidea and Katz (2018), "Topological data analysis of financial time
series: Landscapes of crashes". Two tests are added: rescaling each window, and
comparing it with random clouds of the same volatility and correlation.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ripser import ripser
from scipy.stats import kendalltau

TICKERS = {"^GSPC": "S&P 500", "^DJI": "Dow Jones", "^IXIC": "NASDAQ", "^RUT": "Russell 2000"}
START, END = "1987-12-23", "2016-12-09"  # the paper's range (END is not included)
CRASHES = {"Dot-com": "2000-03-10", "Lehman": "2008-09-15"}

WINDOW = 50        # days in each point cloud
ROLLING = 500      # days of signal behind each rolling statistic
LEAD = 250         # trading days before a crash in which we look for a trend
SLOW = 50          # "low frequency" = cycles of at least this many days (my choice)
STEP = 5           # run the chance test on every 5th window
RANDOM_CLOUDS = 99

for folder in ("data", "results", "images"):
    Path(folder).mkdir(exist_ok=True)


# ---------- data ----------

def load_prices(path=Path("data/prices.csv")):
    """Daily closes. Downloaded once, then read from data/prices.csv."""
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import yfinance as yf
    raw = yf.download(list(TICKERS), start=START, end=END, auto_adjust=False, progress=False)
    prices = raw["Close"].rename(columns=TICKERS)[list(TICKERS.values())].dropna()
    if prices.empty:
        raise SystemExit("Nothing was downloaded. Check your connection, then try again.")
    prices.to_csv(path)
    return prices


def synthetic_prices(seed=0, plant_loop=True):
    """Four correlated markets with bursts of volatility and no special shape,
    except (if plant_loop) that days in 2007-08 are pushed onto a ring."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(START, END, inclusive="left")
    n = len(dates)
    log_vol = np.zeros(n)
    for t in range(1, n):
        log_vol[t] = 0.98 * log_vol[t - 1] + 0.12 * rng.normal()
    chol = np.linalg.cholesky(np.full((4, 4), 0.8) + 0.2 * np.eye(4))
    z = rng.normal(size=(n, 4))
    if plant_loop:
        days = (dates >= "2007-09-15") & (dates < "2008-09-15")
        log_vol[days] = 0  # steady volatility, so the ring isn't smeared out
        angle = rng.uniform(0, 2 * np.pi, days.sum())
        ring = np.column_stack([np.cos(angle), np.sin(angle)]) * np.sqrt(2)
        z[days] = np.column_stack([ring, 0.15 * z[days][:, 2:]])
    returns = 0.01 * np.exp(log_vol)[:, None] * (z @ chol.T)
    return pd.DataFrame(100 * np.exp(returns.cumsum(axis=0)), dates, list(TICKERS.values()))


# ---------- topology ----------

def l1_norm(points):
    """L1 norm of the H1 persistence landscape.

    The layers of the landscape are just the tents re-sorted at each point, so
    their total area is the total area of the tents. A tent for (birth, death)
    has area ((death - birth) / 2)^2, so no grid is needed.
    """
    d = ripser(points, maxdim=1)["dgms"][1]
    return float((((d[:, 1] - d[:, 0]) / 2) ** 2).sum())


def rescale(points):
    """Give every index unit variance within the window."""
    return (points - points.mean(axis=0)) / points.std(axis=0)


def whiten(points):
    """Remove the correlation as well: the window's covariance becomes the identity."""
    centred = points - points.mean(axis=0)
    return np.linalg.solve(np.linalg.cholesky(np.cov(centred.T)), centred.T).T


def random_twin(points, rng):
    """A random cloud with about the same volatility and correlation.

    Undo the correlation, keep each day's distance from the centre (so big days
    stay big), pick a random direction for it, then put the correlation back.
    """
    chol = np.linalg.cholesky(np.cov(points.T))
    white = whiten(points)
    direction = rng.normal(size=white.shape)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return (direction * np.linalg.norm(white, axis=1, keepdims=True)) @ chol.T


def chance_rank(points, rng):
    """Share of random twins with a smaller norm than this window, after whitening.
    Near 1 means loops that volatility and correlation don't explain."""
    real = l1_norm(whiten(points))
    twins = [l1_norm(whiten(random_twin(points, rng))) for _ in range(RANDOM_CLOUDS)]
    return float(np.mean(np.array(twins) < real))


def measure(returns, seed=0):
    """All daily signals. Each value uses only that day and the 49 before it."""
    rng = np.random.default_rng(seed)
    x = returns.to_numpy()
    rows = []
    for end in range(WINDOW, len(x) + 1):
        w = x[end - WINDOW:end]
        test = (end - WINDOW) % STEP == 0
        rows.append({
            "topology": l1_norm(w),
            "topology_rescaled": l1_norm(rescale(w)),
            "volatility": w.std(axis=0).mean(),
            "correlation": np.corrcoef(w.T)[np.triu_indices(x.shape[1], 1)].mean(),
            "chance_rank": chance_rank(w, rng) if test else np.nan,
            # The same test on a window known to be random. It averages a little
            # under 0.5, so this is the baseline to compare with, not 0.5.
            "control_rank": chance_rank(random_twin(w, rng), rng) if test else np.nan,
        })
        if len(rows) % 1000 == 0:
            print(f"  {len(rows)} of {len(x) - WINDOW + 1} windows")
    return pd.DataFrame(rows, index=returns.index[WINDOW - 1:])


# ---------- early-warning statistics ----------

def slow_power(series):
    """Average power of the slow cycles in the previous ROLLING days."""
    freq = np.fft.rfftfreq(ROLLING)
    slow = (freq > 0) & (freq <= 1 / SLOW)
    v = np.lib.stride_tricks.sliding_window_view(series.to_numpy(), ROLLING)
    power = np.abs(np.fft.rfft(v - v.mean(axis=1, keepdims=True), axis=1)) ** 2 / ROLLING
    return pd.Series(power[:, slow].mean(axis=1), series.index[ROLLING - 1:])


def trends(series):
    """Kendall's tau over the LEAD days ending each day: 1 = always rising."""
    v, t = series.to_numpy(), np.arange(LEAD)
    return pd.Series([kendalltau(t, v[i - LEAD:i])[0] for i in range(LEAD, len(v) + 1)],
                     series.index[LEAD - 1:])


def warning_table(signals):
    """Trend before each crash, and how often ordinary periods match it."""
    rows = []
    for name in ["topology", "topology_rescaled", "volatility"]:
        tau = trends(slow_power(signals[name]))
        near = np.zeros(len(tau), dtype=bool)
        for date in CRASHES.values():  # leave out stretches overlapping a run-up
            i = tau.index.searchsorted(pd.Timestamp(date))
            near[max(0, i - LEAD):i + LEAD] = True
        ordinary = tau[~near]
        for crash, date in CRASHES.items():
            before = tau[tau.index < date]
            if before.empty:
                continue
            rows.append({"signal": name, "crash": crash, "tau": before.iloc[-1],
                         "ordinary periods as high": (ordinary >= before.iloc[-1]).mean()})
    return pd.DataFrame(rows)


def rank_table(signals):
    """Average rank before each crash, and how often ordinary periods match it."""
    ranks = signals[["chance_rank", "control_rank"]].dropna()
    k = LEAD // STEP
    smooth = ranks["chance_rank"].rolling(k).mean().dropna()
    ordinary = np.ones(len(smooth), dtype=bool)
    for date in CRASHES.values():
        i = smooth.index.searchsorted(pd.Timestamp(date))
        ordinary[max(0, i - k):i + k] = False
    rows = [{"period": "All windows", "real": ranks["chance_rank"].mean(),
             "control": ranks["control_rank"].mean(), "ordinary periods as high": np.nan}]
    for crash, date in CRASHES.items():
        before = ranks[ranks.index < date].iloc[-k:]
        real = before["chance_rank"].mean()
        rows.append({"period": f"{LEAD} days before {crash}", "real": real,
                     "control": before["control_rank"].mean(),
                     "ordinary periods as high": (smooth[ordinary] >= real).mean()})
    return pd.DataFrame(rows)


# ---------- output ----------

def plot(prices, signals, path, note):
    fig, axes = plt.subplots(5, 1, figsize=(12, 13), sharex=True, constrained_layout=True)
    axes[0].semilogy(prices.iloc[:, 0], color="black", lw=1)
    axes[0].set_title(f"{prices.columns[0]}, log scale{note}", loc="left")
    panels = [("topology", "Topology signal (L1 norm)", "tab:pink"),
              ("volatility", "Volatility, 50 days", "tab:grey"),
              ("topology_rescaled", "Topology signal after rescaling", "tab:pink")]
    for ax, (col, title, colour) in zip(axes[1:4], panels):
        ax.plot(signals[col], color=colour, lw=1)
        ax.set_title(title, loc="left")
    rank = signals["chance_rank"].dropna()
    axes[4].plot(rank, ".", color="lightgrey", ms=3)
    axes[4].plot(rank.rolling(LEAD // STEP).mean(), color="tab:pink", lw=2)
    axes[4].axhline(signals["control_rank"].mean(), color="black", lw=1, ls="--")
    axes[4].set(ylim=(0, 1))
    axes[4].set_title("Rank among random twins (line: 250-day average, dashes: random control)", loc="left")
    for ax in axes:
        for date in CRASHES.values():
            ax.axvline(pd.Timestamp(date), color="tab:red", lw=1)
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="self-test on simulated prices")
    synthetic = parser.parse_args().synthetic
    prices = synthetic_prices() if synthetic else load_prices()
    tag = "synthetic" if synthetic else "real"
    print(f"{tag} data: {len(prices)} days, {prices.index[0].date()} to {prices.index[-1].date()}")

    returns = np.log(prices).diff().dropna()
    signals = measure(returns)
    signals.to_csv(f"results/signals_{tag}.csv")

    print("\nCorrelation of the topology signal with volatility (Spearman):")
    print(signals[["topology", "topology_rescaled"]]
          .corrwith(signals["volatility"], method="spearman").round(2).to_string())
    print("\nTrend in slow power before each crash:")
    print(warning_table(signals).round(2).to_string(index=False))
    print("\nAverage rank among random twins (compare real with control):")
    print(rank_table(signals).round(2).to_string(index=False))

    plot(prices, signals, f"images/crash_topology_{tag}.png", " (SIMULATED)" if synthetic else "")
    print(f"\nSaved results/signals_{tag}.csv and images/crash_topology_{tag}.png")


if __name__ == "__main__":
    main()
