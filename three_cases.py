"""Pure noise, normal markets and crash markets side by side.  python three_cases.py"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ripser import ripser

from crash_topology import chance_rank, l1_norm, random_twin, rescale

SIZE = 50
CRASHES = ["2000-03-10", "2008-09-15", "2020-02-19"]
rng = np.random.default_rng(0)
prices = pd.read_csv("data/prices_US.csv", index_col=0, parse_dates=True)
r = 100 * np.log(prices).diff().dropna()
x = r.to_numpy()
starts = [r.index.searchsorted(pd.Timestamp(d)) for d in CRASHES]

# Crash: the 100 trading days from each crash date, as two separate windows.
crash = [x[s + k:s + k + SIZE] for s in starts for k in (0, SIZE)]
# Normal: separate windows at least 250 days from the start of any crash.
normal = [x[i:i + SIZE] for i in range(0, len(x) - SIZE + 1, SIZE)
          if all(i + SIZE <= s - 250 or i >= s + 250 for s in starts)]
# Noise: independent bell-curve moves, with the typical size of a normal window's moves.
sd = np.median([w.std(axis=0) for w in normal], axis=0)
noise = [rng.normal(size=(SIZE, 4)) * sd for _ in range(len(normal))]
# Matched noise: random twins with each normal window's own volatility and correlation.
matched = [random_twin(w, rng) for w in normal]

rows = []
for name, group in [("Pure noise", noise), ("Matched noise", matched), ("Normal market", normal), ("Crash market", crash)]:
    for w in group:
        rows.append({"case": name, "loops": len(ripser(w, maxdim=1)["dgms"][1]), "signal": l1_norm(w),
                     "rescaled": l1_norm(rescale(w)), "volatility": w.std(axis=0).mean(),
                     "correlation": np.corrcoef(w.T)[np.triu_indices(4, 1)].mean(),
                     "rank": chance_rank(w, rng)})
t = pd.DataFrame(rows)
t.to_csv("results/three_cases.csv", index=False)
order = ["Pure noise", "Matched noise", "Normal market", "Crash market"]
print(t.groupby("case").median().loc[order].round(3).to_string())
print(t.groupby("case")["rank"].mean().loc[order].round(3).to_string())
print(t.case.value_counts().to_string())
from scipy.stats import mannwhitneyu
for a, b in [("Pure noise", "Normal market"), ("Matched noise", "Normal market"), ("Normal market", "Crash market")]:
    print(a, "vs", b, {c: round(mannwhitneyu(t[t.case == a][c], t[t.case == b][c]).pvalue, 4) for c in ("loops", "signal", "rescaled", "rank")})
print(t[t.case == "Crash market"].round(3).to_string())

# ---------- picture ----------
INK, PINK, GREY = "#22313a", "#d6246e", "#9aa5ab"
colours = {"Pure noise": GREY, "Matched noise": "#6d7b83", "Normal market": INK, "Crash market": PINK}
groups = dict(zip(order, [noise, matched, normal, crash]))
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})
fig = plt.figure(figsize=(12, 7.6), constrained_layout=True)
grid = fig.add_gridspec(2, 4, height_ratios=[1, 1.15])
for i, name in enumerate(order):
    part = t[t.case == name].reset_index()
    middle = (part.signal - part.signal.median()).abs().idxmin()  # a typical window
    w = groups[name][middle]
    ax = fig.add_subplot(grid[0, i])
    ax.scatter(w[:, 0], w[:, 3], s=16, color=colours[name])
    ax.set(xlim=(-9, 9), ylim=(-9, 9), aspect="equal", xlabel="S&P 500, daily %",
           ylabel="Russell 2000, daily %" if i == 0 else "")
    ax.set_title(name, loc="left", fontweight="bold")
for j, (column, title) in enumerate([("signal", "Loop signal (log scale)"),
                                     ("rescaled", "After removing volatility (log scale)")]):
    ax = fig.add_subplot(grid[1, 2 * j:2 * j + 2])
    for i, name in enumerate(order):
        v = t[t.case == name][column]
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=22, color=colours[name], alpha=0.65)
        ax.plot([i - 0.32, i + 0.32], [v.median()] * 2, color="black", lw=2)
    ax.set_yscale("log")
    ax.set_xticks(range(4), [n.replace(" ", "\n") for n in order])
    ax.set_title(title, loc="left")
fig.savefig("images/three_cases.png", dpi=140)
