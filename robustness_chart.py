"""Summarise robustness.py: one chart of every version, and how much of the
topology signal volatility and correlation predict.  python robustness_chart.py"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SPLIT = "2004-01-01"  # fit before this date, test after it

for size in (50, 100):
    s = pd.read_csv(f"robustness_signals_{size}.csv", index_col=0, parse_dates=True)
    y = np.log(s["topology L1"])
    parts = {"volatility only": [np.log(s["volatility"])],
             "volatility + correlation": [np.log(s["volatility"]), np.log(1 - s["correlation"])]}
    for name, columns in parts.items():
        X = np.column_stack([np.ones(len(s)), *columns])
        train = s.index < SPLIT
        beta = np.linalg.lstsq(X[train], y[train], rcond=None)[0]
        error = y[~train] - X[~train] @ beta
        r2 = 1 - (error ** 2).sum() / ((y[~train] - y[~train].mean()) ** 2).sum()
        print(f"{size}-day clouds, {name}: out-of-sample R2 = {r2:.2f}")

grid = pd.read_csv("robustness_trends.csv")
paper = {"Dot-com": 0.89, "Lehman": 1.00}
groups = [("Topology", "topology", "#d6246e"), ("Topology, rescaled", "rescaled", "#e98bb1"),
          ("Volatility", "volatility", "#555555")]
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, constrained_layout=True)
for ax, (crash, target) in zip(axes, paper.items()):
    for i, (_, key, colour) in enumerate(groups):
        g = grid[(grid.crash == crash) & grid.signal.str.startswith(key)]
        x = i + rng.uniform(-0.2, 0.2, len(g))
        rare = (g.ordinary_as_high <= 0.05).to_numpy()
        ax.scatter(x[~rare], g.tau[~rare], s=38, facecolors="none", edgecolors=colour)
        ax.scatter(x[rare], g.tau[rare], s=38, color=colour)
    ax.plot([-0.35, 0.35], [target] * 2, color="black", lw=2)
    ax.text(0.4, target, f"paper: {target:.2f}", va="center")
    ax.axhline(0, color="lightgrey", lw=1, zorder=0)
    ax.set_xticks(range(3), [g[0] for g in groups])
    ax.set(title=f"Before {crash}", ylim=(-1.08, 1.12), xlim=(-0.5, 2.5))
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Trend (Kendall's tau)")
fig.suptitle("Every version tested. Filled = as high in 5% or fewer of ordinary periods")
fig.savefig("robustness.png", dpi=150)
