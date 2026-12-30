"""One small loop and one big loop: born and filled in at different distances.  python two_loops.py"""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from ripser import ripser

INK, SMALL, BIG = "#22313a", "#2a7fb8", "#d6246e"
rng = np.random.default_rng(2)
a = np.deg2rad(np.linspace(35, 325, 11))  # an open ring, closed by the small square
ring = 2 * np.column_stack([np.cos(a), np.sin(a)]) + rng.normal(0, 0.04, (len(a), 2))
square = np.array([[2.0, 0.42], [2.42, 0], [2.0, -0.42], [1.58, 0]])
p = np.vstack([ring, square])

loops = ripser(p, maxdim=1)["dgms"][1]
loops = loops[np.argsort(loops[:, 0] - loops[:, 1])][:2]
loops = loops[np.argsort(loops[:, 0])]
print("all loops", ripser(p, maxdim=1)["dgms"][1].round(3).tolist())
(b1, d1), (b2, d2) = loops
stages = [0, (b1 + d1) / 2, (b2 + min(d2, b2 + 0.5)) / 2, d2 * 1.02]
titles = ["No lines yet:\nno loops", "Small loop is born", "Small loop filled in,\nbig loop is born", "Big loop filled in:\nno loops"]
dist = np.linalg.norm(p[:, None] - p[None], axis=2)

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(12, 5.6), constrained_layout=True)
grid = fig.add_gridspec(2, 4, height_ratios=[2.2, 1])
for i, (e, title) in enumerate(zip(stages, titles)):
    ax = fig.add_subplot(grid[0, i])
    edges = [(j, k) for j, k in combinations(range(len(p)), 2) if dist[j, k] <= e]
    tris = [t for t in combinations(range(len(p)), 3) if all(dist[j, k] <= e for j, k in combinations(t, 2))]
    ax.add_collection(PolyCollection([p[list(t)] for t in tris], facecolors="#c9ced1", lw=0))
    ax.add_collection(LineCollection([p[list(t)] for t in edges], colors=INK, lw=1))
    ax.scatter(*p.T, s=30, color=INK, zorder=3)
    ax.set(xlim=(-2.5, 2.9), ylim=(-2.5, 2.5), aspect="equal", xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    ax.set_title(title)
    ax.text(0.5, -0.04, f"ε = {e:.2f}", transform=ax.transAxes, ha="center")
bars = fig.add_subplot(grid[1, :])
for y, (b, d), c, name in [(1, (b1, d1), SMALL, "small loop"), (0, (b2, d2), BIG, "big loop")]:
    bars.plot([b, d], [y, y], color=c, lw=12, solid_capstyle="butt")
    bars.text(d + 0.04, y, f"{name}: born {b:.2f}, filled in {d:.2f}", va="center")
for e in stages:
    bars.axvline(e, color=INK, lw=0.8, ls=":")
bars.set(ylim=(-0.7, 1.7), xlim=(-0.05, d2 * 1.4), yticks=[], xlabel="distance ε")
bars.spines["left"].set_visible(False)
fig.savefig("images/two_loops.png", dpi=130)
