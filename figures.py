"""Pictures for the README.  python figures.py   (needs data/prices_US.csv)"""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection, PolyCollection
from ripser import ripser

from crash_topology import l1_norm, random_twin

INK, PINK, GREY = "#22313a", "#d6246e", "#9aa5ab"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})


def draw_complex(ax, p, eps):
    """The Vietoris-Rips complex of a flat cloud at distance eps."""
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    edges = [(i, j) for i, j in combinations(range(len(p)), 2) if d[i, j] <= eps]
    linked = d <= eps
    triangles = [(i, j, k) for i, j in edges for k in range(j + 1, len(p))
                 if linked[i, k] and linked[j, k]]
    ax.add_collection(PolyCollection([p[list(t)] for t in triangles], facecolors=PINK, alpha=0.10, lw=0))
    ax.add_collection(LineCollection([p[list(e)] for e in edges], colors=INK, lw=0.8, alpha=0.55))
    ax.scatter(*p.T, s=26, color=INK, zorder=3)
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])


def betti(points, grid):
    """Number of pieces (H0) and loops (H1) at each distance."""
    h0, h1 = ripser(points, maxdim=1)["dgms"]
    alive = lambda d: ((d[:, [0]] <= grid) & (grid < d[:, [1]])).sum(axis=0)
    return alive(h0), alive(h1)


def filtration_gif():
    rng = np.random.default_rng(3)
    angle = (np.arange(26) + rng.uniform(-0.35, 0.35, 26)) * 2 * np.pi / 26
    p = np.column_stack([np.cos(angle), np.sin(angle)]) * (1 + rng.normal(0, 0.09, 26))[:, None]
    loops = ripser(p, maxdim=1)["dgms"][1]
    loops = loops[np.argsort(loops[:, 0] - loops[:, 1])]
    born, dies = loops[0]
    steps = np.concatenate([np.linspace(0, 1.05 * dies, 56), [1.05 * dies] * 10])
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 4.3), gridspec_kw={"width_ratios": [1, 1.05]})
    fig.subplots_adjust(left=0.03, right=0.97, top=0.86, bottom=0.14, wspace=0.12)

    def frame(eps):
        left.clear(), right.clear()
        draw_complex(left, p, eps)
        left.set(xlim=(-1.35, 1.35), ylim=(-1.35, 1.35))
        left.spines[:].set_visible(False)
        pieces, count = betti(p, np.array([eps]))
        left.set_title(f"ε = {eps:.2f}   pieces: {pieces[0]}   loops: {count[0]}", loc="left")
        for i, (b, d) in enumerate(loops):
            right.plot([b, d], [i, i], color="#e6e9ea", lw=9, solid_capstyle="butt")
            if eps > b:
                right.plot([b, min(d, eps)], [i, i], color=PINK, lw=9, solid_capstyle="butt")
        right.axvline(eps, color=INK, lw=1)
        right.set(xlim=(0, 1.1 * dies), ylim=(max(len(loops), 3) - 0.4, -0.6), yticks=[], xlabel="distance ε")
        right.spines["left"].set_visible(False)
        right.set_title("Each bar is one loop, from birth to death", loc="left")

    FuncAnimation(fig, frame, frames=steps).save("images/filtration.gif", PillowWriter(fps=9), dpi=80)
    plt.close(fig)
    print(f"gif: {len(loops)} loop(s), main one born {born:.2f}, dies {dies:.2f}")


def real_window():
    """Pieces and loops in the last 50 days before Lehman, against random twins."""
    prices = pd.read_csv("data/prices_US.csv", index_col=0, parse_dates=True)
    r = np.log(prices).diff().dropna()
    w = 100 * r[r.index < "2008-09-15"].iloc[-50:].to_numpy()  # in per cent
    rng, grid = np.random.default_rng(0), np.linspace(0, 3, 400)
    pieces, loops = betti(w, grid)
    twins = [betti(random_twin(w, rng), grid) for _ in range(200)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), constrained_layout=True)
    for ax, real, i, title in [(axes[0], pieces, 0, "Separate pieces"), (axes[1], loops, 1, "Loops")]:
        t = np.array([x[i] for x in twins])
        ax.fill_between(grid, *np.percentile(t, [5, 95], axis=0), color=GREY, alpha=0.4, lw=0,
                        label="random twins (middle 90%)")
        ax.step(grid, real, where="post", color=PINK, lw=2, label="real market")
        ax.set_title(title, loc="left")
        ax.set(xlabel="distance ε (percentage points)", ylim=(0, None), xlim=(0, 3))
    axes[1].set_yticks(range(6)), axes[1].set_ylim(0, 5.6)
    axes[1].legend(frameon=False, loc="upper right")
    fig.savefig("images/real_window.png", dpi=150)
    inside = np.mean([(l >= a) & (l <= b) for l, a, b in zip(loops, *np.percentile([x[1] for x in twins], [5, 95], axis=0))])
    print("real window peak loops", loops.max(), "one piece at", grid[pieces == 1][0].round(2),
          "last loop gone at", grid[np.nonzero(loops)[0].max() + 1].round(2), "inside band", inside.round(2))


def landscape_figure():
    loops = np.array([[0, 4], [1, 3]])
    t = np.linspace(-0.3, 4.3, 921)
    tents = np.maximum(0, np.minimum(t - loops[:, [0]], loops[:, [1]] - t))
    layers = np.sort(tents, axis=0)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for i, (b, d) in enumerate(loops):
        axes[0].plot([b, d], [i, i], color=[PINK, INK][i], lw=11, solid_capstyle="butt")
        axes[0].text(2, i - 0.24, f"born {b}, dies {d}", ha="center")
        axes[1].plot(t, tents[i], color=[PINK, INK][i], lw=2)
        axes[2].fill_between(t, layers[i], color=[PINK, INK][i], alpha=[0.3, 0.45][i], lw=0)
        axes[2].plot(t, layers[i], color=[PINK, INK][i], lw=2)
    axes[0].set(ylim=(1.6, -0.6), yticks=[])
    axes[0].spines["left"].set_visible(False)
    axes[1].annotate("height = half the lifetime", (2, 2), (2, 2.3), ha="center")
    axes[2].annotate("area 4", (2, 1.35), ha="center"), axes[2].annotate("area 1", (2, 0.35), ha="center", color="white")
    for ax, title in zip(axes, ["1. Two loops", "2. A tent for each", "3. Layers λ₁ and λ₂: L¹ norm = 4 + 1 = 5"]):
        ax.set_title(title, loc="left")
        ax.set(xlim=(-0.3, 4.3), xlabel="ε")
    for ax in axes[1:]:
        ax.set_ylim(0, 2.6)
    fig.savefig("images/landscape.png", dpi=150)


def loop_size_figure():
    rng = np.random.default_rng(11)
    z = rng.normal(size=(40, 2))
    rho = 0.95
    clouds = [("Random cloud", z), ("Volatility doubled", 2 * z),
              ("Correlation 0.95", z @ np.linalg.cholesky([[1, rho], [rho, 1]]).T)]
    base = l1_norm(z)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), constrained_layout=True)
    for ax, (name, p) in zip(axes, clouds):
        draw_complex(ax, p, 0.72 * (2 if "doubled" in name else 1))
        ax.set(xlim=(-5.2, 5.2), ylim=(-5.2, 5.2))
        ax.set_title(f"{name}: signal {l1_norm(p) / base:.2f}×", loc="left", pad=10)
        ax.spines[:].set_visible(False)
        print(name, "loops", len(ripser(p, maxdim=1)["dgms"][1]), "ratio", round(l1_norm(p) / base, 3))
    fig.savefig("images/loop_size.png", dpi=150)


def four_points():
    """How often do 4 random points make a loop?"""
    rng = np.random.default_rng(0)
    for d in (2, 4):
        clouds = rng.normal(size=(20000, 4, d))
        distances = np.linalg.norm(clouds[:, :, None] - clouds[:, None], axis=3)
        hits = np.mean([len(ripser(m, maxdim=1, distance_matrix=True)["dgms"][1]) > 0 for m in distances])
        print(f"4 random points in R^{d} form a loop {hits:.1%} of the time")
    print("50 random points in R^4: average loops",
          np.mean([len(ripser(rng.normal(size=(50, 4)), maxdim=1)["dgms"][1]) for _ in range(500)]))


if __name__ == "__main__":
    filtration_gif()
    real_window()
    landscape_figure()
    loop_size_figure()
    four_points()
