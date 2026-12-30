"""Toy example: does persistent homology see a loop, and is the signal just scale?

Setup:  pip install numpy matplotlib ripser
Run:    python toy_persistence.py
"""
import matplotlib.pyplot as plt
import numpy as np
from ripser import ripser

N = 100  # points per cloud, the same as a 100-day window


def noisy_circle(rng, n=N, noise=0.1):
    """n points on the unit circle, plus Gaussian noise."""
    theta = rng.uniform(0, 2 * np.pi, n)
    circle = np.column_stack([np.cos(theta), np.sin(theta)])
    return circle + rng.normal(0, noise, (n, 2))


def blob(rng, n=N):
    """Gaussian blob with the circle's variance (1/2 per axis), but no loop."""
    return rng.normal(0, np.sqrt(0.5), (n, 2))


def h1(points):
    """(birth, death) of every H1 class in the Vietoris-Rips filtration."""
    return ripser(points, maxdim=1)["dgms"][1]


def lifetimes(dgm):
    """Persistence (death - birth) of each class, longest first."""
    return np.sort(dgm[:, 1] - dgm[:, 0])[::-1]


def landscape(dgm, grid):
    """Row k is lambda_{k+1}: the (k+1)-th largest tent at each grid point."""
    if len(dgm) == 0:
        return np.zeros((1, len(grid)))
    births, deaths = dgm[:, [0]], dgm[:, [1]]
    tents = np.maximum(0, np.minimum(grid - births, deaths - grid))
    return np.sort(tents, axis=0)[::-1]


def landscape_norm(dgm, p, steps=4000):
    """L^p norm of the whole landscape: (sum_k integral lambda_k^p)^(1/p)."""
    if len(dgm) == 0:
        return 0.0
    grid = np.linspace(0, dgm.max(), steps)
    lam = landscape(dgm, grid)
    return float(((lam**p).sum() * (grid[1] - grid[0])) ** (1 / p))


def standardise(points):
    """Centre the cloud and rescale each axis to unit variance."""
    return (points - points.mean(axis=0)) / points.std(axis=0)


def main():
    rng = np.random.default_rng(0)
    clouds = {"Noisy circle": noisy_circle(rng), "Gaussian blob": blob(rng)}

    print("1. Does H1 see the loop?")
    for name, pts in clouds.items():
        d = h1(pts)
        print(f"  {name:14s} classes={len(d):2d}  "
              f"longest lifetimes={np.round(lifetimes(d)[:3], 3)}  "
              f"L1={landscape_norm(d, 1):.4f}  L2={landscape_norm(d, 2):.4f}")

    print("\n2. Is that luck? Longest lifetime over 200 random clouds")
    for name, make in [("Noisy circle", noisy_circle), ("Gaussian blob", blob)]:
        longest = [lifetimes(h1(make(rng)))[0] for _ in range(200)]
        lo, mid, hi = np.percentile(longest, [5, 50, 95])
        print(f"  {name:14s} median={mid:.3f}  5th-95th percentile={lo:.3f}-{hi:.3f}")

    print("\n3. Same blob, scaled by c (volatility up, shape unchanged)")
    pts = clouds["Gaussian blob"]
    base1, base2 = (landscape_norm(h1(pts), p) for p in (1, 2))
    std1 = landscape_norm(h1(standardise(pts)), 1)
    for c in (1, 2, 3):
        d = h1(c * pts)
        s = landscape_norm(h1(standardise(c * pts)), 1)
        print(f"  c={c}  L1 ratio={landscape_norm(d, 1) / base1:.3f} (c^2={c**2})  "
              f"L2 ratio={landscape_norm(d, 2) / base2:.3f} (c^1.5={c**1.5:.3f})  "
              f"standardised L1 ratio={s / std1:.3f}")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), constrained_layout=True)
    diagrams = {name: h1(pts) for name, pts in clouds.items()}
    top = 1.05 * max(d.max() for d in diagrams.values())
    peak = 1.1 * max(lifetimes(d)[0] / 2 for d in diagrams.values())
    grid = np.linspace(0, top, 1000)
    for row, (name, pts) in zip(axes, clouds.items()):
        d = diagrams[name]
        row[0].scatter(*pts.T, s=14)
        row[0].set(title=f"{name}: points", aspect="equal",
                   xlim=(-2.3, 2.3), ylim=(-2.3, 2.3))
        row[1].plot([0, top], [0, top], color="grey", lw=1)
        row[1].scatter(d[:, 0], d[:, 1], s=22, color="tab:orange")
        row[1].set(title="H1 persistence diagram", xlabel="birth", ylabel="death",
                   aspect="equal", xlim=(0, top), ylim=(0, top))
        for k, lam in enumerate(landscape(d, grid)[:3], start=1):
            row[2].plot(grid, lam, label=f"$\\lambda_{k}$")
        row[2].set(title="Persistence landscape", xlabel="filtration value",
                   xlim=(0, top), ylim=(0, peak))
        row[2].legend()
    fig.savefig("images/toy_persistence.png", dpi=150)
    print("\nSaved images/toy_persistence.png")


if __name__ == "__main__":
    main()
