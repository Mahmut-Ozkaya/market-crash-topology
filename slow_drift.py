"""What "slow drift" is, and why it decides the 2000 result.  python slow_drift.py

The signal in a 500-day window is split into its longest wave (one cycle in 500
days) and everything faster. Before the 2000 crash the two parts moved in
opposite directions, so the answer depends on whether the longest wave is kept.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from crash_topology import CRASHES, LEAD, ROLLING, l1_norm, load_prices, trends

GREY, BLUE, PINK = "#8a8a8a", "#1f6fa8", "#d6246e"


def main():
    returns = np.log(load_prices()).diff().dropna()
    x = returns.to_numpy()
    signal = pd.Series([l1_norm(x[e - 50:e]) for e in range(50, len(x) + 1)], returns.index[49:])
    end = signal.index.searchsorted(pd.Timestamp(CRASHES["Dot-com"]))

    windows = np.lib.stride_tricks.sliding_window_view(signal.to_numpy(), ROLLING)
    centred = windows - windows.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(centred, axis=1)[:, 1:63]) ** 2 / ROLLING / 62  # cycles of 8+ days
    index = signal.index[ROLLING - 1:]
    slow = pd.Series(power[:, 0], index)
    fast = pd.Series(power[:, 1:].sum(axis=1), index)
    last = end - ROLLING  # position of the last window before the crash
    for name, s in [("Slow drift", slow), ("Everything faster", fast), ("Both", slow + fast)]:
        print(f"{name}: trend before the 2000 crash {trends(s).iloc[last - LEAD + 1]:.2f}")

    fig, axes = plt.subplots(3, 1, figsize=(8, 9), constrained_layout=True)
    titles = ["A year before the crash: one long wave across the 500-day window",
              "The day before the crash: the long wave has gone, the fast swings have grown"]
    pair = [signal.iloc[end - LEAD - ROLLING + 1:end - LEAD + 1] * 1e6, signal.iloc[end - ROLLING:end] * 1e6]
    top = max(w.max() for w in pair) * 1.05
    for ax, w, title in zip(axes, pair, titles):
        c = np.fft.rfft(w.to_numpy() - w.mean())[1]
        wave = w.mean() + 2 / ROLLING * np.real(c * np.exp(2j * np.pi * np.arange(ROLLING) / ROLLING))
        ax.plot(w.index, w, color=GREY, lw=1.2, label="Loop signal")
        ax.plot(w.index, wave, color=BLUE, lw=2.6, ls="--", label="Slow drift (the longest wave)")
        ax.set(ylim=(-0.02 * top, top), ylabel="Loop signal (millionths)")
        ax.set_title(title, loc="left")
    axes[0].legend(loc="upper left", frameon=False)
    slow, fast = slow.iloc[last - LEAD + 1:last + 1] * 1e12, fast.iloc[last - LEAD + 1:last + 1] * 1e12
    axes[2].plot(slow, color=BLUE, lw=2.6, ls="--")
    axes[2].plot(fast, color=PINK, lw=2.2)
    axes[2].text(fast.index[150], 48, "Everything faster", color=PINK, ha="center")
    axes[2].text(slow.index[150], 5, "Slow drift", color=BLUE, ha="center")
    axes[2].set(ylim=(0, 95), ylabel="Power (rescaled)")
    axes[2].set_title("Fluctuation over the final year: the two parts go opposite ways", loc="left")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig("images/slow_drift.png", dpi=150)


if __name__ == "__main__":
    main()
