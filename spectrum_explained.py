"""Spectral density, low frequencies and detrending, on a made-up signal.

python spectrum_explained.py
"""
import matplotlib.pyplot as plt
import numpy as np

GREY, BLUE, PINK = "#6f6f6f", "#1f6fa8", "#c2185b"
DAYS, SHOWN, CUTOFF = 500, 200, 8  # the window, the days drawn, and the cut-off used in the project

t = np.arange(DAYS)
WAVES = [(100, 1.0), (20, 0.6), (4, 0.35)]  # (days per cycle, height)
signal = sum(height * np.sin(2 * np.pi * t / days) for days, height in WAVES)

freq = np.fft.rfftfreq(DAYS)
transform = np.fft.rfft(signal)
power = np.abs(transform) ** 2 / DAYS
slow_part = np.fft.irfft(np.where(freq <= 1 / CUTOFF, transform, 0), DAYS)

climbing = signal + 0.02 * t
line = np.polyval(np.polyfit(t, climbing, 1), t)


def main():
    plt.rcParams.update({"font.size": 11, "axes.titlelocation": "left",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(t[:SHOWN], signal[:SHOWN], color=GREY, lw=1.4)
    ax.set_title("1. A signal made of three waves")

    ax = axes[0, 1]
    for days, _ in WAVES:
        height = power[round(DAYS / days)]
        ax.plot([days, days], [0, height], color=GREY, lw=7, solid_capstyle="butt")
        ax.text(days, height + 4, f"{days}-day wave", ha="center")
    ax.set_title("Its spectral density: how strong each wave is")

    ax = axes[1, 0]
    ax.plot(t[:SHOWN], signal[:SHOWN], color=GREY, lw=1, alpha=0.6, label="Whole signal")
    ax.plot(t[:SHOWN], slow_part[:SHOWN], color=BLUE, lw=2.4, label="Low frequencies only")
    ax.legend(loc="lower left", frameon=False)
    ax.set_title("2. Low frequencies: the slow waves")

    ax = axes[1, 1]
    ax.axvspan(CUTOFF, 200, color=BLUE, alpha=0.12, lw=0)
    for days, _ in WAVES:
        ax.plot([days, days], [0, power[round(DAYS / days)]], color=BLUE if days >= CUTOFF else GREY,
                lw=7, solid_capstyle="butt")
    ax.text(40, 122, "kept: 8 days or longer", color=BLUE, ha="center")
    ax.text(4, 24, "left out", color=GREY, ha="center")
    ax.set_title("The part of the spectral density we keep")

    ax = axes[2, 0]
    ax.plot(t, climbing, color=GREY, lw=1.2, label="Signal that also climbs")
    ax.plot(t, line, color=PINK, lw=2.4, ls="--", label="Straight line through it")
    ax.legend(loc="upper left", frameon=False)
    ax.set_title("3. Detrending: find the straight line")

    ax = axes[2, 1]
    ax.plot(t, climbing - line, color=GREY, lw=1.2)
    ax.axhline(0, color=PINK, lw=2, ls="--")
    ax.set_title("Then subtract it, so that only the swings are left")

    for ax in (axes[0, 1], axes[1, 1]):
        ax.set_xscale("log")
        ax.set_xticks([2, 4, 8, 20, 50, 100, 200], ["2", "4", "8", "20", "50", "100", "200"])
        ax.minorticks_off()
        ax.set(xlim=(2, 200), ylim=(0, 145), xlabel="Length of one cycle (days)", ylabel="Strength (power)")
    for ax in (axes[0, 0], axes[1, 0], axes[2, 0], axes[2, 1]):
        ax.set(xlabel="Day", ylabel="Signal")
    axes[1, 0].set_ylim(-3.2, 2.3)
    axes[2, 0].set_ylim(-2, 15)
    fig.savefig("images/spectrum_explained.png", dpi=150)
    return fig


if __name__ == "__main__":
    main()
