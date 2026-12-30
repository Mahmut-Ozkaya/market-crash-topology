"""The paper's trend test beside its two controls.  python controls_chart.py"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

real, fake, years = (pd.read_csv(f"results/controls_{n}.csv") for n in ("crashes", "random", "yearly"))
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(11, 5.4), constrained_layout=True)
y = years[(years.market == "US") & (years.cloud == 50)].tau
ax.scatter(rng.uniform(-0.2, 0.2, len(y)), y, s=34, color="#555555")
labels = ["US, start of\nevery year\n1996–2021"]
paper = {"Dot-com": 0.89, "Lehman": 1.00}
for i, r in enumerate(real[real.cloud == 50].itertuples(), start=1):
    f = fake[(fake.market == r.market) & (fake.cloud == 50) & (fake.crash == r.crash)].tau
    ax.scatter(i + rng.uniform(-0.2, 0.2, len(f)), f, s=14, color="#c4c4c4",
               label="200 random histories" if i == 1 else None)
    ax.plot([i - 0.3, i + 0.3], [r.topology] * 2, color="#d6246e", lw=4,
            label="Real data" if i == 1 else None)
    if r.market == "US" and r.crash in paper:
        ax.scatter(i + 0.38, paper[r.crash], marker="<", s=60, color="black", clip_on=False,
                   label="Paper" if i == 1 else None)
    labels.append({"Dot-com": "Dot-com 2000", "Lehman": "Lehman 2008", "COVID": "COVID 2020"}[r.crash]
                  + f"\n{r.market}")
ax.set_xticks(range(len(labels)), labels)
ax.set(ylim=(-1.08, 1.08), ylabel="Trend (Kendall's tau)")
ax.set_title("The 2000 and 2008 trends replicate, but random histories show them too", loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=3, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig("images/controls.png", dpi=150)
