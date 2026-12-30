# The shape of a market crash

**Using algebraic topology to ask whether stock market data changes shape before a crash.**

My background is in pure mathematics, and this project is my attempt to apply it. I take a tool from algebraic topology, homology, and use it on market data.

The idea comes from [Gidea and Katz (2018)](https://arxiv.org/abs/1703.04385), who argue that the shape of the data gives an early warning of a crash. I replicate their result for the 2000 and 2008 crashes, then test whether the warning is really about shape. I also try the method on COVID, the Australian market and flash crashes.

**What I found:** the 2000 and 2008 trends are real, but random data with about the same volatility and correlation often shows them too. So the signal seems to pick up turbulence, not a hidden shape that predicts crashes.

![Trends before each crash, compared with normal years and random histories](controls.png)

*Pink is the real market. Each light grey dot is a random history with about the same volatility and correlation. If the warning came from shape, pink would sit above nearly all of them.*

## Why topology?

Topology describes shape using very little. This method only needs the distances between data points, so I don't have to assume that returns follow a normal distribution or fit a model of the market. I still have to choose the indices, the window length and what to compare the result with.

### What H₁ measures

H₁ counts the holes that a loop can go around. A ring has one hole and a figure eight has two. A solid disc has none, because any loop drawn on it can be shrunk to a point.

So the rule is simple: **count the loops, but ignore any loop that is just the edge of something filled in.** What's left is the number of real holes. That number doesn't change if you stretch or bend the shape, which is what makes it topology.

<details>
<summary>The maths behind it</summary>

The first way to study loops is usually the fundamental group $\pi_1(X)$, which also records the order in which you walk around them. It holds more information, but it is hard to compute. For a path-connected space, homology is what remains when the order stops mattering:

$$H_1(X) \cong \pi_1(X)^{\mathrm{ab}}$$

For a figure eight, $\pi_1$ is the free group on two generators and $H_1 \cong \mathbb{Z}^2$. Homology can also be computed with linear algebra:

$$H_1 = \ker \partial_1 / \mathrm{im}\ \partial_2$$

The top is every closed loop, and the bottom is every loop that bounds something filled in. I use coefficients in $\mathbb{F}_2$, so $H_1$ is a vector space and its dimension is the number of independent holes.

</details>

## The method

### 1. Turn the market into points

Each trading day, I record how much four indices went up or down. That is one point in $\mathbb{R}^4$. A window of 50 days gives a cloud of 50 points.

### 2. Connect the points

A bare cloud has no loops, so I build a shape from it. Pick a distance $\varepsilon$ and join any two points that are at most $\varepsilon$ apart. Whenever three points are all joined, fill in the triangle, and so on for larger groups. The result is called the **Vietoris–Rips complex**.

<details>
<summary>The formal definition</summary>

```math
\mathrm{VR}_\varepsilon(X) = \lbrace \sigma \subseteq X \text{ finite, nonempty} : d(x, y) \le \varepsilon \text{ for all } x, y \in \sigma \rbrace
```

</details>

### 3. Let the distance grow

No single $\varepsilon$ is the right one, so I use all of them.

![A noisy ring as the distance grows: separate points, then a loop, then a filled shape](filtration.gif)

*At first every point is on its own. As ε grows, the points join and a loop is born. In the end, triangles cover the hole and the loop dies.*

Following each loop from birth to death like this is called **persistent homology**. Loops that live for a long time are strong features of the shape.

Real market data does the same thing. This is the 50 days before Lehman Brothers collapsed:

![Pieces and loops in a real 50-day window, compared with random twins](real_window.png)

*Fifty separate days merge into one piece, loops appear in between, and then everything fills in. The grey band is random data, and the real market mostly stays inside it. Having some shape at medium distances isn't enough to prove structure.*

### 4. Turn the loops into one number

Each loop, born at $b$ and dying at $d$, becomes a tent: a triangle on $[b, d]$ whose height is half its lifetime. Stack the tents and read off the layers. $\lambda_1$ is the highest tent at each point, $\lambda_2$ the second highest, and so on. These functions are the **persistence landscape**.

![Two loops become two tents, then two layers with a total area of 5](landscape.png)

The signal is the size of the landscape, measured with the usual $L^1$ norm. For a function, that is the area under it. Here I add up the areas of all the layers:

```math
\lVert \lambda \rVert_1 = \sum_k \int \lambda_k(t)\, dt = \sum_{\text{loops}} \left( \frac{d - b}{2} \right)^2
```

The last step works because sorting the tents into layers doesn't change their total area. Many long-lived loops give a big number.

### 5. Look for a trend

Moving the window forward a day at a time gives one number a day. Following Gidea and Katz, I measure how strongly this signal fluctuates over the past 500 days (its low-frequency power). I then check whether that rises over the 250 trading days before a crash. **Kendall's tau** measures the trend: 1 means always rising, 0 means no trend, and −1 means always falling.

The definition of low-frequency power comes from the [public code](https://github.com/tee-lab/indicators-financial-meltdowns) of [Guttal et al. (2016)](https://doi.org/10.1371/journal.pone.0144198), whose approach Gidea and Katz follow.

## Why a big signal can mislead

**Random clouds have loops.** Take four points placed roughly like the corners of a square. The sides join before the diagonals do, so for a while there is a hole in the middle. Four random points in $\mathbb{R}^4$ do this only about 5% of the time, but 50 points contain 230,300 groups of four. Other points fill in most of these holes, yet about 17 loops are left on average. It's like scattering coins on a table: nobody planned the gaps, but there are always some.

**Volatility and correlation change the size of the loops.**

![The same random cloud, stretched by volatility and squashed by correlation](loop_size.png)

- **Volatility** is how big the moves are. Doubling every move doubles every distance, so each loop is born and dies at twice the distance. The signal grows by $2^2 = 4$, although the shape is the same. Gidea and Katz point out this link with volatility themselves.
- **Correlation** is how closely the indices move together *on the same day*. It isn't a trend: the market can go nowhere for months while all four indices rise and fall together. If they moved in perfect step, every day would lie on one straight line, and points on a line can't surround a hole. High correlation squashes the cloud and shrinks the signal.

So a changing signal might only mean that the market has become more volatile, or that the indices have started moving differently.

## Is the market just noise?

I compared 50-day windows of four kinds:

- **Pure noise:** four made-up indices that move independently.
- **Matched noise:** random data given the volatility and correlation of a real, normal window.
- **Normal market:** real windows well away from any crash.
- **Crash market:** the 100 trading days from the start of each US crash.

![Typical clouds and loop signals for noise, normal markets and crashes](three_cases.png)

*Top: a typical window of each kind, showing two of the four indices. Bottom: every window, with a line at the median.*

| Median window | Pure noise | Matched noise | Normal market | Crash market |
|---|---|---|---|---|
| Loops | 17 | 8 | 8 | 7 |
| Loop signal | 0.110 | 0.013 | 0.013 | 0.097 |
| After removing volatility | 0.161 | 0.022 | 0.019 | 0.009 |

- **A normal market is not pure noise.** Its signal is about eight times smaller, because real indices move together and flatten the cloud.
- **But correlation explains the difference.** Give random data the same volatility and correlation, and it looks the same as the real market to this method.
- **A crash stands out because of volatility.** Its signal is about seven times a normal market's. Once volatility is removed, there is no clear difference. There are only six crash windows, so this is a small sample.

## The controls

**Normal times.** I ran the same test at the start of every year from 1996 to 2021, crash or not.

**Random histories.** For each crash, I made 200 fake versions of the same period:

1. Take a window of returns and remove its volatility and correlation.
2. Keep each day's distance from the centre, so big days stay big.
3. Point each day in a random direction in $\mathbb{R}^4$.
4. Put the volatility and correlation back, then run the whole test again.

These keep the size and timing of the market's moves but destroy any special arrangement of the points. If they give the same trend, the trend isn't about shape.

## Results

Trend before each crash, using 50-day clouds:

| Crash | Gidea and Katz | This project | Ordinary periods at least as high | Random histories at least as high |
|---|---|---|---|---|
| Dot-com, 2000 (US) | 0.89 | 0.88 | 9% | 59% |
| Lehman, 2008 (US) | 1.00 | 0.93 | 3% | 37% |
| COVID, 2020 (US) | – | 0.97 | 2% | 5% |
| COVID, 2020 (Australia) | – | −0.17 | 33% | 70% |

- **2000 and 2008:** I get close to the published trends, but random histories often do as well.
- **COVID:** the two markets disagree. The US shows a strong trend, which weakens to 0.78 with 100-day clouds. Australia had the same crash with no rising trend, so the signal isn't a reliable warning.
- **Normal times:** 5 of the 26 years began with a trend as strong as the one before the 2000 crash. Only 2020 came just before one of these crashes.
- **100-day clouds:** the 2000 trend disappears (−0.32) and the 2008 trend weakens (0.52).

### Why studies disagree about 2000

An independent replication by [Rozo (2026)](https://github.com/crozol/05-tda-finance) found **no** warning before 2000, with a trend of −0.32. My own first attempt failed too (−0.34). So I ran every combination of the steps that the original paper leaves open:

| 50-day clouds, 2000 crash | Trend, across four frequency ranges |
|---|---|
| Slow drift kept | −0.74 to −0.23 |
| Slow drift removed | +0.20 to +0.92 |

"Slow drift" is the part of the signal that moves over the whole 500-day window: a straight line or a single long wave. Keep it, and the warning vanishes. Remove either one, and it comes back. The frequency range barely matters.

The code I followed, from Guttal et al., removes both, which is why I match the paper (0.88 against 0.89). Keeping the drift, with the frequency range Rozo used, I get his −0.32 exactly. So the two studies don't contradict each other: they made different choices at one step. The 2008 trend is positive either way.

This also shows how fragile the 2000 result is. A warning that depends on one unstated choice shouldn't be relied on.

### Flash crashes

I also ran the method with minutes in place of days, on the 10 biggest 30-minute falls in Bitcoin during 2025. I fixed the events and the pass rule before looking at any results.

![Trends before flash crashes, at normal times and in random histories](flash.png)

The median trend was 0.06 before a flash crash and 0.09 at normal times, so there was no warning.

## Is it a predictor or a symptom?

The paper presents the signal as an early warning. My results suggest it is closer to a symptom of turbulence. It also can't tell a rise from a fall: flipping the sign of every return leaves all the distances unchanged, so a rally and a mirror-image crash give exactly the same signal.

## Related work

- [Rozo (2026)](https://github.com/crozol/05-tda-finance) also finds no evidence that topology adds an early warning beyond volatility and correlation, using different tests.
- [Akingbade (2026)](https://arxiv.org/abs/2602.00383) argues that the signal does carry extra information, for Bitcoin and the S&P 500. That study builds its clouds from one series at a time and uses different random comparisons, so our results aren't directly comparable.

I found both after finishing my main analysis.

## Going to higher dimensions

The method generalises in two ways:

- **More indices.** Only distances are used, so $\mathbb{R}^{10}$ works just like $\mathbb{R}^4$. But 50 points spread very thinly in ten dimensions, so it would need more data.
- **Higher homology.** $H_0$ counts separate pieces, $H_2$ counts hollow voids, and so on. These cost more to compute and are harder to interpret.

I kept to $H_1$ and four indices, to match the paper and because every extra test is another chance to find a pattern by luck.

## Data

| Market | Series | Period used | Source |
|---|---|---|---|
| US | S&P 500, Dow Jones, NASDAQ, Russell 2000 | Jan 1992 – Jun 2021, daily | Yahoo Finance |
| Australia | ASX 200 Financials, Materials, Health Care, Energy | Jul 2013 – Jun 2021, daily | Yahoo Finance |
| Crypto | Bitcoin, Ether, BNB, XRP | 2025, every minute | Binance public data |

All returns are log returns, $\ln(P_t / P_{t-1})$. The price files aren't included here.

## Limits

- These are case studies, not proof. Three market crashes and ten flash crashes are a small sample.
- Australia is a counterexample to "a crash always comes with a warning". It doesn't show that the signal never helps.
- The 2000 result depends on how slow drift in the signal is handled (see "Why studies disagree about 2000").
- I calculated the COVID trends above after an earlier version of the test, with a rule fixed in advance, had given no warning in either market.
- The Australian data is short, so its comparison with ordinary periods is weak.

## Run it

```
pip install -r requirements.txt
python crash_topology.py     # downloads US prices for 2000 and 2008
python covid.py              # downloads US and Australian prices to 2021
python paper_match.py        # the replication
python controls.py           # normal times and random histories
python controls_chart.py     # the first chart
python spectrum_choices.py   # why studies disagree about 2000
python flash.py              # flash crashes
python three_cases.py        # noise, normal markets and crashes
python figures.py            # the other pictures
```

`robustness.py` and `covid.py` contain the earlier versions of the test mentioned under Limits.

## Credits

The method is from M. Gidea and Y. Katz, ["Topological data analysis of financial time series: Landscapes of crashes"](https://arxiv.org/abs/1703.04385), *Physica A* (2018). The trend statistics follow V. Guttal et al., ["Lack of critical slowing down suggests that financial meltdowns are not critical transitions, yet rising variability could signal systemic risk"](https://doi.org/10.1371/journal.pone.0144198), *PLoS ONE* (2016).

The replication, the random-history and normal-times controls, and the COVID, Australian and flash-crash tests are this project's own work.
