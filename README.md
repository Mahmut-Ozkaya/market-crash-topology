# The shape of a market crash

**Using algebraic topology to ask whether stock market data changes shape before a crash.**

My background is in pure mathematics, and this project is me trying to apply it to something real. The tool I use is homology, which comes from algebraic topology, and the data is the stock market.

The main idea is that by looking at the shape of the data, we can make statistical inferences while assuming very little about the market. The idea comes from [Gidea and Katz (2018)](https://arxiv.org/abs/1703.04385), who argue that this shape gives an early warning of a crash. I first replicate their results for the 2000 and 2008 crashes, and then I test if the warning is really about shape. I also look at COVID, flash crashes, and the markets in Australia, China, Asia and Europe.

**What I found:** the trends before 2000 and 2008 are there, but if we make random data with about the same volatility and correlation, it often shows the same trends. So the signal seems to be picking up turbulence in the market, rather than a hidden shape that predicts crashes.

![Trends before each crash, compared with normal years and random histories](images/controls.png)

*Pink is the real market, and each light grey dot is a random history with about the same volatility and correlation. If the warning really came from shape, then pink would be above nearly all of the grey dots.*

## Why topology?

Topology lets us describe a shape using very little information. All this method needs is the distances between the data points, so we don't have to assume that returns follow a normal distribution or fit a model of the market. We do still have to choose which indices to use, how long the window is, and what we compare the result with.

### What H₁ measures

H₁ counts the holes that a loop can go around. For example, a ring has one hole and a figure eight has two. A solid disc has none, since any loop we draw on it can be shrunk down to a point.

So what we are doing is **counting the loops, but ignoring any loop that is just the edge of something filled in**, and what we have left is the number of real holes. If we stretch or bend the shape this number doesn't change, and this is what makes it topology.

<details>
<summary>The maths behind it</summary>

The first way we usually learn to study loops is the fundamental group $\pi_1(X)$, which also keeps track of the order in which we go around them. This holds more information, but it is hard to compute. If the space is path-connected, then homology is what we get when we stop caring about the order:

$$H_1(X) \cong \pi_1(X)^{\mathrm{ab}}$$

For example, for a figure eight $\pi_1$ is the free group on two generators, and $H_1 \cong \mathbb{Z}^2$. We can also compute homology using linear algebra:

$$H_1 = \ker \partial_1 / \mathrm{im}\ \partial_2$$

The top is all of the closed loops, and the bottom is all of the loops that are the boundary of something filled in. I use coefficients in $\mathbb{F}_2$, so $H_1$ is a vector space and its dimension is the number of independent holes.

</details>

## The method

### 1. Turn the market into points

For each trading day, we take four indices and record how much each one went up or down. This gives us one point in $\mathbb{R}^4$, so a window of 50 days gives us a cloud of 50 points.

### 2. Connect the points

A cloud of points doesn't have any loops by itself, so we have to build a shape from it. To do this we pick a distance $\varepsilon$ and join any two points that are at most $\varepsilon$ apart. If three points are all joined to each other then we fill in the triangle, and we do the same for larger groups. What we get is called the **Vietoris–Rips complex**.

<details>
<summary>The formal definition</summary>

```math
\mathrm{VR}_\varepsilon(X) = \lbrace \sigma \subseteq X \text{ finite, nonempty} : d(x, y) \le \varepsilon \text{ for all } x, y \in \sigma \rbrace
```

</details>

### 3. Let the distance grow

There isn't one correct choice of $\varepsilon$, so we slide it from small to large and look at all of them.

![A noisy ring as the distance grows: separate points, then a loop, then a filled shape](images/filtration.gif)

*At the start every point is on its own. As we slide ε up, the points join together and a loop is born. Eventually everything is close enough to be joined, so the triangles fill in the hole and the loop dies.*

Following each loop from when it is born to when it dies is called **persistent homology**. If a loop lasts for a long time, then it is a strong feature of the shape.

Different loops can also appear at different distances. In this example, a small loop is born and gets filled in before the big loop appears:

![A small loop is born and filled in, then a big loop is born and filled in](images/two_loops.png)

*Since the small gaps close first and the big gaps close later, how long a loop lasts tells us how big its hole is compared with the spacing between the points.*

The same thing happens with real market data. These are the 50 days before Lehman Brothers collapsed:

![Pieces and loops in a real 50-day window, compared with random twins](images/real_window.png)

*We start with 50 separate days, which join into one piece. Loops appear in between, and then everything gets filled in. The grey band is random data, and since the real market mostly stays inside it, having some shape at the middle distances isn't enough to say that there is real structure.*

### 4. Turn the loops into one number

If a loop is born at $b$ and dies at $d$, we draw it as a tent, which is a triangle on $[b, d]$ whose height is half of the loop's lifetime. We then draw all of the tents together and read off the layers, where $\lambda_1$ is the highest tent at each point, $\lambda_2$ is the second highest, and so on. These functions together are called the **persistence landscape**.

![Two loops become two tents, then two layers with a total area of 5](images/landscape.png)

To get one number from this we use the $L^1$ norm, which for these functions is just the area under them. So we add up the area under every layer:

```math
\lVert \lambda \rVert_1 = \sum_k \int \lambda_k(t)\, dt = \sum_{\text{loops}} \left( \frac{d - b}{2} \right)^2
```

This last step works because sorting the tents into layers doesn't change the total area.

In the picture, one loop lasts 4 and the other lasts 2, so the signal is $(4/2)^2 + (2/2)^2 = 4 + 1 = 5$. This is essentially a weighted sum of the lifetimes, where the longer a loop lasts, the more weight it gets. If a loop lasts twice as long then it counts four times as much, so the signal mostly comes from the long loops.

### 5. Look for a trend

As we move the window forward one day at a time, we get one number for each day, and this is our daily signal. What we want to know is if this signal starts to fluctuate more before a crash. Following Gidea and Katz, we take the last 500 days of the signal and measure its **low-frequency power**. There are three ideas we need for this, and here they are on a made-up signal:

![Spectral density, low frequencies and detrending, shown on a made-up signal](images/spectrum_explained.png)

- **Spectral density:** we can think of the signal as a sound made of different pitches, from slow waves to fast wiggles. The spectral density tells us how strong each one is.
- **Low frequencies:** these are the slow waves. Here we keep the cycles that take about 8 days or longer, and we leave out the faster ones.
- **Detrending:** if the signal is climbing overall, we first subtract the straight line through it, so that we are measuring the swings and not the climb.

We then check if this power goes up over the 250 trading days before a crash. To measure this we use **Kendall's tau**, where 1 means it is always rising, 0 means there is no trend, and −1 means it is always falling.

The exact definition of low-frequency power that I use comes from the [public code](https://github.com/tee-lab/indicators-financial-meltdowns) of [Guttal et al. (2016)](https://doi.org/10.1371/journal.pone.0144198), since Gidea and Katz follow their approach.

## Why a big signal can mislead

**Random clouds also have loops.** This wasn't obvious to me at first, so here is one way to see it. If we take four points that are roughly at the corners of a square, the sides will join before the diagonals do, so for a while there is a hole in the middle. With four random points in $\mathbb{R}^4$ this only happens about 5% of the time, but with 50 points there are 230,300 ways to choose four of them. Most of these holes get filled in by the other points, but on average we still have about 17 loops left. It is similar to dropping coins on a table, where nobody planned the gaps but there will always be some.

**Volatility and correlation also change the size of the loops.**

![The same random cloud, stretched by volatility and squashed by correlation](images/loop_size.png)

- **Volatility** is how big the moves are. If we double every move, then every distance doubles, so each loop is born at twice the distance and dies at twice the distance. Each tent is then twice as wide and twice as tall, which makes the signal $2^2 = 4$ times bigger even though the shape is the same. Gidea and Katz also point out this link with volatility.
- **Correlation** is how closely the indices move together *on the same day*. This is different from a trend, since the market can go nowhere for months while all four indices still rise and fall together. If they moved together perfectly, then every day would be on one straight line, and points on a line can't go around a hole. So when correlation is high, the cloud gets squashed and the signal gets smaller.

This means that if the signal changes, it could just be because the market became more volatile, or because the indices started moving together differently.

## Is the market just noise?

To check this I compared four kinds of 50-day windows:

- **Pure noise:** four made-up indices that move independently of each other.
- **Matched noise:** random data that has the same volatility and correlation as a real, normal window.
- **Normal market:** real windows that are far away from any crash.
- **Crash market:** the 100 trading days from the start of each US crash.

![Typical clouds and loop signals for noise, normal markets and crashes](images/three_cases.png)

*The top row is a typical window of each kind, showing two of the four indices. The bottom row is every window, with a line at the median.*

| Median window | Pure noise | Matched noise | Normal market | Crash market |
|---|---|---|---|---|
| Loops | 17 | 8 | 8 | 7 |
| Loop signal | 0.110 | 0.013 | 0.013 | 0.097 |
| After removing volatility | 0.161 | 0.022 | 0.019 | 0.009 |

- **A normal market is not the same as pure noise.** Its signal is about eight times smaller, since real indices move together and this flattens the cloud.
- **However, correlation explains the difference.** If we give random data the same volatility and correlation as the market, then this method can't really tell the two apart.
- **A crash stands out because of its volatility.** Its signal is about seven times bigger than a normal market's, but once we remove volatility there isn't a clear difference. There are only six crash windows though, so this is a small sample.

## The controls

**Normal times.** I ran the same test at the start of every year from 1996 to 2021, whether or not there was a crash. This tells us how often we would get a strong trend anyway.

**Random histories.** For each crash, I made 200 fake versions of the same period:

1. We take a window of returns and remove its volatility and correlation.
2. We keep how far each day is from the centre, so that the big days are still big.
3. We point each day in a random direction in $\mathbb{R}^4$.
4. We put the volatility and correlation back, and then run the whole test again.

This keeps the size and timing of the market's moves, but it destroys any special arrangement of the points. So if the random histories give the same trend, then we don't need shape to explain it.

## Results

These are the trends before each crash, using 50-day clouds:

| Crash | Gidea and Katz | This project | Ordinary periods at least as high | Random histories at least as high |
|---|---|---|---|---|
| Dot-com, 2000 (US) | 0.89 | 0.88 | 9% | 59% |
| Lehman, 2008 (US) | 1.00 | 0.93 | 3% | 37% |
| COVID, 2020 (US) | – | 0.97 | 2% | 5% |
| COVID, 2020 (Australia) | – | −0.17 | 33% | 70% |

- **2000 and 2008:** my trends are close to the published ones, but the random histories often do just as well.
- **COVID:** the two markets don't agree. Australia went through the crash without a rising trend, so we can't rely on the signal as a warning. The US result is different, and it leans against my conclusion, since only 5% of the random histories had a trend as strong as the real one. So for this crash, volatility and correlation don't explain the trend as easily. I still don't think it is enough by itself, because if we test many crashes then about 1 in 20 will get this far by luck, and this trend gets weaker (0.78) if we use 100-day clouds, where 27% of the random histories are at least as strong.
- **Normal times:** 5 of the 26 years started with a trend as strong as the one before the 2000 crash, and out of these only 2020 was just before one of the crashes in the table.
- **100-day clouds:** if we use these instead, the 2000 trend disappears (−0.32) and the 2008 trend gets weaker (0.52).

### Why studies disagree about 2000

[Rozo (2026)](https://github.com/crozol/05-tda-finance) also tried to replicate the paper and found **no** warning before 2000, with a trend of −0.32. My own first attempt gave something similar (−0.34). To find out why, I ran every combination of the steps that I couldn't find described in the original paper:

| 50-day clouds, 2000 crash | Trend, across four frequency ranges |
|---|---|
| Slow drift kept | −0.74 to −0.23 |
| Slow drift removed | +0.20 to +0.92 |

By "slow drift" I mean the part of the signal that moves across the whole 500-day window, which is either a straight line or one long wave. If we keep it, the warning disappears. If we remove either one, the warning comes back. Which range of frequencies we use makes very little difference.

![The slow drift fades before the 2000 crash while the faster swings grow](images/slow_drift.png)

*Here we split the signal's fluctuation into its longest wave and everything faster. In the year before the 2000 crash the long wave was fading (trend −0.73) while the faster swings were growing (0.76), so what we see depends on whether we keep the long wave.*

The code I followed from Guttal et al. removes both of these, which is why I get close to the paper (0.88 compared with 0.89). If I keep the drift and use the same frequency range as Rozo, I get exactly his −0.32. So the two studies don't really contradict each other, since they just made a different choice at one step. For 2008 the trend is positive either way.

This also shows how fragile the 2000 result is, since the answer changes with one choice that is easy to miss.

### More crashes and more countries

If we only look at famous crashes that we picked ourselves, the method can look better than it is. So I also used a rule to pick them, which takes the biggest 30-day falls in each market. The falls have to be at least 15% and at least 250 trading days apart, with at most five for each market. I fixed the rule and what would count as a warning before running it, although I already knew the US results for 2008 and 2020.

![Trends before the biggest falls in the US, China, Asia and Europe, compared with normal times](images/more_crashes.png)

| Market | Falls | Median trend before a fall | Median trend at normal times | Random histories beaten, on average |
|---|---|---|---|---|
| US | 5 | 0.89 | −0.52 | 52% |
| China | 2 | −0.34 | −0.11 | 51% |
| Asia | 5 | 0.05 | −0.48 | 33% |
| Europe | 5 | −0.22 | −0.10 | 46% |

- **In the US there is a pattern.** The trend is higher before a fall than at normal times (p = 0.03). However, the real market only beats about half of the random histories, which is what we would expect by chance, so we don't need shape to explain it.
- **It doesn't carry over to the other markets.** If we put China, Asia and Europe together, the trends before the 12 falls are not clearly higher than at normal times (p = 0.20). Asia by itself is a bit higher (p = 0.05), but it beats even fewer of the random histories.
- **The same crash can look completely different.** In February 2020 the trend was 0.99 in the US, 0.04 in Asia and −0.53 in Europe.

These falls are also not independent of each other, since many of them are the same global event seen in different markets.

### Flash crashes

I also wanted to see if the method works on a much shorter time scale, so I ran it with minutes instead of days on the 10 biggest 30-minute falls in Bitcoin during 2025. I chose the events and what would count as a warning before looking at any of the results.

![Trends before flash crashes, at normal times and in random histories](images/flash.png)

*Each dot is the trend over the 250 minutes before one moment. The pink dots are flash crashes, the dark dots are the same time of day on ordinary days, and the light dots are random versions of the crash data. If the method gave a warning, the pink dots would be close together at the top, but they are spread out just like the others.*

The median trend was 0.06 before a flash crash and 0.09 at normal times, so there was no warning here.

## How sure can we be?

If we don't find a warning, it could be because there isn't one, or because our test isn't able to see it. So I checked three ways this could go wrong.

**Is it the window length?** I tried clouds of 30, 50 and 100 days, a statistic over 250 or 500 days, and a trend over 125 or 250 days. This gives 12 versions, and I ran all of them on the 17 falls above. The table shows how many of the random histories the real market beats on average, where 50% is what we would expect by chance:

| Cloud | 250-day statistic, 125-day trend | 250-day statistic, 250-day trend | 500-day statistic, 125-day trend | 500-day statistic, 250-day trend |
|---|---|---|---|---|
| 30 days | 54% | 46% | 41% | 44% |
| 50 days | 51% | 48% | 46% | 42% |
| 100 days | 55% | 51% | 62% | 56% |

None of them reach the 65% that I set as the pass mark beforehand, so changing the window doesn't bring the warning back.

**Would the test notice a real change in shape?** To check this I hid a ring in the random histories, which grows over the last 250 days. If all of the days end up on the ring, the test beats 70% of the ordinary random histories on average. If only half of them do, this drops to 59%. So the test can pick up a strong change in shape more often than not (5 out of 8 tries), but it could easily miss a weaker one (2 out of 8).

**Do we have enough data?** The 17 falls beat 44% of the random histories on average, and with a sample this small the true value could be anywhere from about 31% to 58%. This makes a strong effect unlikely, but it doesn't rule out a small one. If the true value was 60%, we would need about 52 independent crashes to have a good chance of seeing it. The 17 falls only come from 10 different years, so waiting for enough crashes would take more than a century.

So I can't say that I proved the signal doesn't work. What I can say is that I found no evidence that it does, and that if shape does add something, the effect is probably small.

## Is it a predictor or a symptom?

The paper presents this signal as an early warning, but from my results I think it is closer to a symptom of a turbulent market. Another reason to think this is that the signal can't tell the difference between the market going up and going down. If we flip the sign of every return, all of the distances stay the same, so a crash and a rally that mirrors it would give exactly the same signal.

## Conclusion

I started this project to see if the shape of market data changes before a crash. From what I found, the signal does react to the market, but what it reacts to can mostly be explained by volatility and correlation, which we can already measure in much simpler ways. So I don't think this method, as it is used here, gives us a useful early warning.

The one result that leans the other way is COVID in the US, where the real trend was stronger than nearly all of the random histories. It is only one crash though, and the other markets didn't show the same thing.

I still think the result is useful, since it shows why we need to compare a signal with random data before we trust it. If I had only looked at 2000 and 2008, I would have thought that the method works. It also shows how one small choice in a calculation can change the answer completely.

This doesn't mean that topology isn't useful for data. It may work better where we have a reason to expect real loops, such as data that repeats in cycles, while there isn't a clear reason for daily returns to go around in one.

## Related work

- [Rozo (2026)](https://github.com/crozol/05-tda-finance) uses different tests, and also doesn't find evidence that topology gives an early warning beyond volatility and correlation.
- [Akingbade (2026)](https://arxiv.org/abs/2602.00383) argues that the signal does have extra information, for Bitcoin and the S&P 500. In that study each cloud is built from one series at a time and the random comparisons are different, so we can't directly compare the results.

I found both of these after finishing my main analysis.

## Going to higher dimensions

Since this comes from pure maths, the method generalises easily in two ways:

- **More indices.** We only use distances, so $\mathbb{R}^{10}$ works in the same way as $\mathbb{R}^4$. The problem is that 50 points are spread very thinly in ten dimensions, so we would need more data.
- **Higher homology.** We can also use $H_0$, which counts separate pieces, or $H_2$, which counts hollow voids, and so on. These get harder to interpret, and the higher ones take longer to compute.

I stayed with $H_1$ and four indices so that I could match the paper, and also because the more tests we run, the more likely we are to find a pattern by luck.

## Data

| Market | Series | Period used | Source |
|---|---|---|---|
| US | S&P 500, Dow Jones, NASDAQ, Russell 2000 | Jan 1992 – Jun 2021, daily | Yahoo Finance |
| Australia | ASX 200 Financials, Materials, Health Care, Energy | Jul 2013 – Jun 2021, daily | Yahoo Finance |
| China | China Merchants Bank, Kweichow Moutai, Sinopec, Hengrui Pharma | Jan 2010 – Nov 2026, daily | Yahoo Finance |
| Asia | Main indices of Japan, Hong Kong, South Korea and Taiwan | Jul 1997 – Nov 2026, daily | Yahoo Finance |
| Europe | Main indices of the UK, Germany, France and Switzerland | Nov 1990 – Nov 2026, daily | Yahoo Finance |
| Crypto | Bitcoin, Ether, BNB, XRP | 2025, every minute | Binance public data |

All of the returns are log returns, $\ln(P_t / P_{t-1})$. I haven't included the price files here.

## Tools

Everything is written in Python.

| Part of the project | Tool | What it does here |
|---|---|---|
| Topology | [Ripser](https://ripser.scikit-tda.org/) | Builds the Vietoris–Rips complexes and finds when each loop is born and dies |
| Landscapes and random histories | NumPy | Turns the loops into the $L^1$ norm, and removes and restores volatility and correlation |
| Spectral density | NumPy | Fourier transform of the signal, following the method of Guttal et al. |
| Statistics | SciPy, NumPy | Kendall's tau, the Mann–Whitney test for flash crashes, and a permutation test for the four markets |
| Data | pandas, yfinance | Downloads, cleans and lines up the prices |
| Pictures | Matplotlib | All of the charts and the animation |

## Limits

- **These are case studies.** I'm not claiming that these crashes, or my random data, represent how crises happen in financial markets, and this isn't a tool for predicting one.
- The samples are small, with 17 market falls picked by the rule and ten flash crashes.
- Australia is a counterexample to "a crash always comes with a warning", but this doesn't mean that the signal never helps.
- The 2000 result depends on what we do with the slow drift (see "Why studies disagree about 2000").
- Before calculating the COVID trends above, I had an earlier version of the test with a rule fixed in advance, and it gave no warning in either market.
- The Australian data is short, so comparing it with ordinary periods doesn't tell us much. For China the rule only found two falls, so we can't say much there either.

## Run it

The scripts are in the main folder and should be run from there. The pictures are saved in `images`, the tables of results in `results`, and the downloaded prices in `data`, which isn't on GitHub.

```
pip install -r requirements.txt
python crash_topology.py      # downloads US prices for 2000 and 2008
python covid.py               # downloads US and Australian prices to 2021
python paper_match.py         # the replication
python controls.py            # normal times and random histories
python controls_chart.py      # the first chart
python spectrum_choices.py    # why studies disagree about 2000
python slow_drift.py          # what slow drift is
python more_crashes.py        # crashes picked by a rule, in four markets
python how_sure.py            # window lengths and planted loops, about 20 minutes
python flash.py               # flash crashes
python three_cases.py         # noise, normal markets and crashes
python spectrum_explained.py  # spectral density, low frequencies, detrending
python two_loops.py           # the two loops picture
python figures.py             # the other pictures
```

The earlier version of the test that I mention under Limits is in `robustness.py` and `covid.py`.

## Credits

The idea and the method come from M. Gidea and Y. Katz, ["Topological data analysis of financial time series: Landscapes of crashes"](https://arxiv.org/abs/1703.04385), *Physica A* (2018). The trend statistics follow V. Guttal et al., ["Lack of critical slowing down suggests that financial meltdowns are not critical transitions, yet rising variability could signal systemic risk"](https://doi.org/10.1371/journal.pone.0144198), *PLoS ONE* (2016).

The replication, the controls, and the tests on COVID, flash crashes and the other markets are this project's own work.
