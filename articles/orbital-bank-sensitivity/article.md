# When does an orbital template bank improve continuous-wave sensitivity?

Nathaniel Fairfield

## Abstract

A search for continuous gravitational waves can recover more signal power
by trying several pulsar orbits. It must also clear a higher detection
threshold. We measure both effects at the same false-alarm probability
for a coherent filter with two degrees of freedom in white Gaussian noise.
We hold frequency and spin-down fixed. For PSR J1400−1431 we use a
deliberately broad timing fit with nine free orbital parameters.
In 8,192 trials across O4ab, the best-fit orbit loses more than 3% of the
power in 36.5% of trials. A bank of 12 stays within 3% in every trial.
Yet at a 1% false-alarm probability, 95% detection averaged over the
timing errors requires 2.1% more amplitude than a known orbit for the
best-fit template and 3.9% more for the bank. For the 5% of orbits
with the greatest loss the bank cuts this penalty from 10.3% to 4.5%.
One template still wins on average at $10^{-4}$. At $10^{-8}$ the bank
gains about 0.1% in amplitude. Constraining the poorly measured orbital
period derivative leaves the average penalties within 0.07 percentage
points of each other at all three thresholds. The choice depends on
which signals a search aims to recover and how often noise may pass.

## 1. Which signals should a search recover?

Consider a binary pulsar with a radio timing solution. We want to add
a year's worth of gravitational-wave data in phase. Each trial orbit,
or template, predicts a different light-travel time from the pulsar.
Using the best-fit orbit is cheap. If the true orbit is far enough from
the best fit, a second template can recover power the first one loses.
It also gives noise a second chance to look like a signal.

These effects pull in opposite directions for PSR J1400−1431 (Figure 1).
We compare one template with a bank designed to cover a joint region of
orbital errors. We ask how large a signal must be for the search to
detect 95% of a specified population. Each comparison gives the two
searches the same probability of a false alarm over **all** their orbital
templates. For a known orbit we use a single perfectly matched filter.

<div style="break-inside: avoid">

![Extra signal amplitude for all orbits and for those with the greatest loss at the best fit.](figures/sensitivity.png)

*Figure 1. Extra amplitude in percent relative to a known orbit. Lower is
better. The left panel averages over the nine-parameter LOFAR timing
errors. The right uses the same bank and thresholds, selecting the 5%
of orbits for which the best-fit template loses the most power. We select
these orbits before adding noise. Section 3 describes the simulations.*

</div>

The distinction matters when selecting targets. The LIGO–Virgo–KAGRA
narrowband search split observations of J1400−1431 in the first two
parts of the fourth observing run (O4ab) into three segments and used
two. Its orbital selection rule compares an uncertainty in Doppler shift
with half a frequency bin ([Mirasola et al. 2024](#ref-mirasola2024),
[LVK 2026a, §4.1](#ref-lvk2026a)). Our companion study asked how much
coherent power a search could retain across O4ab and constructed the
12 templates used here ([Fairfield 2026b, §3](#ref-fairfield2026b)).
Here we ask when those templates improve detection.

Orbital phase metrics and template counts have a long history
([Dhurandhar & Vecchio 2001](#ref-dhurandhar2001),
[Leaci & Prix 2015](#ref-leaci2015)). The LIGO S5 search drew timing
offsets from covariances to estimate power loss for known pulsars
([Abbott et al. 2010, §3](#ref-abbott2010)). Timing correlations can
also enter as priors in a Bayesian search
([Pitkin et al. 2017, §2.3.2](#ref-pitkin2017)) or guide the choice of
template coordinates ([Wagner et al. 2022](#ref-wagner2022)).
Our calculation combines the distribution of orbital losses with
the noise threshold of the actual, overlapping templates. We use
J1400−1431 for a numerical experiment. We have not searched its strain.

## 2. From a timing fit to a bank

### 2.1 Two models for the same pulsar

J1400−1431 rotates once every 3.08 ms. It orbits a white dwarf every
9.55 days with a projected semimajor axis of 8.42 light-seconds
([Swiggum et al. 2017](#ref-swiggum2017)). We use 1,468 pulse arrival times from the Low Frequency Array
(LOFAR) from October 2015 to January 2020, released as J1400−1438
([Donner et al. 2020](#ref-donner2020)). The observations end 3.4 years
before O4a. Predicting the orbit so far ahead makes the treatment of
orbital drift particularly important.

We start from the companion fit using TEMPO2 and its ELL1 model
([Hobbs et al. 2006](#ref-hobbs2006), [Lange et al. 2001](#ref-lange2001),
[Fairfield 2026b](#ref-fairfield2026b)). The nine parameters are period
$P_b$, projected axis $x$, ascending-node epoch, two eccentricity
components and the rates of change of $P_b$, $x$ and both eccentricity
components. The fit allows a dispersion correction each observing day
and offsets between stations. We take the orbital covariance from the
joint fit so it includes uncertainty from the other fitted parameters.

**Free fit.** LOFAR gives $\dot P_b=(-0.1\pm3.8)\times10^{-11}$.
Its uncertainty is about 38 times the apparent period change expected
from transverse motion. We keep all nine parameters free to study a case
in which the orbit is poorly predicted.

**Constrained fit.** For proper motion $\mu$ and distance $d$, the
kinematic contribution is $P_b\mu^2d/c$. We use the Nançay proper motion
of 42.5 milliarcseconds per year ([LVK 2026c](#ref-lvk2026c)) and the
parallax of $3.6\pm1.1$ milliarcseconds ([Swiggum et al. 2017, Table 2](#ref-swiggum2017)).
We apply a Gaussian constraint on $\dot P_b$ with mean
$1.005\times10^{-12}$ and standard deviation $10^{-12}$.
For fitted mean $\theta_0$, covariance $C$, parameter index $k$,
constraint mean $p$ and width $\sigma_p$, we use

$$
K=\frac{C_{:k}}{C_{kk}+\sigma_p^2},\qquad
\theta'_0=\theta_0+K(p-\theta_{0k}),\qquad
C'=C-K C_{k:}.
$$

This updates the whole orbit without refitting the arrival times. The
width is an assumption. Tripling it gives the same counts at 3% and 5%.

### 2.2 How much power does a template lose?

At fixed gravitational-wave frequency $f$, the difference between
two orbital delays gives a phase difference $\delta\Phi=2\pi f\,\delta\Delta$.
We evaluate the binary delay $\Delta$ in the full timing model
([Pitkin & Woan 2007](#ref-pitkinwoan2007)). A constant phase is free.
For nonnegative sample weights $w_j$ with positive sum, the fraction
of power lost is

$$
m=1-\left|\frac{\sum_j w_j\exp[i\,\delta\Phi(t_j)]}{\sum_j w_j}\right|^2
\ \le\ {\rm Var}_w(\delta\Phi).
$$

To see the inequality, let $X$ and $Y$ be independent draws from the
phases with probabilities proportional to their weights. The loss is
$E[1-\cos(X-Y)]$, which is at most $E[(X-Y)^2]/2={\rm Var}(X)$.
For small phase differences the variance gives the leading term.

We factor $C=LL^{\mathsf T}$ and write $\theta=\theta_0+Lz$.
In the Gaussian approximation the components of $z$ are independent
standard normals. We differentiate the phase along the columns of $L$
by central differences with a step of 0.1 standard deviations. If
$D_a$ is the phase derivative in direction $a$, the metric is

$$
g_{ab}=\langle D_a D_b\rangle_w-\langle D_a\rangle_w\langle D_b\rangle_w .
$$

In the linear phase model the variance for an offset $\delta z$ is
$\delta z^{\mathsf T}g\,\delta z$. Rotate to the eigenvectors of $g$
and call the new coordinates $y_i$, with eigenvalues
$\gamma_1\ge\gamma_2\ge\dots$. In coordinates $u_i=\sqrt{\gamma_i}\,y_i$
the variance is squared distance. The ball $|z|^2\le R^2$ becomes an
ellipsoid of semi-axes $R\sqrt{\gamma_i}$. Its largest variance relative
to the centre is $\gamma_1R^2$.

For the free fit we use the simulation-calibrated 95% region of the
companion study. Refitting the noise in 200 simulated datasets gave
94% coverage at the nominal nine-parameter radius. The 196th ordered
squared distance gives $R^2=17.967$, a conservative estimate of the
95th percentile under that noise model. A standard nine-dimensional
Gaussian places 96.4% of its mass inside this radius. We retain the
radius for the constrained fit without recalibrating coverage.
The sensitivity experiments draw from the entire Gaussian in each case.

<div style="break-inside: avoid">

### 2.3 Sharing the loss allowance

For J1400−1431 we use 649.1 Hz, the upper edge of the narrowband
search at 1.001 times twice the spin frequency. We weight times
uniformly from 24 May 2023 to 28 January 2025, including the break
between O4a and O4b. For the free fit the first four values of
$\gamma_iR^2$ are 0.586, 0.0352, 0.0216 and 0.0178 rad².
The leading direction mixes period, period derivative and ascending-node
epoch. A constant shift of orbital longitude accounts for 98% of its
phase variance. Evaluating the coherent sum on the boundary of the ball
with the linear phase map gives losses as high as 47% at the central
template.

</div>

All directions share one allowance. For example, on a rectangular grid
with squared spacing $\nu$ along each of $k$ axes, the squared distance at
a cell corner is $k\nu/4$. For $\nu=0.2$ this gives 0.25 in five dimensions.
The actual power loss still depends on the phase sum.

For allowed loss $\epsilon$ we limit the squared distance to
$(\sqrt{\epsilon}-10^{-4})^2$, reserving $10^{-4}$ rad for error in
the linear phase map. We partition the longest axis into intervals.
Each gets one template on the axis or a pair with opposite second
coordinates. For a single template at $u_1=c$, the squared distance at
$u_1=q$ is bounded by

$$
(q-c)^2+\gamma_2(R^2-q^2/\gamma_1).
$$

The expression is convex in $q$, so the endpoints suffice. For a pair,
split the interval by the sign of $u_2$. At fixed $q$ the bound uses
$\gamma_3$ for the remaining directions. It is convex in $|u_2|$,
so we test zero and the largest allowed $|u_2|$. The resulting bounds
are convex in $q$ as well. We minimize the template count over partitions
on a grid of 257 boundaries. If no such partition works, we subdivide
successive axes into equal intervals, carrying the remaining variance
and radius into each subdivision. The counts are sufficient for these
placements. Other lattices may use fewer templates
([Wette 2014](#ref-wette2014)).

### 2.4 Coverage and measured losses

At 3% the free fit gives eight intervals with two templates in each of
the four central intervals (Figure 2). The bound on the 131,072-point
uniform grid is 2.9995% including the reserve. The largest loss in
4,151 full-delay tests in the companion study, many on the boundary,
was 2.958% ([Fairfield 2026b](#ref-fairfield2026b)). The bound applies
to the linear phase model. The full-delay tests check the reserve at
sampled points.

<div style="break-inside: avoid">

![Projected template locations with the later orbit and cumulative distributions of power loss.](figures/placement.png)

*Figure 2. The two leading coordinates show the 12 templates and 2,000
drawn orbits. The dashed ellipse projects the nine-dimensional region.
The discs have radius $\sqrt{0.03}$ in the displayed plane. Offsets in
the other seven directions use part of the same allowance. The curves
use all 8,192 draws and full TEMPO2 delays.*

</div>

We drew 8,192 new orbits and evaluated the full delay at 8,192 uniform
times for each orbit and all 13 templates (Table 1). In this noiseless
comparison the bank loss is the smallest of its 12 losses. The bank
omits the central template, which does better on 15% of the draws.
The largest bank loss among the 7,900 draws inside the region was
2.13%. The remaining 292 included the largest loss overall. Across all
comparisons the mean-subtracted phase differed from its linear
approximation by less than $2.8\times10^{-5}$ rad.

<div style="break-inside: avoid">

*Table 1. Fraction of coherent power lost across O4ab with the free fit.
The last two rows count the fraction of orbits exceeding each loss.*

| Quantity | Best-fit template | Bank of 12 |
|---|---:|---:|
| Median loss | 1.85% | 0.49% |
| 95th percentile | 12.04% | 1.16% |
| 99th percentile | 19.35% | 1.55% |
| Largest loss | 37.09% | 2.91% |
| Orbits losing more than 3% | 36.5% | 0% |
| Orbits losing more than 10% | 7.8% | 0% |

</div>

**Observing times.** We repeated the calculation weighting each grid
cell by the seconds of public Hanford and Livingston data it contains,
counting simultaneous observations twice. This lowered the largest
eigenvalue by 1.7%. The largest bank loss was 2.89% and no bank loss
changed by more than 0.08 percentage points. The weights ignore noise
variations and antenna response.

**A later orbit.** The Nançay solution released by LVK spans September
2012 to December 2024, ending 28 days before the grid ends. It holds
the four orbital derivatives fixed at zero ([LVK 2026c](#ref-lvk2026c)).
After conversion from barycentric coordinate time to barycentric
dynamical time it lies at $|z|^2=4.81$, just 0.08 standard deviations
from the LOFAR centre in the leading direction. If this were the true
orbit, the best-fit LOFAR template would lose 0.52% of the power and the
best of the 12 would lose 0.80%. Moving each Nançay parameter separately
by plus or minus three quoted errors gives ranges of 0.49–0.59% and
0.57–0.82%. This is one consistency check. It cannot establish the
coverage of the LOFAR region. Centring a template on Nançay itself
gives a separate bound of 0.293% in the first-order ELL1 model when all
five parameters vary together within three quoted errors of their
fitted values ([Fairfield 2026b, §3](#ref-fairfield2026b)).

**Physical constraint.** Updating the period derivative reduces the
leading variance at the edge from 0.586 to 0.0372 rad². Including the
reserve, one template bounds the loss at 3.73%. At 3% we compare two
different pairs. The interval construction with the original phase
derivatives gives a bound of 2.994%. With derivatives recomputed at
the updated centre, the companion analysis places templates symmetrically
at $\pm(a^2-b^2)/(2a)$ on the first axis for leading semi-axes
$a\ge b$. This equalizes the bounds at the centre and the tip of
each half and gives 2.552% ([Fairfield 2026b](#ref-fairfield2026b)).
Both pairs meet 3%. One template suffices at 5%.

<div style="break-inside: avoid">

## 3. Detection at equal false-alarm probability

### 3.1 The cost of taking the maximum

Let $e_k$ denote the complex phasor of template $k$ normalized to unit
length on the uniform time grid. Its matched-filter output $X_k$ has
unit mean squared modulus in noise. We maximize $2|X_k|^2$ over
templates. For circular complex white Gaussian noise, the vector of
outputs has covariance $G_{kl}=e_k^\dagger e_l$. A signal with unit
phasor $e_s$ and optimal signal-to-noise ratio $\rho$ adds the mean

$$
E[X_k]=\frac{\rho}{\sqrt{2}}\,e_k^\dagger e_s .
$$

</div>

Thus one filter gives a noncentral $\chi^2$ variate with two degrees
of freedom and noncentrality $\rho^2(1-m)$. The amplitude is proportional
to $\rho$. For a population of orbits we average the detection
probability at each amplitude, then solve for the amplitude at which
the average reaches 95% ([Dreissigacker et al. 2018](#ref-dreissigacker2018)).
This differs from taking the average of individual threshold amplitudes.

A single filter crosses threshold $t$ in noise with probability
$\exp(-t/2)$. More templates require a higher threshold at the same
false-alarm probability $\alpha$, with the increase depending on their
correlations ([Astone et al. 2014](#ref-astone2014),
[Tenorio et al. 2022](#ref-tenorio2022)). The 12 templates share much of
the same noise. At $\alpha=10^{-2}$ the threshold rises from 9.21 to 11.20,
a tail probability multiplier $\alpha\exp(t/2)$ of only 2.71. At
$10^{-4}$ it rises from 18.42 to 20.83, a multiplier of 3.34.

### 3.2 Measuring the rare tail

A search that also scans frequency and spin-down can allocate only a
small probability of a false alarm to any one orbit bank. For example,
dividing 1% equally among a million trials gives $10^{-8}$ per trial.
We include that probability to see how the comparison changes. We
simulate one bank at one frequency throughout.

To measure such a small probability, we choose a template uniformly and
draw the noise conditional on that filter crossing $t$. If $M$ filters
cross, this scheme samples that realization $M/[N\exp(-t/2)]$ times as
often as ordinary noise for $N$ templates. Summing the probabilities
of all realizations with at least one crossing gives

$$
P\!\left(\max_k 2|X_k|^2>t\right)
=N\exp(-t/2)\,E_{\rm conditional}\!\left[1/M\right].
$$

For the selected filter we draw its squared modulus as $t/2$ plus a
unit-mean exponential variate. A common phase rotation leaves all
powers unchanged. We draw the other outputs from their conditional
Gaussian distribution using $G$ and iterate the equation to obtain
$t$. At $10^{-8}$ the 12-template threshold is $39.732\pm0.002$,
giving a multiplier of 4.24. Extending the multiplier measured at
$10^{-4}$ to this threshold would underestimate the cost of the bank.

For detection we integrate out the real component of the white noise
along the signal. In units of $\rho$ it is a standard normal variable
$Z$ independent of the remaining noise. For fixed remaining noise, each
filter stays below threshold in an interval of $\rho+Z$, found from a
quadratic inequality. Intersecting the intervals and integrating the
normal distribution gives the probability of missing the signal. For
the central template we use the noncentral $\chi^2$ distribution directly.

We run ten independent batches for each placement, each with 65,536
conditional noise draws for thresholds and 6,144 orbits with eight
noise draws apiece for detection. We use 8,192 uniform times and the
linear phase map. Within each batch both searches use the same orbits.
For the right panel of Figure 1 we use the 307 orbits in each batch
with the greatest central-template loss. We estimate the standard error
of each mean difference from the ten paired batch differences. These
errors include sampling of thresholds, orbits and noise. They exclude
uncertainty about the timing model.

<div style="break-inside: avoid">

### 3.3 Who benefits?

*Table 2. Extra amplitude needed by the bank compared with the best-fit
template, in percentage points of the amplitude required for a known
orbit. Positive values favour one template. Errors are one Monte Carlo
standard error. We compare both constrained pairs with the same
updated best-fit template.*

| Orbits and placement | $\alpha=10^{-2}$ | $10^{-4}$ | $10^{-8}$ |
|---|---:|---:|---:|
| Free fit, 12 templates | +1.805 ± 0.010 | +0.805 ± 0.011 | −0.102 ± 0.013 |
| Free fit, same bank, worst 5% | −5.86 ± 0.07 | −7.16 ± 0.07 | −8.26 ± 0.07 |
| Constrained, interval pair | +0.067 ± 0.005 | +0.058 ± 0.003 | +0.049 ± 0.002 |
| Constrained, symmetric pair | +0.020 ± 0.005 | +0.013 ± 0.003 | +0.006 ± 0.002 |

</div>

At 1% false-alarm probability most orbits lose too little power to
justify raising the threshold. For the free fit the central template
needs 2.07% more amplitude than a known orbit and the bank needs 3.88%.
For the worst 5% the central template needs 10.35% more and the bank
4.49%. At $10^{-8}$ the population averages nearly coincide, with
penalties of 2.24% for the central template and 2.14% for the bank.

With the physical constraint, one template stays within 0.27% of a
known orbit at all three probabilities. The symmetric pair gives a
tighter bound on loss than the interval pair and costs less on average.
The largest difference between either pair and the central template
is only 0.067 percentage points. A search requiring 3% coverage can
therefore meet it at little cost in average sensitivity.

### 3.4 Direct checks and smaller banks

We checked the first two false-alarm probabilities with a separate
simulation. We drew 20 million noise vectors per bank without conditioning,
then 20,000 orbits and 16 noise vectors per orbit. We interpolated the
detection probability on a grid spaced by 0.1 in $\rho$. The ratios of
required amplitude to that for a known orbit agree with §3.2 to within
0.001 for the central template and the bank of 12.

<div style="break-inside: avoid">

*Table 3. Direct simulation for all orbits of the free fit. Each entry
is the amplitude for 95% detection divided by that for a known orbit.
The two-template bank here covers the free fit at 20% loss. The two
pairs in Table 2 cover the narrower constrained fit at 3%.*

| Search | Templates | $10^{-2}$ | $10^{-4}$ |
|---|---:|---:|---:|
| Best-fit template | 1 | 1.021 | 1.021 |
| 20% allowance | 2 | 1.032 | 1.033 |
| 10% allowance | 3 | 1.035 | 1.029 |
| 5% allowance | 5 | 1.036 | 1.028 |
| 3% allowance | 12 | 1.039 | 1.030 |

</div>

None of these banks beats the central template at the two probabilities
in Table 3. The two templates placed for 20% miss the centre by enough
to give a median loss of 5.7%, against 2.0% at the central template.
Adding the centre to the bank of 12 changes its amplitude ratios by
less than 0.001 in the separate simulation of §4.

We also generated noise on the time grid and filtered it with the
12 templates. At the direct simulation's 1% threshold, 200,000 noise
trials gave a false-alarm fraction of $0.0101\pm0.0002$. With 5,000
signals at each of $\rho=3.0$ and 4.7, the detection fractions were
0.498 and 0.948. Simulating the filter outputs gave 0.500 and 0.948.

## 4. How large must the timing errors be?

More recent radio timing can reduce the predicted drift. Extending the
observing span with the same LOFAR fit requires more templates (Table 4).

<div style="break-inside: avoid">

*Table 4. Sufficient template counts for the free fit at four loss
allowances. Column 2 gives the largest central-template loss found
numerically on the boundary using the linear phase map. These calculations
use 16,384 uniform times per span, including gaps.*

| Span | Central loss | 3% | 5% | 10% | 20% |
|---|---:|---:|---:|---:|---:|
| O4a (237 days) | 35% | 9 | 4 | 3 | 2 |
| O4ab (615 days) | 47% | 12 | 5 | 3 | 2 |
| O4a through O4c (909 days) | 57% | 17 | 7 | 4 | 3 |

</div>

To vary the uncertainty alone, we fix the O4ab span and multiply the
standard deviations of the free fit by $s$, preserving their correlations.
Each metric eigenvalue scales by $s^2$. We place a new bank for each
$s$ and repeat the comparison on 2,048 uniform times. Only $s=1$
represents the LOFAR fit. We keep 20,000 simulated orbits in standardized
coordinates across all scales.

<div style="break-inside: avoid">

![Extra amplitude for detection as the error scale grows, with two different false-alarm probabilities.](figures/scaling.png)

*Figure 3. Increasing the timing errors eventually makes the bank
more sensitive on average. Dots show simulations. Dashed lines mark
interpolations between adjacent scales for the 3% placement.*

</div>

For a 3% allowance the interpolated crossings are near $s=1.7$ at
$10^{-2}$ and $s=1.3$ at $10^{-4}$. The first lies between the
simulations at 1.50 and 1.75, the second between 1.25 and 1.50.
The crossings are uncertain. At 1.75 and $10^{-2}$ the bank gains
0.0009 in amplitude ratio. Threshold and detection noise alone give
a rough error of 0.0013, before allowing for sampling the orbits.
At $s=3$ and $10^{-2}$ the difference is large. The central template
needs 42% more amplitude than a known orbit, the bank 14% more.

Already at $s=1.25$ the third direction reaches 0.0337 rad² at the
boundary. A bank confined to the first two axes cannot satisfy our
3% variance criterion. The nested intervals of §2.3 use 98 templates
at this scale and 7,114 at $s=4$. Changing the placement changes both
the signal overlaps and the threshold. For example, relaxing the
allowance to 10% gives estimated crossings near 1.6 and 1.3.

## 5. A control with well measured orbital phase

PSR J0437−4715 illustrates why the decision must start from a consistent
timing model. We use the companion analysis of Parkes data
([Reardon et al. 2024a](#ref-reardon2024a), [2024b](#ref-reardon2024b),
[Fairfield 2026a](#ref-fairfield2026a)). The ten-parameter T2 binary
fit gives a correlation of 0.99999936 between $P_b$ and the rate
of periastron advance $\dot\omega$. In this nearly circular orbit the
longitude advances at approximately $2\pi/P_b+\dot\omega$. A longer
period and faster advance can leave it nearly unchanged.

We use 347.376 Hz and weight by squared template amplitude divided by
the noise variance of each reduced strain file. The 246.1 days include
data from 15 May 2023, before the official 24 May start used in Table 4
([LVK 2026b](#ref-lvk2026b)). On 1,632 sampled detector times, moving
the period alone by one standard deviation costs 71.4% of the power.
Moving the periastron advance by one standard deviation with it costs
$3.2\times10^{-10}$ (Figure 4).

<div style="break-inside: avoid">

![Loss when the orbital period changes alone, with periastron advance or along the joint covariance.](figures/j0437.png)

*Figure 4. Power lost at the best fit of J0437−4715. For each period
change the third curve puts the other nine parameters at their
conditional means. Zero loss at the origin lies off the logarithmic scale.*

</div>

<div style="break-inside: avoid">

At 13,056 sampled times the largest linear variance in the Gaussian 95% ball
is $4.93\times10^{-9}$ rad². The full model can exceed that estimate
inside the ball. For index $k$ of the ascending-node longitude, take
$\delta\theta=-4C_{:k}/\sqrt{C_{kk}}$. Its squared radius is 16,
below 18.31. PINT, TEMPO2 and LALSuite give a loss of
$1.36\times10^{-8}$ using shared barycentric inputs
([Luo et al. 2021](#ref-luo2021), [Edwards et al. 2006](#ref-edwards2006),
[Wette 2020](#ref-wette2020)). The largest loss in the joint draw
and box-corner tests was $3.73\times10^{-8}$. The corners lie outside
the ball. The nonlinear maximum is unknown, but the tested losses
leave ample margin for a single template at 3%.

</div>

**Correction to an earlier draft.** In our original search we converted
the T2 solution to ELL1 and dropped periastron advance without adjusting
the period. By the middle of the observation this amounted to about
31 rad of gravitational-wave phase modulation. The best of the 15
reconstructed templates retained only 1.7% of the correctly modeled
signal power. Simulated signals shared the faulty model and gave no
warning. We withdraw the $1.48\times10^{-25}$ recovery amplitude from
that search. The companion study rephased the reduced data to the full
T2 model and reports the corrected strain analysis
([Fairfield 2026a, §3](#ref-fairfield2026a)).

## 6. Choosing an orbit search

If a search must protect every orbit in a stated region, use a shared
loss allowance and test the resulting bank with full delays. If the
aim is to detect 95% of a population, compare the filters at the same
false-alarm probability after averaging over that population. For
J1400−1431 the difference matters most when we let a poorly measured
derivative vary freely. The bank helps the orbits with the greatest loss at
the best fit even when one template wins on average. Constraining the
derivative makes the average cost of protecting the region small.

The timing distributions are conditional on the adopted noise models.
The thresholds here apply to the maximum over orbits at fixed frequency
and spin-down in white Gaussian noise. A frequency scan can absorb
some phase drift and adds correlated trials. Detector weights also vary,
and fitting both polarizations with the $\mathcal F$-statistic gives
four degrees of freedom ([Jaranowski et al. 1998](#ref-jaranowski1998)).
The small reversal at $10^{-8}$ gives a reason to repeat the comparison
for the intended statistic and search volume before choosing a bank.

## Data and reproducibility

The [reproduction guide](https://github.com/thandal/gravid/blob/main/articles/orbital-bank-sensitivity/README.md)
maps the tables and figures to saved measurements and scripts. The
J1400−1431 simulations start from the fitted LOFAR orbit, covariance and
bank. The observing-time check uses public GWOSC segments. For J0437−4715
the [companion guide](https://github.com/thandal/gravid/blob/main/articles/j0437-one-orbital-template/README.md)
gives the reduced strain and checksums for rerunning the detector-time
comparisons. The correction above uses an archived reconstruction.

## Acknowledgments

We thank Daniel Reardon for clarifying the Solar System ephemeris used in
the released timing analysis, and Matthew Pitkin for pointing us to earlier
work.

This research has made use of data or software obtained from the
Gravitational Wave Open Science Center (gwosc.org), a service of the LIGO
Scientific Collaboration, the Virgo Collaboration, and KAGRA. This material
is based upon work supported by NSF's LIGO Laboratory which is a major
facility fully funded by the National Science Foundation, as well as the
Science and Technology Facilities Council (STFC) of the United Kingdom, the
Max-Planck-Society (MPS), and the State of Niedersachsen/Germany for support
of the construction of Advanced LIGO and construction and operation of the
GEO600 detector. Additional support for Advanced LIGO was provided by the
Australian Research Council. Virgo is funded, through the European
Gravitational Observatory (EGO), by the French Centre National de Recherche
Scientifique (CNRS), the Italian Istituto Nazionale di Fisica Nucleare (INFN)
and the Dutch Nikhef, with contributions by institutions from Belgium,
Germany, Greece, Hungary, Ireland, Japan, Monaco, Poland, Portugal, Spain.
KAGRA is supported by Ministry of Education, Culture, Sports, Science and
Technology (MEXT), Japan Society for the Promotion of Science (JSPS) in
Japan; National Research Foundation (NRF) and Ministry of Science and ICT
(MSIT) in Korea; Academia Sinica (AS) and National Science and Technology
Council (NSTC) in Taiwan.

## References

<a id="ref-abbott2010"></a>

Abbott, B. P.; et al. (2010). [Searches for gravitational waves from known pulsars with science run 5 LIGO data](https://doi.org/10.1088/0004-637X/713/1/671). *The Astrophysical Journal*, **713**, 671–685.

<a id="ref-astone2014"></a>

Astone, P.; Colla, A.; D'Antonio, S.; et al. (2014). [Method for narrow-band search of continuous gravitational wave signals](https://doi.org/10.1103/PhysRevD.89.062008). *Physical Review D*, **89**, 062008.

<a id="ref-dhurandhar2001"></a>

Dhurandhar, S. V.; Vecchio, A. (2001). [Searching for continuous gravitational wave sources in binary systems](https://doi.org/10.1103/PhysRevD.63.122001). *Physical Review D*, **63**, 122001.

<a id="ref-donner2020"></a>

Donner, J. Y.; Verbiest, J. P. W.; Tiburzi, C.; et al. (2020). [Dispersion measure variability for 36 millisecond pulsars at 150 MHz with LOFAR](https://doi.org/10.1051/0004-6361/202039517). *Astronomy and Astrophysics*, **644**, A153. [Timing models, templates, arrival times and dispersion series](https://doi.org/10.5281/zenodo.4290012).

<a id="ref-dreissigacker2018"></a>

Dreissigacker, C.; Prix, R.; Wette, K. (2018). [Fast and accurate sensitivity estimation for continuous-gravitational-wave searches](https://doi.org/10.1103/PhysRevD.98.084058). *Physical Review D*, **98**, 084058.

<a id="ref-edwards2006"></a>

Edwards, R. T.; Hobbs, G. B.; Manchester, R. N. (2006). [TEMPO2, a new pulsar timing package - II. The timing model and precision estimates](https://doi.org/10.1111/j.1365-2966.2006.10870.x). *Monthly Notices of the Royal Astronomical Society*, **372**, 1549–1574.

<a id="ref-fairfield2026a"></a>

Fairfield, N. (2026a). [Radio timing supports one orbital template for PSR J0437−4715 in LIGO O4a](https://github.com/thandal/gravid/tree/main/articles/j0437-one-orbital-template). gravid repository.

<a id="ref-fairfield2026b"></a>

Fairfield, N. (2026b). [Reassessing binary pulsars for the O4ab narrowband search](https://github.com/thandal/gravid/tree/main/articles/o4ab-binary-targets). gravid repository.

<a id="ref-hobbs2006"></a>

Hobbs, G. B.; Edwards, R. T.; Manchester, R. N. (2006). [tempo2, a new pulsar-timing package - I. An overview](https://doi.org/10.1111/j.1365-2966.2006.10302.x). *Monthly Notices of the Royal Astronomical Society*, **369**, 655–672.

<a id="ref-jaranowski1998"></a>

Jaranowski, P.; Królak, A.; Schutz, B. F. (1998). [Data analysis of gravitational-wave signals from spinning neutron stars: The signal and its detection](https://doi.org/10.1103/PhysRevD.58.063001). *Physical Review D*, **58**, 063001.

<a id="ref-lange2001"></a>

Lange, Ch.; Camilo, F.; Wex, N.; et al. (2001). [Precision timing measurements of PSR J1012+5307](https://doi.org/10.1046/j.1365-8711.2001.04606.x). *Monthly Notices of the Royal Astronomical Society*, **326**, 274–282.

<a id="ref-leaci2015"></a>

Leaci, P.; Prix, R. (2015). [Directed searches for continuous gravitational waves from binary systems: Parameter-space metrics and optimal Scorpius X-1 sensitivity](https://doi.org/10.1103/PhysRevD.91.102003). *Physical Review D*, **91**, 102003.

<a id="ref-lvk2026a"></a>

LIGO Scientific Collaboration, Virgo Collaboration, and KAGRA Collaboration (LVK) (2026a). [Narrowband Searches for Continuous Gravitational Waves from known Pulsars in the First Two Parts of the Fourth LIGO–Virgo–KAGRA Observing Run](https://doi.org/10.3847/1538-4357/ae77fc). *The Astrophysical Journal*, **1005**, 221.

<a id="ref-lvk2026b"></a>

LIGO Scientific Collaboration, Virgo Collaboration, and KAGRA Collaboration (LVK) (2026b). [Open Data from LIGO, Virgo, and KAGRA through the First Part of the Fourth Observing Run](https://doi.org/10.3847/1538-4357/ae211e). *The Astrophysical Journal*, **1004**, 232.

<a id="ref-lvk2026c"></a>

LIGO Scientific Collaboration, Virgo Collaboration, and KAGRA Collaboration (LVK) (2026c). [O4ab narrowband data products](https://dcc.ligo.org/LIGO-T2600052/public). LIGO-T2600052, released ephemerides of the analysed targets.

<a id="ref-luo2021"></a>

Luo, J.; Ransom, S.; Demorest, P.; et al. (2021). [PINT: A Modern Software Package for Pulsar Timing](https://doi.org/10.3847/1538-4357/abe62f). *The Astrophysical Journal*, **911**, 45.

<a id="ref-mirasola2024"></a>

Mirasola, L.; Leaci, P.; Astone, P.; et al. (2024). [New semicoherent targeted search for continuous gravitational waves from pulsars in binary systems](https://doi.org/10.1103/PhysRevD.110.123043). *Physical Review D*, **110**, 123043.

<a id="ref-pitkinwoan2007"></a>

Pitkin, M.; Woan, G. (2007). [Binary system delays and timing noise in searches for gravitational waves from known pulsars](https://doi.org/10.1103/PhysRevD.76.042006). *Physical Review D*, **76**, 042006.

<a id="ref-pitkin2017"></a>

Pitkin, M.; Isi, M.; Veitch, J.; Woan, G. (2017). [A nested sampling code for targeted searches for continuous gravitational waves from pulsars](https://arxiv.org/abs/1705.08978). arXiv:1705.08978.

<a id="ref-reardon2024a"></a>

Reardon, D. J.; Bailes, M.; Shannon, R. M.; et al. (2024a). [The Neutron Star Mass, Distance, and Inclination from Precision Timing of the Brilliant Millisecond Pulsar J0437-4715](https://doi.org/10.3847/2041-8213/ad614a). *The Astrophysical Journal Letters*, **971**, L18.

<a id="ref-reardon2024b"></a>

Reardon, D. J.; Bailes, M.; Shannon, R.; et al. (2024b). [Parkes Pulsar Timing Array data sets for PSR J0437-4715](https://doi.org/10.25919/20rx-5f63). CSIRO Data Access Portal, data collection.

<a id="ref-swiggum2017"></a>

Swiggum, J. K.; Kaplan, D. L.; McLaughlin, M. A.; et al. (2017). [A Multiwavelength Study of Nearby Millisecond Pulsar PSR J1400−1431: Improved Astrometry and an Optical Detection of Its Cool White Dwarf Companion](https://doi.org/10.3847/1538-4357/aa8994). *The Astrophysical Journal*, **847**, 25.

<a id="ref-tenorio2022"></a>

Tenorio, R.; Modafferi, L. M.; Keitel, D.; Sintes, A. M. (2022). [Empirically estimating the distribution of the loudest candidate from a gravitational-wave search](https://doi.org/10.1103/PhysRevD.105.044029). *Physical Review D*, **105**, 044029.

<a id="ref-wagner2022"></a>

Wagner, K. J.; Whelan, J. T.; Wofford, J. K.; Wette, K. (2022). [Template lattices for a cross-correlation search for gravitational waves from Scorpius X-1](https://doi.org/10.1088/1361-6382/ac5012). *Classical and Quantum Gravity*, **39**, 075013.

<a id="ref-wette2014"></a>

Wette, K. (2014). [Lattice template placement for coherent all-sky searches for gravitational-wave pulsars](https://doi.org/10.1103/PhysRevD.90.122010). *Physical Review D*, **90**, 122010.

<a id="ref-wette2020"></a>

Wette, K. (2020). [SWIGLAL: Python and Octave interfaces to the LALSuite gravitational-wave data analysis libraries](https://doi.org/10.1016/j.softx.2020.100634). *SoftwareX*, **12**, 100634.
