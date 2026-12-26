# A search for continuous gravitational waves from the unseen companion of J2145+2837

Nathaniel Fairfield

## Abstract

The orbit of J2145+2837 is known from Gaia astrometry and radial velocities.
The spin of its unseen companion is unknown. We searched for a continuous
gravitational wave from the companion between 50 and 500 Hz in public LIGO
data. In the first two parts of the fourth observing run (O4a and O4b),
four of 74 candidate clusters passed tests in both detectors and both
observing periods. All four overlap the projected frequency windows of
a Hanford comb. Line diagnostics suggest contamination for one and leave
three unexplained. Five more clusters were inconclusive. Across 13
frequency bands below
449.36 Hz, the median strain at which 95% of simulated signals beat the
loudest unmarked peak in their band was $1.0\times10^{-25}$. This measures
first-stage sensitivity. The selection rule could not advance even the
loudest unmarked peak in one of those bands. None of the nine peaks met
the O4c recurrence criteria. The injection trials had insufficient power
to exclude persistence. An exploratory search across all three periods
selected three tracks. Their phase tests were consistent with noise.

## 1. What the orbit tells us

J2145+2837 (Gaia DR3 1801110822095134848) lies about 242 pc away.
A solar-type star moves in an eccentric 889.5-day orbit. The joint
astrometric and spectroscopic solution of [El-Badry et al. (2024)](#ref-eb24)
gives the unseen companion a mass of $1.396\pm0.035\,M_\odot$. This makes
it a neutron-star candidate. Dynamical mass alone cannot settle its identity.
A radio search found no pulsations ([Gao et al. 2025](#ref-gao)).

If the companion is a rotating neutron star with a persistent mass
quadrupole, it may radiate at twice its rotation frequency. We can predict
the orbital modulation of that wave without knowing the rotation frequency.
The size of the modulation matters here. For example, the O3 long-period
search of [Covas et al. (2025)](#ref-covas) covered projected semimajor axes
of 40–200 light-seconds. The corresponding distance for J2145 is nearly
400 light-seconds.

Independently, [Ball et al. (2026)](#ref-ball) studied the feasibility
of directed searches for the 21 Gaia DR3 neutron-star candidates of
[El-Badry et al. (2024)](#ref-eb24). They introduced a per-parameter
frequency metric for wide eccentric orbits, accelerated the binary
Doppler calculation by downsampling and interpolation, and tested a
hybrid FastTracks pipeline on simulated signals in Gaussian noise and
O4b data over 50–200 Hz for two candidates, without reporting search
results on astrophysical candidates. Here we search for a continuous
wave from J2145+2837 across 50–500 Hz in O4a, O4b and O4c.

### Which star supplies the clock?

The measured velocities belong to the visible star. For a relative semimajor
axis $a$, inclination $i$, and stellar and companion masses $M_1$ and $M_2$,
the companion's projected light travel time is

$$
x=\frac{a\sin i}{c}\frac{M_1}{M_1+M_2}.
$$

We use $a=2.405\pm0.029$ au, $i=125.29\pm0.24$ degrees and
$M_1=0.950\pm0.050\,M_\odot$. We shift the visible star's argument of
periastron by 180 degrees. Predicting the visible star's velocities from
the opposite side of this orbit gives a root mean square residual of
0.035 km/s for the 11 published TRES measurements. Reversing the sign
gives 15.1 km/s. Using the same incorrect sign in a simulated signal
and a search could hide this error.

We treated the five parameters below as independent Gaussians, propagating
the quoted errors in the mass ratio, inclination and size to first order.
This was the uncertainty model available to the search. It discards
correlations in the joint solution.

| Companion parameter | Mean | Standard deviation |
|---|---:|---:|
| Period $P_b$ (days) | 889.49999 | 0.70 |
| Projected light time $x$ (s) | 396.67 | 14.62 |
| Eccentricity $e$ | 0.5840 | 0.0035 |
| Argument of periastron $\omega$ (degrees) | 63.03 | 0.33 |
| Periastron epoch $T_0$ (MJD, TDB) | 56996.0998 | 0.90 |

We converted the Gaia time scale to barycentric dynamical time (TDB).
For the orbital calculation we counted seconds from MJD 44244 and used
that coordinate on the barycentric time grid. This approximation neglects
the small offset between the TDB and GPS time origins.

At barycentric arrival time $t$ we evaluate the orbital phase at emission
time $t-R(t)$. The classical light travel delay depends on the eccentric
anomaly $E$ through

$$
E-e\sin E = 2\pi(t-T_0)/P_b,
$$

$$
R=x\left[\sin\omega\,(\cos E-e)+\sqrt{1-e^2}\cos\omega\sin E\right].
$$

We solve Kepler's equation directly. An expansion to first order in
eccentricity would be inaccurate here.

## 2. Searching the first two observing periods

We used the 4 kHz public strain from LIGO Hanford (H1) and Livingston
(L1) for the [fourth observing run](#ref-gwosc). The table gives the
selected GPS intervals with the end excluded. The first starts about
15 hours before formal O4a. The second includes part of the ER16
engineering run and ends about six days before the end of O4b. We use
“O4a+b” for these two intervals. We set aside O4c for a later test.

| Data | Start (s) | End (s) |
|---|---:|---:|
| O4a and adjacent data | 1368921600 | 1389456018 |
| ER16 and O4b | 1396417050 | 1421625600 |
| O4c before the commissioning break | 1422129869 | 1427553918 |
| O4c after the break | 1433689218 | 1447514533 |

We fixed the sky position, proper motion and parallax at the Gaia DR3
values. We corrected for the motion of the observatory, mixed each band
to baseband, low-pass filtered and resampled onto a uniform Solar System
barycentric grid at 64 complex samples per second. We left the binary
motion in these data. Fifteen overlapping products each supply a central
30.72 Hz band, called a tile. We stop the last tile at 500 Hz. Each
frequency belongs to one tile.

We divided each detector's series into complete 2.5-day segments, set
missing samples to zero and kept a separate live mask. We retained
segments with at least 10% live time. The 387 retained detector segments
were 68.05% live in aggregate. The two detector grids were offset by
4,295 s. We interleaved their midpoints in time order.

### How many orbits?

Orbital error changes the phase more rapidly at higher frequency. We
placed templates separately for each tile using a quadratic phase metric
([Dhurandhar & Vecchio 2001](#ref-dv), [Leaci & Prix 2015](#ref-lp)).
For each of 243 nominal windows over the data span, we removed a constant
and a linear trend from each phase derivative and formed the mean products
of the residuals. The final window absorbed the remaining fraction of a
segment. We averaged these matrices with equal weights, using the tile's
mixing frequency plus 32 Hz. Placement ignores gaps and antenna response.

In coordinates scaled by the five parameter uncertainties we diagonalized
this matrix. Along an eigenvector with eigenvalue $\lambda$ we divided
the interval from $-3$ to $+3$ into
$\max(1,\lceil6\sqrt{\lambda/0.2}\rceil)$ equal parts. Their midpoints
define the grid. A template's weight is the Gaussian mass of its cell.
The weights sum to 0.9866 in each tile. The 15 grids contain 6,716 templates in total.
By comparison, [Ball et al. (2026, §§IV and VI.2)](#ref-ball) estimate
template counts parameter by parameter from a frequency-bin metric and
sample orbital templates randomly from Gaussian priors while retaining
the epoch-propagation covariance between $P_b$ and $T_0$.

### What the tracker maximizes

For each orbit we removed the binary phase at the mixing frequency and
interpolated onto a uniform emission-time grid by cubic convolution
(see also [Singhal et al. 2019](#ref-singhal)). Padding the
Fourier transform to twice its length gives a spacing $\Delta f=1/432000$ Hz, or 2.315 µHz.
For each detector segment we divided the squared Fourier amplitude by
the live sample count. We estimated the local mean noise power from
the first grid template, taking medians in disjoint groups of 1,001 bins,
dividing by $\ln 2$ and interpolating in log power. All orbits share this
background. Write $Q_{ik}$ for the power divided by that mean for orbit
$i$ and segment $k$. Its noise scale is unity. This statistic omits the
daily modulation of the detector response.

We allowed a track to stay in the same frequency bin or move down. Across
a gap of $\Delta t$ seconds the largest allowed drop in bins was

$$
d=\left\lfloor10^{-11}\Delta t/\Delta f+1/2\right\rfloor .
$$

Rounding matters. A 2.5-day step permits a drop of one bin, equivalent to
$1.07\times10^{-11}$ Hz/s. A short gap between sites permits none.
The nominal spin-down scale thus sets a discrete rule. We allowed no
upward steps and assigned no penalty to any allowed transition.

For each endpoint $f$ we used a Viterbi recurrence
([Suvorova et al. 2016](#ref-suvorova)) to find the largest sum on each
orbit. Only then did we combine the orbits with their weights $w_i$,

$$
L(f)=\log\sum_i w_i\exp\left[\max_{f_K=f}\sum_{k=1}^K Q_{ik}(f_k)\right].
$$

The maximum runs over all permitted histories. Maximizing over tracks means that
$L$ cannot be interpreted as Bayesian evidence. The reported
O4a+b frequencies refer to the last active midpoint, GPS 1421359857.859375.

<div style="break-inside: avoid">

### Checking the grid against later measurements

[El-Badry et al. (2026)](#ref-eb26) published 14 velocities and updated
orbital summaries. We reconstructed the 15-parameter fit with the Gaia
DR3 covariance, parallax correction, stellar mass prior and an additional
velocity scatter. The public tables provide no posterior chains. Our
16th, 50th and 84th percentiles for 13 quantities agree with the reported
values to within 0.217 times the respective half-width between the outer
percentiles. Our draws give a mean $x$ of 414.61 s.

</div>

For each draw we found the nearest original template in the placement
metric. At least 19,960 of 20,000 draws in every tile fell within squared
metric distance 0.2. We included the 144 draws outside the grid's
three-standard-deviation box.

The result depends on the orbit model. We also drew 20,000 orbits from
the correlated [Gaia DR4](#ref-gaia) astrometric solution alone, with
no parallax correction and a dark companion. We chose the periastron branch consistent with the velocities and
solved the mass function for $M_2$ under three Gaussian priors on $M_1$. The table shows the
least well covered tile, 418.64–449.36 Hz, for all three.

| Stellar mass ($M_\odot$) | Mean $x$ (s) | Within 0.2 |
|---|---:|---:|
| $0.865\pm0.021$ | 370 | 89.4% |
| $0.950\pm0.050$ | 390 | 94.1% |
| $1.027\pm0.050$ | 407 | 96.5% |

Removing a linear phase trend allows an independent frequency adjustment
in every window. The actual tracker can reject those adjustments. The
percentages describe grid geometry and give no guarantee of recovered
power. We kept the original weights and injection population for O4a+b.

## 3. Which peaks advanced?

We retained the largest $L$ in each of 45,000 cells of width 0.01 Hz.
For comparisons within a tile we subtracted the median of $L$ over its
frequency bins and divided by 1.4826 times the median absolute deviation.
We call the result $z$. The correlated peaks have no Gaussian significance
scale.

We projected the [instrumental line and hardware injection catalogues](#ref-lines)
into the search frame using bounds on the observatory and binary Doppler
shifts. In this search we marked the frequency of each winning bin.
There were 12,817 peaks matching lines and 137 matching artificial signals
introduced at the detectors, with some overlap. The 32,067 remaining peaks
formed the reference set. Above the 449.36 Hz boundary every peak was
marked. We draw no O4a+b conclusion for that interval.

Within a tile with $n$ reference peaks we used the rank fraction

$$
p=\frac{1+\#\{j\ {\rm in\ reference}: z_j\ge z\}}{1+n}.
$$

The threshold $p\le30/32067$ controlled the follow-up workload. Ties
count against the peak. An unmarked peak counts itself, so its best
possible rank is $2/(n+1)$. A marked peak can reach $1/(n+1)$.
Only one unmarked peak per tile could qualify, and in the 295.76–326.48 Hz
tile even the best rank, $2/1970$, exceeds the threshold.

After removing hardware injections, 249 cells passed. We set aside 152
marked solely by persistent lines. Of the 97 left, 12 were the loudest
unmarked peaks in the 12 tiles where an unmarked peak could qualify.
The other 85 overlapped time-limited lines. We linked peaks at most 0.01 Hz
apart within a tile and followed the loudest member of each of 74 clusters.

<div style="break-inside: avoid">

### Repeating the search in parts of the data

We fixed the split rules internally on 31 July 2026 before inspecting
the split scores. We searched H1 alone, L1 alone, O4a with both sites
and O4b with both sites. Each split has its own normalization and final
midpoint. For a change of epoch $\delta t$ we searched between the two
predictions $f$ and $f-10^{-11}\delta t$, extending both ends by 50 µHz.
For O4a the resulting offsets run from $-50$ to $+369.68$ µHz. Landing
inside the window follows from how we chose the maximum.

</div>

We applied the following rules in order. A fall below threshold after a
time cut can also result from the lost exposure. The label alone cannot
identify a line.

| First applicable outcome | Clusters |
|---|---:|
| Below $z=3$ after removing catalogued times | 39 |
| One detector at least 5, the other below 3 | 22 |
| One period at least 5, the other below 3 | 4 |
| All four scores at least 3 and endpoint spread at most 420 µHz | 4 |
| Inconclusive | 5 |

The 420 µHz tolerance is a separate cut on the range of the four recovered
frequencies. The loudest unmarked peak, at 272.013072 Hz, had $z=67.29$.
Its scores were 83.66 in H1, 1.39 in L1, 86.21 in O4a and 2.35 in O4b.
Its origin remains uncertain. As a separate check after selection we
examined the strongest unmarked peak in the tile where the rank threshold
was unreachable. At 307.694863 Hz the two periods scored 1.02 and 7.37.
It fails the period comparison. We keep it outside the 74 clusters.

All four survivors overlap projected frequency windows of the Hanford
OM2 heater-driver comb, a regularly spaced family of spectral lines.
All four have stronger Hanford scores. At 104.226470 Hz a nearby stationary Hanford feature
makes residual contamination likely. The other three remain unexplained.

The splits reuse the data that selected the peaks. At 121 control cell
centres away from injections, none passed all four score thresholds.
At the actual maxima of 1,218 unselected, unmarked cells with $z\ge6$
away from the nine candidates, 30 passed. Selecting a loud bin before
testing it matters. The 74 clusters went through a different selection
and include peaks marked by lines. Applying the control rate to all 74
would mix those populations.

The choice of catalogue matters too. Applying the later whole-O4 list to
the same peaks leaves 31,935 unmarked. In the first tile the loudest
unmarked score falls from 11.76 to 3.98. Repeating selection gives 86
clusters, 13 with no member in the original set. We have no equivalent
follow-up for those 13 and retain the original catalogue for the results
below.

## 4. How strong a signal would beat the loudest peak?

We added 80 simulated signals per usable tile to the two detectors'
O4a+b baseband data. Each signal had a constant spin-down drawn uniformly
between $-10^{-11}$ and 0 Hz/s, an isotropic spin axis, random polarization
and initial phase, and an orbit drawn from the 2024 Gaussian model without
truncation. We drew amplitudes on a logarithmic scale and extended the
range to bracket 95% recovery. The frequencies were unmarked cell centres
at least 0.08 Hz apart and 0.2 Hz from tile edges. We avoided the loudest
1% by rank and guarded against nearby marked or loud cells.

The injected strain used the time-dependent response of each detector
and the ideal positive-frequency factor of one half. A separate real
cosine passed through the strain reduction gave a factor of 0.49965.
That check covers one test frequency. Direct baseband injections share
the search's orbital model and bypass strain reduction. We added all
80 signals in a tile together. In three comparisons with isolated
injections the fractional change in excess score was below 2%.

We counted a recovery when the largest $L$ within 50 µHz of the true
endpoint reached the loudest unmarked value in that tile before injection.
**This test ends before rank selection, clustering and split checks.**
The 13 estimates measure first-stage recovery and give no strain upper limit.
The low strain estimate near 311 Hz is compatible with the selection
gap in §3. A signal there can beat the original loudest peak even though
an unmarked peak cannot pass the rank cut.

We binned trials into ten equal intervals in log strain, fitted a
nondecreasing recovery fraction by isotonic regression weighted by bin counts and
interpolated in log strain to 95%. The following table gives the original
threshold peak and the fitted strain $h_{95}$ in units of $10^{-25}$.
The intervals are the 5th and 95th percentiles of 2,000 resamples of the
trials at fixed bin edges.

| Tile (Hz) | Orbits | Unmarked | Peak (Hz) | $z$ | $h_{95}$ | 90% interval |
|---|---:|---:|---:|---:|---:|---:|
| 50.00–80.72 | 15 | 2,729 | 75.030921 | 11.76 | 4.86 | 4.63–5.00 |
| 80.72–111.44 | 21 | 2,697 | 109.480840 | 5.18 | 1.41 | 1.32–1.49 |
| 111.44–142.16 | 36 | 2,486 | 118.726412 | 7.61 | 0.97 | 0.74–1.02 |
| 142.16–172.88 | 100 | 2,662 | 154.683312 | 9.25 | 1.02 | 0.67–1.07 |
| 172.88–203.60 | 144 | 2,476 | 193.536338 | 9.35 | 1.13 | 0.66–1.21 |
| 203.60–234.32 | 156 | 2,633 | 213.287183 | 15.22 | 1.26 | 1.00–1.37 |
| 234.32–265.04 | 210 | 2,373 | 250.231590 | 9.53 | 1.02 | 0.77–1.08 |
| 265.04–295.76 | 256 | 2,456 | 272.013072 | 67.29 | 2.53 | 1.86–2.63 |
| 295.76–326.48 | 432 | 1,969 | 307.694863 | 7.18 | 0.88 | 0.77–0.93 |
| 326.48–357.20 | 513 | 2,397 | 351.704414 | 9.68 | 1.01 | 0.57–1.18 |
| 357.20–387.92 | 630 | 2,332 | 372.481525 | 8.66 | 0.93 | 0.59–1.02 |
| 387.92–418.64 | 759 | 2,593 | 409.026822 | 9.65 | 1.15 | 0.94–1.28 |
| 418.64–449.36 | 792 | 2,264 | 433.420648 | 9.08 | 0.99 | 0.78–1.10 |
| 449.36–480.08 | 1,248 | 0 | — | — | — | — |
| 480.08–500.00 | 1,404 | 0 | — | — | — | — |

<div style="break-inside: avoid">

![Loudest scores and the spread of sensitivity estimates for the 13 calibrated tiles.](figures/sensitivity.png)

*Figure 1. Each point represents a tile. The 272 Hz peak raises the
strain needed to beat the background throughout its tile. The light bars
in B show the range of estimates obtained by varying the number of bins.
The shaded frequency range has no unmarked reference peaks.*

</div>

The median estimate is $1.02\times10^{-25}$. Repeating the fit with
5, 6, 8, 10, 12, 15 and 20 bins gives ranges 17–56% as wide as the
point estimates. The bootstrap holds the fit procedure, detector data
and loudest peak fixed. It omits calibration uncertainty and variation
between noise realizations. We therefore interpret the strains as
approximate measures of first-stage sensitivity. They supply neither
confidence upper limits nor a probability of eventual detection.

In a separate set of 640 injections in four tiles, 71 beat the first-stage
threshold and 69 of these passed the standard split tests. Across all
strengths 103 passed the splits. We centred the tests on the true
frequencies, which are unknown for real candidates.

A small follow-up illustrates why the distinction matters. In two tiles we
used a different reduction and filtered four-second samples. Only 36 of
131 unmarked peaks returned within one bin of the old frequency. We then
added 48 signals one at a time and repeated selection against the historical
background. Of 22 selected peaks, eight lay within 50 µHz of the true
endpoint. All eight survived, but the weakest had $z=11.92$, above all
nine cases carried into O4c. Widening the matching window to 200 µHz
after inspection gave 20 matches and 18 survivors. These trials cannot
measure selection efficiency for the weak candidates.

<div style="break-inside: avoid">

## 5. Did the peaks recur in O4c?

We tested the four survivors (S1–S4) and five inconclusive clusters
(I1–I5) before including O4c in any joint search. We also checked
272.013 Hz separately. We reused the 3,151 templates from the eight
relevant tiles, searching each detector separately and both together.
We applied the same change-of-epoch window as in §3.

</div>

Each O4c maximum was ranked against equivalent windows at 2,258–2,659
unmarked, unselected O4a+b peak frequencies in its tile. We excluded
frequencies within 0.03 Hz of the ten cases and within 0.2 Hz of a tile
edge. We used the same add-one rank formula. Recurrence in both detectors
required a joint rank fraction at most 0.005 and each single-detector
fraction at most 0.05. The smallest joint fraction was 0.192, at
118.726412 Hz. No single detector reached 0.005 either. In the separate
272.013 Hz check the fractions were 0.677 jointly, 0.505 in H1 and 0.043
in L1.

<div style="break-inside: avoid">

The table pairs each O4a+b peak with its split scores and its joint O4c
rank fraction. The cut column gives the O4a+b score after removing the
times associated with temporary lines. A dash means no cut applied.

| ID | O4a+b Hz | $z$ | H1 | L1 | O4a | O4b | Cut | O4c $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | 104.226470 | 5.06 | 5.79 | 3.77 | 4.12 | 6.12 | 4.62 | 0.453 |
| S2 | 109.744306 | 6.09 | 4.46 | 3.46 | 5.84 | 3.87 | 5.83 | 0.676 |
| S3 | 172.950153 | 8.56 | 5.42 | 3.75 | 3.99 | 7.57 | 8.87 | 0.771 |
| S4 | 345.841516 | 9.39 | 4.90 | 3.17 | 5.02 | 5.07 | 8.99 | 0.203 |
| I1 | 118.726412 | 7.61 | 4.62 | -0.24 | 4.05 | 5.66 | — | 0.192 |
| I2 | 339.298618 | 8.92 | 3.13 | 2.80 | 5.48 | 6.94 | 8.37 | 0.414 |
| I3 | 372.481525 | 8.66 | 0.50 | 3.87 | 7.79 | 3.85 | — | 0.641 |
| I4 | 409.026822 | 9.65 | 2.00 | 2.38 | 6.89 | 3.21 | — | 0.380 |
| I5 | 433.420648 | 9.08 | 2.18 | 1.15 | 4.04 | 5.43 | — | 0.714 |

</div>

<div style="break-inside: avoid">

![Joint O4c ranks of the nine candidates and injection recovery under three orbital populations.](figures/recurrence.png)

*Figure 2. Smaller fractions in A indicate louder O4c peaks. The labels
give O4a+b frequencies. In B even the largest measured recovery fraction
falls far below the required lower bound. Each row in B compares the same candidate under three orbit models.*

</div>

We fixed the criteria and measured recovery before inspecting the candidate
scores. We required at least 30 trials and a one-sided 95% Wilson lower
bound of at least 80% on joint recovery in each of three orbital populations
before interpreting non-recurrence as evidence against persistence.

We continued strong O4a+b injections ($z\ge20$) into O4c. At their original
amplitudes all 351 cleared the joint threshold. For a candidate with score $z_c$ and an injection with score $z_i$ in O4a+b,
we multiplied the injected amplitude by $\sqrt{(z_c-1)/z_i}$.
Subtracting one unit allowed for upward fluctuations in the selected peaks.
We repeated this calculation with draws from the 2026 reconstruction and
a mixture of the three DR4 mass assumptions. For a changed orbit we
scaled the denominator by $(1-m_{\rm new})/(1-m_{\rm old})$ using the
estimated nearest-template mismatches, omitting new mismatches over 0.5.

Only 123 of 1,359 reduced-amplitude trials cleared the joint threshold
alone. The additional single-detector cuts apply to the observed peaks.
The best group recovered
11 of 40. Some groups reuse injection frequencies. The assumed square-law
scaling is uncertain at low scores, and we lack O4a+b measurements at
those reduced strengths. There is no basis here for excluding a persistent
signal at any of the nine frequencies.

## 6. An exploratory search across O4

A signal could be too weak to stand out in O4c alone. We therefore searched
all four intervals together, reusing the independent test data. We
changed the orbit bank and fitted the daily detector response. We had
already inspected earlier rankings when we revised the statistic and
the treatment of lines. We have no calibrated strain sensitivity for
this exploratory search.

<div style="break-inside: avoid">

### Fitting the daily response

Earth's rotation modulates a continuous wave and can move the largest
Fourier peak to a sidereal sideband. We fitted the two antenna responses
before choosing the frequency track. In each detector and block we
orthonormalized the responses on the live samples, then summed the squared
Fourier projections in the $r$ measured modes to obtain $P$. The contribution
was $(P/B-r)/\sqrt r$, where $B$ is the local mean noise power from the
unweighted data. We weighted this by integrated antenna sensitivity divided
by $B$ and normalized the sum by the root sum of squared weights at the
endpoint. Each detector and block had independent complex amplitudes.

</div>

We compared this method with tracking Fourier power and then correcting
the daily offset. In 864 paired injections across six selected neighbourhoods,
the median absolute track error over 300 midpoints was within one bin
in 377 trials with the response fit and 225 with the earlier method. The
new fit retained all 225 successes. These narrow-band trials measure
frequency recovery in those neighbourhoods.

The detectors shared a barycentric clock and one frequency per 2.5-day
block. Before line cuts, 265 of 300 occupied blocks had both sites.
The retained exposures were 431 days at Hanford and 515 at Livingston.
We rebuilt the metric using live-time weights and the narrower 2026
reconstruction. Including the 2024, 2026 and DR4 means gave 5–21 orbits
per tile. We took the maximum over both tracks and orbits.

<div style="break-inside: avoid">

### Selecting three tracks for phase tests

We marked entire cells using the whole-O4 catalogue, allowing for drift.
Initially 32,024 cells were clear. Hanford suspension resonances marked
the whole upper end of the survey. We removed affected Hanford times
and recomputed the tracks. Where the catalogue gave no reliable end time
we used Livingston alone. This restored 3,249 two-site cells and 676
Livingston-only cells. Of the 35,949 now eligible, 3,798 lie at or above
449.36 Hz. We excluded 9,051 cells.

</div>

<div style="break-inside: avoid">

We ranked the 35,273 two-site cells separately from Livingston alone.
Within each tile we fitted a quartic trend to alternating 0.64 Hz intervals
and scored the intervening intervals, then reversed the roles. Five
iterations rejected residuals beyond three robust scales from the fit.
We centred and scaled the held-out residuals using the reference median
and 1.4826 times its median absolute deviation.

</div>

We selected the two highest two-site scores over the grid and the highest
on the fixed 2026 mean orbit, which has its own background. We then
filtered the data near each endpoint, keeping one complex sample every
four seconds and trimming 40 s at the edges of uninterrupted stretches.

| Endpoint (Hz) | Orbit choice | Score | Site $p$ | Growth $p$ | Smooth $p$ |
|---|---|---:|---:|---:|---:|
| 483.335583 | Grid | 6.84 | 0.312 | 0.222 | 0.722 |
| 333.580345 | Grid | 6.49 | 0.282 | 0.044 | 0.039 |
| 423.485917 | Fixed mean | 6.67 | 0.711 | 0.836 | 0.249 |

As a control we also ranked the same 35,273 cells without an orbital
correction. The top scores were 6.93 and 6.49, comparable to 6.84 and
6.49 on the orbit grid. In the 333.58 Hz cell the fixed 2026 mean
orbit scored −0.015. These comparisons give context for the rankings.
They do not calibrate the survey's false-alarm probability.

The last three columns give individual conditional ranks. We measured
three different aspects of the phase.

1. **Site agreement.** We compared the detectors' complex projections on
   the selected track using their cross term in a common polarization
   fit. We rotated Livingston relative to Hanford independently by block.
2. **Growth with duration.** We integrated the linearly interpolated track
   across midpoints, including the elapsed time in gaps. We fitted common
   polarization amplitudes in groups of blocks and took the largest
   standardized excess over durations of 5 to 640 days in factors of two
   and the full 910-day clock. We rotated both sites together by block
   and repeated the choice of duration.
3. **Smooth spin-down.** We fitted one pair of complex polarization
   amplitudes across both sites and the full run. We varied the endpoint
   by up to 50 µHz, the constant derivative over the original injection
   range and $x$ by up to $32/f$ seconds for frequency $f$ in Hz. We
   rotated 40-day intervals independently at each site. This preserved the
   initial screening scores. Each trial repeated the maximum over the
   surviving templates from both 2.5-day and 10-day starts.

We applied each rotation to all three frequencies and took their maximum
again. All three observed maxima came from the 333.58 Hz band.

| Test | Rotations matching or exceeding the maximum | Conditional $p$ |
|---|---:|---:|
| Site agreement | 31,190 / 49,999 | 0.62382 |
| Growth with duration | 1,254 / 9,999 | 0.1255 |
| Smooth spin-down | 132 / 1,999 | 0.0665 |

<div style="break-inside: avoid">

![Track and constant-spin-down fit at 333.58 Hz and phase agreement versus coherent duration.](figures/tracks.png)

*Figure 3. Both frequency histories use the selected orbit's coordinates.
The smooth fit and the selected track agree within a bin at only two of
300 midpoints. The growth test follows the blue track and peaks at 80 days.*

</div>

A continuous refinement of the smooth fit at 333.58 Hz gave twice the
log likelihood ratio $2\mathcal F=48.77$. We used the grid maximum for
the rank comparison. The smooth fit lies a median 180.5 µHz from the
power track. The two small individual ranks therefore describe different
frequency histories.

In a separate five-day fit we allowed the orbit, endpoint and path to
change again. We rotated the second half of each five-day interval. In
the data, 108 of 127 rotations matched or exceeded the 333.58 Hz score,
giving an add-one rank of 109/128. Taking the maximum standardized score
across the three bands gave 54/128 ($p=0.422$). Injections at
$h_0=4\times10^{-26}$ and $1.2\times10^{-25}$ each gave a three-band
rank of 1/128.

The smallest three-frequency rank, corrected for three tests by the
Bonferroni method, is 0.1995. These comparisons assume the rotated
phases are exchangeable under noise. Persistent lines can violate that
assumption. The correction covers site agreement, growth and smooth
spin-down at the three selected frequencies. It excludes the separate
five-day check and earlier exploratory choices and supplies no
survey-wide false-alarm probability.

<div style="break-inside: avoid">

## 7. Conclusions and reproducibility

The measured orbit makes a search over hundreds of hertz feasible even
without a spin ephemeris. The strong excess near 272 Hz failed the detector
comparison. None of the nine weaker peaks met the O4c recurrence
criteria. The injection results leave persistence unresolved. The
all-O4 phase tests were consistent with noise. The nature of the
companion remains open.

</div>

The injection study leaves one important question unanswered. How often
would a signal that beats the original loudest peak survive selection? A repeat search could reserve the loudest unmarked peak in
every usable tile and carry isolated injections through the same selection,
line cuts and follow-up as the data. This would also test the effect of using the measured peak frequency
in place of the true endpoint.

The [public reproduction guide](https://github.com/thandal/gravid/blob/main/articles/j2145-o4/README.md)
shows how to rebuild the template grids, peak selections,
sensitivity fits and phase comparisons from the released measurements.
The original reduced O4a+b data survive only in part. Of 3,030 inputs
listed in the later processing record, 30 could be verified against saved
bytes. The earliest jobs also lack a complete executable environment record.
The release therefore supports analysis from the retained measurements.
It cannot reproduce the original strain reduction byte for byte.

<div style="break-inside: avoid">

## Acknowledgments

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
Japan, National Research Foundation (NRF) and Ministry of Science and ICT
(MSIT) in Korea, Academia Sinica (AS) and National Science and Technology
Council (NSTC) in Taiwan.

This work has made use of data from the European Space Agency (ESA)
mission [Gaia](https://www.cosmos.esa.int/gaia), processed by the Gaia
Data Processing and Analysis Consortium
([DPAC](https://www.cosmos.esa.int/web/gaia/dpac/consortium)).
Funding for DPAC has been provided by national institutions, in particular
the institutions participating in the Gaia Multilateral Agreement.

</div>

<div style="break-inside: avoid">

## References

<a id="ref-ball"></a>Ball, M., Bussières, S., Mirasola, L., et al. (2026). *Search Method for Continuous Gravitational Waves from Rotating Neutron Stars in Highly Eccentric Wide Orbits*. [arXiv:2611.14197](https://arxiv.org/abs/2611.14197).

<a id="ref-covas"></a>Covas, P. B., Papa, M. A., and Prix, R. (2025). *Search for Continuous Gravitational Waves from Unknown Neutron Stars in Binary Systems with Long Orbital Periods in O3 Data*. [ApJ 985, 192](https://doi.org/10.3847/1538-4357/adcc2b).

<a id="ref-dv"></a>Dhurandhar, S. V., and Vecchio, A. (2001). *Searching for continuous gravitational wave sources in binary systems*. [Physical Review D 63, 122001](https://doi.org/10.1103/PhysRevD.63.122001).

<a id="ref-eb24"></a>El-Badry, K., et al. (2024). *A population of neutron star candidates in wide orbits from Gaia astrometry*. [The Open Journal of Astrophysics](https://doi.org/10.33232/001c.121261).

<a id="ref-eb26"></a>El-Badry, K., et al. (2026). *Spectroscopic follow-up of compact object binary candidates from Gaia DR3: White dwarfs, neutron stars, black holes, and the parallax zeropoint*. [The Open Journal of Astrophysics](https://doi.org/10.33232/001c.172274). [Tables used for the reconstruction](https://arxiv.org/abs/2608.06453v1).

<a id="ref-gaia"></a>European Space Agency, Gaia. [Data Release 3](https://www.cosmos.esa.int/web/gaia/dr3) and [Data Release 4](https://gaia.aip.de/files/cms/data/gdr4/). Non-single-star solutions for source 1801110822095134848.

<a id="ref-gao"></a>Gao, S.-J., et al. (2025). *Search for Radio Pulsations from Neutron Star Candidates in Detached Binaries*. [arXiv 2511.20242](https://arxiv.org/abs/2511.20242).

<a id="ref-gwosc"></a>Gravitational Wave Open Science Center. Public data releases for [O4a](https://doi.org/10.7935/kt51-6n86), [O4b](https://doi.org/10.7935/8emv-ag54) and [O4c](https://doi.org/10.7935/gjj2-bd05). LIGO, Virgo and KAGRA collaborations, accompanying papers for [O4a](https://doi.org/10.3847/1538-4357/ae211e), [O4b](https://arxiv.org/abs/2605.27090) and [O4c](https://arxiv.org/abs/2612.24172).

<a id="ref-lp"></a>Leaci, P., and Prix, R. (2015). *Directed searches for continuous gravitational waves from binary systems: Parameter-space metrics and optimal Scorpius X-1 sensitivity*. [Physical Review D 91, 102003](https://doi.org/10.1103/PhysRevD.91.102003).

<a id="ref-lines"></a>LIGO. Instrumental lines for [O4a+b, T2500212-v2](https://dcc.ligo.org/T2500212/public) and [O4, T2600154-v1](https://dcc.ligo.org/LIGO-T2600154/public). [O4 pulsar hardware injections, T2500198-v3](https://dcc.ligo.org/T2500198/public).

<a id="ref-singhal"></a>Singhal, A., et al. (2019). *A resampling algorithm to detect continuous gravitational-wave signals from neutron stars in binary systems*. [Classical and Quantum Gravity 36, 205015](https://doi.org/10.1088/1361-6382/ab4367).

<a id="ref-suvorova"></a>Suvorova, S., et al. (2016). *Hidden Markov model tracking of continuous gravitational waves from a neutron star with wandering spin*. [Physical Review D 93, 123009](https://doi.org/10.1103/PhysRevD.93.123009).

</div>
