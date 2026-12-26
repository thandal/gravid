# A search for continuous gravitational waves from the unseen companion of J2145+2837

[Read the article](article.pdf) · [Manuscript](article.md) · [References](references.bib) · [Analysis code](../../scripts/search/j2145/) · [Measurements](../../results/j2145_search/)

This analysis has three parts. The O4a+b search defines the original peaks
and estimates the strain needed to beat the loudest unmarked peak in each
tile. The O4c test asks whether nine of those peaks recur in new data.
The exploratory search uses all three periods and a different statistic.
Only the first part has a strain sensitivity estimate.

## Reproduce the article

Run these commands from the repository root with Python 3.10 or later.
The calculation runs offline after installation. No detector data download,
GPU, TEMPO2 or timing software is needed.

```bash
python -m pip install -e ".[dev]"
(cd results/j2145_search && sha256sum -c SHA256SUMS)
OPENBLAS_NUM_THREADS=1 python -m scripts.search.j2145.reproduce \
    --json /tmp/j2145.json --figures /tmp/j2145-figures
python -m pytest -q tests/test_tracking.py tests/test_j2145.py
```

The [driver](../../scripts/search/j2145/reproduce.py) compares intermediate
calculations with the saved results. It stops on disagreement. Omit
`--json` to print the numbers. Omit `--figures` to skip plotting. Setting
the BLAS thread count to one speeds up the small matrix calculations.
The numerical report includes the alternative bin counts, bootstrap
crossings, control counts, individual ranks and joint phase tests.
For O4c, `recovered` counts reduced injections clearing the joint
threshold alone. The extra site cuts apply to the observed subjects.
In `survey`, `isolated_leaders` gives the no-orbit controls and
`fixed_2026_z` gives the fixed-mean score in each grid leader's cell.

To update the three article figures, set `--figures articles/j2145-o4/figures`.
Build the PDF using the repository's [renderer](../../scripts/build_article_pdf.cjs)
with the Markdown PDF extension for VS Code and Chromium installed.

```bash
node scripts/build_article_pdf.cjs articles/j2145-o4/article.md
```

## Where reproduction starts

The release contains the orbital inputs, search grids, measured maxima,
split measurements, injection trials, phase projections and rotation
results. It omits the raw and reduced strain, the full frequency maps and
the distributed search infrastructure. The first generation of search
jobs did not preserve every executable environment. Only 30 of the
3,030 consumed O4a+b products could be matched to surviving bytes.
[The later input ledger](../../results/j2145_search/o4ab/reduced_inputs.json)
lists all 3,030 SHA-256 digests. A different reduction exists for the
narrow-band checks. Its peaks can move by many frequency bins.

During preparation we checked the retained peak table against all 15
original merged O4a+b maps. Re-extracting the 45,000 cells and the 39,936
sets of split maxima reproduced their original arrays. Replaying the 61
O4c runs from their maps reproduced the controls, trial counts and subject
scores. We also compared the all-O4 orbit-grid and mean-orbit maxima with
the 15 initial maps and three time-cut reruns. The public calculation
starts with the resulting measurements. The digests of the larger inputs
are provenance records. The checksums in `SHA256SUMS` cover only the
files distributed here.

Two sets of O4a+b injections survive in different forms.
[The processing records](../../results/j2145_search/o4ab/provenance.json)
distinguish them. The 95% sensitivity fit uses the later set of 80 signals
per tile. We matched its 13 manifests to the plan and the trial table.
The full injected spectra for that set were unavailable, so the public
fit starts at each recorded window maximum. The earlier set used 160
signals per tile. For the four tiles used in the split calibration we
checked all 640 joint maxima against those earlier spectra.

[gravid/tracking.py](../../gravid/tracking.py) gives CPU implementations
of the baseband signal, binary resampling, zero-padded power, noise
estimate, bounded frequency tracker, orbit combination and antenna
statistic. These operate on supplied sky-corrected data, live masks and
detector responses. They do not reconstruct those inputs. The phase
analysis uses the same tracker to recover three paths from saved score
arrays. [Kernel tests](../../tests/test_tracking.py) include a circular
orbit with an independently specified propagation delay and a comparison
with exhaustive path enumeration.

## Results and inputs

File names below are relative to [results/j2145_search](../../results/j2145_search/).
Python modules are in [scripts/search/j2145](../../scripts/search/j2145/).
The report keys follow the three searches. Frequency cells start at
50 Hz, have width 0.01 Hz and are indexed from zero. The right edge is
excluded. All orbit arrays use period in seconds, projected light time
in seconds, eccentricity, periastron angle in radians and periastron
epoch in seconds from MJD 44244, in that order.

| Article result | Calculation | Saved inputs or comparison |
|---|---|---|
| §§1–2. Companion orbit and velocity sign | [orbits.py](../../scripts/search/j2145/orbits.py), `search_orbit` and `velocity_check` | `orbit/orbit_2024.json`, `orbit/gaia_dr3.csv`, `orbit/J2145+2837.par` |
| §2. Placement, 6,716 templates and coverage | `geometry` with [window_metric](../../gravid/orbital_metric.py) and [nodes_metric](../../gravid/posterior.py) | `o4ab/tiles.json`, `orbit/templates.npz`, `orbit/draws_2026.npz`, `orbit/verification_2026.json`, `orbit/gaia_dr4.csv`, `orbit/masses_dr4.csv` |
| §3. Marks, rank floor, selection and later catalogue | [lines.py](../../scripts/search/j2145/lines.py) and [first_stage.py](../../scripts/search/j2145/first_stage.py), `annotate` and `select` | `o4ab/maxima.npz`, `o4ab/mask.json`, `o4ab/O4*lines*.csv`. The last raw transform extends past 500 Hz. Its owned cells stop at 500 Hz. |
| §§3, 5. Cluster table, four splits, time cuts, controls and 307.69 Hz check | `consistency`, `classify` and `window` | `o4ab/clusters.csv`, `o4ab/splits.npz`, `o4ab/checks.json`. The last file includes the rule date and the separate cell-centre controls. `o4ab/lines.json` records the exploratory line measurements. |
| §4 and Fig. 1. Loudest peaks and 95% recovery | `efficiency` with [upper_limit.py](../../gravid/upper_limit.py) | `o4ab/injections.csv`, `o4ab/sensitivity.csv`. The seed for each 2,000-trial bootstrap is 214595 plus the tile index. |
| §4. Split calibration, transfer, packing and alternate reduction | `consistency` and `pilot` | `o4ab/split_calibration.csv`, `o4ab/checks.json`, `o4ab/pilot.json` |
| §5 and Fig. 2. O4c recurrence and recovery | [followup.py](../../scripts/search/j2145/followup.py), `recurrence` | `o4c/inputs.json`, `o4c/controls.npz`, `o4c/subjects.json`, `o4c/injections.csv`, `o4c/unscaled.csv`. Join the original injection by tile and injection number. |
| §6. All-O4 live intervals, banks and whole-cell masks | [survey_inputs.py](../../scripts/search/j2145/survey_inputs.py) | `all_o4/inputs.json`, `all_o4/ssb_lines.json.gz`, whole-O4 catalogues. The projected line rows give period index, site, lower and upper barycentric frequencies, detector frequency and description. |
| §6. Paired injections and ordering across the survey | `paired`, `survey` and `detrend` in followup.py | `all_o4/paired.csv`, `all_o4/survey.csv.gz`. The paired errors are in µHz. Columns beginning with `prior_` refer to the search before the time cuts. |
| §6 and Fig. 3. Paths and phase tests | [phase.py](../../scripts/search/j2145/phase.py) | `all_o4/phase.json`, `all_o4/tracks.csv`, `all_o4/{43333,28358,37348}.npz`, `all_o4/five_days.json` |
| All figures | [plot.py](../../scripts/search/j2145/plot.py) | The verified report and `all_o4/tracks.csv` |

### Reading the search files

- In O4a+b and O4c, `logz` denotes the orbit-weighted profile score
  $L$. The field `robust_z` is the scaled deviation from the tile median.
  The empirical ranks include ties. The two O4a+b tiles with no reference
  have missing ranks. Split windows use each run's own frequency epoch.
- The O4c trials retain the injected orbital parameters and both mismatch
  estimates when changing the orbit. These estimates used the nominal
  610-day planning window. They affect only the amplitude scaling. The
  geometric coverage calculation uses the executed windows instead.
- In the all-O4 packets `k` indexes occupied blocks by detector and
  `clock` lists each occupied block once. Column zero of `score` is the
  chosen endpoint. `m` contains response Gram matrices. The two complex
  projections in `y` retain the relative site phases and those in
  `wave` include phase propagation along the track. `smooth_y` holds
  the projections at the refined constant-spin-down fit.
- The code regenerates the site and growth rotations from those projections.
  For the smooth fit it checks the refined likelihood and ranks the
  original grid maximum against the stored 1,999 trial maxima in
  `independent`. The five-day comparison uses 128 maxima per band,
  including the unrotated case first. Each row under `five_days` records
  `h0`, `kind` (data or injection), the three-band rank in `family` and
  individual ranks by `subject`. Only the zero-amplitude row reports the
  data alone. The survey subjects are cell IDs, including 28358 at
  333.58 Hz. Repeating the waveform searches would require filtered strain.

### Optional independent orbit fit

The default calculation uses 20,000 correlated samples from our
reconstruction of the [2026 fit](https://arxiv.org/abs/2608.06453v1).
To refit the 15-parameter Gaia DR3 solution and 14 radial velocities,
install the optional sampler and give it a new output file.

```bash
python -m pip install emcee==3.1.6
OPENBLAS_NUM_THREADS=1 python -m scripts.search.j2145.reconstruct /tmp/j2145-orbit.npz
```

[reconstruct.py](../../scripts/search/j2145/reconstruct.py) uses the DR3
catalogue covariance and the velocities, parallax correction, luminous
mass prior and published quantiles in `orbit/elbadry2026.json`. It runs
64 walkers for 1,500 burn-in and 3,000 production steps. The saved
verification reports the autocorrelation estimates and the comparison
with 13 published quantities. The fresh fit writes a separate archive
and leaves the article's comparison samples unchanged. Exact chains can
depend on the numerical libraries. The archived fit used NumPy 1.26.4.

### Data sources

The [manuscript references](article.md#references) link to the orbit
papers, Gaia catalogues, LIGO line and hardware-injection lists and the
public strain releases. The selected GPS intervals are in §2. The
[GWOSC O4a](https://gwosc.org/O4/O4a/), [O4b](https://gwosc.org/O4/O4b/)
and [O4c](https://gwosc.org/O4/O4c/) releases provide the original
4 kHz data. The local measurement files preserve the original catalogue
versions and the derived Doppler bounds needed for each comparison.
