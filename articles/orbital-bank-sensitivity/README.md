# When does an orbital template bank improve continuous-wave sensitivity?

[Article](article.md) · [PDF](article.pdf) · [Bibliography](references.bib) ·
[Analysis](../../scripts/timing/j1400_bank/) · [Saved measurements](../../scripts/timing/j1400_bank/results/)

The [O4ab study](../o4ab-binary-targets/) asks how many orbits suffice to
limit coherent power loss. This study asks which search recovers signals
at lower amplitude once the noise threshold includes every template.
J1400−1431 is a simulation at fixed frequency and spin-down. The
[J0437 study](../j0437-one-orbital-template/) reports the strain search.

## Check the tables and redraw the figures offline

Run from the repository root with Python 3.10 or later. The table check
uses NumPy and SciPy. For plots and tests also install Matplotlib and
pytest, available in the [dev extra](../../README.md#install).

```bash
bank=scripts/timing/j1400_bank
(cd "$bank" && sha256sum -c inputs.sha256)
python "$bank/replay.py"
python "$bank/figures.py"
python -m pytest -q tests/test_j1400_placement.py tests/test_j1400_detection.py
```

This uses the files in the checkout. No strain, timing installation or
network access is needed. The replay verifies the shared offsets and
covariance, recomputes loss percentiles, paired differences and standard
errors, interpolates the direct detection curves and places banks from
the saved metrics. The tests check the thresholds for identical and
independent filters and compare a correlated pair with direct numerical
integration down to a false-alarm probability of 10⁻⁸. The replay reports
the saved maximum central losses for Table 4 and interpolates the crossings
in Figure 3. Use `figures.py --out-dir DIR`
to write the four PNGs elsewhere.

At a false-alarm probability of 0.01, the free fit gives average amplitude
penalties of 2.07% for one template and 3.88% for the bank. For the 5% of
orbits with the greatest best-fit loss these become 10.35% and 4.49%.
Table 2 subtracts the two unrounded ratios within each batch. A positive
difference means the bank costs sensitivity. The errors measure variation
across ten independent batches under the specified timing and noise models.

## Where the numbers come from

Paths in this table are relative to [the bank directory](../../scripts/timing/j1400_bank/).
Each analysis script writes a JSON file of the same name under `results/`.

| Article | Calculation | Saved measurements |
|---|---|---|
| Figure 1 and Table 2 | `conditional.py` samples noise conditional on a threshold crossing and integrates one noise component for detection | `conditional.json` contains seeds, all batches and summaries for `free`, `interval` and `symmetric` |
| §§2.1–2.3 | `physical_bounds.py` updates the covariance, `leading_directions.py` identifies the leading phase changes and `budget_check.py` checks spacing at a cell corner | `physical_bounds.json`, `leading_directions.json`, `budget_check.json` |
| Figure 2 and Table 1 | `draw_losses.py` and `exact.py` evaluate 8,192 orbits using full ELL1 delays | `draw_losses.json` and `placement_draws.npz` with both loss arrays and the first 2,000 projected positions |
| §2.4 | `observing_times.py` repeats the draws using the public observing intervals. `later_orbit.py` converts and tests the Nançay solution | `observing_times.json`, `later_orbit.json` |
| Table 3 and §3.4 | `detection.py` draws unconditioned noise and checks the filter outputs against time series | `detection.json`, including the probability curves and direct checks at 0.01 and 0.0001 |
| Table 4 | `template_counts.py` calculates each metric, searches the boundary and calls `placement.py` | `template_counts.json` contains the spans, eigenvalues, bounds and sampled checks |
| Figure 3 | `scaled_errors.py` multiplies all timing errors by the same factor and places a new bank at each scale | `scaled_errors.json` contains eight simulations and the intervals bracketing the crossings |

The 12-template calculation uses the saved O4ab metric on 131,072 times.
For the constrained comparison, the interval pair uses derivatives at the
original centre. The symmetric pair uses derivatives at the updated centre
as in the [O4ab replay](../o4ab-binary-targets/README.md). Their bounds
with the phase reserve are 2.994% and 2.552%. Both use the same updated
timing distribution. Table 4 independently recomputes each span on 16,384
times. Its central loss is a numerical maximum over 4,096 random directions
and both signs of each coordinate axis, refining the best four directions.

## Rerun the J1400 simulations

Use a C++ compiler and the TEMPO2 library, headers and runtime data in
`.conda/` or set `J1400_TEMPO2_PREFIX` to their installation prefix.
The calculations used TEMPO2 2024.12.1, NumPy 1.26.4 and SciPy 1.17.1.
The following commands keep the distributed results intact. Without
`J1400_RESULTS` the scripts write directly into the tracked results folder.

```bash
set -e
bank=scripts/timing/j1400_bank
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1
export J1400_WORK="$PWD/results/timing/j1400_bank"
export J1400_RESULTS="$J1400_WORK/rerun"
mkdir -p "$J1400_RESULTS"
bash "$bank/build.sh"
for step in conditional detection draw_losses later_orbit observing_times \
            leading_directions budget_check physical_bounds template_counts scaled_errors
do
    python "$bank/$step.py" > "$J1400_WORK/$step.log"
done
python "$bank/replay.py"
python "$bank/figures.py" --out-dir "$J1400_WORK/figures"
unset J1400_RESULTS J1400_WORK
```

Run `conditional.py` alone after the build to repeat Figure 1 and Table 2.
The full loop includes 20 million noise draws per bank for Table 3 and
banks of up to 7,114 templates for Figure 3. The last step can take tens
of minutes. For Figure 3 up to $s=2$ we draw four million
noise vectors for the thresholds and eight noise draws per orbit for detection.
For the larger banks we reduce these counts, reaching 380,469
noise vectors and one draw per orbit at $s=4$.

Compare numerical results at the precision reported in the article.
Linear algebra libraries can change the signs of eigenvectors or
the particular noise realization. The scale study also records elapsed time.

## Timing inputs and observing intervals

[common.py](../../scripts/timing/j1400_bank/common.py) reads the central
model, fitted shift and covariance, and the released Nançay model from
[the O4ab directory](../../scripts/timing/o4ab_targets/). The replay
compares the physical bank offsets with `results/lofar_offsets.csv`
there. The checksum list covers all four shared files and seven local
inputs. To recreate the fit from pulse arrival times, follow the
[O4ab guide](../o4ab-binary-targets/README.md) through `reproduce.sh`.
Three more products of that run are kept here.

| Under `results/timing/o4ab_targets/lofar/` | Under `scripts/timing/j1400_bank/inputs/` |
|---|---|
| `bank_efficiency/uniform_slabs_bank.npz` | `lofar_bank.npz` |
| `lofar_fit/bootstrap_results.json` | `lofar_bootstrap.json` |
| `lofar_fit_fixed_lvk/native.par` | `lofar_fit_nancay_orbit.par` with trailing spaces removed |

The four files in [inputs/segments](../../scripts/timing/j1400_bank/inputs/segments/)
contain GWOSC DATA intervals for H1 and L1 in O4a and O4b. The
[observing-time results](../../scripts/timing/j1400_bank/results/observing_times.json)
record the timeline URLs, GPS limits and checksums. These are calendars,
so the J1400 calculations never read detector strain.

## J0437 control and the correction in §5

Figure 4 uses [loss_curves.json](../../scripts/timing/binary_model/loss_curves.json).
The [model checks](../../scripts/timing/binary_model/) include the linear
metric in `model_validation.json`, the joint tests in `uncertainty_crosscheck.json`,
the corner study in `corner_scaling.json` and the ascending-node offsets in
`node_check.json`. The last file compares PINT, TEMPO2 and LALSuite at
13,056 shared barycentric samples. The test at squared radius 16 gives
a counterexample to treating the largest linear variance as a bound on
the full model.

To repeat these comparisons, install the `cwinpy` extra, keep TEMPO2 in
`.conda/` and restore the 102 reduced strain files using the archive and
checksums in the [J0437 guide](../j0437-one-orbital-template/README.md).
The following commands refresh the saved checks and Figure 4.

```bash
python scripts/timing/validate_j0437_uncertainty.py
python scripts/timing/validate_j0437_uncertainty.py --node-check
python scripts/timing/j0437_corner_scaling.py
python scripts/timing/j0437_loss_curves.py
python scripts/timing/j1400_bank/figures.py j0437
```

[model_correction.json](../../scripts/timing/binary_model/model_correction.json)
preserves an earlier reconstruction of the 15 templates and their recovered
power. Its legacy search inputs are outside this release. The corresponding
recovery amplitude is withdrawn. Use the companion study for the corrected
strain analysis.

## Build the PDF

The [repository build script](../../scripts/build_article_pdf.cjs) uses
Node.js, the VS Code Markdown PDF extension (`yzane.markdown-pdf`) and
Chrome or Chromium. Run it from the repository root.

```bash
node scripts/build_article_pdf.cjs articles/orbital-bank-sensitivity/article.md
```
