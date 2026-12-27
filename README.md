# gravid

Code and results for continuous gravitational-wave searches of binary
pulsars and neutron-star candidates, published article by article.

## Articles

| Article | Folder |
|---|---|
| Radio timing supports one orbital template for PSR J0437−4715 in LIGO O4a | [`articles/j0437-one-orbital-template/`](articles/j0437-one-orbital-template/) |
| Reassessing binary pulsars for the O4ab narrowband search | [`articles/o4ab-binary-targets/`](articles/o4ab-binary-targets/) |
| A search for continuous gravitational waves from the unseen companion of J2145+2837 | [`articles/j2145-o4/`](articles/j2145-o4/) |
| When does an orbital template bank improve continuous-wave sensitivity? | [`articles/orbital-bank-sensitivity/`](articles/orbital-bank-sensitivity/) |

Each article folder holds the text, the PDF, a bibliography and a README
that maps the results to the analysis code and saved measurements.
The [J2145 reproduction guide](articles/j2145-o4/README.md) explains
which steps can be rerun from the surviving data. The [orbital bank
guide](articles/orbital-bank-sensitivity/README.md) includes an offline
check of the four tables using the saved simulations.

## Layout

| Path | Contents |
|---|---|
| `articles/` | one folder per article |
| `gravid/` | the Python library the analyses import |
| `scripts/` | search scripts, and under `scripts/timing/` one folder per timing analysis with its code and small saved results |
| `results/` | saved search outputs |
| `tests/` | tests of the library |

Bulk outputs (`results/timing/`), downloaded radio data and the reduced
strain are not in the repository. Each article's README says where they come
from and how much of the analysis can be repeated.

## Install

Python 3.10 or later.

```bash
pip install -e ".[dev]"            # library and tests
pip install -e ".[dev,cwinpy]"     # also what the strain searches and timing checks need
pytest
```

The `cwinpy` extra builds one of its dependencies (`lintegrate`) from source.
That needs the GSL library and its `gsl-config` tool on the `PATH`, for example
from the conda-forge package `gsl`.

Recomputing timing delays also requires TEMPO2. The scripts expect it
in a conda environment at `.conda/` in the repository root.

## Licence

The code is under the BSD 3-Clause licence (`LICENSE`). The article text and
figures under `articles/` are under the Creative Commons Attribution 4.0
International licence (`articles/LICENSE`).
