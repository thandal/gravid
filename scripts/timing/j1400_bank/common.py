"""Shared inputs and delay evaluation for the J1400-1431 template bank study.

The LOFAR timing fit, its covariance under the fitted noise model, the
calibrated 95% region and the 12-template bank come from the O4ab analysis
in the adjacent o4ab_targets folder. The bank includes the directions
of the dense metric. Its physical offsets are also in lofar_offsets.csv.

Coordinates. ``AXES`` maps unit-variance coordinates v to physical offsets
of the nine orbital parameters: offsets = SHIFT + v @ AXES.T, relative to
the values in LOFAR_PAR. Under the fitted noise model v is a
standard normal vector, and AXES @ AXES.T is the orbital covariance. The
columns of AXES are ordered by their effect on the phase: for uniform time
weights across O4ab the phase metric in v is diag(EIGENVALUES).
"""

import json
import os
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUTS = HERE / "inputs"
O4AB_INPUTS = HERE.parent / "o4ab_targets"
RESULTS = Path(os.environ.get("J1400_RESULTS", HERE / "results")).resolve()
WORK = Path(os.environ.get("J1400_WORK", ROOT / "results/timing/j1400_bank")).resolve()
TEMPO = Path(os.environ.get("J1400_TEMPO2_PREFIX", ROOT / ".conda")).resolve()
TOOL = WORK / "bin/delays"

LOFAR_PAR = O4AB_INPUTS / "results/orbits/J1400-1431_lofar.par"
NANCAY_PAR = O4AB_INPUTS / "models/J1400-1431.par"

# UTC limits of the observing periods as barycentric MJDs, as in the O4ab article.
O4A = (60088.625, 60325.0 + 16 / 24)
O4B = (60410.625, 60703.0 + 17 / 24)
O4AB = (O4A[0], O4B[1])
O4C = (O4B[1], 60997.0 + 16 / 24)
O4 = (O4A[0], O4C[1])


_fit = json.loads((O4AB_INPUTS / "results/lofar_region.json").read_text())
NAMES = _fit["parameters"]
KEYS = _fit["parameter_ids"]
COVARIANCE = np.asarray(_fit["covariance"])
SHIFT = np.asarray(_fit["shift"])
_bank = np.load(INPUTS / "lofar_bank.npz")
AXES = _bank["physical_axes"]
EIGENVALUES = _bank["eigenvalues"]
CRITICAL_Q = float(_bank["critical_q"])  # squared radius of the calibrated 95% region
RADIUS = float(np.sqrt(CRITICAL_Q))
BANK_COORDINATES = _bank["coordinates"]  # 12 templates in v
BANK_OFFSETS = _bank["binary_offsets"]  # the same, as physical offsets (include SHIFT)
BOOTSTRAP = json.loads((INPUTS / "lofar_bootstrap.json").read_text())


def par_value(path, name):
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if parts and parts[0] == name:
            return float(parts[1])
    raise KeyError(name)


SPIN_HZ = par_value(LOFAR_PAR, "F0")
# Upper edge of the narrowband search band: 1.001 times twice the spin frequency.
PHASE_PER_SECOND = 2 * np.pi * 2 * SPIN_HZ * 1.001


def offsets_from_v(v):
    """Physical parameter offsets for coordinates v (rows)."""
    return SHIFT + np.atleast_2d(v) @ AXES.T


def v_from_offsets(offsets):
    """Coordinates v for physical offsets relative to lofar_fit.par."""
    return np.linalg.solve(AXES, (np.atleast_2d(offsets) - SHIFT).T).T


def native_delays(offsets, n_times, span=O4AB, par=LOFAR_PAR, tag="delays"):
    """TEMPO2 binary delays in seconds, shape (rows, n_times).

    ``offsets`` are added to the nine orbital parameters of ``par`` in native
    TEMPO2 units. Times are equally spaced barycentric MJDs across ``span``.
    """
    offsets = np.atleast_2d(np.asarray(offsets, dtype=float))
    if not TOOL.exists():
        raise FileNotFoundError(f"{TOOL}: run build.sh first")
    WORK.mkdir(parents=True, exist_ok=True)
    text = WORK / f"{tag}.{os.getpid()}.txt"
    binary = WORK / f"{tag}.{os.getpid()}.bin"
    with text.open("w") as stream:
        stream.write(
            f"{n_times} {len(offsets)} {len(KEYS)} {span[0]!r} {span[1]!r}\n"
            + " ".join(str(k) for k in KEYS)
            + "\n"
        )
        np.savetxt(stream, offsets, fmt="%.19e")
    try:
        subprocess.run(
            [str(TOOL), str(par), str(text), str(binary), "unused"],
            env=dict(os.environ, TEMPO2=str(TEMPO / "share/tempo2")),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=True,
        )
        return np.fromfile(binary).reshape(len(offsets), n_times)
    finally:
        text.unlink(missing_ok=True)
        binary.unlink(missing_ok=True)


def phase_map(n_times, span=O4AB, step=0.1):
    """Phase change per unit v at each time, shape (9, n_times), in radians.

    Central differences of the TEMPO2 delays along each column of AXES,
    at the best-fit orbit. The mean over time is not removed.
    """
    rows = np.vstack([SHIFT, SHIFT + step * AXES.T, SHIFT - step * AXES.T])
    d = native_delays(rows, n_times, span, tag="phase_map")
    n = len(KEYS)
    return PHASE_PER_SECOND * (d[1 : n + 1] - d[n + 1 :]) / (2 * step)


def power_loss(phase, weights=None):
    """Fraction of coherent power lost for phase errors along the last axis.

    A constant phase offset costs nothing. The frequency is held fixed.
    """
    mean = np.average(np.exp(1j * np.asarray(phase)), axis=-1, weights=weights)
    return 1 - np.abs(mean) ** 2
