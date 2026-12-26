"""One- and two-template bounds after constraining J1400's period derivative."""

import numpy as np
from scipy.constants import c, parsec, Julian_year

from native_bank_check import native_delays
from paths import HERE, LOFAR, OUT


def inputs():
    """Export the orbital part of the full LOFAR fit in native parameter units."""
    work = LOFAR / "lofar_fit"
    rows = [line.split() for line in (work / "covariance.tsv").read_text().splitlines()
            if line.startswith("parameter\t")]
    with np.load(work / "red_fit.npz") as fit:
        return dict(parameters=[r[1] for r in rows], parameter_ids=[int(r[2]) for r in rows],
                    covariance=fit["binary_cov"].tolist(), shift=fit["binary_shift"].tolist())


def parameter(path, name):
    return float(next(line.split()[1] for line in path.read_text().splitlines()
                      if line.split() and line.split()[0] == name))


def bounds(variance, reserve):
    """Cover both halves of the phase ellipsoid with symmetric templates.

    For a >= b the two longest semi-axes, the squared distance to a
    template at d on the first axis is bounded on 0 <= x <= a by
    (x-d)^2 + b^2 (1-x^2/a^2). This convex function is largest at
    an endpoint. Equating the two endpoint values gives d below.
    """
    a, b = np.sqrt(variance[:2])
    d = (a*a - b*b) / (2*a)
    return dict(one_template_bound=float((a + reserve)**2),
                two_template_bound=float((a - d + reserve)**2),
                template_offset_rms_rad=float(d))


def calculate(fit, model, placement):
    """Update the Gaussian timing fit, then evaluate the linear phase map."""
    names = fit["parameters"]
    k = names.index("PBDOT")
    initial = np.asarray(fit["covariance"])
    shift = np.asarray(fit["shift"])
    nancay = HERE / "models/J1400-1431.par"
    proper_motion = np.hypot(parameter(nancay, "PMRA"), parameter(nancay, "PMDEC"))
    mu = np.deg2rad(proper_motion / 3.6e6) / Julian_year
    parallax_mas = 3.6  # Swiggum et al. (2017), Table 2
    expected = parameter(model, "PB") * 86400 * mu**2 * (1000 / parallax_mas) * parsec / c
    width = 1e-12
    gain = initial[:, k] / (initial[k, k] + width**2)
    cov = initial - np.outer(gain, initial[k])
    centre = shift + gain * (expected - parameter(model, "PBDOT") - shift[k])

    # Differentiate at the updated centre along the constrained covariance axes.
    sigma = np.sqrt(np.diag(cov))
    axes = sigma[:, None] * np.linalg.cholesky(cov / np.outer(sigma, sigma))
    steps = 0.1 * axes.T
    folder = OUT / "lofar_constraint"
    folder.mkdir(parents=True, exist_ok=True)
    offsets = np.vstack([centre + steps, centre - steps])
    delays = native_delays(model, fit["parameter_ids"], offsets, 8192, folder, "axes")
    plus, minus = np.split(delays, 2)
    phase = (2*np.pi * 2 * parameter(model, "F0") * 1.001) * (plus - minus) / 0.2
    phase -= phase.mean(axis=1, keepdims=True)
    metric = phase @ phase.T / phase.shape[1]
    variance = placement["critical_q"] * np.linalg.eigvalsh(metric)[::-1]
    result = bounds(variance, placement["reserved_nonlinear_phase_rad"])
    result.update(proper_motion_mas_per_year=float(proper_motion),
                  parallax_mas=parallax_mas, expected_pbdot=float(expected),
                  constraint_sigma=width, fitted_sigma=float(np.sqrt(initial[k, k])),
                  leading_variances_rad2=variance[:2].tolist(), uniform_times=phase.shape[1])
    if not (result["two_template_bound"] < .03 < result["one_template_bound"] < .05):
        raise ValueError(f"Unexpected J1400 bounds: {result}")
    return result
