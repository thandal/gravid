"""Template count for J1400-1431 when unmeasured rates carry physical bounds.

The LOFAR fit leaves the rate of change of the orbital period free. Its
error (3.8e-11) is far larger than the expected kinematic contribution. The expected rate is
set by the pulsar's motion across the sky (the Shklovskii term),
PBDOT = PB * mu**2 * d / c. We add that expectation to the fit as a Gaussian
constraint and recompute the phase metric, the template count and the loss
with the best-fit template. A second case also constrains both eccentricity
rates to zero with Gaussian widths of 1e-16 per second. Rotation by general
relativity changes them by about e * omega_dot, some 1e-18 per second.

The update is linear algebra on the saved covariance, with no refit:
    C' = C - C K (K^T C K + P)^-1 K^T C,   mean' = mean + C K (...)^-1 (prior - mean),
where K selects the constrained parameters and P holds the prior variances.
Phases use the linear phase map of common.phase_map, which the exact checks
show is accurate to 3e-5 rad on the tested draws. Writes results/physical_bounds.json.
"""

import json

import numpy as np
from scipy.stats import chi2

import common
import placement

TIMES = 8192
DRAWS = 20000
SEED = 2026122404
MAS_PER_YEAR = np.radians(1 / 3.6e6) / (365.25 * 86400)  # rad/s
PARSEC = 3.0856775814913673e16
C_LIGHT = 299792458.0


def expected_period_derivative():
    """Shklovskii term from the Nançay proper motion and the published parallax."""
    par = common.NANCAY_PAR
    pmra, pmdec = common.par_value(par, "PMRA"), common.par_value(par, "PMDEC")
    mu = np.hypot(pmra, pmdec) * MAS_PER_YEAR
    parallax_mas, parallax_error_mas = 3.6, 1.1  # Swiggum et al. 2017, Table 2
    period_s = common.par_value(common.LOFAR_PAR, "PB") * 86400
    value = period_s * mu**2 * (1000 / parallax_mas) * PARSEC / C_LIGHT
    low = period_s * mu**2 * (1000 / (parallax_mas + 2 * parallax_error_mas)) * PARSEC / C_LIGHT
    high = period_s * mu**2 * (1000 / (parallax_mas - 2 * parallax_error_mas)) * PARSEC / C_LIGHT
    return {
        "proper_motion_mas_per_year": float(np.hypot(pmra, pmdec)),
        "parallax_mas": parallax_mas,
        "parallax_error_mas": parallax_error_mas,
        "expected": float(value),
        "range_for_parallax_within_two_errors": [float(low), float(high)],
    }


def constrained(names, centres, widths):
    """Covariance and best-fit shift after Gaussian constraints on some parameters."""
    cov = common.COVARIANCE
    k = np.zeros((len(common.NAMES), len(names)))
    for j, name in enumerate(names):
        k[common.NAMES.index(name), j] = 1
    fitted = np.array(
        [common.par_value(common.LOFAR_PAR, n) + common.SHIFT[common.NAMES.index(n)] for n in names]
    )
    gain = cov @ k @ np.linalg.inv(k.T @ cov @ k + np.diag(np.square(widths)))
    return cov - gain @ k.T @ cov, gain @ (np.asarray(centres) - fitted)


def summarize(label, cov, mean_shift, phase_per_parameter, rng):
    """Metric, template counts and losses for one covariance."""
    sigma = np.sqrt(np.diag(cov))
    root = np.linalg.cholesky(cov / np.outer(sigma, sigma)) * sigma[:, None]
    phase = root.T @ phase_per_parameter  # per unit-variance coordinate
    metric = phase @ phase.T / phase.shape[1]
    eigenvalues, vectors = np.linalg.eigh(metric)
    eigenvalues, vectors = eigenvalues[::-1], vectors[:, ::-1]
    principal = vectors.T @ phase
    # Offset of the constrained best fit from the LOFAR best-fit template.
    offset_phase = mean_shift @ phase_per_parameter
    w = rng.normal(size=(DRAWS, len(sigma)))
    inside = np.sum(w * w, axis=1) <= common.CRITICAL_Q
    loss_new_fit = np.empty(DRAWS)
    loss_old_fit = np.empty(DRAWS)
    for start in range(0, DRAWS, 500):
        block = w[start : start + 500] @ principal
        loss_new_fit[start : start + 500] = common.power_loss(block)
        loss_old_fit[start : start + 500] = common.power_loss(block + offset_phase)

    def stats(loss):
        return {
            "median": float(np.median(loss)),
            "percentile_95": float(np.percentile(loss, 95)),
            "percentile_99": float(np.percentile(loss, 99)),
            "largest": float(loss.max()),
            "largest_inside_95_percent_region": float(loss[inside].max()),
            "fraction_above_3_percent": float(np.mean(loss > 0.03)),
        }

    edge = common.RADIUS * principal[0]
    counts = {}
    for tolerance in (0.03, 0.05, 0.10):
        bank = placement.place(eigenvalues, common.RADIUS, tolerance)
        counts[f"{tolerance:.2f}"] = {
            "templates": int(len(bank["coordinates"])),
            "method": bank["method"],
            "loss_bound": float(bank["loss_bound_with_reserve"]),
        }
    return {
        "case": label,
        "standard_deviation_of_each_parameter": dict(zip(common.NAMES, sigma.tolist())),
        "eigenvalues": eigenvalues.tolist(),
        "eigenvalues_times_squared_radius": (eigenvalues * common.CRITICAL_Q).tolist(),
        "largest_loss_at_region_edge_along_first_direction": float(common.power_loss(edge)),
        "shift_of_best_fit_loss_against_lofar_best_fit_template": float(
            common.power_loss(offset_phase)
        ),
        "loss_with_constrained_best_fit_template": stats(loss_new_fit),
        "loss_with_lofar_best_fit_template": stats(loss_old_fit),
        "templates_sufficient": counts,
    }


def main():
    rng = np.random.default_rng(SEED)
    per_v = common.phase_map(TIMES)
    per_v -= per_v.mean(axis=1, keepdims=True)
    phase_per_parameter = np.linalg.solve(common.AXES.T, per_v)
    expected = expected_period_derivative()
    fitted = common.par_value(common.LOFAR_PAR, "PBDOT") + common.SHIFT[common.NAMES.index("PBDOT")]
    fitted_error = float(np.sqrt(common.COVARIANCE[2, 2]))
    cases = [summarize("all nine parameters free (as fitted)", common.COVARIANCE, np.zeros(9), phase_per_parameter, rng)]
    for width in (1e-12, 3e-12):
        cov, shift = constrained(["PBDOT"], [expected["expected"]], [width])
        cases.append(
            summarize(
                f"period derivative constrained to the expected value within {width:.0e}",
                cov, shift, phase_per_parameter, rng,
            )
        )
    cov, shift = constrained(
        ["PBDOT", "EPS1DOT", "EPS2DOT"], [expected["expected"], 0.0, 0.0], [1e-12, 1e-16, 1e-16]
    )
    cases.append(
        summarize(
            "period derivative within 1e-12 and Gaussian eccentricity rates centred on zero with widths 1e-16/s",
            cov, shift, phase_per_parameter, rng,
        )
    )
    result = {
        "pulsar": "J1400-1431",
        "span": "O4ab, uniform times",
        "times": TIMES,
        "draws": DRAWS,
        "seed": SEED,
        "squared_radius_of_region": common.CRITICAL_Q,
        "nominal_squared_radius_nine_parameters": float(chi2.ppf(0.95, 9)),
        "period_derivative": {
            "fitted_by_lofar": float(fitted),
            "fitted_error": fitted_error,
            **expected,
            "fitted_error_over_expected": fitted_error / expected["expected"],
        },
        "cases": cases,
        "scope": "Linear update of the saved covariance and linear phase map; no refit of the arrival times.",
    }
    (common.RESULTS / "physical_bounds.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["period_derivative"], indent=1))
    for case in cases:
        print(
            case["case"],
            "| eig*R2",
            np.round(case["eigenvalues_times_squared_radius"][:4], 4),
            "| edge loss %.4f" % case["largest_loss_at_region_edge_along_first_direction"],
            "| templates",
            {k: v["templates"] for k, v in case["templates_sufficient"].items()},
            "| median %.4f p95 %.4f max-in %.4f"
            % tuple(
                case["loss_with_constrained_best_fit_template"][k]
                for k in ("median", "percentile_95", "largest_inside_95_percent_region")
            ),
            "| with LOFAR template: p95 %.4f max-in %.4f"
            % tuple(
                case["loss_with_lofar_best_fit_template"][k]
                for k in ("percentile_95", "largest_inside_95_percent_region")
            ),
        )


if __name__ == "__main__":
    main()
