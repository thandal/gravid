"""Count templates for J1400-1431 by observing span and total loss tolerance.

For O4a, O4ab and all of O4 this evaluates the phase metric of the LOFAR
timing errors on uniform times, the largest loss of the central template
inside the calibrated 95% region, and the bank from placement.place at each
tolerance. Every bank is tested at points on and inside the region with the
exact loss of the linear phase map. Writes results/template_counts.json.
"""

import json

import numpy as np
from scipy.optimize import minimize

import common
import placement

TIMES = 16384
TOLERANCES = [0.01, 0.03, 0.05, 0.10, 0.20, 0.30]
SPANS = {"O4a": common.O4A, "O4ab": common.O4AB, "O4 (a to c)": common.O4}
SEED = 2026122401


def metric(span, times=TIMES):
    """Eigenvalues (descending), rotation and phase per unit rotated coordinate."""
    phase = common.phase_map(times, span)
    phase -= phase.mean(axis=1, keepdims=True)
    values, vectors = np.linalg.eigh(phase @ phase.T / phase.shape[1])
    order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0)
    vectors = vectors[:, order]
    return values, vectors, vectors.T @ phase


def central_loss(phase_per_unit, radius, seed=SEED):
    """Largest exact loss of the central template found inside the region."""

    def loss(y):
        return 1 - abs(np.exp(1j * (y @ phase_per_unit)).mean()) ** 2

    n = len(phase_per_unit)
    rng = np.random.default_rng(seed)
    start = rng.normal(size=(4096, n))
    start = np.vstack([start, np.eye(n), -np.eye(n)])
    start *= radius / np.linalg.norm(start, axis=1)[:, None]
    values = np.array([loss(y) for y in start])
    best = values.max()
    for y in start[np.argsort(values)[-4:]]:
        fit = minimize(
            lambda u: -loss(radius * u / np.linalg.norm(u)), y, method="Nelder-Mead"
        )
        best = max(best, -fit.fun)
    return float(best)


def main():
    radius = common.RADIUS
    result = {
        "pulsar": "J1400-1431",
        "timing": "LOFAR fit through January 2020, fitted noise model",
        "region_squared_radius": common.CRITICAL_Q,
        "uniform_times_per_span": TIMES,
        "frequency_hz": common.PHASE_PER_SECOND / (2 * np.pi),
        "reserved_phase_error_rad": placement.RESERVE,
        "check_seed": SEED,
        "spans": {},
    }
    for name, span in SPANS.items():
        values, vectors, phase = metric(span)
        entry = {
            "barycentric_mjd": list(span),
            "days": span[1] - span[0],
            "eigenvalues": values.tolist(),
            "eigenvalues_times_squared_radius": (values * radius**2).tolist(),
            "central_template_largest_loss_in_region": central_loss(phase, radius),
            "tolerances": {},
        }
        for tolerance in TOLERANCES:
            bank = placement.place(values, radius, tolerance)
            points = placement.check_points(
                radius, len(values), bank["intervals"], seed=SEED
            )
            losses = placement.sampled_losses(
                phase, bank["coordinates"], values, points
            )
            assert losses.max() <= bank["variance_bound"], (name, tolerance)
            entry["tolerances"][f"{tolerance:.2f}"] = {
                "templates": len(bank["coordinates"]),
                "method": bank["method"],
                "phase_variance_bound": bank["variance_bound"],
                "loss_bound_with_reserve": bank["loss_bound_with_reserve"],
                "points_tested": len(points),
                "largest_loss_at_tested_points": float(losses.max()),
                "templates_per_interval": (
                    [n for _, _, n, _ in bank["intervals"]]
                    if bank["intervals"]
                    else None
                ),
                # Offsets from the best-fit orbit in the coordinates of common.py.
                "template_coordinates_v": (bank["coordinates"] @ vectors.T).tolist()
                if len(bank["coordinates"]) <= 16
                else None,
            }
            print(name, tolerance, len(bank["coordinates"]), flush=True)
        result["spans"][name] = entry
    saved = placement.place(common.EIGENVALUES, radius, 0.03)
    result["published_o4ab_bank"] = {
        "templates": len(saved["coordinates"]),
        "largest_coordinate_difference_from_saved_bank": float(
            np.abs(saved["coordinates"] - common.BANK_COORDINATES).max()
        ),
        "eigenvalues_used": "saved with the bank (131,072 uniform times)",
    }
    assert result["published_o4ab_bank"]["templates"] == 12
    assert result["spans"]["O4ab"]["tolerances"]["0.03"]["templates"] == 12
    common.RESULTS.mkdir(exist_ok=True)
    (common.RESULTS / "template_counts.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
