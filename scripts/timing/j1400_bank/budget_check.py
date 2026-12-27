"""Worst quadratic mismatch of the earlier per-direction placement rule.

The earlier rule (gravid.posterior.nodes_metric) works in coordinates of
unit variance rotated to the metric's eigen-directions. In each direction it
picks a step so that one full step costs ``mu`` in that direction alone,
inside a box of plus or minus 3. A point at a cell corner is half a step from
its template in every direction at once, so the metric contributions add:
sum(eig * (half step)**2). With n directions that each need more than one
template this reaches n * mu / 4.

Case (a) is a synthetic metric with five such directions. Case (b) applies
the rule to the J1400-1431 O4ab metric. Each worst case is computed from the
rule and confirmed against the templates that nodes_metric returns.
Writes results/budget_check.json.
"""

import json
import sys

import numpy as np

import common

sys.path.insert(0, str(common.ROOT))
from gravid.posterior import OrbitalPosterior, metric_node_count, nodes_metric  # noqa: E402

BOX = 3.0


def per_direction_rule(eigenvalues, mu):
    """Templates per direction and the worst-corner quadratic mismatch."""
    lam = np.asarray(eigenvalues, dtype=float)
    counts = np.ones(len(lam), dtype=int)
    for i, value in enumerate(lam):
        step = np.sqrt(mu / value) if value > 0 else np.inf
        if step < 2 * BOX:
            counts[i] = int(np.ceil(2 * BOX / step))
    half_steps = BOX / counts
    terms = lam * half_steps**2
    return counts, terms


def confirm(eigenvalues, mu, counts, worst):
    """Squared metric distance to the nearest template at the box corner."""
    n = len(eigenvalues)
    posterior = OrbitalPosterior(np.zeros(n), np.eye(n), names=range(n))
    metric = np.diag(eigenvalues)
    assert metric_node_count(metric, mu, BOX) == np.prod(counts.astype(float))
    templates, _, info = nodes_metric(posterior, metric, mu, BOX, max_nodes=10**7)
    assert info["effective_mu"] == mu
    corner = np.full(n, -BOX)  # a corner of the box is a corner of its cell
    d = templates - corner
    nearest = np.min(np.einsum("ki,ij,kj->k", d, metric, d))
    assert abs(nearest - worst) < 1e-12 * max(worst, 1), (nearest, worst)
    return float(nearest)


def case(eigenvalues, mu):
    counts, terms = per_direction_rule(eigenvalues, mu)
    worst = float(terms.sum())
    return {
        "allowance_per_direction_for_one_full_step": mu,
        "eigenvalues": [float(x) for x in eigenvalues],
        "templates_per_direction": counts.tolist(),
        "templates": int(np.prod(counts)),
        "directions_with_more_than_one_template": int(np.sum(counts > 1)),
        "worst_corner_loss_per_direction": terms.tolist(),
        "worst_corner_quadratic_loss": worst,
        "confirmed_with_nodes_metric": confirm(np.asarray(eigenvalues), mu, counts, worst),
    }


def main():
    mu = 0.2
    # Five directions whose step divides the box into 6, 5, 4, 3 and 2 cells.
    # The factor keeps rounding from adding a cell to an exact division.
    exact = [mu * n * n / (2 * BOX) ** 2 * (1 - 1e-9) for n in (6, 5, 4, 3, 2)]
    # Five directions with unrelated eigenvalues, each needing several templates.
    uneven = [1.0, 0.47, 0.21, 0.09, 0.03]
    result = {
        "box_half_width": BOX,
        "synthetic_five_directions_exact_steps": case(exact, mu),
        "synthetic_five_directions_uneven_steps": case(uneven, mu),
        "J1400_O4ab_allowance_0.20": case(common.EIGENVALUES, 0.20),
        "J1400_O4ab_allowance_0.03": case(common.EIGENVALUES, 0.03),
        "note": (
            "These are quadratic mismatches. The box of plus or minus 3 "
            "per direction and the calibrated 95% ball of radius 4.24 "
            "overlap, and neither contains the other."
        ),
    }
    expected = 5 * mu / 4
    found = result["synthetic_five_directions_exact_steps"]["worst_corner_quadratic_loss"]
    assert abs(found - expected) < 1e-8, found
    common.RESULTS.mkdir(exist_ok=True)
    (common.RESULTS / "budget_check.json").write_text(json.dumps(result, indent=2) + "\n")
    for key, value in result.items():
        if isinstance(value, dict):
            print(key, value["templates"], round(value["worst_corner_quadratic_loss"], 4))


if __name__ == "__main__":
    main()
