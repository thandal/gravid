"""Checks of the template placement used for the J1400-1431 bank.

These need only NumPy and SciPy. The phase map is synthetic: one cosine per
direction, scaled so the phase metric is exactly diag(eigenvalues).
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "scripts/timing/j1400_bank"
sys.path.insert(0, str(FOLDER))

import placement  # noqa: E402

SAVED = np.load(FOLDER / "inputs/lofar_bank.npz")
EIGENVALUES = SAVED["eigenvalues"]
RADIUS = float(np.sqrt(SAVED["critical_q"]))


def cosine_phase_map(eigenvalues, times=4096):
    """Radians per unit coordinate with zero mean and variance eigenvalues."""
    t = (np.arange(times) + 0.5) / times
    k = np.arange(1, len(eigenvalues) + 1)[:, None]
    return np.sqrt(2 * np.asarray(eigenvalues))[:, None] * np.cos(2 * np.pi * k * t)


def largest_sampled_loss(eigenvalues, radius, bank):
    points = placement.check_points(radius, len(eigenvalues), bank["intervals"], seed=1)
    losses = placement.sampled_losses(
        cosine_phase_map(eigenvalues), bank["coordinates"], eigenvalues, points
    )
    return losses.max()


def test_saved_metric_gives_the_published_twelve_templates():
    bank = placement.place(EIGENVALUES, RADIUS, 0.03)
    assert len(bank["coordinates"]) == 12
    assert np.allclose(bank["coordinates"], SAVED["coordinates"], atol=1e-9)
    assert bank["variance_bound"] <= placement.variance_limit(0.03)
    assert bank["loss_bound_with_reserve"] < 0.03


def test_placement_draws_match_loss_statistics():
    results = FOLDER / "results"
    summary = json.loads((results / "draw_losses.json").read_text())
    draws = np.random.default_rng(summary["seed"]).normal(size=(summary["draws"], 9))
    inside = (draws**2).sum(axis=1) <= summary["squared_radius_of_95_percent_region"]
    with np.load(results / "placement_draws.npz") as plot:
        np.testing.assert_array_equal(plot["v"], draws[:2000, :2])
        for field, key in (("central_loss", "central_template_alone"),
                           ("bank_loss", "bank_of_12_templates")):
            loss = plot[field]
            stats = summary[key]["all_draws"]
            assert loss.shape == (stats["draws"],)
            np.testing.assert_allclose(np.percentile(loss, [50, 95, 99, 100]),
                                       [stats["median"], stats["percentile_95"],
                                        stats["percentile_99"], stats["maximum"]])
            np.testing.assert_allclose(loss[inside].max(),
                                       summary[key]["inside_95_percent_region"]["maximum"])


def test_sampled_losses_stay_below_the_bound():
    for tolerance in (0.03, 0.10):
        bank = placement.place(EIGENVALUES, RADIUS, tolerance)
        assert largest_sampled_loss(EIGENVALUES, RADIUS, bank) <= bank["variance_bound"]


def test_one_template_when_the_strongest_direction_fits():
    eigenvalues = np.array([0.001, 0.0005, 1e-6])
    assert eigenvalues[0] * RADIUS**2 < placement.variance_limit(0.03)
    bank = placement.place(eigenvalues, RADIUS, 0.03)
    assert len(bank["coordinates"]) == 1
    assert np.all(bank["coordinates"] == 0)
    assert np.isclose(bank["variance_bound"], eigenvalues[0] * RADIUS**2)


def test_nested_intervals_cover_three_strong_directions():
    eigenvalues = np.array([0.02, 0.012, 0.008, 1e-6])
    radius, tolerance = 3.0, 0.05
    limit = placement.variance_limit(tolerance)
    assert np.sum(eigenvalues * radius**2 > limit) == 3
    assert placement.slab_bank(eigenvalues, radius, limit) is None
    bank = placement.place(eigenvalues, radius, tolerance)
    assert bank["method"].startswith("nested")
    assert bank["variance_bound"] <= limit
    assert largest_sampled_loss(eigenvalues, radius, bank) <= bank["variance_bound"]
