"""Small analytic checks on the orbit-only sensitivity calculation."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.stats import ncx2

HERE = Path(__file__).resolve().parents[1] / "scripts/timing/j1400_bank"
sys.path.insert(0, str(HERE))

import conditional  # noqa: E402


def test_thresholds_in_independent_and_identical_noise():
    rng = np.random.default_rng(2026122711)
    for matrix, count in [(np.ones((3, 1)), 1), (np.eye(3), 3)]:
        for rate, t in conditional.thresholds(rng, matrix).items():
            exact = -2 * np.log(-np.expm1(np.log1p(-rate) / count))
            np.testing.assert_allclose(t, exact, rtol=0, atol=0.003)


def test_correlated_pair_thresholds_against_quadrature():
    """Integrate the probability that just the second filter crosses.

    By symmetry, the union consists of a first-filter crossing plus a
    second-filter crossing with the first below threshold. Conditional on
    the latter filter's power, the first has a scaled noncentral chi-square law.
    """
    rng = np.random.default_rng(2026122712)
    correlation = 0.94
    variance = 1 - correlation**2
    matrix = np.array([[1, 0], [1j * correlation, np.sqrt(variance)]])
    for rate, t in conditional.thresholds(rng, matrix).items():
        def integrand(excess):
            noncentrality = correlation**2 * (t + 2 * excess) / variance
            return np.exp(-excess) * ncx2.cdf(t / variance, 2, noncentrality)

        probability = np.exp(-t / 2) * (1 + quad(integrand, 0, np.inf)[0])
        np.testing.assert_allclose(probability, rate, rtol=0.01, atol=0)


def test_quadratic_intersection_matches_direct_filter():
    rng = np.random.default_rng(7)
    noise = conditional.complex_noise(rng, (60, 4, 3))
    m = conditional.complex_noise(rng, (60, 1, 3))
    m[:20, :, 0] = 0
    lo, hi = conditional.miss_interval(m, noise, 4.0)
    for u in np.linspace(-4.0, 4.0, 41):
        missed = np.max(2 * np.abs(noise + m*u)**2, axis=-1) <= 4.0
        np.testing.assert_array_equal(missed, (lo <= u) & (u <= hi))


def test_single_filter_matches_noncentral_chi_square():
    rng = np.random.default_rng(12042)
    times = 128
    phase = 0.3 * np.cos(2*np.pi*np.arange(times)[None, :] / times)
    basis = np.ones((times, 1)) / np.sqrt(times)
    rows = conditional.batch(rng, np.ones((1, 1)), basis, phase, orbits=8192, noises=16)
    for row in rows.values():
        assert abs(row["gap"]) < 0.001
        assert abs(row["tail_gap"]) < 0.004


def test_saved_comparisons_and_batch_errors():
    data = json.loads((HERE / "results/conditional.json").read_text())
    direct = json.loads((HERE / "results/detection.json").read_text())
    for name in ("free", "interval", "symmetric"):
        runs = data[name]["batches"]
        assert len(runs) == data["batches"]
        for rate, summary in data[name]["summary"].items():
            for prefix in ("", "tail_"):
                gaps = [b[rate][prefix+"bank_ratio"] - b[rate][prefix+"central_ratio"] for b in runs]
                gap = summary[prefix+"gap"]
                np.testing.assert_allclose([np.mean(gaps), np.std(gaps, ddof=1)/np.sqrt(len(runs))],
                                           [gap["mean"], gap["se"]], atol=1e-14)
    for rate, key in [("0.01", "1e-2"), ("0.0001", "1e-4")]:
        summary = data["free"]["summary"][rate]
        for case, field in [("central template alone", "central_ratio"),
                            ("bank at 3% total loss", "bank_ratio")]:
            reference = direct["detection"][key][case]["ratio_to_known_orbit"]["0.95"]
            assert abs(reference - summary[field]["mean"]) < 0.001
        assert summary["gap"]["mean"] > 0
        assert summary["tail_gap"]["mean"] < 0
    assert data["free"]["summary"]["1e-08"]["gap"]["mean"] < 0
