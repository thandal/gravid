"""Small independent checks on the two frequency trackers."""
from itertools import product

import numpy as np
import pytest

from gravid import tracking


def test_discrete_drift():
    df = 1/432000
    np.testing.assert_array_equal(tracking.max_drop([0, 4295, 216000, 432000], df), [0, 0, 1, 2])
    np.testing.assert_array_equal(tracking.max_drop([1, 3], 2, spin_down=1), [1, 2])
    with pytest.raises(ValueError):
        tracking.max_drop(-1, df)


def test_traceback_exhaustive():
    data = np.random.default_rng(16).normal(size=(4, 5))
    drops = [1, 0, 8]
    maxima = tracking.track(data, drops)
    for endpoint in range(5):
        allowed = [p for p in product(range(5), repeat=4) if p[-1] == endpoint and
                   all(0 <= p[i]-p[i+1] <= limit for i, limit in enumerate(drops))]
        path, score = tracking.track(data, drops, endpoint)
        assert tuple(path) in allowed
        assert score == maxima[endpoint] == max(sum(data[range(4), p]) for p in allowed)
    path, _ = tracking.track(np.ones((4, 5)), drops, 0)
    np.testing.assert_array_equal(path, [0]*4)


def test_profile_and_antenna_weighting():
    power = np.array([[1., 4.], [2., 1.]])
    out = tracking.profile([power, power[:, ::-1]], [.3, .6], [1])
    np.testing.assert_allclose(out, np.log(.3*np.exp([6, 5]) + .6*np.exp([5, 3])))
    value = tracking.antenna_score(power, np.ones_like(power), [1, 1], [1, 2], [1])
    np.testing.assert_allclose(value, [5/np.sqrt(5), 3/np.sqrt(5)])
    np.testing.assert_allclose(tracking.background(np.ones(1004)), 1/np.log(2))


def test_circular_delay_from_first_principles():
    # For e=omega=0 the propagation delay is x sin(2 pi t/P).
    t = np.arange(4096, dtype=float)
    pb, x, fc = 100000., .5, 100.
    orbit = (pb, x, 0., 0., 0.)
    antenna = np.column_stack([np.ones(len(t)), np.zeros(len(t))])
    data = tracking.baseband_signal(t, antenna, orbit, fc, 0., fc, 0., 2., 1., 0., 0.)
    tone = np.exp(-2j*np.pi*fc*x*np.sin(2*np.pi*t/pb))
    np.testing.assert_allclose(data, tone, atol=1e-12)
    live = t % 7 != 0
    direct = tracking.segment_power(tone, live, 0., 1., orbit, fc)
    modes, r = tracking.segment_power(tone, live, 0., 1., orbit, fc, antenna)
    assert r == 1 and direct.argmax() == len(t)
    np.testing.assert_allclose(modes, direct, atol=1e-10)
    assert direct.max() == pytest.approx(live.sum(), rel=.001)


def test_two_polarizations_invariant_to_rotation():
    t = np.arange(512)
    data = np.exp(.3j*t)
    factors = np.stack([np.sin(t), np.cos(t)], axis=1)
    args = (data, t % 5 > 0, 0., 1., (10000, 0., 0., 0., 0.), 50.)
    a, ra = tracking.segment_power(*args, antenna=factors)
    b, rb = tracking.segment_power(*args, antenna=factors @ np.array([[.6, -.8], [.8, .6]]))
    assert ra == rb == 2
    np.testing.assert_allclose(a, b, atol=1e-10)
