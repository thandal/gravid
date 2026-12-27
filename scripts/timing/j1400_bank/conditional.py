"""Sensitivity of the J1400 orbital banks at fixed false-alarm probability.

A batch draws new noise for the threshold, new orbits, and new noise for
detection. The bank and central template share the orbits within a batch.
Each orbit has a fixed frequency and one complex amplitude in white noise.
"""
import json

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import ncx2

import common
import physical_bounds
import placement

TIMES = 8192
BATCHES = 10
N_CONDITIONAL = 65536
N_ORBITS = 6144
N_NOISE = 8
RATES = (1e-2, 1e-4, 1e-8)
SEED = 2026122701


def complex_noise(rng, shape):
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)


def thresholds(rng, matrix, draws=N_CONDITIONAL):
    """Solve P(max 2|X_k|² > t) = rate for circular Gaussian X = matrix @ z.

    Draw uniformly from the mixture of single-filter exceedance laws.
    Relative to ordinary noise the mixture density is m / (N exp(-t/2)),
    with m the number of exceedances. Reuse the random variates across t.
    """
    count = len(matrix)
    gram = matrix @ matrix.conj().T
    np.testing.assert_allclose(np.diag(gram), 1, atol=1e-12, rtol=0)
    k = rng.integers(0, count, size=draws)
    ix = np.arange(draws)
    x = complex_noise(rng, (draws, matrix.shape[1])) @ matrix.T
    coupling = gram.T[k]
    residual = x - coupling * x[ix, k, None]
    # The squared modulus has an exponential excess. A common rotation
    # leaves all powers unchanged, so the selected filter can be real.
    excess = rng.exponential(size=draws)
    output = {}
    for rate in RATES:
        t = 2 * np.log(count / rate)
        for _ in range(10):
            conditional = residual + coupling * np.sqrt(excess[:, None] + t / 2)
            exceed = np.abs(conditional)**2 > t / 2
            if not np.all(exceed[ix, k]):
                raise ArithmeticError("selected template did not cross threshold")
            effective = count * np.mean(1 / exceed.sum(axis=1))
            next_t = 2 * np.log(effective / rate)
            change = abs(t - next_t)
            t = next_t
            if change < 1e-6:
                break
        if change >= 1e-4:
            raise ArithmeticError(f"unstable threshold for {rate}: last change {change}")
        output[rate] = t
    return output


def miss_interval(m, noise, t):
    """Interval of real amplitudes u for which all 2|noise + m*u|² <= t."""
    a = np.abs(m)**2
    b = (noise * m.conj()).real
    c = np.abs(noise)**2 - t / 2
    disc = b*b - a*c
    half = np.sqrt(np.maximum(0, disc))
    # A zero response either imposes no restriction or rules out a miss.
    lo = np.divide(-b-half, a, where=a > 0, out=np.full_like(b, -np.inf))
    hi = np.divide(-b+half, a, where=a > 0, out=np.full_like(b, np.inf))
    invalid = ((disc < 0) | ((a == 0) & (c > 0))).any(axis=-1)
    return lo.max(axis=-1), np.where(invalid, -np.inf, hi.min(axis=-1))


def required_amplitudes(kept, lo, hi, rate, known):
    """Solve for 95% population detection, then normalize by known-orbit rho."""
    def miss_gap(rho):
        return np.maximum(0, ndtr(hi-rho) - ndtr(lo-rho)).mean() - 0.05

    single = -2 * np.log(rate)
    central = brentq(lambda r: ncx2.sf(single, 2, kept*r*r).mean() - 0.95, 1, 15)
    bank = brentq(miss_gap, 1, 15)
    return dict(central_ratio=central/known, bank_ratio=bank/known, gap=(bank-central)/known)


def batch(rng, matrix, basis, phase, orbits=N_ORBITS, noises=N_NOISE):
    bank_thresholds = thresholds(rng, matrix)
    signals = rng.normal(size=(orbits, len(phase)))
    kept = np.empty(orbits)
    projected = np.empty((orbits, basis.shape[1]), complex)
    times = phase.shape[1]
    for i in range(0, orbits, 256):
        s = np.exp(1j * (signals[i:i+256] @ phase))
        kept[i:i+256] = np.abs(s.mean(axis=1))**2
        projected[i:i+256] = s @ basis / np.sqrt(times)

    # Project white noise onto the unit signal, including its part outside
    # the template span. The standardized real component is N(0,1).
    residual_power = 1 - np.sum(np.abs(projected)**2, axis=1)
    if np.min(residual_power) < -1e-12:
        raise ArithmeticError("signal projection exceeds unit norm")
    z = complex_noise(rng, (orbits, noises, basis.shape[1]))
    along = np.sqrt(2) * np.einsum("ijk,ik->ij", z, projected.conj()).real
    along += np.sqrt(np.maximum(residual_power, 0))[:, None] * rng.normal(size=along.shape)
    m = (projected @ matrix.T)[:, None, :] / np.sqrt(2)
    noise = z @ matrix.T - along[:, :, None] * m

    # Integrate out 'along', independent of the residual. With optimal
    # amplitude rho the miss interval is an interval in u = rho + along.
    worst = np.argsort(kept)[:round(orbits * 0.05)]
    out = {}
    for rate, t in bank_thresholds.items():
        lo, hi = miss_interval(m, noise, t)
        single = -2 * np.log(rate)
        known = brentq(lambda r: ncx2.sf(single, 2, r*r) - 0.95, 1, 15)
        tail = required_amplitudes(kept[worst], lo[worst], hi[worst], rate, known)
        out[rate] = dict(
            threshold=t, effective_templates=rate*np.exp(t/2), known_rho=known,
            **required_amplitudes(kept, lo, hi, rate, known),
            **{"tail_" + key: value for key, value in tail.items()},
        )
    return out


def summarize(batches):
    """Average paired differences within batches before computing their SE."""
    summary = {}
    for rate in batches[0]:
        summary[rate] = {}
        for key in batches[0][rate]:
            values = np.array([b[rate][key] for b in batches])
            summary[rate][key] = dict(mean=values.mean(), se=values.std(ddof=1)/np.sqrt(len(values)))
    return summary


def experiment(rng, phase, coordinates):
    templates = np.exp(1j * (coordinates @ phase)) / np.sqrt(phase.shape[1])
    u, s, vh = np.linalg.svd(templates, full_matrices=False)
    matrix = (u*s).conj()
    basis = vh.conj().T
    np.testing.assert_allclose(matrix @ matrix.conj().T, templates.conj() @ templates.T, atol=1e-12)
    batches = [batch(rng, matrix, basis, phase) for _ in range(BATCHES)]
    summary = summarize(batches)
    print(len(matrix), json.dumps(summary, indent=2), flush=True)
    return dict(templates=len(matrix), coordinates=coordinates.tolist(), summary=summary, batches=batches)


def constrained_banks(phase):
    """Interval placement at the original derivatives and the O4ab symmetric pair."""
    expected = physical_bounds.expected_period_derivative()["expected"]
    cov, shift = physical_bounds.constrained(["PBDOT"], [expected], [1e-12])
    sigma = np.sqrt(np.diag(cov))
    root = np.linalg.cholesky(cov / np.outer(sigma, sigma)) * sigma[:, None]
    transformed = root.T @ np.linalg.solve(common.AXES.T, phase)
    lam, rotation = np.linalg.eigh(transformed @ transformed.T / TIMES)
    interval = placement.place(lam[::-1], common.RADIUS, 0.03)
    if len(interval["coordinates"]) != 2:
        raise ValueError("unexpected constrained placement")
    yield "interval", rotation[:, ::-1].T @ transformed, interval["coordinates"], interval["loss_bound_with_reserve"]

    # Differentiate at the updated centre as in the O4ab analysis.
    offsets = common.SHIFT + shift + 0.1 * np.vstack((root.T, -root.T))
    plus, minus = np.split(common.native_delays(offsets, TIMES), 2)
    updated = common.PHASE_PER_SECOND * (plus - minus) / 0.2
    updated -= updated.mean(axis=1, keepdims=True)
    lam, rotation = np.linalg.eigh(updated @ updated.T / TIMES)
    a, b = common.RADIUS * np.sqrt(lam[::-1][:2])
    d = (a*a - b*b) / (2*a)
    coordinates = np.zeros((2, len(lam)))
    coordinates[:, 0] = np.array([-d, d]) / np.sqrt(lam[-1])
    yield "symmetric", rotation[:, ::-1].T @ updated, coordinates, (a-d+placement.RESERVE)**2


def main():
    rng = np.random.default_rng(SEED)
    phase = common.phase_map(TIMES)
    phase -= phase.mean(axis=1, keepdims=True)
    results = dict(seed=SEED, symmetric_seed=SEED+1, batches=BATCHES, orbits_per_batch=N_ORBITS,
                   tail_per_batch=round(N_ORBITS*0.05), noises_per_orbit=N_NOISE,
                   conditional_draws_per_batch=N_CONDITIONAL, times=TIMES)
    results["free"] = experiment(rng, phase, common.BANK_COORDINATES)
    for name, transformed, coordinates, bound in constrained_banks(phase):
        if name == "symmetric":
            rng = np.random.default_rng(SEED+1)
        results[name] = experiment(rng, transformed, coordinates)
        results[name]["loss_bound_with_reserve"] = bound
    common.RESULTS.mkdir(exist_ok=True, parents=True)
    (common.RESULTS / "conditional.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
