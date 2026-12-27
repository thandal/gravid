"""How large must timing errors be before a bank beats the best-fit template?

This is a calculation about the method, not about J1400-1431. It keeps the
J1400-1431 O4ab phase map and the radius of the calibrated region, and
multiplies the timing errors by a factor s. Coordinates v stay standard
normal; the phase per unit v is multiplied by s, so every eigenvalue of the
phase metric becomes s**2 times its value.

For each s it compares, at equal false-alarm probability: the orbit known
exactly, the central (best-fit) template alone, the banks of placement.place
at total loss tolerances of 3% and 10%, and the 3% bank with the best-fit
template added. The statistic is the largest coherent power 2|x_k|^2 over the
templates, as in detection.py.

All templates of one s are simulated together. Their phasors span only a few
tens of functions of time, so noise and signals are drawn in that basis and
mapped to all templates at once. For each signal and noise draw, the power in
template k is a quadratic in the signal-to-noise ratio rho, which gives the
rho where that draw is first detected without stepping through a grid.
Writes results/scaled_errors.json.
"""

import json
import time

import numpy as np
from scipy.optimize import brentq
from scipy.stats import ncx2

import common
import placement

TIMES = 2048
SCALES = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]
TOLERANCES = {"3% bank": 0.03, "10% bank": 0.10}
ALPHAS = {"1e-2": 1e-2, "1e-4": 1e-4}
TARGETS = [0.90, 0.95, 0.99]
SIGNALS = 20000
RHO_TOP = 40.0
RHO_GRID = np.arange(0, RHO_TOP + 1e-9, 0.005)
SEED = 2026122403
KNOWN = "orbit known exactly"
CENTRAL = "central template alone"
PLUS = "3% bank plus best-fit template"
CASES = [KNOWN, CENTRAL, "3% bank", PLUS, "10% bank"]


def complex_normal(rng, shape):
    out = np.empty(shape, dtype=np.complex64)
    out.real = rng.standard_normal(shape, dtype=np.float32)
    out.imag = rng.standard_normal(shape, dtype=np.float32)
    out *= np.float32(np.sqrt(0.5))
    return out


def power(x):
    """|x|^2 for a complex64 matrix without large temporaries."""
    parts = x.view(np.float32).reshape(x.shape + (2,))
    return np.einsum("...c,...c->...", parts, parts)


def time_basis(templates, phase):
    """Matrix A with x = A @ w for unit complex normal w, and the basis W.

    The rows of A have unit length: each template's noise power is one.
    A signal with phasor e enters as w = rho / sqrt(2) * (e @ W) / sqrt(TIMES).
    """
    gram = np.zeros((TIMES, TIMES), dtype=complex)
    for start in range(0, len(templates), 1000):
        e = np.exp(1j * (templates[start : start + 1000] @ phase))
        gram += e.conj().T @ e
    values, vectors = np.linalg.eigh(gram)
    values = np.maximum(values[::-1], 0)
    vectors = vectors[:, ::-1]
    kept = int(np.argmax(np.cumsum(values) >= (1 - 1e-10) * values.sum())) + 1
    basis = vectors[:, :kept]
    rows = []
    for start in range(0, len(templates), 1000):
        e = np.exp(1j * (templates[start : start + 1000] @ phase))
        rows.append((e @ basis).conj() / np.sqrt(TIMES))
    return np.vstack(rows).astype(np.complex64), basis


def first_detection(alpha, beta, base, noise_power, loudest, half_threshold):
    """Rho where each draw is first detected, and where an early detection ends.

    Template k exceeds the threshold where alpha rho^2 + 2 beta rho +
    noise_power - half_threshold > 0. Usually that is rho above the larger
    root. If the noise alone exceeds the threshold the draw counts from rho
    = 0, either for all rho or up to the smaller root. ``loudest`` is the
    largest noise power over the templates of each draw.
    """
    root = base + alpha * np.float32(half_threshold)
    np.maximum(root, 0, out=root)
    np.sqrt(root, out=root)
    root -= beta
    root /= alpha
    first = np.maximum(root.min(axis=2), 0)
    early_end = np.zeros_like(first)
    for i, j in zip(*np.nonzero(loudest > half_threshold)):
        gap = noise_power[i, j] - half_threshold
        k = np.nonzero(gap > 0)[0]
        b = beta[i, j, k].astype(float)
        a = alpha[i, 0, k].astype(float)
        disc = b * b - a * gap[k]
        if np.any((b >= 0) | (disc <= 0)):
            first[i, j] = 0
        else:
            early_end[i, j] = np.max((-b - np.sqrt(disc)) / a)
    return first, early_end


def detection_curve(first, early_end):
    """Detection probability on RHO_GRID from the per-draw values."""
    n = first.size
    curve = np.searchsorted(np.sort(first.ravel()), RHO_GRID, side="right") / n
    early = early_end.ravel() > 0
    if early.any():
        end = np.minimum(early_end.ravel()[early], first.ravel()[early])
        curve = curve + (RHO_GRID[None, :] < end[:, None]).sum(axis=0) / n
    return curve


def crossing(curve, target):
    above = np.nonzero(curve >= target)[0]
    if not len(above):
        return None
    i = above[0]
    if i == 0:
        return 0.0
    p0, p1 = curve[i - 1], curve[i]
    return float(RHO_GRID[i - 1] + (target - p0) / (p1 - p0) * (RHO_GRID[1] - RHO_GRID[0]))


def exact_rho(threshold, power_kept, target):
    """Rho for a detection probability with one template, averaged over signals."""

    def excess(rho):
        return np.mean(ncx2.sf(threshold, 2, rho * rho * power_kept)) - target

    if excess(RHO_TOP) < 0:
        return None
    return float(brentq(excess, 1e-3, RHO_TOP, xtol=1e-5))


def one_scale(s, unit_phase, signals, rng):
    started = time.time()
    phase = s * unit_phase
    eigenvalues = common.EIGENVALUES * s * s
    inside = np.sum(signals**2, axis=1) <= common.CRITICAL_Q
    out = {
        "error_scale_factor": s,
        "leading_eigenvalue_rad2": float(eigenvalues[0]),
        "leading_eigenvalue_times_squared_radius": float(
            eigenvalues[0] * common.CRITICAL_Q
        ),
        "banks": {},
    }
    coordinates = {}
    for name, tolerance in TOLERANCES.items():
        bank = placement.place(eigenvalues, common.RADIUS, tolerance)
        points = placement.check_points(common.RADIUS, 9, bank["intervals"], seed=SEED)
        tested = placement.sampled_losses(phase, bank["coordinates"], eigenvalues, points)
        coordinates[name] = bank["coordinates"]
        out["banks"][name] = {
            "templates": len(bank["coordinates"]),
            "method": bank["method"],
            "phase_variance_bound": bank["variance_bound"],
            "largest_loss_at_tested_points": float(tested.max()),
            "tested_losses_below_bound": bool(tested.max() <= bank["variance_bound"]),
            "points_tested": len(points),
            "has_template_at_best_fit": bool(
                np.any(np.all(bank["coordinates"] == 0, axis=1))
            ),
        }
    k3 = len(coordinates["3% bank"])
    templates = np.vstack([coordinates["3% bank"], np.zeros((1, 9)), coordinates["10% bank"]])
    count = len(templates)
    columns = {
        "3% bank": slice(0, k3),
        CENTRAL: slice(k3, k3 + 1),
        "10% bank": slice(k3 + 1, count),
    }
    sizes = {
        KNOWN: 1,
        CENTRAL: 1,
        "3% bank": k3,
        PLUS: k3 + 1,
        "10% bank": count - k3 - 1,
    }
    root, basis = time_basis(templates, phase)
    root_t = np.ascontiguousarray(root.T)
    out["basis_functions"] = int(root.shape[1])
    out["smallest_template_noise_power"] = float(power(root).sum(axis=1).min())

    # Noise alone: the largest power in each bank.
    trials = int(np.clip(3e9 // count, 3e5, 4e6))
    step = max(1, int(min(8e6 // count, 4e6 // root.shape[1])))
    maxima = {name: np.empty(trials, dtype=np.float32) for name in columns}
    for start in range(0, trials, step):
        n = min(step, trials - start)
        p = power(complex_normal(rng, (n, root.shape[1])) @ root_t)
        for name, cols in columns.items():
            maxima[name][start : start + n] = 2 * p[:, cols].max(axis=1)
    maxima[PLUS] = np.maximum(maxima["3% bank"], maxima[CENTRAL])
    thresholds = {label: {} for label in ALPHAS}
    record = {label: {} for label in ALPHAS}
    for label, alpha in ALPHAS.items():
        single = -2 * np.log(alpha)
        thresholds[label][KNOWN] = thresholds[label][CENTRAL] = single
        k = int(round(alpha * trials))
        for name in ["3% bank", PLUS, "10% bank"]:
            value = float(np.partition(maxima[name], -k)[-k])
            thresholds[label][name] = value
            record[label][name] = {
                "templates": sizes[name],
                "threshold": value,
                "monte_carlo_error": float(2 * np.sqrt((1 - alpha) / (alpha * trials))),
                "effective_independent_templates": float(alpha * np.exp(value / 2)),
            }
        simulated = float(np.partition(maxima[CENTRAL], -k)[-k])
        record[label]["one template"] = {
            "threshold": single,
            "threshold_from_the_same_noise_trials": simulated,
        }
    out["noise_trials"] = trials
    out["thresholds"] = record
    del maxima

    # Signals: project each phasor on the basis; record the central-template loss.
    weights = np.empty((SIGNALS, root.shape[1]), dtype=np.complex64)
    kept = np.empty(SIGNALS)
    for start in range(0, SIGNALS, 1000):
        e = np.exp(1j * (signals[start : start + 1000] @ phase))
        weights[start : start + 1000] = e @ basis / np.sqrt(TIMES)
        kept[start : start + 1000] = np.abs(e.mean(axis=1)) ** 2
    loss = 1 - kept
    out["central_template_loss"] = {
        "median": float(np.median(loss)),
        "mean": float(loss.mean()),
        "percentile_95": float(np.percentile(loss, 95)),
        "largest_inside_95_percent_region": float(loss[inside].max()),
        "largest": float(loss.max()),
    }

    # Detection: rho at which each signal and noise draw is first detected.
    per_signal = int(np.clip(2.5e8 // (count * SIGNALS), 1, 8))
    block = max(1, int(min(6e6 // count, 2e6 // root.shape[1]) // per_signal))
    names = [CENTRAL, "3% bank", PLUS, "10% bank"]
    first = {(n, a): np.empty((SIGNALS, per_signal), np.float32) for n in names for a in ALPHAS}
    early = {key: np.zeros((SIGNALS, per_signal), np.float32) for key in first}
    for start in range(0, SIGNALS, block):
        w = weights[start : start + block]
        b = len(w)
        a = (w @ root_t) * np.float32(np.sqrt(0.5))
        noise = complex_normal(rng, (b * per_signal, root.shape[1])) @ root_t
        noise = noise.reshape(b, per_signal, count)
        alpha = power(a)[:, None, :] + np.float32(1e-30)  # avoids division by zero
        beta = a.real[:, None, :] * noise.real + a.imag[:, None, :] * noise.imag
        noise_power = power(noise)
        base = beta * beta - alpha * noise_power
        del noise
        rows = slice(start, start + b)
        loudest = {n: noise_power[:, :, c].max(axis=2) for n, c in columns.items()}

        def solve(name, threshold):
            cols = columns[name]
            return first_detection(
                alpha[:, :, cols],
                beta[:, :, cols],
                base[:, :, cols],
                noise_power[:, :, cols],
                loudest[name],
                threshold / 2,
            )

        for label in ALPHAS:
            for name in [CENTRAL, "3% bank", "10% bank"]:
                f, e = solve(name, thresholds[label][name])
                first[name, label][rows], early[name, label][rows] = f, e
            f3, e3 = solve("3% bank", thresholds[label][PLUS])
            fc, ec = solve(CENTRAL, thresholds[label][PLUS])
            first[PLUS, label][rows] = np.minimum(f3, fc)
            early[PLUS, label][rows] = np.maximum(e3, ec)
    out["detection_draws"] = SIGNALS * per_signal

    needed = {label: {} for label in ALPHAS}
    ratios = {label: {} for label in ALPHAS}
    errors = {label: {} for label in ALPHAS}
    reached = {}
    for label in ALPHAS:
        single = thresholds[label][KNOWN]
        needed[label][KNOWN] = {
            f"{t:.2f}": float(brentq(lambda r: ncx2.sf(single, 2, r * r) - t, 1e-3, RHO_TOP))
            for t in TARGETS
        }
        needed[label][CENTRAL] = {f"{t:.2f}": exact_rho(single, kept, t) for t in TARGETS}
        reached[label] = float(np.mean(ncx2.sf(single, 2, RHO_TOP**2 * kept)))
        simulated_central = detection_curve(first[CENTRAL, label], early[CENTRAL, label])
        for name in ["3% bank", PLUS, "10% bank"]:
            curve = detection_curve(first[name, label], early[name, label])
            needed[label][name] = {f"{t:.2f}": crossing(curve, t) for t in TARGETS}
            i = int(np.argmin(np.abs(curve - 0.95)))
            lo, hi = max(i - 20, 0), min(i + 20, len(curve) - 1)
            slope = (curve[hi] - curve[lo]) / (RHO_GRID[hi] - RHO_GRID[lo])
            draws = SIGNALS * per_signal
            from_draws = np.sqrt(0.95 * 0.05 / draws) / slope
            from_threshold = record[label][name]["monte_carlo_error"] / (
                2 * np.sqrt(thresholds[label][name])
            )
            errors[label][name] = float(
                np.hypot(from_draws, from_threshold) / needed[label][KNOWN]["0.95"]
            )
        for name in CASES:
            ratios[label][name] = {
                key: (None if value is None else value / needed[label][KNOWN][key])
                for key, value in needed[label][name].items()
            }
        exact = needed[label][CENTRAL]["0.95"]
        out.setdefault("check_central_template_simulated_minus_exact_rho_95", {})[label] = (
            None if exact is None else crossing(simulated_central, 0.95) - exact
        )
    out["rho_for_detection"] = needed
    out["ratio_to_known_orbit"] = ratios
    out["monte_carlo_error_of_ratio_at_95_percent"] = errors
    out[f"central_template_detection_probability_at_rho_{RHO_TOP:.0f}"] = reached
    out["seconds"] = round(time.time() - started, 1)
    return out


def crossover(scales, bank, label):
    """Smallest s where ``bank`` needs less amplitude than the central template."""
    s = [entry["error_scale_factor"] for entry in scales]
    gap = []
    for entry in scales:
        r = entry["ratio_to_known_orbit"][label]
        if r[bank]["0.95"] is None:
            gap.append(np.nan)
        elif r[CENTRAL]["0.95"] is None:
            gap.append(-np.inf)
        else:
            gap.append(r[bank]["0.95"] - r[CENTRAL]["0.95"])
    listed = [float(g) if np.isfinite(g) else None for g in gap]
    for i, value in enumerate(gap):
        if value < 0:
            if i == 0:
                at = s[0]
            elif np.isinf(value):
                at = s[i]
            else:
                at = s[i - 1] + gap[i - 1] / (gap[i - 1] - value) * (s[i] - s[i - 1])
            leading = common.EIGENVALUES[0] * at * at
            return {
                "error_scale_factor": float(at),
                "between_grid_values": [s[max(i - 1, 0)], s[i]],
                "leading_eigenvalue_rad2": float(leading),
                "leading_eigenvalue_times_squared_radius": float(leading * common.CRITICAL_Q),
                "bank_minus_central_ratio_by_scale": listed,
            }
    return {"error_scale_factor": None, "bank_minus_central_ratio_by_scale": listed}


def main():
    started = time.time()
    rng = np.random.default_rng(SEED)
    unit_phase = common.phase_map(TIMES)
    unit_phase -= unit_phase.mean(axis=1, keepdims=True)
    signals = rng.normal(size=(SIGNALS, 9))
    scales = []
    for s in SCALES:
        scales.append(one_scale(s, unit_phase, signals, rng))
        print(s, scales[-1]["banks"]["3% bank"]["templates"], scales[-1]["seconds"], flush=True)
    result = {
        "what": (
            "A calculation about the method. The J1400-1431 O4ab phase map and "
            "region radius are kept and the timing errors are multiplied by a "
            "factor; only the factor 1 describes the pulsar."
        ),
        "uniform_times": TIMES,
        "signal_orbits": SIGNALS,
        "seed": SEED,
        "region_squared_radius": common.CRITICAL_Q,
        "unscaled_leading_eigenvalue_rad2": float(common.EIGENVALUES[0]),
        "statistic": "largest 2|x_k|^2 over templates; 2 degrees of freedom each",
        "top_of_rho_range": RHO_TOP,
        "scales": scales,
        "smallest_scale_where_bank_beats_central_template_at_95_percent_detection": {
            bank: {label: crossover(scales, bank, label) for label in ALPHAS}
            for bank in ["3% bank", PLUS, "10% bank"]
        },
        "seconds": round(time.time() - started, 1),
    }
    common.RESULTS.mkdir(exist_ok=True)
    (common.RESULTS / "scaled_errors.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
