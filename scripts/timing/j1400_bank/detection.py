"""Detection probability with one template and with banks, at equal false alarm.

Signals follow orbits drawn from the LOFAR timing errors of J1400-1431
(coordinates v of common.py, standard normal). Phases come from the linear
phase map on uniform times across O4ab. Each template k gives the coherent
power 2|x_k|^2 with free amplitude and phase, chi-squared with two degrees
of freedom in noise. A search keeps the largest value over its templates.

In Gaussian noise the vector x over templates is complex normal with
covariance G_kl = mean over time of conj(e_k) e_l, where e_k is the unit
phasor of template k. A signal of optimal signal-to-noise ratio rho at orbit
s adds the mean (rho / sqrt 2) * mean(conj(e_k) e_s). We simulate x directly,
and check one case against noise and signals generated on the time grid.

Cases: the true orbit known exactly, the central template alone, and the
banks of placement.place at total loss tolerances of 20%, 10%, 5% and 3%
(the last is the published 12-template bank). The comparison is repeated for
the 5% of signal orbits where the central template loses the most power.
Writes results/detection.json.
"""

import json

import numpy as np
from scipy.stats import chi2, ncx2

import common
import placement

TIMES = 8192
SIGNALS = 20000
NOISE_PER_SIGNAL = 16
NOISE_TRIALS = 20_000_000
RHO = np.round(np.arange(0, 16.01, 0.1), 10)
TARGETS = [0.50, 0.90, 0.95, 0.99]
SEED = 2026122402


def complex_normal(rng, shape):
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)


def crossing(probability, target):
    """Smallest rho on the grid curve where detection reaches ``target``."""
    above = np.nonzero(probability >= target)[0]
    if not len(above):
        return None
    i = above[0]
    if i == 0:
        return float(RHO[0])
    p0, p1 = probability[i - 1], probability[i]
    return float(RHO[i - 1] + (target - p0) / (p1 - p0) * (RHO[i] - RHO[i - 1]))


def one_template_curve(threshold, power_kept):
    """Exact detection probability for one template, averaged over signals."""
    curve = np.empty(len(RHO))
    for r, rho in enumerate(RHO):
        if rho == 0:
            curve[r] = chi2.sf(threshold, 2)
        else:
            curve[r] = np.mean(ncx2.sf(threshold, 2, rho * rho * power_kept))
    return curve


def noise_maxima(rng, root, trials=NOISE_TRIALS, chunk=250_000):
    """Largest 2|x_k|^2 over templates in noise alone, one value per trial."""
    out = np.empty(trials, dtype=np.float32)
    for start in range(0, trials, chunk):
        x = complex_normal(rng, (min(chunk, trials - start), len(root))) @ root.T
        out[start : start + len(x)] = 2 * np.max(np.abs(x) ** 2, axis=1)
    return out


def main():
    rng = np.random.default_rng(SEED)
    phase = common.phase_map(TIMES)
    phase -= phase.mean(axis=1, keepdims=True)

    def phasors(v):
        return np.exp(1j * (np.atleast_2d(v) @ phase))

    banks = {"central template alone": np.zeros((1, 9))}
    for tolerance in [0.20, 0.10, 0.05, 0.03]:
        bank = placement.place(common.EIGENVALUES, common.RADIUS, tolerance)
        banks[f"bank at {tolerance:.0%} total loss"] = bank["coordinates"]
    np.testing.assert_allclose(banks["bank at 3% total loss"], common.BANK_COORDINATES, atol=1e-8)
    banks["bank at 3% total loss"] = common.BANK_COORDINATES

    signals = rng.normal(size=(SIGNALS, 9))
    inside = np.sum(signals**2, axis=1) <= common.CRITICAL_Q
    single = {  # threshold for one template at each false-alarm probability
        "1e-2": -2 * np.log(1e-2),
        "1e-4": -2 * np.log(1e-4),
    }

    false_alarm = {"orbit known exactly": {"templates": 1, "thresholds": dict(single)}}
    curves = {label: {} for label in single}
    tail_curves = {label: {} for label in curves}
    tail = None  # the signal orbits worst for the central template
    losses = {}
    details = {}
    for label in curves:
        curve = one_template_curve(single[label], 1.0)
        curves[label]["orbit known exactly"] = curve
        tail_curves[label]["orbit known exactly"] = curve

    for name, coordinates in banks.items():
        count = len(coordinates)
        templates = phasors(coordinates)
        overlap = np.empty((SIGNALS, count), dtype=complex)
        for start in range(0, SIGNALS, 500):
            block = phasors(signals[start : start + 500])
            overlap[start : start + 500] = block @ templates.conj().T / TIMES
        kept = np.max(np.abs(overlap) ** 2, axis=1)
        loss = 1 - kept
        losses[name] = {
            "templates": count,
            "median": float(np.median(loss)),
            "mean": float(loss.mean()),
            "percentile_95": float(np.percentile(loss, 95)),
            "largest": float(loss.max()),
            "largest_inside_95_percent_region": float(loss[inside].max()),
            "fraction_above_3_percent": float(np.mean(loss > 0.03)),
            "fraction_above_20_percent": float(np.mean(loss > 0.20)),
        }
        if count == 1:
            thresholds = dict(single)
            false_alarm[name] = {"templates": 1, "thresholds": dict(single)}
            tail = loss >= np.percentile(loss, 95)
            exact = {t: one_template_curve(t, kept) for t in set(thresholds.values())}
            worst = {
                t: one_template_curve(t, kept[tail]) for t in set(thresholds.values())
            }
            for label, threshold in thresholds.items():
                curves[label][name] = exact[threshold]
                tail_curves[label][name] = worst[threshold]
            # Same root as the banks, to check the simulation against the exact curve.
            root = np.ones((1, 1), dtype=complex)
        else:
            gram = templates.conj() @ templates.T / TIMES
            root = np.linalg.cholesky(gram)
            maxima = noise_maxima(rng, root)
            thresholds = {}
            record = {}
            for label, alpha in [("1e-2", 1e-2), ("1e-4", 1e-4)]:
                k = int(round(alpha * NOISE_TRIALS))
                threshold = float(np.partition(maxima, -k)[-k])
                relative = np.sqrt((1 - alpha) / (alpha * NOISE_TRIALS))
                thresholds[label] = threshold
                record[label] = {
                    "threshold": threshold,
                    "monte_carlo_error": float(2 * relative),
                    "effective_independent_templates": float(
                        alpha * np.exp(threshold / 2)
                    ),
                    "noise_trials": NOISE_TRIALS,
                }
            false_alarm[name] = {"templates": count, "thresholds": record}
            del maxima
        # Simulated detection with the same noise at every rho.
        labels = list(thresholds)
        hits = np.zeros((len(labels), len(RHO)))
        tail_hits = np.zeros((len(labels), len(RHO)))
        for start in range(0, SIGNALS, 1000):
            m = overlap[start : start + 1000, None, :]
            in_tail = tail[start : start + 1000]
            noise = complex_normal(rng, (m.shape[0], NOISE_PER_SIGNAL, count)) @ root.T
            for r, rho in enumerate(RHO):
                stat = 2 * np.max(np.abs(rho / np.sqrt(2) * m + noise) ** 2, axis=2)
                for i, label in enumerate(labels):
                    found = stat > thresholds[label]
                    hits[i, r] += np.count_nonzero(found)
                    tail_hits[i, r] += np.count_nonzero(found[in_tail])
        simulated = hits / (SIGNALS * NOISE_PER_SIGNAL)
        if count == 1:
            exact = np.array([curves[label][name] for label in labels])
            details["largest_difference_simulated_minus_exact_one_template"] = float(
                np.max(np.abs(simulated - exact))
            )
        else:
            for i, label in enumerate(labels):
                curves[label][name] = simulated[i]
                tail_curves[label][name] = tail_hits[i] / (tail.sum() * NOISE_PER_SIGNAL)
        print(name, count, losses[name]["median"], flush=True)

    known = "orbit known exactly"

    def summarize(all_curves):
        table = {}
        for label, by_case in all_curves.items():
            table[label] = {}
            for name, curve in by_case.items():
                needed = {f"{t:.2f}": crossing(curve, t) for t in TARGETS}
                reference = {f"{t:.2f}": crossing(by_case[known], t) for t in TARGETS}
                table[label][name] = {
                    "templates": 1 if name == known else len(banks[name]),
                    "rho_for_detection": needed,
                    "ratio_to_known_orbit": {
                        key: (None if value is None else value / reference[key])
                        for key, value in needed.items()
                    },
                }
        return table

    detection = summarize(curves)
    tail_detection = summarize(tail_curves)

    # Check the 12-template bank at 1e-2 with noise and signals on the time grid.
    name = "bank at 3% total loss"
    templates = phasors(banks[name])
    threshold = false_alarm[name]["thresholds"]["1e-2"]["threshold"]
    check_rng = np.random.default_rng(SEED + 1)
    noise_trials = 200_000
    exceed = 0
    for start in range(0, noise_trials, 500):
        data = complex_normal(check_rng, (500, TIMES))
        x = data @ templates.conj().T / np.sqrt(TIMES)
        exceed += np.count_nonzero(2 * np.max(np.abs(x) ** 2, axis=1) > threshold)
    grid_check = {
        "threshold": threshold,
        "noise_trials": noise_trials,
        "false_alarm_fraction": exceed / noise_trials,
        "expected": 1e-2,
        "binomial_error": float(np.sqrt(1e-2 * 0.99 / noise_trials)),
        "signal_trials_per_rho": 5000,
        "detection": [],
    }
    curve = curves["1e-2"][name]
    for target in [0.50, 0.95]:
        rho = round(crossing(curve, target), 1)
        v = check_rng.normal(size=(5000, 9))
        found = 0
        for start in range(0, 5000, 500):
            signal = phasors(v[start : start + 500]) * rho / np.sqrt(2 * TIMES)
            data = signal + complex_normal(check_rng, (500, TIMES))
            x = data @ templates.conj().T / np.sqrt(TIMES)
            found += np.count_nonzero(2 * np.max(np.abs(x) ** 2, axis=1) > threshold)
        direct = float(curve[int(np.argmin(np.abs(RHO - rho)))])
        grid_check["detection"].append(
            {
                "rho": rho,
                "time_grid_fraction": found / 5000,
                "covariance_simulation_fraction": direct,
                "binomial_error": float(np.sqrt(direct * (1 - direct) / 5000)),
            }
        )

    result = {
        "pulsar": "J1400-1431",
        "span": "O4ab, uniform times",
        "times": TIMES,
        "signal_orbits": SIGNALS,
        "noise_draws_per_signal": NOISE_PER_SIGNAL,
        "seed": SEED,
        "statistic": "largest 2|x_k|^2 over templates; 2 degrees of freedom each",
        "fraction_of_signal_orbits_inside_95_percent_region": float(inside.mean()),
        "power_loss_over_signal_orbits": losses,
        "false_alarm": false_alarm,
        "detection": detection,
        "detection_for_orbits_worst_for_the_central_template": {
            "definition": "the 5% of signal orbits with the largest central-template loss",
            "orbits": int(tail.sum()),
            "smallest_central_template_loss": float(
                np.min(1 - np.abs(np.exp(1j * (signals[tail] @ phase)).mean(axis=1)) ** 2)
            ),
            **tail_detection,
        },
        "checks": {**details, "time_grid": grid_check},
        "curves": {
            "rho": RHO.tolist(),
            **{
                label: {name: np.asarray(c).tolist() for name, c in by_case.items()}
                for label, by_case in curves.items()
            },
        },
        "curves_for_orbits_worst_for_the_central_template": {
            label: {name: np.asarray(c).tolist() for name, c in by_case.items()}
            for label, by_case in tail_curves.items()
        },
    }
    common.RESULTS.mkdir(exist_ok=True)
    (common.RESULTS / "detection.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
