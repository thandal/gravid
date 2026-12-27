"""Repeat the J1400-1431 loss calculation with the real observing times.

The bank was placed for equal weight at every time across O4ab, including
the break between O4a and O4b and every gap. Here each time is weighted by
how long LIGO Hanford (H1) and Livingston (L1) had public data around it,
using the GWOSC DATA segments within the official limits of O4a and O4b.
A time with both detectors observing counts twice. The script recomputes
the phase metric and the losses of the central template and the bank for
the same drawn orbits as draw_losses.py.

Detector times are used as barycentric times. The two differ by up to about
nine minutes, which is small beside the 9.5-day orbit.

Writes results/observing_times.json.
"""

import hashlib
import json

import numpy as np
from common import CRITICAL_Q, EIGENVALUES, O4A, O4AB, O4B, RESULTS, INPUTS, WORK, phase_map
from exact import DRAWS, SEED, TIMES, by_region, draws, exact_losses

SEGMENTS = INPUTS / "segments"
DETECTORS = ("H1", "L1")
RUNS = {"O4a": O4A, "O4b": O4B}
DENSE = 32768


def gps(mjd):
    """GPS seconds of a UTC MJD in 2023-2025 (GPS runs 18 s ahead of UTC)."""
    return (np.asarray(mjd) - 44244.0) * 86400.0 + 18.0


LIMITS = {run: tuple(int(round(float(gps(x)))) for x in span) for run, span in RUNS.items()}
assert LIMITS == {"O4a": (1368975618, 1389456018), "O4b": (1396796418, 1422118818)}


def load(run, detector):
    """Public data segments of one detector, clipped to the official run limits."""
    dataset, flag = f"{run}_4KHZ_R1", f"{detector}_DATA"
    path = SEGMENTS / f"{dataset}_{flag}.json"
    start, end = LIMITS[run]
    data = json.loads(path.read_text())
    if (data["dataset"], data["id"]) != (dataset, flag):
        raise ValueError(f"{path}: wrong data selection")
    if data["start"] > start or data["end"] < end:
        raise ValueError(f"{path}: does not cover the run")
    all_segments = np.asarray(data["segments"], dtype=np.int64)
    if np.any(all_segments[:, 0] >= all_segments[:, 1]) or np.any(
        all_segments[1:, 0] < all_segments[:-1, 1]
    ):
        raise ValueError(f"{path}: invalid or overlapping segments")
    clipped = np.clip(all_segments, start, end)
    clipped = clipped[clipped[:, 1] > clipped[:, 0]]
    record = {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source": f"https://gwosc.org/timeline/segments/json/{dataset}/{flag}/"
                  f"{data['start']}/{data['end']-data['start']}/",
        "query_gps": [int(data["start"]), int(data["end"])],
        "seconds_outside_official_run_limits": int(
            np.diff(all_segments).sum() - np.diff(clipped).sum()
        ),
    }
    return clipped, record


def covered(segments, x):
    """Seconds of data before each GPS time in x."""
    starts, ends = segments[:, 0], segments[:, 1]
    total = np.concatenate([[0], np.cumsum(ends - starts)])
    k = np.searchsorted(starts, x, side="right")
    partial = np.zeros(len(x))
    inside = k > 0
    last = np.minimum(x[inside], ends[k[inside] - 1]) - starts[k[inside] - 1]
    partial[inside] = last - (ends[k[inside] - 1] - starts[k[inside] - 1])
    return total[k] + partial


def overlap(a, b):
    """Seconds during which both sets of segments have data."""
    total, i, j = 0, 0, 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i, 1], b[j, 1]) - max(a[i, 0], b[j, 0]))
        if a[i, 1] < b[j, 1]:
            i += 1
        else:
            j += 1
    return int(total)


def cell_seconds(segments, n_times):
    """Seconds of data nearest to each of n equally spaced times across O4ab."""
    times = gps(np.linspace(*O4AB, n_times))
    edges = np.concatenate([[times[0]], (times[1:] + times[:-1]) / 2, [times[-1]]])
    return np.diff(covered(segments, edges))


def metric(weights, linear_map):
    """Phase metric in v for the given time weights, constant phase free."""
    mean = linear_map @ weights / weights.sum()
    centred = linear_map - mean[:, None]
    return (centred * weights) @ centred.T / weights.sum()


segments, sources, duty = {}, {}, {}
for run in RUNS:
    length = LIMITS[run][1] - LIMITS[run][0]
    for detector in DETECTORS:
        segments[run, detector], sources[f"{run} {detector}"] = load(run, detector)
    both = overlap(segments[run, "H1"], segments[run, "L1"])
    live = {d: int(np.diff(segments[run, d]).sum()) for d in DETECTORS}
    duty[run] = {
        "run_length_days": length / 86400,
        "H1_fraction_of_run_with_data": live["H1"] / length,
        "L1_fraction_of_run_with_data": live["L1"] / length,
        "both_detectors_fraction": both / length,
        "at_least_one_detector_fraction": (live["H1"] + live["L1"] - both) / length,
    }
merged = {d: np.vstack([segments[run, d] for run in RUNS]) for d in DETECTORS}
grid_seconds = float(gps(O4AB[1]) - gps(O4AB[0]))
duty["O4ab grid including the break"] = {
    "grid_length_days": grid_seconds / 86400,
    "H1_fraction_of_grid_with_data": float(np.diff(merged["H1"]).sum() / grid_seconds),
    "L1_fraction_of_grid_with_data": float(np.diff(merged["L1"]).sum() / grid_seconds),
}

metrics = {}
for n_times in (TIMES, DENSE):
    linear_map = phase_map(n_times)
    weights = {d: cell_seconds(merged[d], n_times) for d in DETECTORS}
    weights["H1 plus L1"] = weights["H1"] + weights["L1"]
    weights["uniform"] = np.ones(n_times)
    row = {}
    for label, w in weights.items():
        g = metric(w, linear_map)
        values, vectors = np.linalg.eigh(g)
        row[label] = {
            "eigenvalues": values[::-1].tolist(),
            "largest_eigenvalue_relative_to_uniform": float(values[-1] / EIGENVALUES[0]),
            "metric_along_the_nine_bank_axes": np.diag(g).tolist(),
            "alignment_of_leading_direction_with_first_bank_axis": float(abs(vectors[0, -1])),
        }
    metrics[f"{n_times} times"] = row
    if n_times == TIMES:
        observed = weights["H1 plus L1"]
        assert np.isclose(
            observed.sum(), sum(np.diff(merged[d]).sum() for d in DETECTORS), rtol=1e-12
        )

v = draws()
uniform = exact_losses(v)
weighted = exact_losses(v, weights=observed)
inside = (v**2).sum(axis=1) <= CRITICAL_Q
np.savez(
    WORK / "observing_times_losses.npz",
    v=v,
    central_loss=weighted[:, 0],
    bank_loss=weighted[:, 1:].min(axis=1),
    best_template=weighted[:, 1:].argmin(axis=1),
    weights=observed,
)
result = {
    "seed": SEED,
    "draws": DRAWS,
    "times_per_orbit": TIMES,
    "time_span_mjd": list(O4AB),
    "weights": "seconds of public H1 data plus seconds of public L1 data nearest to each grid time, within the official limits of O4a and O4b",
    "official_run_limits_gps": {run: list(limits) for run, limits in LIMITS.items()},
    "segment_files": sources,
    "duty_cycles": duty,
    "fraction_of_grid_times_with_no_data": float((observed == 0).mean()),
    "phase_metric": metrics,
    "observed_time_weights": {
        "central_template_alone": by_region(v, weighted[:, 0]),
        "bank_of_12_templates": by_region(v, weighted[:, 1:].min(axis=1)),
        "draws_where_best_template_differs_from_uniform_weights": float(
            (weighted[:, 1:].argmin(axis=1) != uniform[:, 1:].argmin(axis=1)).mean()
        ),
    },
    "uniform_time_weights_same_draws": {
        "central_template_alone": by_region(v, uniform[:, 0]),
        "bank_of_12_templates": by_region(v, uniform[:, 1:].min(axis=1)),
    },
    "largest_change_in_loss_from_uniform_weights": {
        "central_template_alone": float(np.abs(weighted[:, 0] - uniform[:, 0]).max()),
        "bank_of_12_templates": float(
            np.abs(weighted[:, 1:].min(axis=1) - uniform[:, 1:].min(axis=1)).max()
        ),
    },
    "scope": "Weights count observing time only. They ignore the detectors' changing noise level and the antenna response to this sky position. Full TEMPO2 delays; the bank is the one placed for uniform weights.",
}
RESULTS.mkdir(exist_ok=True)
(RESULTS / "observing_times.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
