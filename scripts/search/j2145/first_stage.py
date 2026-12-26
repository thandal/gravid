"""Recompute the original selection, diagnostics and injection efficiencies."""
from collections import Counter

import numpy as np

from gravid.upper_limit import (binned_isotonic_efficiency, bootstrap_crossing,
                                efficiency_crossing)
from . import AB, ORBIT, read, rows
from .lines import orbit_factor_bounds, read_o4_catalog

SPLITS = ("H1_only", "L1_only", "O4a_joint", "O4b_joint")


def window(frequency, elapsed):
    """Allow either extreme of the nominal drift, then pad both ends."""
    shift = -1e-11 * elapsed
    return frequency + min(0, shift) - 50e-6, frequency + max(0, shift) + 50e-6


def annotate(peaks, tiles, later=False):
    """Expand detector lines and count matches at the measured peak, inclusively."""
    mask = read(AB / "mask.json")
    f = peaks["frequency_hz"]
    lines = np.zeros((2, len(f)), dtype=int)
    hardware = np.zeros((len(mask["injections"]), len(f)), dtype=bool)
    with np.load(ORBIT / "templates.npz") as archive:
        bounds = np.array([orbit_factor_bounds(archive[f"nodes_{t['tile']}"])[:2]
                           for t in tiles])
    for det, spec in mask["ssb"].items():
        name = f"O4{det}lines_v1.csv" if later else spec["catalog_file"]
        catalog = read_o4_catalog(AB / name, det)
        lo, hi = bounds[peaks["tile"]].T
        lo *= spec["barycentric_hz_per_detector_hz_min"]
        hi *= spec["barycentric_hz_per_detector_hz_max"]
        for i in (0, 1):
            subset = [r for r in catalog if r.always_present == bool(i)]
            starts = sorted(r.low_hz for r in subset)
            stops = sorted(r.high_hz for r in subset)
            lines[i] += (np.searchsorted(starts, f / lo, side="right")
                         - np.searchsorted(stops, f / hi))
        for flags, record in zip(hardware, mask["injections"]):
            band = record["detectors"][det]
            flags |= ((f >= lo * band["detector_frequency_low_hz"])
                      & (f <= hi * band["detector_frequency_high_hz"]))
    if not later:
        for name, result in (("known_line_match_count", lines.sum(axis=0)),
                             ("has_always_present_line", lines[1] > 0),
                             ("has_time_limited_line", lines[0] > 0),
                             ("hardware_injection_match_count", hardware.sum(axis=0))):
            np.testing.assert_array_equal(peaks[name], result)
    return lines[0] > 0, lines[1] > 0, hardware.any(axis=0)


def rank(reference, scores):
    """Add one to both the upper-tail count (including ties) and sample size."""
    if not len(reference):
        return np.full_like(scores, np.nan, dtype=float)
    count = len(reference) - np.searchsorted(np.sort(reference), scores)
    return (count + 1) / (len(reference) + 1)


def select(peaks, tiles, later=False):
    temporary, permanent, hardware = annotate(peaks, tiles, later)
    clean = ~(temporary | permanent | hardware)
    z = peaks["robust_z"]
    p = np.full_like(z, np.nan)
    table = []
    for t in tiles:
        here = peaks["tile"] == t["tile"]
        indices = np.flatnonzero(clean & here)
        np.testing.assert_allclose(z[here], (peaks["logz"][here] - t["logz_median"])
                                   / t["logz_mad_sigma"], atol=1e-6)
        p[here] = rank(z[indices], z[here])
        entry = dict(low=t["f_low"], high=min(500., t["f_high"]), n=len(indices), nodes=t["n_nodes"])
        if len(indices):
            j = indices[np.argmax(z[indices])]
            entry.update(cell=int(j), z=z[j], hz=peaks["frequency_hz"][j],
                         threshold=peaks["logz"][j], floor=2/(1+len(indices)))
        table.append(entry)
    if not later:
        np.testing.assert_allclose(peaks["tile_empirical_p"], p)
    threshold = 30 / clean.sum()
    selected = (p <= threshold) & ~hardware
    kept = selected & (~permanent | temporary)
    cells = np.flatnonzero(kept)
    boundary = ((np.diff(peaks["frequency_hz"][cells]) > .01)
                | (np.diff(peaks["tile"][cells]) != 0))
    clusters = np.split(cells, np.flatnonzero(boundary) + 1)
    summary = dict(tiles=table, clean=int(clean.sum()), threshold=threshold,
                   hardware=int(hardware.sum()), marked=int((temporary | permanent).sum()),
                   selected=int(selected.sum()), kept=len(cells), clusters=len(clusters),
                   unmarked_selected=int((clean & kept).sum()))
    return summary, clean, selected, clusters


def classify(z, freq, cut=np.inf):
    if cut < 3:
        return "catalog_time_limited_line"
    for pair, name in ((z[:2], "detector"), (z[2:], "epoch")):
        if max(pair) >= 5 and min(pair) < 3:
            return name + "_inconsistent"
    if min(z) >= 3 and np.ptp(freq) <= .00042:
        return "followup_outlier"
    return "inconclusive"


def consistency(peaks, table, clean, selected, groups):
    with np.load(AB / "splits.npz") as source:
        splits = dict(source)
    cells = splits["cell"]
    np.testing.assert_array_equal(cells, np.arange(len(cells)))
    np.testing.assert_allclose(splits["frequency_hz"], peaks["frequency_hz"][cells], rtol=0)
    z = np.column_stack([splits[name + "_robust_z"] for name in SPLITS])
    f = np.column_stack([splits[name + "_frequency_hz"] for name in SPLITS])
    checks = read(AB / "checks.json")
    epoch = read(AB / "tiles.json")[0]["frequency_epoch"]
    for j, key in enumerate(SPLITS):
        low, high = window(splits["frequency_hz"], checks["epoch"][key]-epoch)
        assert np.all((low <= f[:, j]) & (f[:, j] <= high))
    centers = np.concatenate([np.column_stack([entry["z"][k] for k in SPLITS])
                              for entry in checks["controls"].values()])
    counts = Counter()
    for group, r in zip(groups, rows(AB / "clusters.csv"), strict=True):
        j = group[peaks["robust_z"][group].argmax()]
        assert len(group) == int(r["member_count"])
        assert peaks["frequency_hz"][j] == float(r["representative_frequency_hz"])
        np.testing.assert_allclose(z[j], [float(r[s+"_robust_z"]) for s in SPLITS])
        np.testing.assert_allclose(f[j], [float(r[s+"_frequency_hz"]) for s in SPLITS], rtol=0)
        for value, key in zip(f[j], SPLITS):
            assert float(r[key+"_allowed_frequency_low_hz"]) <= value <= float(
                r[key+"_allowed_frequency_high_hz"])
        label = classify(z[j], f[j], float(r["catalog_cut_robust_z"] or "inf"))
        assert r["disposition"] == label
        counts[label] += 1
    control = (clean[cells] & ~selected[cells] & (splits["subject_quarantine"] == "")
               & (peaks["robust_z"][cells] >= 6))
    extra = {t["cell"]: z[t["cell"]].tolist() for t in table
             if t["n"] and t["floor"] > 30 / clean.sum()}
    calibration = rows(AB / "split_calibration.csv")
    passed = []
    detected = []
    for r in calibration:
        passed.append(classify([float(r[k]) for k in SPLITS],
                               [float(r[k+"_hz"]) for k in SPLITS]) == "followup_outlier")
        detected.append(float(r["joint_logz"]) >= table[int(r["tile"])]["threshold"])
        assert detected[-1] == (r["detected"] == "True")
    return dict(counts=dict(counts), extra=extra, controls=int(control.sum()),
                centers=len(centers), centers_pass=int(np.all(centers >= 3, axis=1).sum()),
                all_four=int(np.all(z[control] >= 3, axis=1).sum()),
                calibration=len(passed), passed=int(sum(passed)), detected=int(sum(detected)),
                both=int(np.sum(np.logical_and(passed, detected))))


def efficiency(table):
    data = rows(AB / "injections.csv")
    for stored in rows(AB / "sensitivity.csv"):
        i = int(stored["tile"])
        tile = table[i]
        sample = [r for r in data if int(r["tile"]) == i]
        assert len(sample) == 80
        h = np.array([float(r["h0"]) for r in sample])
        found = [float(r["recovered_logz"]) >= tile["threshold"] for r in sample]
        for r, decision in zip(sample, found):
            assert abs(float(r["recovered_frequency_hz"]) -
                       float(r["expected_frequency_hz"])) <= 50e-6
            assert decision == (r["detected"] == "True")
        point, interval, valid, _ = bootstrap_crossing(
            h, found, n_bins=10, n_bootstrap=2000, seed=214595+i)
        assert valid == int(stored["crossings"]) and sum(found) == int(stored["detections"])
        np.testing.assert_allclose([tile["threshold"], point, *interval],
                                   [float(stored[k]) for k in ("threshold", "h95", "low", "high")],
                                   rtol=1e-10, atol=0)
        estimates = [efficiency_crossing(binned_isotonic_efficiency(h, found, n_bins=b))
                     for b in (5, 6, 8, 10, 12, 15, 20)]
        tile.update(h95=point, interval=interval, valid=valid, detections=int(sum(found)),
                    binning=estimates)


def pilot():
    data = read(AB / "pilot.json")
    clear = [r for run in data for r in run["replay_cells"] if r["clear"]]
    trials = [r for run in data for r in run["trials"]]
    result = dict(trials=len(trials), selected=sum(r["added"]["peak"]["selected"] for r in trials),
                  clear=len(clear), same=sum(abs(r["bin_difference"]) <= 1 for r in clear))
    for width in (50, 200):
        matches = [r for r in trials if r["added"]["peak"]["selected"] and
                   abs(r["added"]["peak"]["frequency_hz"] - r["f"]) <= width*1e-6]
        result[width] = dict(counts=dict(Counter(r["stratum"] for r in matches)),
                             survivors=sum(r["added"]["evaluated"]["disposition"] ==
                                           "followup_outlier" for r in matches),
                             min_z=min(r["added"]["peak"]["z"] for r in matches))
    return result


def first_stage():
    with np.load(AB / "maxima.npz") as source:
        peaks = dict(source)
    np.testing.assert_array_equal(peaks["cell"], np.arange(45000))
    tiles = read(AB / "tiles.json")
    result, clean, selected, clusters = select(peaks, tiles)
    result["splits"] = consistency(peaks, result["tiles"], clean, selected, clusters)
    later, _, _, updated = select(peaks, tiles, later=True)
    old = set(np.concatenate(clusters))
    later["new_clusters"] = sum(old.isdisjoint(group) for group in updated)
    result.update(later=later, pilot=pilot())
    efficiency(result["tiles"])
    return result
