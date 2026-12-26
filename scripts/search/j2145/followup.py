"""Recompute the O4c ranks, injection counts and all-O4 survey ordering."""
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import norm, rankdata

from . import AB, BIN, C, O4, read, rows
from .first_stage import rank, window
from .survey_inputs import verify_inputs


def lower_limit(successes, n):
    """One-sided Wilson lower limit, treating the trials as independent."""
    z = norm.ppf(.95)
    p = successes / n
    return (p + z*z/(2*n) - z*np.sqrt((p*(1-p)+z*z/(4*n))/n)) / (1 + z*z/n)


def recurrence():
    with np.load(C / "controls.npz") as archive:
        control = dict(archive)
    runs = {r["run"]: r for r in read(C / "inputs.json")["control_runs"]}
    cases = read(C / "subjects.json")
    tiles = read(AB / "tiles.json")
    epoch = tiles[0]["frequency_epoch"]
    with np.load(AB / "maxima.npz") as peaks:
        f = peaks["frequency_hz"]
        clean = (peaks["known_line_match_count"] + peaks["hardware_injection_match_count"]) == 0
        use = clean & (peaks["tile_empirical_p"] > 30 / clean.sum())
        for r in cases:
            use &= abs(f - r["frequency_at_o4ab_epoch_hz"]) > .03
        tile_numbers = peaks["tile"]
    for key, run in runs.items():
        tile = tiles[run["tile"]]
        keep = use & (tile_numbers == run["tile"])
        keep &= (f-tile["f_low"] >= .2) & (tile["f_high"]-f >= .2)
        assert keep.sum() == len(control[key])

    def tail(tile, z, det="joint"):
        return float(rank(control[f"t{int(tile):02d}_clean_{det}"], float(z)))

    original = {(r["tile"], r["injection"]): r for r in rows(AB / "injections.csv")}
    targets = {r["id"]: r["o4ab_first_stage_robust_z"] - 1 for r in cases}
    power = defaultdict(list)
    for name in ("injections", "unscaled"):
        for r in rows(C / (name + ".csv")):
            source = original[r["tile"], r["injection"]]
            meta = tiles[int(r["tile"])]
            z = (float(source["recovered_logz"]) - meta["logz_median"]) / meta["logz_mad_sigma"]
            assert z >= 20
            amplitude = float(source["h0"])
            if name == "injections":
                if r["population"] != "2024":
                    assert float(r["m_new"]) <= .5
                    z *= (1 - float(r["m_new"])) / (1 - float(r["m_old"]))
                amplitude *= np.sqrt(targets[r["subject"]] / z)
            np.testing.assert_allclose(float(r["h0"]), amplitude, rtol=1e-10, atol=0)
            p = tail(r["tile"], r["robust_z"])
            np.testing.assert_allclose(p, float(r["p"]))
            key = (r["subject"], r["population"]) if name == "injections" else ("strong", "")
            power[key].append(p <= .005)
    strong = power.pop(("strong", ""))
    subjects = []
    for r in cases:
        ranks = {}
        for det in ("joint", "H1", "L1"):
            run = runs[f"t{r['tile']:02d}_clean_{det}"]
            low, high = window(r["frequency_at_o4ab_epoch_hz"], run["frequency_epoch_gps"]-epoch)
            assert low <= r[det]["recovered_frequency_hz"] <= high
            np.testing.assert_allclose([low, high], r[det]["window_hz"], rtol=0, atol=1e-10)
            z = (r[det]["logz"] - run["median_logz"]) / run["robust_scale"]
            np.testing.assert_allclose(z, r[det]["robust_z"])
            ranks[det] = tail(r["tile"], r[det]["robust_z"], det)
            np.testing.assert_allclose(ranks[det], r[det]["p_unannotated"])
        groups = {}
        for (subject, model), flags in power.items():
            if subject == r["id"]:
                n, k = len(flags), sum(flags)
                bound = float(lower_limit(k, n))
                reference = r["power"]["by_population"][model]
                assert (k, n) == (reference["recovered"], reference["injections"])
                np.testing.assert_allclose(bound, reference["wilson_lower_95"])
                groups[model] = dict(n=n, recovered=k, lower=bound, sufficient=n>=30 and bound>=.8)
        subjects.append(dict(id=r["id"], hz=r["frequency_at_o4ab_epoch_hz"],
                             z=r["o4ab_first_stage_robust_z"], ranks=ranks, groups=groups))
    return dict(subjects=subjects, strong=sum(strong), n_strong=len(strong),
                recovered=sum(map(sum, power.values())), trials=sum(map(len, power.values())))


def detrend(values, common, *, block_cells=64, offset=0):
    """Estimate smooth in-band bias from alternating blocks (0.64 Hz by default).

    Using the same background in all maps is useful near detector lines but
    gives the unwarped template a different frequency response at the edges.
    No cell contributes to the fit used to score it. Each fold fits a smooth
    quartic and estimates its own MAD. Outlier clipping only affects the fit.
    """
    x = np.arange(len(values))
    result = np.full(len(values), np.nan)
    if not common.any():
        return result
    for fold in (0, 1):
        test = ((x + offset) // block_cells) % 2 == fold
        reference = common & ~test
        fit = reference.copy()
        for _ in range(5):
            if fit.sum() < 5:
                raise ValueError("too few cells for detrending")
            trend = np.polynomial.Chebyshev.fit(x[fit], values[fit], 4)
            residual = values - trend(x)
            residual -= np.median(residual[reference])
            scale = 1.4826 * np.median(np.abs(residual[reference]))
            if not np.isfinite(scale) or scale <= 0.:
                raise ValueError("invalid frequency-dependent scale")
            fit = reference & (np.abs(residual) < 3 * scale)
        result[test & common] = residual[test & common] / scale
    return result


def paired():
    trials = defaultdict(dict)
    for r in rows(O4 / "paired.csv"):
        key = tuple(r[k] for k in ("tile", "cell", "model", "h", "injected_endpoint"))
        assert r["method"] not in trials[key]
        within = float(r["error"]) <= BIN * 1e6
        assert within == (r["localized"] == "True")
        trials[key][r["method"]] = within
    return dict(n=len(trials), power=sum(r["power"] for r in trials.values()),
                antenna=sum(r["antenna"] for r in trials.values()),
                lost=sum(r["power"] and not r["antenna"] for r in trials.values()))


def survey():
    data = rows(O4 / "survey.csv.gz")
    np.testing.assert_array_equal([int(r["cell"]) for r in data], np.arange(45000))
    sites = np.array([r["sites"] for r in data])
    tiles = np.array([int(r["tile"]) for r in data])
    clear = np.array([r["eligible"] == "True" for r in data])
    original = np.array([r["prior_unmarked"] == "True" for r in data])
    changed = np.array([r["time_cut"] == "True" for r in data])
    assert np.all(clear[original]) and np.all(changed[clear != original])
    leaders = []
    isolated = []
    for column, field, number in (("score", "rank", 2), ("2026", "mean_rank", 1),
                                  ("isolated", None, 2)):
        peaks = np.array([r[column+"_max"] for r in data],
                         dtype="f4" if field == "rank" else "f8")
        for group in np.unique(sites):
            use = clear & (sites == group)
            z = np.full(len(peaks), np.nan)
            for tile in np.unique(tiles[use]):
                here = tiles == tile
                z[here] = detrend(peaks[here], use[here])
            index = np.flatnonzero(use)
            ranks = rankdata(-z[use], method="min")
            np.testing.assert_allclose(z[use], [float(data[j][column+"_detrended"]) for j in index],
                                       atol=1e-5)
            if field:
                np.testing.assert_array_equal(ranks, [int(data[j][field]) for j in index])
            if group == "H1+L1":
                for j in index[np.argsort(ranks)[:number]]:
                    entry = dict(cell=int(j), z=float(z[j]), method=column,
                                 hz=float(data[j][column+"_hz"]))
                    if column == "score":
                        entry["fixed_2026_z"] = float(data[j]["2026_detrended"])
                    if column == "isolated":
                        isolated.append(entry)
                    else:
                        leaders.append(entry)
    for leader, c in zip(leaders, read(O4 / "phase.json")["candidates"], strict=True):
        assert c["cell"] == leader["cell"] and leader["hz"] == c["frequency"]
        np.testing.assert_allclose(c["detrended"], leader["z"])
    return dict(original=int(original.sum()), eligible=dict(Counter(sites[clear])),
                excluded=int((~clear).sum()), upper=int(clear[tiles>=13].sum()),
                leaders=leaders, isolated_leaders=isolated,
                paired=paired(), inputs=verify_inputs(data))
