"""Conditional phase tests on antenna-selected detector tracks with real gaps."""
import numpy as np

from gravid.orbit import bsb_delay
from gravid.tracking import max_drop, track
from . import BIN, O4, SEGMENT, read, rows


def empirical(observed, draws):
    ge = int(np.sum(draws >= observed))
    return dict(exceedances=ge, trials=len(draws), p=(1+ge)/(1+len(draws)))


LENGTHS = (2, 4, 8, 16, 32, 64, 128, 256, 364)
SEED = 2026122301
CLOCK = 364


def by_block(y, m, clock, length):
    """Collapse all site contributions into one coherent projection per time block."""
    starts = np.r_[0, np.flatnonzero(np.diff(clock//length))+1]
    group_m = np.add.reduceat(m, starts, axis=0)
    inv = np.linalg.inv(np.linalg.cholesky(group_m))
    group_id = np.searchsorted(starts, np.arange(len(clock)), side="right")-1
    whitened = (inv[group_id] @ y[:, :, None])[..., 0]
    return whitened, starts


def group_value(whitened, starts, phase):
    """Sum coherent 2F at the chosen duration, refitting both polarizations per group."""
    z = np.add.reduceat(phase[..., None]*whitened, starts, axis=-2)
    return 2*np.sum(abs(z)**2, axis=(-2, -1))


def growth(clock, y, m, trials, lengths=LENGTHS, seed=SEED, offset=0):
    """Compare phase propagation from block to block with common rotations of both sites.

    The conditional mean and variance of the coherent sum follow from
    uniform independent angles. Its angle-dependent part is a sum of
    4 Re(exp(i*(phi_j-phi_i)) times the whitened inner product) over i<j.
    """
    points = []
    draws = np.empty((trials, len(lengths)))
    for n, length in enumerate(lengths):
        # Moving the grouping boundaries leaves the randomization clock fixed.
        whitened, starts = by_block(y, m, clock+offset, length)
        gram = np.add.reduceat(whitened[:, :, None] * whitened[:, None, :].conj(), starts, axis=0)
        power = np.sum(abs(whitened)**2, axis=-1)
        variance = 4*(np.sum(abs(gram)**2)-np.sum(power**2))
        if not variance > 0:
            raise ValueError("no coherent pairs")
        sigma = np.sqrt(variance)
        expected = 2*power.sum()
        measured = group_value(whitened, starts, np.ones(len(y)))
        value = (measured-expected)/sigma
        # The same clock rotations are used for every duration and target.
        rng = np.random.default_rng(seed)
        for start in range(0, trials, 512):
            stop = min(trials, start+512)
            angles = rng.uniform(-np.pi, np.pi, (stop-start, CLOCK))
            score = group_value(whitened, starts, np.exp(1j*angles[:, clock]))
            draws[start:stop, n] = (score-expected)/sigma
        points.append(dict(days=length*2.5, groups=len(starts), two_f=float(measured),
                           expected=float(expected), phase_z=float(value),
                           tail=empirical(value, draws[:, n])))
    best = max(points, key=lambda a: a["phase_z"])
    maximum = draws.max(axis=1)
    return dict(points=points, best_days=best["days"], peak=best["phase_z"],
                within_search=empirical(best["phase_z"], maximum)), maximum


def agreement(clock, terms, trials, length=1, seed=SEED+1):
    """Uniform Livingston rotations relative to Hanford on a common fine or coarse clock."""
    n = (CLOCK+length-1)//length
    by_group = np.zeros(n, complex)
    np.add.at(by_group, clock//length, terms)
    sigma = np.sqrt(.5*np.vdot(by_group, by_group).real)
    if not sigma > 0:
        raise ValueError("no inter-site information")
    obs = float(by_group.sum().real/sigma)
    draws = np.empty(trials)
    rng = np.random.default_rng(seed)
    for start in range(0, trials, 1024):
        stop = min(trials, start+1024)
        angles = rng.uniform(-np.pi, np.pi, (stop-start, n))
        draws[start:stop] = (np.exp(1j*angles) @ (by_group/sigma)).real
    return dict(z=obs, days=length*2.5, cross=float(by_group.sum().real),
                tail=empirical(obs, draws)), draws


def predicted(fit, epoch, clock, reference):
    """Express a constant-spin-down fit in the track's orbital coordinates."""
    tau = 1368921600 + .5/64 + (clock+.5)*SEGMENT

    def rate(node):
        return 1 + (bsb_delay(tau+60., *node) - bsb_delay(tau-60., *node))/120

    u = tau - epoch + bsb_delay(tau, *fit["node"])
    return (fit["f_hz"] + fit["fdot"]*u)*rate(fit["node"])/rate(reference)


def check_path(candidate, data, table):
    """Rebuild the Viterbi path, cross terms and full coherent fit value."""
    k, clock, m, y = (data[key] for key in ("k", "clock", "m", "y"))
    drops = max_drop(np.diff(k)*SEGMENT, BIN)
    path, score = track(data["score"], drops, endpoint=0)
    scale = np.sqrt(np.add.accumulate(data["variance"], dtype="f4")[-1])
    np.testing.assert_allclose(score / scale, candidate["raw"], rtol=2e-6)
    cells = np.searchsorted(k, clock)
    np.testing.assert_array_equal(k[cells], clock)
    np.testing.assert_array_equal(path, path[cells][np.searchsorted(clock, k)])
    selected = candidate["frequency"] + path[cells]*BIN
    fit = candidate["fit"]
    smooth = predicted(fit, candidate["epoch"], clock, candidate["theta"])
    terms = 4*np.sum(y[:, 0].conj()*np.linalg.solve(
        m.sum(axis=1), y[:, 1, :, None])[..., 0], axis=1)
    for result, key in [(clock, "block"), (selected, "track_hz"),
                        (smooth, "smooth_hz_in_track_frame"),
                        (terms.real, "cross_real"), (terms.imag, "cross_imag")]:
        np.testing.assert_allclose(result, [float(r[key]) for r in table], rtol=0, atol=1e-9)
    total = data["smooth_y"].sum(axis=0)
    two_f = 2*np.vdot(total, np.linalg.solve(m.sum(axis=(0, 1)), total)).real
    np.testing.assert_allclose(two_f, fit["two_f"])
    error = abs(selected-smooth)
    return terms, dict(median_microhz=float(np.median(error)*1e6),
                       within_bin=int(np.sum(error <= BIN)), two_f=float(two_f))


def phase():
    record = read(O4 / "phase.json")
    table = rows(O4 / "tracks.csv")
    samples = {"cross_draw": [], "growth_draw": [], "independent": []}
    candidates = []
    for c in record["candidates"]:
        with np.load(O4 / f"{c['cell']}.npz") as source:
            data = dict(source)
        terms, values = check_path(c, data, [r for r in table if int(r["cell"]) == c["cell"]])
        clock = data["clock"]
        cross, x = agreement(clock, terms, 49999)
        trend, g = growth(clock, data["wave"].sum(axis=1), data["m"].sum(axis=1), 9999)
        candidates.append(dict(**values, trend=trend, cross=cross["z"], cell=c["cell"]))
        samples["cross_draw"].append((cross["z"], x))
        samples["growth_draw"].append((trend["peak"], g))
        # Calibrate the grid maximum. The later continuous refinement is descriptive.
        samples["independent"].append((c["smooth_grid"], data["independent"]))
    tests = {}
    for key, pairs in samples.items():
        obs, simulated = zip(*pairs)
        single = [empirical(value, draws) for value, draws in pairs]
        family = empirical(max(obs), np.max(simulated, axis=0))
        reference = record["tests"][key]
        for computed, stored in zip([family, *single], [reference["family"],
                                                       *reference["individual"]], strict=True):
            assert computed["exceedances"] == stored["exceedances"]
        tests[key] = dict(family=family, individual=single, index=int(np.argmax(obs)))
    return dict(candidates=candidates, tests=tests,
                adjusted=min(1., 3*min(r["family"]["p"] for r in tests.values())))


def five_days():
    data = read(O4 / "five_days.json")
    summary = {}
    for key, names in (("original", ("S1", "S2", "I1")), ("survey", ("43333", "28358", "37348"))):
        results = []
        amplitudes = (0., 2e-26, 4e-26, 1.2e-25)
        for name in names:
            if tuple(row["h0"] for row in data[name]["results"]) != amplitudes:
                raise ValueError(f"Unexpected five-day amplitude order for {name}")
        for i, h0 in enumerate(amplitudes):
            scores = np.array([data[n]["results"][i]["maxima"] for n in names])
            z = (scores - scores.mean(axis=1, keepdims=True)) / scores.std(axis=1, keepdims=True)
            peak = np.max(z, axis=0)
            results.append(dict(h0=h0, kind="data" if h0 == 0 else "injection",
                                family=empirical(peak[0], peak[1:]),
                                individual=[dict(subject=name, **empirical(r[0], r[1:]))
                                            for name, r in zip(names, z, strict=True)]))
        summary[key] = results
    return summary
