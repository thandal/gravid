"""Reconstruct the all-O4 orbit grids and whole-cell line and injection masks."""
import gzip
import json

import numpy as np

from gravid.orbital_metric import window_metric
from gravid.posterior import OrbitalPosterior, nodes_metric
from . import AB, BIN, O4, ORBIT, SEGMENT, read
from .lines import orbit_factor_bounds, read_o4_catalog

START = 1368921600 + .5/64


def exposure(periods):
    """Placement weights before cuts, from public DATA intervals."""
    seconds = np.zeros(365)
    for period in periods:
        for detector in ("H1", "L1"):
            for a, b in period["live"][detector]:
                for j in range(max(0, int((a-START)//SEGMENT)), int((b-START)//SEGMENT)+1):
                    left = START + j*SEGMENT
                    seconds[j] += min(b, left+SEGMENT) - max(a, left)
    return seconds


def whole_cells(edges, lower, upper):
    """Keep [f,f+0.01) exactly when it misses all closed intervals."""
    return (np.searchsorted(np.sort(lower), edges+.01) ==
            np.searchsorted(np.sort(upper), edges, side="left"))


def masks(record, inputs, lines, handled, edges):
    """Account for frequency drift between each line and the endpoint."""
    lo, hi, _ = orbit_factor_bounds(record["nodes"])
    epoch = record["epoch"]
    starts = [period["start"] for period in inputs["periods"]]
    drift = [(np.ceil(max(0., epoch-t)/SEGMENT)+2)*BIN for t in starts]
    intervals = [(a*lo-drift[period], b*hi+BIN, (det, freq, comment) in handled)
                 for period, det, a, b, freq, comment in lines]
    for inj in inputs["hardware"]:
        f = [inj["f0_ref_hz"]+inj["fdot_hz_s"]*(t-inj["ref_time_gps"])
             for t in (START, epoch+SEGMENT)]
        speed = .00025+inj["speed"]
        intervals.append((min(f)*(1-speed)*lo-.002, max(f)*(1+speed)*hi+.002, False))
    lower, upper, removed = np.array(intervals).T
    keep = (removed == 0) if "groups" in record else np.ones(len(intervals), bool)
    return whole_cells(edges, lower, upper), whole_cells(edges, lower[keep], upper[keep])


def verify_inputs(data):
    inputs = read(O4 / "inputs.json")
    with gzip.open(O4 / "ssb_lines.json.gz") as source:
        lines = json.load(source)
    handled = {(d, r.nominal_hz, r.comment) for d in ("H1", "L1")
               for r in read_o4_catalog(AB / f"O4{d}lines_v1.csv", d)
               if r.line_type == 3 and r.comment.startswith("Violin mode contamination region")}
    seconds = exposure(inputs["periods"])
    active = np.flatnonzero(seconds > 0)
    weights = seconds[active] / seconds.sum()
    windows = [(START+i*SEGMENT, START+(i+1)*SEGMENT) for i in active]
    with np.load(ORBIT / "draws_2026.npz") as fit:
        prior = OrbitalPosterior(fit["mean"], fit["cov"])
    sizes = read(O4 / "phase.json")["bank_sizes"]
    for i, (t, record) in enumerate(zip(read(AB / "tiles.json"), inputs["tiles"], strict=True)):
        metrics = [window_metric(prior.mean, prior.cov, t["f_ref"]+32, a, b, n=128)
                   for a, b in windows]
        bank, _, _ = nodes_metric(prior, np.tensordot(weights, metrics, axes=1))
        nodes = [prior.mean] + [n for n in bank if not np.array_equal(n, prior.mean)]
        # The final four entries are the older mean, DR4 mean and two controls.
        assert sizes[i] == len(nodes)+2
        np.testing.assert_allclose(record["nodes"][:-4], nodes, rtol=1e-9)
        tile = data[i*3072:(i+1)*3072]
        edges = np.array([float(r["low_hz"]) for r in tile])
        old, new = masks(record, inputs, lines, handled, edges)
        for mask, key in [(old, "prior_unmarked"), (new, "eligible")]:
            np.testing.assert_array_equal(mask, [r[key] == "True" for r in tile])
        for group in record.get("groups", []):
            applied = any(w != [] for w in group["windows"])
            for j in range(group["first"], group["stop"]):
                assert applied == (data[j]["time_cut"] == "True")
    segments = inputs["segments"]
    occupied = {k for k, *_ in segments}
    return dict(blocks=len(occupied), joint_blocks=len(segments)-len(occupied),
                days={d: sum(n for _, det, n, _ in segments if det == d)/64/86400
                      for d in ("H1", "L1")}, templates=sizes)
