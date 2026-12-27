#!/usr/bin/env python3
"""Loss of coherent power for J0437 along four lines in parameter space.

(a) the orbital period alone; (b) the period and the periastron advance rate
moved together by the same number of marginal standard deviations; (c) the
most probable joint change of all ten parameters given the period; (d) the
direction of the phase metric's largest eigenvalue. Sampling, weights and
delays are those of j0437_corner_scaling.py.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from j0437_corner_scaling import SAVED, Evaluator


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=SAVED / "loss_curves.json")
    args = ap.parse_args()
    ev = Evaluator()
    keys = list(ev.keys)
    sigma = np.sqrt(np.diag(ev.cov))
    pb, omdot = keys.index("PB"), keys.index("OMDOT")
    placement = np.array(json.loads((SAVED / "model_validation.json").read_text())["metric"])
    eigenvalues, rotation = np.linalg.eigh(placement)
    period_only = np.zeros(10)
    period_only[pb] = sigma[pb]
    pair = period_only.copy()
    pair[omdot] = sigma[omdot]
    directions = {
        "period alone": period_only,
        "period and periastron advance together": pair,
        "most probable joint change given the period": ev.cov[:, pb] / sigma[pb],
        "largest eigen-direction of the phase metric": ev.factor @ rotation[:, -1],
    }
    shifts = np.round(np.linspace(-3, 3, 61), 10)
    curves = {name: [ev.loss(s * d) for s in shifts] for name, d in directions.items()}

    cases = {c["name"]: c["power_loss"]["LAL"] for c in
             json.loads((SAVED / "uncertainty_crosscheck.json").read_text())["cases"]}
    one = int(np.argmin(abs(shifts - 1)))
    checks = {
        "period alone at one standard deviation": [curves["period alone"][one], cases["single_PB"]],
        "pair at one standard deviation": [curves["period and periastron advance together"][one],
                                           cases["PB_OMDOT_pair_only"]],
        "joint change at one standard deviation": [curves["most probable joint change given the period"][one],
                                                   cases["correlated_axis_0_1"]],
    }
    for name, (new, old) in checks.items():
        if abs(new / old - 1) > 1e-3:
            raise RuntimeError(f"{name}: {new} against saved {old}")
    result = dict(
        samples=ev.samples,
        parameter_order=keys,
        marginal_standard_deviations_canonical_units=sigma.tolist(),
        largest_metric_eigenvalue=float(eigenvalues[-1]),
        directions_canonical_units={name: d.tolist() for name, d in directions.items()},
        shift=shifts.tolist(),
        power_loss=curves,
        recomputed_and_saved_values=checks,
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    three = int(np.argmin(abs(shifts - 3)))
    for name, losses in curves.items():
        print(f"{name}: s=1 {losses[one]:.6g}, s=3 {losses[three]:.6g}, s=-1 {losses[60 - one]:.6g}, s=-3 {losses[0]:.6g}")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
