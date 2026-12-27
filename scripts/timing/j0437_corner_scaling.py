#!/usr/bin/env python3
"""Why the J0437 corner losses exceed the quadratic prediction.

The placement metric predicts the same loss, 9 * trace, at every corner of
the box |y_i| <= 3 in its own eigen-coordinates. The exact losses differ
between corners by a factor of twelve. This script recomputes the corners,
follows a few of them along the ray from the centre, and compares each
exact loss with the quadratic form of several metrics.

Sampling and weights follow validate_j0437_uncertainty.py: 16 times per
file (1,632 in all), inverse variance per file times squared template
amplitude. Binary delays come from LAL's T2 model.
"""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SAVED = ROOT / "scripts/timing/binary_model"


class Evaluator:
    """Exact binary phase changes and power losses at the sampled detector times."""

    def __init__(self, start=0):
        """``start`` picks which of every eight sampled times is kept (0 is the saved choice)."""
        import lalpulsar
        from cwinpy.parfile import PulsarParameters
        from cwinpy.signal import HeterodynedCWSimulator
        from gravid.cwinpy_adapter import _ensure_template_amplitude
        from gravid.j0437_campaign import load_chunk
        from gravid.j0437_model import (KEYS, SEARCH_PAR, apply_binary,
                                          binary_mean, load_covariance)
        self._lalpulsar, self._Parameters = lalpulsar, PulsarParameters
        self._apply, self.par_path, self.keys = apply_binary, SEARCH_PAR, KEYS
        par = _ensure_template_amplitude(PulsarParameters(str(SEARCH_PAR)))
        self.cov, _ = load_covariance()
        self.factor = np.linalg.cholesky(self.cov)
        self.mean = binary_mean(par)
        sampled = {}
        for path in sorted((ROOT / "results/campaign_het_v2").glob("het_*_g*.hdf5")):
            det, t, d, _ = load_chunk(path)
            ix = np.linspace(0, len(t) - 1, min(128, len(t)), dtype=int)[start::8]
            sampled.setdefault(det, []).append(
                (t[ix], np.full(len(ix), len(t) / len(ix) / np.var(d))))
        self.sims, weights, gps, base = [], [], [], []
        for det, blocks in sorted(sampled.items()):
            times = np.concatenate([b[0] for b in blocks])
            w = np.concatenate([b[1] for b in blocks])
            sim = HeterodynedCWSimulator(par, det, times)
            self.sims.append(sim)
            weights.append(w * abs(sim.model(newpar=par)) ** 2)
            gps.append(times.astype(np.longdouble) + sim.ssbdelay.data.astype(np.longdouble))
            base.append(sim.bsbdelay.data.copy())
        self.weights = np.concatenate(weights)
        self.weights /= self.weights.sum()
        self.base = np.concatenate(base)
        gps = np.concatenate(gps)
        self.frequency = np.asarray(2 * (np.longdouble(par["F0"]) + np.longdouble(par["F1"])
                                         * (gps + self.base - np.longdouble(par["PEPOCH"]))), float)
        self.samples = len(self.weights)

    def phase(self, delta):
        """Phase change in radians for a parameter offset, weighted mean removed."""
        q = self._apply(self._Parameters(str(self.par_path)), self.mean + np.asarray(delta, float))
        delay = np.concatenate([
            self._lalpulsar.HeterodynedPulsarGetBSBDelay(
                q.PulsarParameters(), s.gpstimes, s.ssbdelay,
                s._HeterodynedCWSimulator__edat).data.copy() for s in self.sims]) - self.base
        phase = 2 * np.pi * self.frequency * delay
        return phase - np.sum(self.weights * phase)

    def loss_of_phase(self, phase):
        return float(max(0.0, 1 - abs(np.sum(self.weights * np.exp(1j * phase))) ** 2))

    def loss(self, delta):
        return self.loss_of_phase(self.phase(delta))

    def jacobian(self, eps):
        """Phase change per unit of each whitened coordinate, by central differences."""
        return np.array([(self.phase(eps * self.factor[:, j]) - self.phase(-eps * self.factor[:, j]))
                         / (2 * eps) for j in range(len(self.keys))])

    def metric(self, eps):
        jac = self.jacobian(eps)
        return (jac * self.weights) @ jac.T, jac


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=SAVED / "corner_scaling.json")
    args = ap.parse_args()
    ev = Evaluator()
    placement = np.array(json.loads((SAVED / "model_validation.json").read_text())["metric"])
    eigenvalues, rotation = np.linalg.eigh(placement)
    signs = np.array(list(itertools.product((-3.0, 3.0), repeat=10)))
    corners = signs @ rotation.T                      # whitened coordinates z
    exact = np.array([ev.loss(ev.factor @ z) for z in corners])

    saved_cases = json.loads((SAVED / "uncertainty_crosscheck.json").read_text())["cases"]
    saved = np.array([c["power_loss"]["LAL"] for c in saved_cases if c["name"].startswith("corner_")])

    # Metrics on the loss samples at three derivative steps, and the phase they predict.
    metrics, jacobians = {}, {}
    for eps in (0.01, 0.1, 1.0):
        metrics[eps], jacobians[eps] = ev.metric(eps)
    quadratic = {
        "placement metric (13,056 samples, step 0.1)": np.einsum("ij,jk,ik->i", corners, placement, corners),
        **{f"metric on the loss samples, step {eps}": np.einsum("ij,jk,ik->i", corners, m, corners)
           for eps, m in metrics.items()},
    }
    best = metrics[0.1]
    linear_phase_loss = np.array([ev.loss_of_phase(z @ jacobians[0.1]) for z in corners])

    # Exact phase against the linear map, for every corner.
    residual_rms, phase_rms = [], []
    for z in corners:
        exact_phase = ev.phase(ev.factor @ z)
        linear = z @ jacobians[0.1]
        residual_rms.append(float(np.sqrt(np.sum(ev.weights * (exact_phase - linear) ** 2))))
        phase_rms.append(float(np.sqrt(np.sum(ev.weights * exact_phase ** 2))))

    order = np.argsort(exact)
    chosen = [int(order[i]) for i in (0, 255, 511, 767, 1000, 1023)]
    scales = np.round(np.arange(0.1, 1.01, 0.1), 1)
    rays = []
    for index in chosen:
        losses = np.array([ev.loss(ev.factor @ (s * corners[index])) for s in scales])
        slope = float(np.polyfit(np.log(scales), np.log(losses), 1)[0])
        rays.append(dict(corner=index, signs=(signs[index] / 3).astype(int).tolist(),
                         scale=scales.tolist(), exact_loss=losses.tolist(),
                         loss_over_scale_squared=(losses / scales ** 2).tolist(),
                         fitted_power_of_scale=slope,
                         quadratic_form_on_loss_samples=float(quadratic["metric on the loss samples, step 0.1"][index]),
                         quadratic_form_placement_metric=float(quadratic["placement metric (13,056 samples, step 0.1)"][index])))

    # Which parameter carries the higher-order terms? Replace the exact dependence
    # on one parameter by its first derivative at the centre and repeat the corners.
    sigma = np.sqrt(np.diag(ev.cov))
    offsets = corners @ ev.factor.T                   # physical offsets, canonical units
    in_sigma = offsets / sigma
    linearized = {}
    for key in ("KOM", "KIN", "OM", "PB"):
        k = ev.keys.index(key)
        unit = np.zeros(10)
        unit[k] = 0.1 * sigma[k]
        slope = (ev.phase(unit) - ev.phase(-unit)) / (0.2 * sigma[k])
        losses = []
        for delta in offsets:
            rest = delta.copy()
            rest[k] = 0.0
            losses.append(ev.loss_of_phase(ev.phase(rest) + slope * delta[k]))
        losses = np.array(losses)
        linearized[key] = dict(minimum=float(losses.min()), median=float(np.median(losses)),
                               maximum=float(losses.max()),
                               largest_offset_in_marginal_sigma=float(abs(in_sigma[:, k]).max()),
                               largest_offset_canonical_units=float(abs(offsets[:, k]).max()),
                               correlation_of_exact_loss_with_squared_offset=float(
                                   np.corrcoef(exact, in_sigma[:, k] ** 2)[0, 1]))

    # Is the factor of ten between the largest corner loss and 9 * trace structural?
    # Repeat the eight largest corners on a different set of sampled times.
    shifted = Evaluator(start=4)
    top = order[-8:]
    shifted_top = np.array([shifted.loss(shifted.factor @ corners[i]) for i in top])
    other_samples = dict(samples=shifted.samples,
                         largest_loss_among_the_same_eight_corners=float(shifted_top.max()),
                         ratio_to_nine_times_trace=float(shifted_top.max() / (9 * np.trace(placement))),
                         ratio_on_the_saved_samples=float(exact.max() / (9 * np.trace(placement))))

    in_basis = rotation.T @ best @ rotation           # loss-sample metric in the placement eigenbasis
    off_diagonal = in_basis - np.diag(np.diag(in_basis))
    best_eigenvalues, best_vectors = np.linalg.eigh(best)
    result = dict(
        samples=ev.samples,
        placement_metric=dict(trace=float(np.trace(placement)), nine_times_trace=float(9 * np.trace(placement)),
                              eigenvalues=eigenvalues.tolist()),
        exact_corner_loss=dict(minimum=float(exact.min()), median=float(np.median(exact)),
                               mean=float(exact.mean()), maximum=float(exact.max())),
        saved_corner_loss=dict(minimum=float(saved.min()), median=float(np.median(saved)), maximum=float(saved.max()),
                               largest_fractional_difference_from_recomputed=float(np.max(abs(exact / saved - 1)))),
        quadratic_predictions={
            name: dict(minimum=float(q.min()), median=float(np.median(q)), mean=float(q.mean()), maximum=float(q.max()),
                       largest_fractional_difference_from_exact=float(np.max(abs(q / exact - 1))))
            for name, q in quadratic.items()},
        linear_phase_map_loss=dict(maximum=float(linear_phase_loss.max()),
                                   largest_fractional_difference_from_exact=float(np.max(abs(linear_phase_loss / exact - 1)))),
        exact_phase_minus_linear_map=dict(largest_weighted_rms_rad=float(max(residual_rms)),
                                          largest_ratio_to_phase_rms=float(np.max(np.array(residual_rms) / np.array(phase_rms)))),
        loss_sample_metric=dict(
            trace=float(np.trace(best)), eigenvalues=best_eigenvalues.tolist(),
            trace_ratio_to_placement=float(np.trace(best) / np.trace(placement)),
            diagonal_in_placement_eigenbasis=np.diag(in_basis).tolist(),
            sum_of_absolute_off_diagonal_entries=float(abs(off_diagonal).sum()),
            nine_times_sum_of_absolute_entries=float(9 * abs(in_basis).sum()),
            largest_quadratic_form_over_sign_patterns=float(quadratic["metric on the loss samples, step 0.1"].max()),
            overlap_of_top_eigenvector_with_placement_top=float(abs(best_vectors[:, -1] @ rotation[:, -1])),
            top_eigenvector_in_placement_eigenbasis=(rotation.T @ best_vectors[:, -1]).tolist()),
        corner_loss_with_one_parameter_linearized=linearized,
        largest_corner_on_other_sampled_times=other_samples,
        offsets_at_largest_loss_corner_in_marginal_sigma=dict(zip(ev.keys, in_sigma[int(np.argmax(exact))].tolist())),
        offsets_at_smallest_loss_corner_in_marginal_sigma=dict(zip(ev.keys, in_sigma[int(np.argmin(exact))].tolist())),
        rays=rays,
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rays"}, indent=2))
    for ray in rays:
        print(ray["corner"], "power", round(ray["fitted_power_of_scale"], 4),
              "loss/scale^2 at 0.1 and 1.0:", ray["loss_over_scale_squared"][0], ray["loss_over_scale_squared"][-1])


if __name__ == "__main__":
    main()
