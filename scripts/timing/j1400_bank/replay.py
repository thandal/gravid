"""Recompute the four tables from saved draws, batches, curves and metrics."""

import json

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import common
import conditional
import detection
import placement
import scaled_errors


def read(name):
    return json.loads((common.RESULTS / f"{name}.json").read_text())


def losses():
    offsets = np.loadtxt(common.O4AB_INPUTS / "results/lofar_offsets.csv", delimiter=",")
    assert_array_equal(common.BANK_OFFSETS, offsets)
    assert_allclose(common.AXES @ common.AXES.T, common.COVARIANCE, rtol=1e-10)
    assert_allclose(common.offsets_from_v(common.BANK_COORDINATES), offsets, rtol=1e-10)
    bank = placement.place(common.EIGENVALUES, common.RADIUS, 0.03)
    assert_allclose(bank["coordinates"], common.BANK_COORDINATES, atol=1e-9)
    print(f"O4ab bank verified. Bound with reserve {bank['loss_bound_with_reserve']:.4%}")
    print("\nTable 1   median   95th    99th     max    >3%   >10%")
    summary = read("draw_losses")
    with np.load(common.RESULTS / "placement_draws.npz") as draws:
        for name, key in [("central", "central_template_alone"), ("bank", "bank_of_12_templates")]:
            x = draws[name + "_loss"]
            stats = summary[key]["all_draws"]
            assert_array_equal(x.size, stats["draws"])
            pct = np.percentile(x, [50, 95, 99, 100])
            tail = [np.mean(x > level / 100) for level in (3, 10)]
            assert_allclose(pct, [stats[k] for k in ("median", "percentile_95", "percentile_99", "maximum")])
            assert_allclose(tail, [stats[f"fraction_losing_more_than_{k}_percent"] for k in (3, 10)])
            print(f"{name:9}", *(f"{v:7.2%}" for v in pct), *(f"{v:5.1%}" for v in tail))


def sensitivity():
    data = read("conditional")
    assert_allclose(data["free"]["coordinates"], common.BANK_COORDINATES)
    print("\nTable 2   false alarm   central    bank     bank − central (percentage points)")
    for name in ("free", "interval", "symmetric"):
        runs = data[name]["batches"]
        assert_array_equal(len(runs), data["batches"])
        summary = conditional.summarize(runs)
        for prefix in (("", "tail_") if name == "free" else ("",)):
            for rate, row in summary.items():
                sample = np.array([[r[rate][prefix + k] for k in ("central_ratio", "bank_ratio")]
                                   for r in runs])
                paired = sample[:, 1] - sample[:, 0]
                assert_allclose(paired, [r[rate][prefix + "gap"] for r in runs], atol=1e-14)
                for key, stat in row.items():
                    saved = data[name]["summary"][rate][key]
                    assert_allclose([stat["mean"], stat["se"]], [saved["mean"], saved["se"]])
                central, bank = sample.mean(axis=0) - 1
                gap = row[prefix + "gap"]
                print(f"{('worst 5%' if prefix else name):10} {float(rate):10.0e} "
                      f"{central:9.2%} {bank:8.2%}  {100*gap['mean']:+7.3f} ± {100*gap['se']:.3f}")
    return data["free"]["summary"]


def direct(summary):
    print("\nTable 3   amplitude relative to a known orbit")
    data = read("detection")
    curves = data["curves"]
    assert_allclose(detection.RHO, curves["rho"])
    for label in ("1e-2", "1e-4"):
        rho = {k: detection.crossing(np.array(v), 0.95) for k, v in curves[label].items()}
        row = summary[str(float(label))]
        keys = {"central template alone": "central_ratio", "bank at 3% total loss": "bank_ratio"}
        for k, value in rho.items():
            ratio = value / rho["orbit known exactly"]
            assert_allclose(ratio, data["detection"][label][k]["ratio_to_known_orbit"]["0.95"])
            if k in keys:
                assert_allclose(ratio, row[keys[k]]["mean"], atol=0.001, rtol=0)
            print(f"{label}  {k:25} {ratio:.3f}")


def counts():
    print("\nTable 4   largest sampled central loss and counts at 3%, 5%, 10%, 20%")
    for span, row in read("template_counts")["spans"].items():
        numbers = []
        for tol in (0.03, 0.05, 0.10, 0.20):
            bank = placement.place(np.array(row["eigenvalues"]), common.RADIUS, tol)
            n = len(bank["coordinates"])
            assert_array_equal(n, row["tolerances"][f"{tol:.2f}"]["templates"])
            numbers.append(n)
        print(f"{span:16} {row['central_template_largest_loss_in_region']:5.1%}  ", *numbers)

    print("\nFigure 3   interpolated scale at equal sensitivity")
    data = read("scaled_errors")
    saved = data["smallest_scale_where_bank_beats_central_template_at_95_percent_detection"]
    for bank in ("3% bank", "10% bank"):
        for label in ("1e-2", "1e-4"):
            row = scaled_errors.crossover(data["scales"], bank, label)
            value = row["error_scale_factor"]
            assert_allclose(value, saved[bank][label]["error_scale_factor"])
            print(f"{bank:9} {label}   {value:.3f} in {row['between_grid_values']}")


def main():
    losses()
    direct(sensitivity())
    counts()


if __name__ == "__main__":
    main()
