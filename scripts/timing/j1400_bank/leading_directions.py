"""Describe the leading directions of the J1400-1431 phase metric.

For each of the first four directions: the change of every orbital
parameter in units of its own standard deviation, and how much of the
phase pattern across O4ab is a shift of the orbital longitude. A longitude
shift moves the delay by a term proportional to the cosine of the orbital
phase counted from the ascending node. Writes results/leading_directions.json.
"""

import json

import numpy as np

import common

TIMES = 8192


def explained(columns, pattern):
    design = np.column_stack(columns)
    coefficients = np.linalg.lstsq(design, pattern, rcond=None)[0]
    return float(1 - np.var(pattern - design @ coefficients) / np.var(pattern))


def main():
    sigma = np.sqrt(np.diag(common.COVARIANCE))
    phase = common.phase_map(TIMES)
    phase -= phase.mean(axis=1, keepdims=True)
    mjd = np.linspace(*common.O4AB, TIMES)
    period = common.par_value(common.LOFAR_PAR, "PB")
    node = common.par_value(common.LOFAR_PAR, "TASC")
    orbit = 2 * np.pi * (mjd - node) / period
    drift = (mjd - mjd.mean()) / np.ptp(mjd)
    directions = []
    for k in range(4):
        directions.append(
            {
                "direction": k + 1,
                "rms_phase_per_standard_deviation_rad": float(phase[k].std()),
                "parameter_change_in_own_standard_deviations": dict(
                    zip(common.NAMES, (common.AXES[:, k] / sigma).round(4).tolist())
                ),
                "phase_variance_from_constant_longitude_shift": explained(
                    [np.cos(orbit)], phase[k]
                ),
                "phase_variance_from_longitude_shift_with_linear_drift": explained(
                    [np.cos(orbit), drift * np.cos(orbit)], phase[k]
                ),
            }
        )
    result = {
        "times": TIMES,
        "time_span_mjd": list(common.O4AB),
        "directions": directions,
    }
    (common.RESULTS / "leading_directions.json").write_text(
        json.dumps(result, indent=1) + "\n"
    )
    for d in directions:
        print(
            d["direction"],
            round(d["phase_variance_from_constant_longitude_shift"], 4),
            round(d["phase_variance_from_longitude_shift_with_linear_drift"], 4),
            d["parameter_change_in_own_standard_deviations"],
        )


if __name__ == "__main__":
    main()
