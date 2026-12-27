"""Test the LOFAR templates against the later Nançay orbit of J1400-1431.

The LOFAR timing ends in January 2020. The Nançay timing solution released
with the O4ab narrowband search uses data through December 2024, so it
measures the orbit during O4ab directly. This script converts the released
Nançay orbit from TCB to TDB, locates it within the LOFAR timing errors and
evaluates full TEMPO2 losses across O4ab for the central LOFAR template and
for each of the 12 bank templates. It repeats the losses with each Nançay
parameter moved by three of its quoted errors.

Writes results/later_orbit.json.
"""

import json
from decimal import Decimal, getcontext

import numpy as np
from common import (
    BANK_OFFSETS,
    COVARIANCE,
    CRITICAL_Q,
    INPUTS,
    NANCAY_PAR,
    LOFAR_PAR,
    NAMES,
    O4AB,
    PHASE_PER_SECOND,
    RESULTS,
    SHIFT,
    WORK,
    native_delays,
    phase_map,
    power_loss,
    v_from_offsets,
)
from exact import TEMPLATE_COORDINATES, TIMES
from scipy.stats import chi2

getcontext().prec = 40
RELEASED = NANCAY_PAR
CONVERTED = INPUTS / "lofar_fit_nancay_orbit.par"
# Constants of the TCB-to-TDB conversion in TEMPO2 and PINT (Irwin & Fukushima 1999).
K = 1 + Decimal("1.55051979176e-8")
MJD0 = Decimal("43144.0003725")
# IAU 2006 Resolution B3, for comparison.
L_B = Decimal("1.550519768e-8")
TDB0_SECONDS = Decimal("-6.55e-5")
FITTED = ["PB", "A1", "TASC", "EPS1", "EPS2"]


def read(path):
    """Parameter values and quoted errors as exact decimals."""
    values, errors = {}, {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in NAMES + ["UNITS", "BINARY"]:
            if parts[0] in ("UNITS", "BINARY"):
                values[parts[0]] = parts[1]
                continue
            values[parts[0]] = Decimal(parts[1])
            if len(parts) >= 4:
                errors[parts[0]] = Decimal(parts[3])
    return values, errors


def to_tdb(tcb):
    """PINT and TEMPO2 rule: intervals divide by K, epochs scale about MJD0."""
    return {
        "PB": tcb["PB"] / K,
        "A1": tcb["A1"] / K,
        "TASC": (tcb["TASC"] - MJD0) / K + MJD0,
        "EPS1": tcb["EPS1"],
        "EPS2": tcb["EPS2"],
    }


def offsets(orbit, lofar):
    """Offsets from the LOFAR reference model in all nine parameters; absent terms are zero."""
    return np.array([float(orbit.get(name, Decimal(0)) - lofar[name]) for name in NAMES])


released, errors = read(RELEASED)
assert released["UNITS"] == "TCB" and released["BINARY"] == "T2"
lofar, _ = read(LOFAR_PAR)
converted, _ = read(CONVERTED)
assert lofar["UNITS"] == converted["UNITS"] == "TDB"
nancay = to_tdb(released)
iau = {
    "PB": released["PB"] * (1 - L_B),
    "A1": released["A1"] * (1 - L_B),
    "TASC": released["TASC"] - L_B * (released["TASC"] - MJD0) + TDB0_SECONDS / 86400,
}
conversion = {
    name: {
        "released_tcb": str(released[name]),
        "converted_tdb": str(+nancay[name]),
        "value_in_lofar_fit_nancay_orbit_par": str(converted[name]),
        "difference": float(nancay[name] - converted[name]),
        "difference_in_quoted_errors": float((nancay[name] - converted[name]) / errors[name]),
    }
    for name in FITTED
}
tasc_convention_seconds = float((iau["TASC"] - nancay["TASC"]) * 86400)

templates = native_delays(np.vstack([SHIFT, BANK_OFFSETS]), TIMES, O4AB, tag="templates")
linear_map = phase_map(TIMES)


def evaluate(orbit):
    """Position in the LOFAR errors and losses of the 13 templates."""
    off = offsets(orbit, lofar)
    v = v_from_offsets(off)[0]
    truth = native_delays(off, TIMES, O4AB, tag="later")[0]
    loss = power_loss(PHASE_PER_SECOND * (truth - templates))
    linear = power_loss((v - TEMPLATE_COORDINATES) @ linear_map)
    q = float(v @ v)
    return {
        "coordinates_v": v.tolist(),
        "squared_distance_q": q,
        "probability_of_larger_q_for_nine_coordinates": float(chi2.sf(q, 9)),
        "inside_95_percent_region": bool(q <= CRITICAL_Q),
        "loss_central_template": float(loss[0]),
        "loss_each_bank_template": loss[1:].tolist(),
        "best_bank_template": int(loss[1:].argmin()),
        "loss_best_bank_template": float(loss[1:].min()),
        "largest_difference_from_linear_map_loss": float(np.abs(loss - linear).max()),
    }, off, truth


result, off, truth = evaluate(nancay)

# The same orbit evaluated from the converted model file, as ELL1 and as T2.
direct = native_delays(np.zeros(9), TIMES, O4AB, par=CONVERTED, tag="direct")[0]
WORK.mkdir(parents=True, exist_ok=True)
t2_par = WORK / "lofar_fit_nancay_orbit_t2.par"
t2_par.write_text(CONVERTED.read_text().replace("BINARY         ELL1", "BINARY         T2"))
assert "BINARY         T2" in t2_par.read_text()
as_t2 = native_delays(np.zeros(9), TIMES, O4AB, par=t2_par, tag="t2")[0]
t2_par.unlink()

shifted = {}
for name in FITTED:
    for sign in (+3, -3):
        orbit = dict(nancay)
        orbit[name] = nancay[name] + sign * errors[name]
        row, _, _ = evaluate(orbit)
        shifted[f"{name} {sign:+d} errors"] = {
            key: row[key]
            for key in [
                "squared_distance_q",
                "loss_central_template",
                "best_bank_template",
                "loss_best_bank_template",
            ]
        }
central = [row["loss_central_template"] for row in shifted.values()]
bank = [row["loss_best_bank_template"] for row in shifted.values()]

output = {
    "later_orbit": "Nançay timing solution in the LVK O4ab release (LIGO-T2600052), data from MJD 56192.6 to 60675.3",
    "times_per_orbit": TIMES,
    "time_span_mjd": list(O4AB),
    "tcb_to_tdb_conversion": {
        "rule": "PB and A1 divide by K; TASC becomes (TASC - MJD0)/K + MJD0; EPS1 and EPS2 unchanged",
        "K_minus_1": "1.55051979176e-8",
        "MJD0": str(MJD0),
        "parameters": conversion,
        "tasc_shift_under_iau_2006_convention_seconds": tasc_convention_seconds,
        "note": "The IAU 2006 definition adds a constant -65.5 microseconds that TEMPO2 and PINT omit; it moves the orbital delay by a few nanoseconds.",
    },
    "offsets_from_lofar_fit": dict(zip(NAMES, off.tolist())),
    "offsets_in_lofar_one_parameter_errors": dict(
        zip(NAMES, ((off - SHIFT) / np.sqrt(np.diag(COVARIANCE))).tolist())
    ),
    "nancay_orbit": result,
    "same_orbit_from_converted_model_file": {
        "largest_delay_difference_ns": float(np.abs(truth - direct).max() * 1e9),
        "largest_delay_difference_ell1_versus_t2_ns": float(np.abs(direct - as_t2).max() * 1e9),
    },
    "nancay_parameters_moved_by_three_quoted_errors": shifted,
    "range_over_moved_parameters": {
        "loss_central_template": [min(central), max(central)],
        "loss_best_bank_template": [min(bank), max(bank)],
    },
    "scope": "Orbital delays only, uniform time weights across O4ab, constant phase free, frequency fixed, at 1.001 times twice the spin frequency. The Nançay model holds the orbital period derivative and the other secular terms at zero.",
}
RESULTS.mkdir(exist_ok=True)
(RESULTS / "later_orbit.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(output, indent=2, ensure_ascii=False))
