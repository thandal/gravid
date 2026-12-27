"""Power lost by the central template alone and by the 12-template bank.

Draws 8,192 orbits from the LOFAR timing errors of J1400-1431 and evaluates
full TEMPO2 binary delays at 8,192 equally spaced times across O4ab. The
loss of a template is the fraction of coherent power lost at 1.001 times
twice the spin frequency, with a free constant phase and the frequency held
fixed. The bank loss is the smallest loss among its 12 templates.

Writes results/draw_losses.json and the plotted subset in results/placement_draws.npz.
The complete per-template arrays go to draw_losses.npz in the bulk folder.
"""

import json

import numpy as np
from common import CRITICAL_Q, EIGENVALUES, O4AB, RESULTS, WORK, phase_map
from exact import DRAWS, SEED, TIMES, by_region, draws, exact_losses
from scipy.stats import chi2

v = draws()
linear_map = phase_map(TIMES)
exact, linear, error = exact_losses(v, linear_map=linear_map)
central = exact[:, 0]
best = exact[:, 1:].argmin(axis=1)
bank = exact[:, 1:].min(axis=1)
inside = (v**2).sum(axis=1) <= CRITICAL_Q
rows = np.arange(len(v))
bank_error = error[rows, best + 1]

centred = linear_map - linear_map.mean(axis=1, keepdims=True)
metric = centred @ centred.T / TIMES

WORK.mkdir(parents=True, exist_ok=True)
np.savez(
    WORK / "draw_losses.npz",
    v=v,
    central_loss=central,
    bank_loss=bank,
    best_template=best,
    template_losses=exact[:, 1:],
    inside_95_percent_region=inside,
)
result = {
    "seed": SEED,
    "draws": DRAWS,
    "times_per_orbit": TIMES,
    "time_span_mjd": list(O4AB),
    "squared_radius_of_95_percent_region": CRITICAL_Q,
    "fraction_of_draws_inside_95_percent_region": float(inside.mean()),
    "fraction_expected_for_nine_gaussian_coordinates": float(chi2.cdf(CRITICAL_Q, 9)),
    "central_template_alone": by_region(v, central),
    "bank_of_12_templates": by_region(v, bank),
    "draws_where_central_template_beats_bank": float((central < bank).mean()),
    "times_each_bank_template_is_best": np.bincount(best, minlength=12).tolist(),
    "linear_phase_map_check": {
        "largest_loss_difference_central_template": float(
            np.abs(exact[:, 0] - linear[:, 0]).max()
        ),
        "largest_loss_difference_best_bank_template": float(
            np.abs(bank - linear[rows, best + 1]).max()
        ),
        "largest_loss_difference_any_template": float(np.abs(exact - linear).max()),
        "largest_phase_error_rad_central_template": float(error[:, 0].max()),
        "largest_phase_error_rad_best_bank_template": float(bank_error.max()),
        "largest_phase_error_rad_central_template_inside_region": float(
            error[inside, 0].max()
        ),
        "largest_phase_error_rad_any_template": float(error.max()),
    },
    "phase_metric_on_these_times": {
        "diagonal": np.diag(metric).tolist(),
        "saved_eigenvalues": EIGENVALUES.tolist(),
    },
    "scope": "Orbits drawn from the Gaussian timing errors under the fitted LOFAR noise model, not truncated to the 95% region. Uniform time weights across O4ab including gaps. Full TEMPO2 ELL1 delays; the linear map is used only for the comparison.",
}
RESULTS.mkdir(exist_ok=True)
np.savez_compressed(
    RESULTS / "placement_draws.npz",
    v=v[:2000, :2],
    central_loss=central,
    bank_loss=bank,
)
(RESULTS / "draw_losses.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
