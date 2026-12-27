"""Exact TEMPO2 losses of drawn orbits against the central template and the bank.

Shared by draw_losses.py and observing_times.py so both use the same draws.
Template 0 is the central template (the best-fit orbit); templates 1 to 12
are the bank.
"""

import numpy as np
from common import (
    BANK_COORDINATES,
    BANK_OFFSETS,
    CRITICAL_Q,
    O4AB,
    PHASE_PER_SECOND,
    SHIFT,
    native_delays,
    offsets_from_v,
    power_loss,
)

SEED = 2026122401
DRAWS = 8192
TIMES = 8192
BATCH = 256
TEMPLATE_COORDINATES = np.vstack([np.zeros(9), BANK_COORDINATES])


def draws():
    """Standard-normal coordinates v of the drawn orbits, shape (DRAWS, 9)."""
    return np.random.default_rng(SEED).normal(size=(DRAWS, 9))


def template_delays(n_times=TIMES, span=O4AB):
    """Delays of the central template (row 0) and the 12 bank templates."""
    return native_delays(np.vstack([SHIFT, BANK_OFFSETS]), n_times, span, tag="templates")


def exact_losses(v, n_times=TIMES, span=O4AB, weights=None, linear_map=None):
    """Loss of each orbit in v against each of the 13 templates.

    Returns the losses, shape (len(v), 13). With ``linear_map`` (from
    common.phase_map on the same times) also returns the losses predicted by
    the linear phase map and the largest phase difference between the exact
    and linear phases after removing each one's mean, in radians.
    """
    templates = template_delays(n_times, span)
    exact = np.empty((len(v), len(templates)))
    linear = np.empty_like(exact)
    error = np.zeros_like(exact)
    for start in range(0, len(v), BATCH):
        rows = slice(start, min(start + BATCH, len(v)))
        truth = native_delays(offsets_from_v(v[rows]), n_times, span, tag="draws")
        for k, template in enumerate(templates):
            phase = PHASE_PER_SECOND * (truth - template)
            exact[rows, k] = power_loss(phase, weights)
            if linear_map is not None:
                model = (v[rows] - TEMPLATE_COORDINATES[k]) @ linear_map
                linear[rows, k] = power_loss(model, weights)
                phase -= phase.mean(axis=1, keepdims=True)
                model -= model.mean(axis=1, keepdims=True)
                error[rows, k] = np.abs(phase - model).max(axis=1)
    if linear_map is None:
        return exact
    return exact, linear, error


def statistics(loss):
    """Summary of a set of fractional power losses."""
    loss = np.asarray(loss)
    if not len(loss):
        return {"draws": 0}
    return {
        "draws": int(len(loss)),
        "median": float(np.median(loss)),
        "mean": float(loss.mean()),
        "percentile_90": float(np.percentile(loss, 90)),
        "percentile_95": float(np.percentile(loss, 95)),
        "percentile_99": float(np.percentile(loss, 99)),
        "maximum": float(loss.max()),
        "fraction_losing_more_than_3_percent": float((loss > 0.03).mean()),
        "fraction_losing_more_than_10_percent": float((loss > 0.10).mean()),
        "fraction_losing_more_than_20_percent": float((loss > 0.20).mean()),
    }


def by_region(v, loss):
    """Statistics for all draws and for those inside and outside the 95% region."""
    inside = (v**2).sum(axis=1) <= CRITICAL_Q
    return {
        "all_draws": statistics(loss),
        "inside_95_percent_region": statistics(loss[inside]),
        "outside_95_percent_region": statistics(loss[~inside]),
    }
