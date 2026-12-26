"""Check the article's finite-sample decisions and archived measurements."""
import numpy as np
import pytest

from scripts.search.j2145 import AB, O4, read, rows
from scripts.search.j2145.first_stage import classify, consistency, rank, select
from scripts.search.j2145.followup import recurrence
from scripts.search.j2145.orbits import search_orbit, velocity_check
from scripts.search.j2145.phase import check_path, five_days
from scripts.search.j2145.survey_inputs import whole_cells


def test_companion_branch():
    orbit = search_orbit()
    assert orbit.mean[1] == pytest.approx(396.672799)
    np.testing.assert_allclose(velocity_check(orbit.mean), [.03549, 15.10676], atol=1e-6,
                               rtol=1e-5)


def test_empirical_ties_and_resolution():
    np.testing.assert_allclose(rank([1, 2, 2], [1, 2, 3]), [1., .75, .25])
    assert np.isnan(rank([], 0))
    assert rank(np.arange(1969), 1968) > 30/32067
    np.testing.assert_array_equal(whole_cells(np.array([1., 2., 3.]), [2.], [3.]),
                                  [True, False, False])


def test_rule_precedence_and_spread():
    assert classify([7, 1, 6, 2], [0]*4, 2.9) == "catalog_time_limited_line"
    assert classify([5, 1, 6, 2], [0]*4) == "detector_inconsistent"
    assert classify([3, 3, 7, 2], [0]*4) == "epoch_inconsistent"
    assert classify([3]*4, [0, 0, 0, .00042]) == "followup_outlier"
    assert classify([3]*4, [0, 0, 0, .000421]) == "inconclusive"


def test_original_selection_and_splits():
    with np.load(AB / "maxima.npz") as source:
        peaks = dict(source)
    result, clean, selected, groups = select(peaks, read(AB / "tiles.json"))
    assert (result["clean"], result["selected"], result["kept"]) == (32067, 249, 97)
    assert len(groups) == 74 and not clean[39936:].any()
    checks = consistency(peaks, result["tiles"], clean, selected, groups)
    assert checks["counts"]["followup_outlier"] == 4
    assert checks["counts"]["inconclusive"] == 5
    assert checks["both"] == 69
    assert list(checks["extra"]) == [25769]


def test_recurrence():
    result = recurrence()
    assert result["strong"] == result["n_strong"] == 351
    assert (result["recovered"], result["trials"]) == (123, 1359)
    assert min(r["ranks"]["joint"] for r in result["subjects"]) > .19
    assert not any(g["sufficient"] for r in result["subjects"] for g in r["groups"].values())


def test_phase_inputs():
    table = rows(O4 / "tracks.csv")
    for c in read(O4 / "phase.json")["candidates"]:
        with np.load(O4 / f"{c['cell']}.npz") as source:
            _, stats = check_path(c, source, [r for r in table if int(r["cell"]) == c["cell"]])
        if c["cell"] == 28358:
            assert stats["within_bin"] == 2


def test_five_day_controls(monkeypatch):
    draws = five_days()
    assert draws["survey"][0]["family"]["p"] == 54/128
    assert draws["original"][0]["family"]["p"] == 72/128
    data, low, middle, high = draws["survey"]
    assert data["kind"] == "data" and data["h0"] == 0
    assert data["individual"][1]["subject"] == "28358"
    assert data["individual"][1]["p"] == 109/128
    assert [r["h0"] for r in (low, middle, high)] == [2e-26, 4e-26, 1.2e-25]
    assert all(r["kind"] == "injection" for r in (low, middle, high))
    assert middle["family"]["p"] == high["family"]["p"] == 1/128

    record = read(O4 / "five_days.json")
    record["28358"]["results"].reverse()
    monkeypatch.setattr("scripts.search.j2145.phase.read", lambda _: record)
    with pytest.raises(ValueError, match="28358"):
        five_days()
