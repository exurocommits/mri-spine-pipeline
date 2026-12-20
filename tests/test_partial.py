import pytest

from mri_spine_pipeline.analysis import measure, regional_angles, textbook
from mri_spine_pipeline.qc import run_qc
from synth import synth_spine

NECK = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "T1", "T2"]
LUMBAR = ["T11", "T12", "L1", "L2", "L3", "L4", "L5", "Sacrum"]
MID = ["T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10"]


@pytest.mark.parametrize("levels,base,regions", [(NECK, "T2", ["thoracic", "cervical"]),
                                                  (LUMBAR, "Sacrum", ["lumbar", "thoracic"]),
                                                  (MID, "T10", ["thoracic"])])
def test_partial_textbook(levels, base, regions):
    v, d, _ = synth_spine(levels)
    m = measure(v, d, 1.0)
    tb = textbook(m)
    for norm in ("supine", "standing"):
        assert tb[norm]["base"] == base
        assert tb[norm]["continuity_max_gap_mm"] < 1e-6
        info = tb[norm]["modes"]["region"]["info"]
        assert sorted(info) == sorted(regions)
        assert set(tb[norm]["modes"]["best"]["xf"]) >= set(levels)
    if len(regions) == 2:
        upper = regions[1]
        assert tb["supine"]["modes"]["region"]["info"][upper]["hinge"] is not None


def test_partial_angles_and_qc():
    v, d, _ = synth_spine(NECK)
    m = measure(v, d, 1.0)
    a = regional_angles(m)
    assert a["cervical_lordosis"]["value_deg"] is not None
    assert a["lumbar_lordosis"]["value_deg"] is None
    q = run_qc([1.0, 1.0, 1.0], m)
    cov = [c for c in q["checks"] if c["id"] == "coverage"][0]
    assert cov["status"] == "info" and "Partial" in cov["message"]
    assert [c for c in q["checks"] if c["id"] == "numbering"][0]["status"] == "pass"


def test_mid_thoracic_only_numbering_needs_review():
    v, d, _ = synth_spine(MID)
    q = run_qc([1.0, 1.0, 1.0], measure(v, d, 1.0))
    assert [c for c in q["checks"] if c["id"] == "numbering"][0]["status"] == "review"
    assert q["status"] == "review"
