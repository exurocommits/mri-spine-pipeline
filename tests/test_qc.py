from mri_spine_pipeline.analysis import measure
from mri_spine_pipeline.meshes import LEVEL_ORDER
from mri_spine_pipeline.qc import run_qc
from synth import synth_spine


def _ids(q, status=None):
    return {c["id"]: c["status"] for c in q["checks"] if status is None or c["status"] == status}


def test_full_clean_spine_passes():
    v, d, _ = synth_spine()
    q = run_qc([1.0, 1.0, 1.0], measure(v, d, 1.0))
    assert q["status"] in ("pass", "warn")
    assert _ids(q)["sequence_gaps"] == "pass"
    assert _ids(q)["coverage"] == "pass"


def test_gap_is_flagged_for_review():
    levels = [n for n in LEVEL_ORDER if n != "T6"]
    v, d, _ = synth_spine(levels)
    q = run_qc([1.0, 1.0, 1.0], measure(v, d, 1.0))
    gaps = [c for c in q["checks"] if c["id"] == "sequence_gaps"][0]
    assert gaps["status"] == "review" and gaps["missing"] == ["T6"]
    assert q["status"] == "review"


def test_thick_slices_warn():
    v, d, _ = synth_spine()
    q = run_qc([0.7, 0.7, 4.4], measure(v, d, 1.0))
    s = _ids(q)
    assert s["voxel_size"] == "warn" and s["anisotropy"] == "warn"
    q = run_qc([0.7, 0.7, 6.0], measure(v, d, 1.0))
    assert _ids(q)["voxel_size"] == "review"


def test_small_level_and_missing_l5s1_disc():
    v, d, _ = synth_spine()
    v["L3"] = v["L3"][::4]
    d.pop("D_L5-S1")
    q = run_qc([1.0, 1.0, 1.0], measure(v, d, 1.0))
    vol = [c for c in q["checks"] if c["id"] == "level_volume"][0]
    assert vol["status"] == "warn" and "L3" in vol["levels"]
    tr = [c for c in q["checks"] if c["id"] == "transitional_anatomy"][0]
    assert tr["status"] == "warn" and "L5-S1" in tr["message"]


def test_label_swap_detected():
    v, d, _ = synth_spine()
    v["T4"], v["T5"] = v["T5"], v["T4"]
    q = run_qc([1.0, 1.0, 1.0], measure(v, d, 1.0))
    assert _ids(q).get("level_order") == "review"
