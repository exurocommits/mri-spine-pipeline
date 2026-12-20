from mri_spine_pipeline.segment import parse_layers, plan_tasks

TINFO = {"available": True, "mr_tasks": ["total_mr", "vertebrae_mr", "tissue_types_mr", "body_mr"], "licence": False}


def test_parse_layers():
    assert parse_layers("all") == ["bones", "discs", "cord", "muscles", "organs"]
    assert parse_layers("cord,disc") == ["bones", "discs", "cord"]


def test_plan_tasks_maps_layers():
    tasks, wired, notes = plan_tasks(parse_layers("all"), TINFO)
    assert tasks == ["vertebrae_mr", "total_mr"]
    assert set(wired) == {"bones", "discs", "cord", "muscles", "organs"}
    tasks, wired, notes = plan_tasks(parse_layers("bones"), TINFO)
    assert "vertebrae_mr" in tasks


def test_missing_task_is_reported_not_fatal():
    tasks, wired, notes = plan_tasks(parse_layers("bones,muscles,skin"), {"available": True, "mr_tasks": ["vertebrae_mr"]})
    assert tasks == ["vertebrae_mr"]
    reasons = " ".join(n["reason"] for n in notes)
    assert "total_mr" in reasons and "unknown layer" in reasons
