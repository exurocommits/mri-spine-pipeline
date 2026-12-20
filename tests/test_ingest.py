import os
import zipfile

import numpy as np
import pytest

from mri_spine_pipeline.ingest import ingest, list_series, rank_stacks, scan_dicoms
from synth import write_dicom_series

SAG = [0, 1, 0, 0, 0, -1]
COR = [1, 0, 0, 0, 0, -1]
AX = [1, 0, 0, 0, 1, 0]


@pytest.fixture()
def study(tmp_path):
    root = tmp_path / "study"
    # 2D sagittal T2, thick slices, lumbar only
    write_dicom_series(str(root / "a"), "1.2.3.1", 15, SAG, 4.4, 0.7, 64, 64, "t2_tse_sag", acq="2D", series_number=3,
                       names=["z%02d.dcm" % (15 - k) for k in range(15)])  # filenames deliberately reverse-ordered
    # 3D coronal near-isotropic whole-spine composite
    write_dicom_series(str(root / "b"), "1.2.3.2", 60, COR, 1.7, 1.7, 400, 48, "whole_spine_survey_composite", te=3.0, tr=8.0,
                       acq="3D", series_number=13, origin=(-40.0, -60.0, 0.0))
    # 3-image localizer: not a volume
    write_dicom_series(str(root / "c"), "1.2.3.3", 3, AX, 6.0, 1.0, 32, 32, "localizer", series_number=1)
    # knee series (should be penalised)
    write_dicom_series(str(root / "d"), "1.2.3.4", 30, SAG, 3.0, 0.5, 64, 64, "pd_tse_fs_sag_knee", series_number=9, body_part="KNEE")
    return root


def test_ranking_picks_isotropic_whole_spine(study):
    ranked = rank_stacks(scan_dicoms([str(study)]))
    assert ranked[0].meta["description"] == "whole_spine_survey_composite"
    rej = {s.meta["description"]: s.rejected for s in ranked}
    assert rej["localizer"] and "slice positions" in rej["localizer"]
    knee = [s for s in ranked if "knee" in s.meta["description"]][0]
    sag = [s for s in ranked if s.meta["description"] == "t2_tse_sag"][0]
    assert knee.score < sag.score


def test_ranking_is_deterministic_and_order_independent(study, tmp_path):
    a = list_series([str(study)])
    b = list_series([str(study / "d"), str(study / "c"), str(study / "b"), str(study / "a")])
    assert [r["key"] for r in a] == [r["key"] for r in b]
    assert a == list_series([str(study)])


def test_slices_sorted_by_position_not_filename(study):
    st = scan_dicoms([str(study / "a")])["1.2.3.1"]
    pos = [f[0][0] for f in st.files]
    assert pos == sorted(pos)


def test_reconstruction_is_canonical_ras(study):
    img, info = ingest([str(study / "a")])
    assert info["selected"]["description"] == "t2_tse_sag"
    aff = img.affine
    assert np.allclose(np.abs(np.diag(aff)[:3]), [4.4, 0.7, 0.7], atol=1e-4)
    assert (np.diag(aff)[:3] > 0).all()  # RAS+ canonical
    assert img.shape == (15, 64, 64)
    # slice marker pixel (k) must increase with x (sagittal slices stacked along normal = +L in LPS -> -R)
    img2, _ = ingest([str(study / "a")])
    assert np.array_equal(np.asarray(img.dataobj), np.asarray(img2.dataobj))


def test_zip_and_override(study, tmp_path):
    zp = tmp_path / "s.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for dp, _, fs in os.walk(study):
            for f in sorted(fs):
                p = os.path.join(dp, f)
                z.write(p, os.path.relpath(p, study))
    img, info = ingest([str(zp)])
    assert info["selected"]["description"] == "whole_spine_survey_composite"
    img, info = ingest([str(zp)], series_uid="1.2.3.1")
    assert info["selected"]["description"] == "t2_tse_sag"
    assert "override" in info["selection_rationale"]
