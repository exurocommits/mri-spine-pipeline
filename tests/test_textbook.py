import math

import numpy as np
import pytest

from mri_spine_pipeline.analysis import (NORMS, apply, build_chain, chain_continuity, align, measure, regional_angles,
                                         textbook, theta, compose)
from mri_spine_pipeline.meshes import LEVEL_ORDER
from synth import synth_spine


def _meas(levels=None, **kw):
    v, d, prof = synth_spine(levels, **kw)
    return measure(v, d, 1.0), prof


def test_measured_tilts_follow_ground_truth():
    m, prof = _meas()
    for l in m["levels"]:
        if l["name"] in ("C1", "C2", "Sacrum"):  # end levels have one disc only
            continue
        assert abs(l["tilt_sagittal_deg"] - prof[l["name"]]) < 1.5, l["name"]


def test_regional_angles_sign_convention():
    m, prof = _meas()
    a = regional_angles(m)
    # synthetic profile: theta_lower - theta_upper (lordosis) / theta_upper - theta_lower (kyphosis)
    assert a["lumbar_lordosis"]["value_deg"] == pytest.approx(prof["Sacrum"] - prof["L1"], abs=2.5)
    assert a["thoracic_kyphosis"]["value_deg"] == pytest.approx(prof["T4"] - prof["T12"], abs=2.5)


@pytest.mark.parametrize("norm", ["supine", "standing"])
def test_textbook_chain_is_continuous_and_hits_norm(norm):
    m, _ = _meas(lateral={"T6": 6.0, "T7": 8.0, "T8": 5.0})
    ch = build_chain(m, NORMS[norm])
    assert chain_continuity(m, ch) < 1e-6
    T = ch["T"]
    th = {n: theta(T[n][0] @ m["up"][n]) for n in m["up"]}
    assert th["L1"] - th["L5"] == pytest.approx(-(0.10 + 0.15 + 0.20 + 0.25) * NORMS[norm]["lumbar_lordosis"], abs=1e-6)
    assert th["Sacrum"] - th["L1"] == pytest.approx(NORMS[norm]["lumbar_lordosis"], abs=1e-6)
    assert th["T4"] - th["T12"] == pytest.approx(NORMS[norm]["thoracic_kyphosis"], abs=1e-6)
    assert th["C7"] - th["C2"] == pytest.approx(NORMS[norm]["cervical_lordosis"], abs=1e-6)
    # zero coronal deviation: every textbook centroid on one sagittal plane, no coronal tilt
    xs = [apply(T[n], m["centroids"][n][None])[0][0] for n in m["up"]]
    assert max(xs) - min(xs) < 1e-6
    for n in m["up"]:
        u = T[n][0] @ m["up"][n]
        assert abs(u[0]) < 1e-9


def test_alignment_modes():
    m, _ = _meas()
    ch = build_chain(m, NORMS["supine"])
    modes = align(m, ch)
    T = ch["T"]
    # anchor: base element untouched
    base = ch["base"]
    c = apply(compose(modes["anchor"]["G"][base], T[base]), m["centroids"][base][None])[0]
    assert np.allclose(c, m["centroids"][base])
    # region: hinge discs stay attached at T12-L1 and C7-T1
    G = modes["region"]["G"]
    for up, lo in (("T12", "L1"), ("C7", "T1")):
        J, _ = ch["joints"][(up, lo)]
        a = apply(compose(G[up], T[up]), J[None])[0] - np.array([ch["shift"][up], 0, 0])
        b = apply(compose(G[lo], T[lo]), J[None])[0] - np.array([ch["shift"][lo], 0, 0])
        assert np.linalg.norm(a - b) < 1e-6
    # best fit is a pure sagittal rotation (x axis) + shift
    R = modes["best"]["G"]["L3"][0]
    assert np.allclose(R[:, 0], [1, 0, 0]) and np.allclose(R[0, :], [1, 0, 0])


def test_best_fit_beats_anchor():
    m, _ = _meas()
    tb = textbook(m)
    md = tb["supine"]["modes"]
    assert md["best"]["rms_mm"] <= md["anchor"]["rms_mm"] + 1e-9
    assert md["region"]["rms_mm"] <= md["best"]["rms_mm"] + 1e-9
