"""Fast checks on the synthetic demo generator (geometry only; the full demo run is slow)."""
import importlib.util
import os

import numpy as np

_p = os.path.join(os.path.dirname(__file__), "..", "scripts", "generate_synthetic_demo.py")
_spec = importlib.util.spec_from_file_location("generate_synthetic_demo", _p)
gsd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gsd)


def test_chain_has_full_spine_and_23_discs():
    cent, frames, disc = gsd.build_chain()
    assert set(cent) == set(gsd.LEVELS) | {"Sacrum"}
    assert len(disc) == 23
    z = [cent[n][2] for n in ["Sacrum"] + gsd.LEVELS[::-1]]
    assert all(b > a for a, b in zip(z, z[1:]))  # strictly head-ward


def test_vertebra_field_has_body_and_open_canal():
    g = np.stack(np.meshgrid(*[np.arange(-40, 40, 1.0)] * 3, indexing="ij"), -1).reshape(-1, 3)
    inside = gsd.vertebra_local("L3", g) <= 0
    assert inside.sum() > 10000
    d = gsd.lerp_table(gsd.BODY_D, "L3")
    canal = np.array([[0.0, -d / 2 * 0.8 - gsd.lerp_table(gsd.CANAL_AP, "L3") / 2, 0.0]])
    assert gsd.vertebra_local("L3", canal)[0] > 0  # canal centre stays empty
