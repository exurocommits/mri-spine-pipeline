import json

import numpy as np

from mri_spine_pipeline.meshes import Structure, build_meshes, QUANT
from mri_spine_pipeline.pipeline import dumps
from mri_spine_pipeline.viewer import render_viewer


def _ellipsoid(shape=(40, 36, 50), r=(14, 11, 18)):
    g = np.indices(shape).astype(float)
    c = [(s - 1) / 2 for s in shape]
    return ((g[0] - c[0]) / r[0]) ** 2 + ((g[1] - c[1]) / r[1]) ** 2 + ((g[2] - c[2]) / r[2]) ** 2 <= 1


def _structs():
    m = _ellipsoid()
    return [Structure("L3", "vertebrae", m, np.array([5, 7, 9]), level="L3"),
            Structure("D_L3-L4", "discs", m[:, :, 20:26], np.array([5, 7, 20]))]


AFF = np.array([[1.2, 0, 0, -30.0], [0, 0.9, 0, 12.5], [0, 0, 1.5, -400.0], [0, 0, 0, 1]])


def test_mesh_is_byte_deterministic():
    a = dumps(build_meshes(_structs(), AFF)[1])
    b = dumps(build_meshes(_structs(), AFF)[1])
    assert a == b


def test_mesh_geometry_and_quantisation():
    origin, ms, pts = build_meshes(_structs(), AFF)
    p = pts["L3"]
    q = (p - origin) / QUANT
    assert np.allclose(q, np.rint(q), atol=1e-6)
    ext = p.max(0) - p.min(0)
    assert np.allclose(ext, [2 * 14 * 1.2, 2 * 11 * 0.9, 2 * 18 * 1.5], rtol=0.12)
    m = [x for x in ms if x["id"] == "L3"][0]
    assert m["idx_type"] == "u16" and m["nt"] > 100


def test_viewer_deterministic_and_escaped():
    data = {"meshes": [], "levels": [], "layers": [], "qc": {"status": "pass", "checks": []},
            "note": "</script><script>alert(1)</script> <!-- x"}
    txt = dumps(data)
    h1, h2 = render_viewer(txt, "t"), render_viewer(txt, "t")
    assert h1 == h2
    body = h1.split('<script id="spine-data" type="application/json">')[1].split("</script>")[0]
    assert json.loads(body)["note"] == data["note"]
    assert "http://" not in h1 and "https://" not in h1  # fully offline
