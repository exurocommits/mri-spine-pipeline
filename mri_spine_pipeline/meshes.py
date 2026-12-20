"""Deterministic label-mask -> surface-mesh extraction.

Masks are cropped, padded, Gaussian-smoothed (fixed sigma), meshed with marching cubes,
optionally decimated (fast_simplification, deterministic quadric decimation), Taubin
smoothed with a fixed schedule, mapped to RAS millimetres and quantised to 0.1 mm.
"""
from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

VERT_ORDER = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8",
              "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5"]
LEVEL_ORDER = VERT_ORDER + ["Sacrum"]
QUANT = 0.1  # mm

# viewer layer definitions (stable order, colours, default opacities)
LAYER_STYLE = {
    "vertebrae": {"label": "Vertebrae", "color": "#e9dcc3", "opacity": 1.0, "visible": True},
    "discs": {"label": "Discs", "color": "#5fb0e6", "opacity": 0.9, "visible": True},
    "cord": {"label": "Spinal cord", "color": "#f2c14e", "opacity": 0.9, "visible": True},
    "bones_other": {"label": "Pelvis & other bones", "color": "#cfc6b4", "opacity": 0.55, "visible": False},
    "muscles": {"label": "Muscles", "color": "#c8524f", "opacity": 0.35, "visible": False},
    "organs": {"label": "Organs", "color": "#8e7cc3", "opacity": 0.35, "visible": False},
}
LAYER_ORDER = list(LAYER_STYLE.keys())
MESH_PARAMS = {  # sigma (voxels), target triangles per structure, taubin iterations, keep fraction
    "vertebrae": (0.7, 1800, 6, 0.0),
    "discs": (0.8, 500, 6, 0.0),
    "cord": (0.8, 3000, 6, 0.0),
    "bones_other": (0.8, 2500, 6, 0.1),
    "muscles": (0.9, 1800, 6, 0.1),
    "organs": (1.0, 1600, 6, 0.1),
}
ORGAN_COLORS = {
    "brain": "#d9a3b5", "heart": "#c0392b", "lung_left": "#9ec9e2", "lung_right": "#9ec9e2", "liver": "#8b4a2b",
    "spleen": "#7d3c63", "kidney_left": "#b5523b", "kidney_right": "#b5523b", "stomach": "#d8a46b",
    "pancreas": "#e0c27a", "gallbladder": "#4f8a3a", "esophagus": "#c98a7a", "small_bowel": "#d9a48c",
    "duodenum": "#d9a48c", "colon": "#b88f6a", "urinary_bladder": "#e3d26f", "prostate": "#a3778f",
    "aorta": "#d8443a", "inferior_vena_cava": "#4468b0", "portal_vein_and_splenic_vein": "#4468b0",
    "iliac_artery_left": "#d8443a", "iliac_artery_right": "#d8443a", "iliac_vena_left": "#4468b0",
    "iliac_vena_right": "#4468b0", "adrenal_gland_left": "#e0b050", "adrenal_gland_right": "#e0b050",
}


@dataclass
class Structure:
    name: str            # stable id, e.g. "L4", "D_L4-L5", "autochthon_left"
    layer: str
    mask: np.ndarray     # cropped boolean mask
    offset: np.ndarray   # ijk of mask[0,0,0] in the full grid
    label: str = ""
    level: str | None = None
    meta: dict = field(default_factory=dict)

    def points_ijk(self) -> np.ndarray:
        return np.argwhere(self.mask).astype(np.float64) + self.offset

    def nvox(self) -> int:
        return int(self.mask.sum())


def vox_to_mm(ijk: np.ndarray, affine: np.ndarray) -> np.ndarray:
    return ijk @ affine[:3, :3].T + affine[:3, 3]


def crop(mask: np.ndarray):
    sl = ndi.find_objects(mask.astype(np.uint8))
    if not sl or sl[0] is None:
        return None, None
    s = sl[0]
    return mask[s].copy(), np.array([x.start for x in s], dtype=np.int64)


def keep_components(mask: np.ndarray, keep_frac: float) -> tuple[np.ndarray, float]:
    """Keep the largest component (and any >= keep_frac of it). Returns mask, discarded fraction."""
    lab, n = ndi.label(mask)
    if n <= 1:
        return mask, 0.0
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    big = sizes.max()
    keep = np.where(sizes >= max(keep_frac * big, big if keep_frac <= 0 else 1))[0]
    keep = keep[keep > 0]
    out = np.isin(lab, keep)
    total = sizes.sum()
    return out, float((total - sizes[keep].sum()) / max(total, 1))


def _taubin(pts: np.ndarray, tri: np.ndarray, iters: int) -> np.ndarray:
    if iters <= 0 or len(tri) == 0:
        return pts
    n = len(pts)
    E = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    E = np.vstack([E, E[:, ::-1]])
    E = np.unique(E, axis=0)
    deg = np.bincount(E[:, 0], minlength=n).astype(np.float64)
    deg[deg == 0] = 1
    for _ in range(iters):
        for lam in (0.5, -0.53):
            acc = np.zeros_like(pts)
            np.add.at(acc, E[:, 0], pts[E[:, 1]])
            pts = pts + lam * (acc / deg[:, None] - pts)
    return pts


def mesh_structure(st: Structure, affine: np.ndarray, sigma: float, target_tris: int, taubin: int):
    from skimage import measure
    m = np.pad(st.mask.astype(np.float32), 2)
    sm = ndi.gaussian_filter(m, sigma, mode="constant") if sigma > 0 else m
    if sm.max() < 0.5:
        sm = m
    verts, faces, _, _ = measure.marching_cubes(sm, 0.5, method="lewiner")
    verts = verts.astype(np.float64) - 2 + st.offset
    faces = faces.astype(np.int64)
    if target_tris and len(faces) > target_tris:
        try:
            import fast_simplification as fs
            red = 1.0 - target_tris / len(faces)
            v2, f2 = fs.simplify(verts.astype(np.float32), faces.astype(np.int32), target_reduction=float(red))
            if len(f2) > 0:
                verts, faces = np.asarray(v2, np.float64), np.asarray(f2, np.int64)
        except ImportError:
            pass
    verts = _taubin(verts, faces, taubin)
    mm = vox_to_mm(verts, affine)
    return mm, faces


def quantize(mm: np.ndarray, origin: np.ndarray) -> np.ndarray:
    q = np.rint((mm - origin) / QUANT)
    if q.min() < -32768 or q.max() > 32767:
        raise ValueError("mesh extends beyond the int16 range around the origin")
    return q.astype("<i2")


def clean_faces(tri: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Drop faces that became degenerate after quantisation; canonical, stable order."""
    a, b, c = q[tri[:, 0]], q[tri[:, 1]], q[tri[:, 2]]
    good = ~((a == b).all(1) | (b == c).all(1) | (a == c).all(1))
    return tri[good]


def encode_mesh(mm: np.ndarray, tri: np.ndarray, origin: np.ndarray) -> dict:
    q = quantize(mm, origin)
    tri = clean_faces(tri, q)
    used = np.unique(tri.ravel())
    remap = -np.ones(len(q), np.int64)
    remap[used] = np.arange(len(used))
    q = q[used]
    tri = remap[tri]
    itype = "u16" if len(q) < 65536 else "u32"
    idx = tri.astype("<u2" if itype == "u16" else "<u4")
    return {"nv": int(len(q)), "nt": int(len(tri)), "pos": base64.b64encode(q.tobytes()).decode("ascii"),
            "idx": base64.b64encode(idx.tobytes()).decode("ascii"), "idx_type": itype}, q.astype(np.float64) * QUANT + origin


def pretty(name: str) -> str:
    if re.fullmatch(r"[CTL]\d+|Sacrum", name):
        return name
    if name.startswith("D_"):
        return name[2:].replace("-", "–") + " disc"
    return name.replace("_", " ").replace("vena", "vein").capitalize()


def color_for(st: Structure) -> str:
    if st.layer == "organs":
        return ORGAN_COLORS.get(st.name, LAYER_STYLE["organs"]["color"])
    return LAYER_STYLE[st.layer]["color"]


def build_meshes(structs: list[Structure], affine: np.ndarray):
    """Mesh every structure. Returns (origin, list of mesh dicts, dict name->decoded mm points)."""
    raw = []
    for st in structs:
        sigma, tgt, tb, _ = MESH_PARAMS[st.layer]
        if st.nvox() < 8:
            continue
        mm, tri = mesh_structure(st, affine, sigma, tgt, tb)
        if len(tri) == 0:
            continue
        raw.append((st, mm, tri))
    allpts = np.vstack([r[1] for r in raw]) if raw else np.zeros((1, 3))
    origin = np.floor((allpts.min(0) + allpts.max(0)) / 2.0)
    out, pts = [], {}
    for st, mm, tri in raw:
        enc, dec = encode_mesh(mm, tri, origin)
        c = dec.mean(0)
        d = {"id": st.name, "layer": st.layer, "label": st.label or pretty(st.name), "level": st.level,
             "color": color_for(st), "centroid": [round(float(x), 2) for x in c]}
        d.update(enc)
        out.append(d)
        pts[st.name] = dec
    return origin, out, pts
