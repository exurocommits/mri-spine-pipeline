"""Spine geometry and the continuous textbook reference spine.

Conventions (RAS millimetres): x = patient right, y = anterior, z = superior.
Sagittal tilt theta(v) = atan2(v_y, v_z) of a vertebra's up-axis (positive = top tipped forward).
Segmental angle (upper vs lower) = theta_upper - theta_lower (positive = kyphotic).
"""
from __future__ import annotations

import math

import numpy as np

from .meshes import LEVEL_ORDER, VERT_ORDER

REGIONS = {
    "cervical": ["C1", "C2", "C3", "C4", "C5", "C6", "C7"],
    "thoracic": ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12"],
    "lumbar": ["L1", "L2", "L3", "L4", "L5"],
    "sacrum": ["Sacrum"],
}
FIT_REGIONS = [("lumbar", ["L1", "L2", "L3", "L4", "L5", "Sacrum"]),
               ("thoracic", REGIONS["thoracic"]),
               ("cervical", REGIONS["cervical"])]
NORMS = {  # regional Cobb targets in degrees
    "supine": {"cervical_lordosis": 18.0, "thoracic_kyphosis": 30.0, "lumbar_lordosis": 42.0},
    "standing": {"cervical_lordosis": 30.0, "thoracic_kyphosis": 35.0, "lumbar_lordosis": 50.0},
}
NORMAL_RANGES = {"cervical_lordosis": [20, 40], "thoracic_kyphosis": [20, 45], "lumbar_lordosis": [40, 60]}
LUMBAR_WEIGHTS = {"L1": 0.10, "L2": 0.15, "L3": 0.20, "L4": 0.25, "L5": 0.30}


def region_of(name: str) -> str:
    if name.startswith("D_"):
        name = name[2:].split("-")[1]
        if name == "S1":
            return "lumbar"
    for r, names in REGIONS.items():
        if name in names:
            return r
    return "other"


def fit_region_of(name: str) -> str:
    """Region used for 'Match each region' (discs follow their lower vertebra)."""
    if name.startswith("D_"):
        name = name[2:].split("-")[1]
        name = "Sacrum" if name == "S1" else name
    for r, names in FIT_REGIONS:
        if name in names:
            return r
    return "lumbar"


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def theta(v) -> float:
    return math.degrees(math.atan2(v[1], v[2]))


def phi(v) -> float:
    return math.degrees(math.atan2(v[0], v[2]))


def rodrigues(a, b):
    a, b = unit(a), unit(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = np.linalg.norm(v)
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        # 180 degrees: rotate about any axis perpendicular to a
        p = unit(np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]))
        return 2 * np.outer(p, p) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def rot_to_quat(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def quat_to_rot(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp_half(R1, R2):
    q1, q2 = rot_to_quat(R1), rot_to_quat(R2)
    if np.dot(q1, q2) < 0:
        q2 = -q2
    return quat_to_rot(q1 + q2)


def Rx(alpha_deg):
    a = math.radians(alpha_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


# --------------------------------------------------------------------------- measurements
def pca_normal(pts: np.ndarray) -> np.ndarray:
    c = pts - pts.mean(0)
    w, V = np.linalg.eigh(c.T @ c / max(len(pts), 1))
    return V[:, 0]  # smallest-variance axis


def measure(vert_pts: dict, disc_pts: dict, voxel_volume: float, noise: dict | None = None) -> dict:
    """vert_pts: name -> (N,3) mm voxel centres; disc_pts: 'D_up-lo' -> (N,3)."""
    noise = noise or {}
    present = [n for n in LEVEL_ORDER if n in vert_pts and len(vert_pts[n]) > 0]
    cent = {n: vert_pts[n].mean(0) for n in present}
    # discs
    discs = {}
    for k in sorted(disc_pts, key=lambda k: LEVEL_ORDER.index(k[2:].split("-")[0]) if k[2:].split("-")[0] in LEVEL_ORDER else 99):
        up, lo = k[2:].split("-")
        lo_n = "Sacrum" if lo == "S1" else lo
        P = disc_pts[k]
        if len(P) < 10:
            continue
        nrm = pca_normal(P)
        ref = (cent[up] - cent[lo_n]) if (up in cent and lo_n in cent) else np.array([0, 0, 1.0])
        if np.dot(nrm, ref) < 0:
            nrm = -nrm
        ev = np.linalg.eigvalsh(np.cov((P - P.mean(0)).T))
        flat = float(math.sqrt(max(ev[0], 0)) / max(math.sqrt(max(ev[1], 1e-9)), 1e-9))
        discs[k] = {"name": k, "upper": up, "lower": lo_n, "centroid": P.mean(0), "normal": unit(nrm),
                    "volume_mm3": float(len(P) * voxel_volume), "flatness": flat,
                    "height_mm": float(np.ptp(P @ unit(nrm)))}
    def disc_between(up, lo):
        k = "D_%s-%s" % (up, "S1" if lo == "Sacrum" else lo)
        d = discs.get(k)
        return d if (d is not None and d["flatness"] < 0.6) else None
    # up-axes
    up_axis, src = {}, {}
    for i, n in enumerate(present):
        if n == "Sacrum":
            d = disc_between(present[i - 1], n) if i > 0 else None
            if d is not None:
                up_axis[n], src[n] = d["normal"], "disc L5-S1 normal (S1 endplate)"
            elif i > 0:
                up_axis[n], src[n] = unit(cent[present[i - 1]] - cent[n]), "centroid direction to L5"
            else:
                up_axis[n], src[n] = np.array([0, 0, 1.0]), "default vertical"
            continue
        above = present[i - 1] if i > 0 else None
        below = present[i + 1] if i + 1 < len(present) else None
        ns = []
        if above is not None and LEVEL_ORDER.index(above) == LEVEL_ORDER.index(n) - 1:
            d = disc_between(above, n)
            if d is not None:
                ns.append(d["normal"])
        if below is not None and LEVEL_ORDER.index(below) == LEVEL_ORDER.index(n) + 1:
            d = disc_between(n, below)
            if d is not None:
                ns.append(d["normal"])
        if ns:
            up_axis[n] = unit(np.mean(ns, 0))
            src[n] = "disc normals (%d)" % len(ns)
        else:
            a = present[max(i - 1, 0)]
            b = present[min(i + 1, len(present) - 1)]
            if a == b:
                up_axis[n], src[n] = np.array([0, 0, 1.0]), "default vertical"
            else:
                up_axis[n], src[n] = unit(cent[a] - cent[b]), "centroid curve tangent"
    if "C1" in up_axis and "C2" in up_axis:
        up_axis["C1"], src["C1"] = up_axis["C2"], "copied from C2"
    levels = []
    for n in present:
        P = vert_pts[n]
        u = up_axis[n]
        lat = unit(np.array([1.0, 0, 0]) - u * u[0])
        ap = np.cross(u, lat)
        pr = (P - cent[n])
        levels.append({
            "name": n, "region": region_of(n), "centroid": cent[n], "voxels": int(len(P)),
            "volume_mm3": float(len(P) * voxel_volume), "up_axis": u, "up_axis_source": src[n],
            "height_mm": float(np.ptp(pr @ u)), "width_mm": float(np.ptp(pr @ lat)), "depth_mm": float(np.ptp(pr @ ap)),
            "tilt_sagittal_deg": theta(u), "tilt_coronal_deg": phi(u), "discarded_fraction": float(noise.get(n, 0.0)),
        })
    return {"present": present, "centroids": cent, "up": up_axis, "discs": discs, "levels": levels}


def endplate(m: dict, name: str, which: str):
    """Normal of a vertebra's superior/inferior endplate (disc normal if available)."""
    idx = LEVEL_ORDER.index(name)
    if which == "inf":
        if idx + 1 >= len(LEVEL_ORDER):
            return None, None
        nb = LEVEL_ORDER[idx + 1]
        k = "D_%s-%s" % (name, "S1" if nb == "Sacrum" else nb)
    else:
        if name == "Sacrum":
            k = "D_L5-S1"
        elif idx == 0:
            return None, None
        else:
            k = "D_%s-%s" % (LEVEL_ORDER[idx - 1], name)
    d = m["discs"].get(k)
    if d is not None and d["flatness"] < 0.6:
        return d["normal"], "disc"
    if name in m["up"]:
        return m["up"][name], "vertebra axis"
    return None, None


def regional_angles(m: dict) -> dict:
    out = {}
    defs = {
        "cervical_lordosis": (("C2", "inf"), ("C7", "inf"), -1, "C2–C7"),
        "thoracic_kyphosis": (("T4", "sup"), ("T12", "inf"), +1, "T4–T12"),
        "lumbar_lordosis": (("L1", "sup"), ("Sacrum", "sup"), -1, "L1–S1"),
    }
    for key, ((a, wa), (b, wb), sign, span) in defs.items():
        na, sa = endplate(m, a, wa) if a in m["up"] else (None, None)
        nb, sb = endplate(m, b, wb) if b in m["up"] else (None, None)
        if na is None or nb is None:
            out[key] = {"value_deg": None, "span": span, "reason": "levels not in scan"}
            continue
        val = sign * (theta(na) - theta(nb))
        out[key] = {"value_deg": round(val, 1), "span": span, "method": "%s %s endplate (%s) vs %s %s endplate (%s)" % (a, wa, sa, b, wb, sb),
                    "normal_range_standing": NORMAL_RANGES[key]}
    # coronal: deviation of centroids from the straight line joining the end levels
    vs = [n for n in m["present"] if n != "Sacrum"]
    if len(vs) >= 3:
        P = np.array([m["centroids"][n] for n in vs])
        a, b = P[0], P[-1]
        t = np.clip(((P - a) @ (b - a)) / max(np.dot(b - a, b - a), 1e-9), 0, 1)
        line = a + t[:, None] * (b - a)
        dev = P[:, 0] - line[:, 0]
        i = int(np.argmax(np.abs(dev)))
        tilts = [phi(m["up"][n]) for n in vs]
        out["coronal"] = {"max_lateral_deviation_mm": round(float(dev[i]), 1), "at": vs[i],
                          "coronal_tilt_range_deg": round(float(max(tilts) - min(tilts)), 1),
                          "note": "positive = toward patient right"}
    return out


# --------------------------------------------------------------------------- textbook chain
def segment_norm(upper: str, norm: dict) -> float:
    """Normative theta_upper - theta_next_lower for the motion segment below 'upper'."""
    C, K, L = norm["cervical_lordosis"], norm["thoracic_kyphosis"], norm["lumbar_lordosis"]
    if upper in ("C1", "C7", "T12"):
        return 0.0
    if upper in ("C2", "C3", "C4", "C5", "C6"):
        return -C / 5.0
    if upper in ("T1", "T2", "T3"):
        return 2.0
    if upper in ("T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11"):
        return K / 8.0
    if upper in LUMBAR_WEIGHTS:
        return -L * LUMBAR_WEIGHTS[upper]
    return 0.0


def seg_sum(lo: str, up: str, norm: dict) -> float:
    i_lo, i_up = LEVEL_ORDER.index(lo), LEVEL_ORDER.index(up)
    return float(sum(segment_norm(LEVEL_ORDER[i], norm) for i in range(i_up, i_lo)))


def joint_point(m: dict, up: str, lo: str):
    k = "D_%s-%s" % (up, "S1" if lo == "Sacrum" else lo)
    if k in m["discs"]:
        return m["discs"][k]["centroid"], "disc centre"
    return (m["centroids"][up] + m["centroids"][lo]) / 2.0, "centroid midpoint"


def apply(X, p):
    return np.asarray(p) @ X[0].T + X[1]


def build_chain(m: dict, norm: dict) -> dict:
    """One continuous kinematic chain: every element tipped to its normative angle,
    hinged on the element below at the shared disc centre, no axial/coronal change."""
    order = [n for n in reversed(LEVEL_ORDER) if n in m["up"]]  # bottom -> top
    if not order:
        return {}
    base = order[0]
    th = {base: theta(m["up"][base])}
    R, T, joints = {}, {}, {}
    for i, n in enumerate(order):
        if i > 0:
            th[n] = th[order[i - 1]] + seg_sum(order[i - 1], n, norm)
        t = np.array([0.0, math.sin(math.radians(th[n])), math.cos(math.radians(th[n]))])
        R[n] = rodrigues(m["up"][n], t)
    if "C1" in R and "C2" in R:
        R["C1"] = R["C2"]
    c0 = m["centroids"][base]
    T[base] = (R[base], c0 - R[base] @ c0)
    for lo, up in zip(order[:-1], order[1:]):
        J, how = joint_point(m, up, lo)
        joints[(up, lo)] = (J, how)
        Jn = apply(T[lo], J[None])[0]
        if up == "C1" and "C2" in T:
            T[up] = (T["C2"][0], T["C2"][1].copy())
            continue
        T[up] = (R[up], Jn - R[up] @ J)
    # midline snap: zero coronal deviation, everything on the base's sagittal plane
    midx = apply(T[base], c0[None])[0][0]
    shift = {}
    for n in order:
        cx = apply(T[n], m["centroids"][n][None])[0][0]
        shift[n] = midx - cx
        T[n] = (T[n][0], T[n][1] + np.array([shift[n], 0, 0]))
    # discs: half-way rotation between neighbours, hinged at their own joint
    for k, d in m["discs"].items():
        up, lo = d["upper"], d["lower"]
        if up not in T or lo not in T:
            continue
        J = d["centroid"]
        Rm = slerp_half(T[lo][0], T[up][0])
        Jn = (apply(T[lo], J[None])[0] + apply(T[up], J[None])[0]) / 2.0
        T[k] = (Rm, Jn - Rm @ J)
    return {"T": T, "theta": th, "base": base, "order": order, "joints": joints, "shift": shift}


def _procrustes_yz(A: np.ndarray, B: np.ndarray):
    """Best rotation about x + translation mapping A -> B (rows = points)."""
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    if len(A) >= 2:
        alpha = math.degrees(math.atan2(float(np.sum(a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1])),
                                        float(np.sum(a[:, 1] * b[:, 1] + a[:, 2] * b[:, 2]))))
    else:
        alpha = 0.0
    Rr = Rx(alpha)
    return (Rr, mb - Rr @ ma), alpha


def _hinge_fit(A: np.ndarray, B: np.ndarray, h_tb: np.ndarray, h_new: np.ndarray):
    a = A - h_tb
    b = B - h_new
    alpha = math.degrees(math.atan2(float(np.sum(a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1])),
                                    float(np.sum(a[:, 1] * b[:, 1] + a[:, 2] * b[:, 2]))))
    Rr = Rx(alpha)
    return (Rr, h_new - Rr @ h_tb), alpha


def compose(G, X):
    return (G[0] @ X[0], G[0] @ X[1] + G[1])


def align(m: dict, chain: dict) -> dict:
    """Return mode -> {"G": name->global transform, "info": ...} for best / region / anchor."""
    T = chain["T"]
    names = [n for n in chain["order"]]
    ctb = {n: apply(T[n], m["centroids"][n][None])[0] for n in names}
    cp = {n: m["centroids"][n] for n in names}
    ident = (np.eye(3), np.zeros(3))
    modes = {}
    # best fit: one sagittal rotation + shift for the whole textbook
    A = np.array([ctb[n] for n in names]); B = np.array([cp[n] for n in names])
    G, alpha = _procrustes_yz(A, B)
    G = (G[0], G[1] + np.array([0, 0, 0]))
    modes["best"] = {"G": {n: G for n in T}, "info": {"rotation_deg": round(alpha, 2)}}
    # region: lowest present region free, each region above hinged at the junction disc
    Gr, info, prev = {}, {}, None
    for reg, members in FIT_REGIONS:
        mem = [n for n in members if n in ctb]
        if not mem:
            prev = None if prev is None else prev
            continue
        A = np.array([ctb[n] for n in mem]); B = np.array([cp[n] for n in mem])
        lowest = max(mem, key=LEVEL_ORDER.index)
        hinge = None
        if prev is not None:
            p_reg, p_G, p_top = prev
            if LEVEL_ORDER.index(p_top) == LEVEL_ORDER.index(lowest) + 1:
                J, _ = chain["joints"].get((lowest, p_top), joint_point(m, lowest, p_top))
                h_tb = apply(T[p_top], J[None])[0]
                h_new = apply(p_G, h_tb[None])[0]
                g, alpha = _hinge_fit(A, B, h_tb, h_new)
                hinge = "%s-%s disc" % (lowest, p_top)
        if hinge is None:
            g, alpha = _procrustes_yz(A, B)
        Gr[reg] = g
        info[reg] = {"rotation_deg": round(alpha, 2), "hinge": hinge, "levels": len(mem)}
        top = min(mem, key=LEVEL_ORDER.index)
        prev = (reg, g, top)
    modes["region"] = {"G": {n: Gr.get(fit_region_of(n), ident) for n in T}, "info": info}
    modes["anchor"] = {"G": {n: ident for n in T}, "info": {"anchored_at": chain["base"]}}
    return modes


def textbook(m: dict) -> dict:
    """Full textbook reference for both norms and all alignment modes (JSON-ready)."""
    out = {}
    for nname, norm in NORMS.items():
        chain = build_chain(m, norm)
        if not chain:
            continue
        modes = align(m, chain)
        md = {}
        for mode, mm in modes.items():
            xf, offs, tilts = {}, {}, {}
            res = []
            for n, X in chain["T"].items():
                F = compose(mm["G"][n], X)
                xf[n] = [round(float(v), 6) for v in np.hstack([F[0], F[1][:, None]]).ravel()]
                if n in m["centroids"]:
                    c = apply(F, m["centroids"][n][None])[0]
                    d = m["centroids"][n] - c
                    offs[n] = {"lateral_mm": round(float(d[0]), 1), "anterior_mm": round(float(d[1]), 1),
                               "superior_mm": round(float(d[2]), 1), "distance_mm": round(float(np.linalg.norm(d)), 1)}
                    tilts[n] = round(theta(F[0] @ m["up"][n]), 2)
                    res.append(float(np.linalg.norm(d)))
            md[mode] = {"xf": dict(sorted(xf.items(), key=lambda kv: _sort_key(kv[0]))), "offsets": offs, "tilt_deg": tilts,
                        "rms_mm": round(float(np.sqrt(np.mean(np.square(res)))) if res else 0.0, 2), "info": mm["info"]}
        cont = chain_continuity(m, chain)
        out[nname] = {"targets": norm, "base": chain["base"], "modes": md, "continuity_max_gap_mm": round(cont, 6),
                      "joints": {"%s-%s" % k: v[1] for k, v in chain["joints"].items()}}
    return out


def chain_continuity(m: dict, chain: dict) -> float:
    """Max distance between where the two neighbours put their shared joint (should be ~0)."""
    T = chain["T"]
    gap = 0.0
    for (up, lo), (J, _) in chain["joints"].items():
        if up == "C1":
            continue
        a = apply(T[up], J[None])[0] - np.array([chain["shift"][up], 0, 0])
        b = apply(T[lo], J[None])[0] - np.array([chain["shift"][lo], 0, 0])
        gap = max(gap, float(np.linalg.norm(a - b)))
    return gap


def _sort_key(n: str):
    if n in LEVEL_ORDER:
        return (LEVEL_ORDER.index(n), 0, n)
    if n.startswith("D_"):
        up = n[2:].split("-")[0]
        return (LEVEL_ORDER.index(up) if up in LEVEL_ORDER else 99, 1, n)
    return (99, 2, n)
