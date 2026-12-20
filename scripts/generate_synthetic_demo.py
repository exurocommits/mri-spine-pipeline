"""Generate a fully synthetic full-spine demo (C1-sacrum, 23 discs, spinal cord, erector spinae).

No patient data is used anywhere: every structure is built from simple parametric shapes
(superellipse vertebral bodies, capsule pedicles/laminae/processes, ring-shaped C1, C2 with dens,
tapered sacrum). The output is a volume plus TotalSegmentator-style label maps, which are then run
through the real pipeline with --seg-dir (meshes, analysis, QC and viewer).

usage:
    python scripts/generate_synthetic_demo.py --out demo_out            # build + run the pipeline
    python scripts/generate_synthetic_demo.py --out demo_out --no-run   # only write the NIfTI inputs

The synthetic "patient" has a flattened neck, a slightly deeper thoracic kyphosis and a
reduced lumbar lordosis, plus a mild thoracic shift, so the textbook comparison is interesting.
Deterministic: no random numbers are used.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

VOX = 0.8  # mm, isotropic

LEVELS = ["C1", "C2", "C3", "C4", "C5", "C6", "C7",
          "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12",
          "L1", "L2", "L3", "L4", "L5"]

# TotalSegmentator class ids (vertebrae_mr / total_mr)
VERT_IDS = {"Sacrum": 1, "L5": 2, "L4": 3, "L3": 4, "L2": 5, "L1": 6, "T12": 7, "T11": 8, "T10": 9, "T9": 10,
            "T8": 11, "T7": 12, "T6": 13, "T5": 14, "T4": 15, "T3": 16, "T2": 17, "T1": 18, "C7": 19, "C6": 20,
            "C5": 21, "C4": 22, "C3": 23, "C2": 24, "C1": 25}
TOTAL = {"sacrum": 18, "vertebrae": 19, "intervertebral_discs": 20, "spinal_cord": 21,
         "autochthon_left": 46, "autochthon_right": 47}


def lerp_table(knots: dict, name: str) -> float:
    """Piecewise-linear value over the level index (knots: level -> value)."""
    idx = LEVELS.index(name)
    ks = sorted((LEVELS.index(k), v) for k, v in knots.items())
    for (i0, v0), (i1, v1) in zip(ks, ks[1:]):
        if i0 <= idx <= i1:
            t = 0.0 if i1 == i0 else (idx - i0) / (i1 - i0)
            return v0 + t * (v1 - v0)
    return ks[0][1] if idx < ks[0][0] else ks[-1][1]


# body width / depth / height (mm), posterior element sizes, per-level interpolation knots
BODY_W = {"C2": 15, "C3": 16, "C7": 24, "T1": 26, "T6": 30, "T12": 40, "L1": 42, "L5": 50}
BODY_D = {"C2": 15, "C3": 15, "C7": 17, "T1": 18, "T6": 26, "T12": 30, "L1": 32, "L5": 34}
BODY_H = {"C2": 16, "C3": 13, "C7": 14, "T1": 16, "T6": 19, "T12": 23, "L1": 25, "L5": 27}
DISC_H = {"C2": 4.5, "C7": 5.5, "T1": 4.0, "T6": 4.5, "T12": 7, "L1": 9, "L4": 11, "L5": 11}  # disc below level
CANAL_HW = {"C1": 13, "C7": 12, "T1": 9, "T6": 8, "T12": 9, "L1": 11, "L5": 12}
CANAL_AP = {"C1": 14, "C7": 13, "T1": 13, "T6": 13, "T12": 14, "L1": 15, "L5": 15}
PED_L = {"C2": 6, "C7": 6, "T1": 8, "T12": 9, "L1": 10, "L5": 10}
PED_R = {"C2": 3.0, "C7": 3.2, "T1": 3.5, "T12": 4.5, "L1": 5.0, "L5": 6.0}
SP_LEN = {"C2": 16, "C3": 13, "C6": 17, "C7": 28, "T1": 32, "T6": 40, "T9": 36, "T12": 28, "L1": 28, "L5": 24}
SP_ANG = {"C2": 15, "C6": 20, "C7": 25, "T1": 30, "T5": 55, "T8": 60, "T10": 40, "T12": 20, "L1": 8, "L5": 10}
SP_R = {"C2": 3.5, "C7": 3.5, "T1": 3.0, "T12": 3.5, "L1": 4.5, "L5": 4.5}
TP_LEN = {"C2": 8, "C7": 12, "T1": 20, "T6": 18, "T12": 8, "L1": 16, "L3": 24, "L5": 20}
TP_ANG = {"C2": -10, "C7": 0, "T1": 25, "T6": 35, "T12": 15, "L1": 5, "L5": 10}  # swept posterior (deg)
TP_R = {"C2": 3.0, "C7": 3.0, "T1": 3.8, "T12": 3.5, "L1": 3.8, "L5": 4.5}

# sagittal tilt of each vertebra's up axis (deg, + = top tipped anterior) for the synthetic patient.
TILT = {"Sacrum": 34, "L5": 22, "L4": 13, "L3": 6, "L2": 1, "L1": -1, "T12": -3, "T11": 1, "T10": 5, "T9": 9,
        "T8": 13, "T7": 17, "T6": 21, "T5": 25, "T4": 28, "T3": 30, "T2": 31, "T1": 30,
        "C7": 27, "C6": 25.5, "C5": 24.5, "C4": 23.5, "C3": 22.5, "C2": 22, "C1": 21}
# mild thoracic shift (coronal tilt, deg, + = top tipped right)
CORONAL = {"T2": 2.0, "T3": 2.5, "T4": 3.0, "T5": 3.0, "T6": 2.0, "T7": 0.5, "T8": -1.0, "T9": -2.5, "T10": -3.0,
           "T11": -2.5, "T12": -1.5, "L1": -0.5}


# --------------------------------------------------------------------------- geometry helpers
def frame(name):
    th = math.radians(TILT[name])
    ph = math.radians(CORONAL.get(name, 0.0))
    u = np.array([math.sin(ph), math.sin(th), math.cos(th)])
    u /= np.linalg.norm(u)
    x = np.array([1.0, 0, 0]) - u[0] * u
    x /= np.linalg.norm(x)
    a = np.cross(u, x)  # anterior
    return x, a, u


def capsule(P, a, b, r0, r1=None):
    """Signed-ish distance (<0 inside) to a tapered capsule from a (radius r0) to b (radius r1)."""
    r1 = r0 if r1 is None else r1
    a = np.asarray(a, float)
    ab = np.asarray(b, float) - a
    t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
    d = np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
    return d - (r0 + t * (r1 - r0))


def ellipsoid(P, c, r):
    q = (P - np.asarray(c, float)) / np.asarray(r, float)
    return (np.sqrt((q ** 2).sum(1)) - 1.0) * min(r)


def body(P, w, d, h):
    """Vertebral body: superellipse cross-section (flattened posterior wall), slight waist, rounded endplates."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    zz = np.clip(np.abs(z) / (h / 2), 0, 1)
    waist = 1.0 - 0.10 * (1 - zz ** 2)
    hx = w / 2 * waist
    hy = np.where(y < 0, d / 2 * 0.80, d / 2) * waist
    n = 2.6
    cross = (np.abs(x) / hx) ** n + (np.abs(y) / hy) ** n
    cross = cross + np.where(y < 0, 0.25 * np.exp(-(x / (w * 0.18)) ** 2) * (np.abs(y) / hy), 0)  # canal-side concavity
    rim = (cross ** (1 / n) - 1.0) * min(w, d) / 2
    cap = np.abs(z) - h / 2
    return np.maximum(rim, cap)


def vertebra_local(name, P):
    """Signed field (<0 inside) for a vertebra in its local frame (x lateral, y anterior, z up)."""
    f = []
    if name == "C1":
        ap_c = 8.0
        ring_ant = [(22 * math.cos(t), ap_c - 12 * math.sin(t) * 0.55, 0) for t in np.linspace(0.25 * math.pi, 0.75 * math.pi, 7)]
        for p, q in zip(ring_ant, ring_ant[1:]):
            f.append(capsule(P, p, q, 3.5))
        for s in (-1, 1):
            f.append(ellipsoid(P, (s * 17, 2, 0), (6.5, 9, 7)))
            f.append(capsule(P, (s * 17, 2, 0), (s * 37, -3, 1), 3.2, 2.6))
            f.append(capsule(P, (s * 17, 2, 0), (s * 22, -6, 0), 4.0, 3.2))  # join posterior arch
            f.append(capsule(P, (s * 17, 2, 0), (s * 15.5, 3.3, 0), 4.0, 3.5))  # join anterior arch
        ang = np.linspace(-math.pi, 0.0, 11)
        ring_post = [(22 * math.cos(t), -6 + 22 * math.sin(t) * 0.85, 0) for t in ang]
        for p, q in zip(ring_post, ring_post[1:]):
            f.append(capsule(P, p, q, 3.2))
        f.append(capsule(P, (0, -6 - 22 * 0.85, 0), (0, -6 - 22 * 0.85 - 4, 0), 4.2))
        return np.minimum.reduce(f)
    w, d, h = lerp_table(BODY_W, name), lerp_table(BODY_D, name), lerp_table(BODY_H, name)
    f.append(body(P, w, d, h))
    if name == "C2":  # dens
        f.append(capsule(P, (0, 1, h / 2 - 2), (0, 1.5, h / 2 + 14), 5.0, 4.0))
    chw, cap_ = lerp_table(CANAL_HW, name), lerp_table(CANAL_AP, name)
    pl, pr = lerp_table(PED_L, name), lerp_table(PED_R, name)
    ypost = -d / 2 * 0.8
    yarch = ypost - pl
    zc = 0.5
    for s in (-1, 1):
        px = s * (chw + pr * 0.6)
        f.append(capsule(P, (px * 0.85, ypost + 3, zc), (px, yarch, zc), pr * 1.05, pr))  # pedicle
        f.append(capsule(P, (px * 1.02, yarch - 1, h * 0.55), (px * 1.02, yarch - 2, -h * 0.55), pr * 1.15))  # facet pillar
        f.append(capsule(P, (px, yarch - 1, 0), (0, yarch - cap_ + 1, -h * 0.1), pr * 0.85, pr * 0.9))  # lamina
        tl, ta, tr = lerp_table(TP_LEN, name), math.radians(lerp_table(TP_ANG, name)), lerp_table(TP_R, name)
        tx = px + s * tl * math.cos(ta)
        ty = yarch - tl * math.sin(ta)
        f.append(capsule(P, (px, yarch, 1.0), (tx, ty, 2.0), tr, tr * 0.85))  # transverse process
        if name.startswith("C"):  # anterior bar of the foramen transversarium
            f.append(capsule(P, (s * w * 0.45, ypost + 4, 0.5), (tx, ty + 3, 1.5), 2.0))
    sl, sa, sr = lerp_table(SP_LEN, name), math.radians(lerp_table(SP_ANG, name)), lerp_table(SP_R, name)
    s0 = np.array([0, yarch - cap_ + 1, -h * 0.1])
    s1 = s0 + np.array([0, -sl * math.cos(sa), -sl * math.sin(sa)])
    if name.startswith("L"):  # tall plate-like lumbar spinous process
        for dz in (-5, 0, 5):
            f.append(capsule(P, s0 + [0, 0, dz * 0.6], s1 + [0, 0, dz], sr * 0.8))
    elif name in ("C2", "C3", "C4", "C5", "C6"):  # bifid tip
        for s in (-1, 1):
            f.append(capsule(P, s0, s1 + [s * 4.5, 0, 0], sr * 0.75, sr * 0.9))
    else:
        f.append(capsule(P, s0, s1, sr, sr * 0.8))
    return np.minimum.reduce(f)


def sacrum_local(P):
    f = []
    w0, d0 = 50.0, 34.0
    pts = []
    for k in range(9):
        t = k / 8.0
        c = np.array([0.0, -9 * t ** 1.8, -t * 92.0])  # curls slightly posteriorly
        pts.append((c, max(w0 * (1 - 0.85 * t), 8), max(d0 * (1 - 0.7 * t), 9)))
    f.append(body(P - [0, 0, -6], w0, d0, 12))  # S1 body / upper endplate
    for (c, w, d), (c2, w2, d2) in zip(pts, pts[1:]):
        f.append(capsule(P, c, c2, min(w, d) / 2 * 0.9, min(w2, d2) / 2 * 0.9))
    for s in (-1, 1):  # alae + auricular wings
        f.append(capsule(P, (s * 18, -2, -8), (s * 48, -10, -14), 12, 9))
        f.append(capsule(P, (s * 44, -10, -14), (s * 30, -22, -55), 9, 5))
        f.append(capsule(P, (s * 20, -5, -10), (s * 12, -20, -60), 10, 5))
    f.append(capsule(P, (0, -26, -6), (0, -30, -60), 5, 3))  # median sacral crest
    for s in (-1, 1):
        f.append(capsule(P, (s * 14, -24, -4), (s * 8, -30, -60), 5, 3))
        f.append(capsule(P, (s * 14, -24, -4), (s * 16, -30, 6), 4.5))  # superior articular process
    return np.minimum.reduce(f)


# --------------------------------------------------------------------------- build the chain
def build_chain():
    """Centres + frames, built bottom (sacrum) to top (C1)."""
    order = ["Sacrum"] + LEVELS[::-1]
    cent, frames, disc = {}, {}, {}
    frames["Sacrum"] = frame("Sacrum")
    cent["Sacrum"] = np.zeros(3)  # S1 upper endplate at local z=0
    top = cent["Sacrum"].copy()
    prev = "Sacrum"
    for n in order[1:]:
        frames[n] = frame(n)
        up_prev, up = frames[prev][2], frames[n][2]
        ua = (up_prev + up) / np.linalg.norm(up_prev + up)
        dh = lerp_table(DISC_H, n) if n != "C1" else 0.0
        h = lerp_table(BODY_H, n) if n != "C1" else 10.0
        if n == "C1":  # atlas ring sits around the dens, no disc
            c = top + ua * (h / 2 + 4.0) + frames[n][1] * -2.0
        else:
            disc[(n, prev)] = (top + ua * dh / 2, ua, dh)
            c = top + ua * dh + up * h / 2
        cent[n] = c
        top = c + up * h / 2
        prev = n
    return cent, frames, disc


def make(out_dir):
    import nibabel as nib
    from scipy import ndimage as ndi

    cent, frames, disc = build_chain()
    allc = np.array(list(cent.values()))
    lo = allc.min(0) - [75, 80, 130]
    hi = allc.max(0) + [75, 80, 40]
    shape = tuple(int(v) for v in np.ceil((hi - lo) / VOX))
    aff = np.diag([VOX, VOX, VOX, 1.0])
    aff[:3, 3] = lo
    vert = np.zeros(shape, np.int16)
    total = np.zeros(shape, np.int16)
    shp = np.array(shape)

    def fill(c, fr, ext, fn, lab_v, lab_t):
        c = np.asarray(c, float)
        x, a, u = fr
        i0 = np.maximum(np.floor((c - ext - lo) / VOX).astype(int), 0)
        i1 = np.minimum(np.ceil((c + ext - lo) / VOX).astype(int) + 1, shp)
        g = np.stack(np.meshgrid(*[np.arange(i0[k], i1[k]) for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
        W = lo + g * VOX - c
        L = np.stack([W @ x, W @ a, W @ u], 1)
        sl = tuple(slice(int(i0[k]), int(i1[k])) for k in range(3))
        m = (fn(L) <= 0).reshape(tuple(int(v) for v in (i1 - i0))) & (total[sl] == 0)
        if lab_v:
            vert[sl][m] = lab_v
        total[sl][m] = lab_t

    fill(cent["Sacrum"], frames["Sacrum"], np.array([80, 80, 120]), sacrum_local, VERT_IDS["Sacrum"], TOTAL["sacrum"])
    for n in LEVELS:
        fill(cent[n], frames[n], np.array([70, 75, 70]), lambda L, n=n: vertebra_local(n, L), VERT_IDS[n], TOTAL["vertebrae"])
    for (up_n, lo_n), (dc, ua, dh) in disc.items():
        w = (lerp_table(BODY_W, up_n) + (lerp_table(BODY_W, lo_n) if lo_n != "Sacrum" else 50)) / 2
        d = (lerp_table(BODY_D, up_n) + (lerp_table(BODY_D, lo_n) if lo_n != "Sacrum" else 34)) / 2
        x = np.array([1.0, 0, 0]) - ua[0] * ua
        x /= np.linalg.norm(x)
        fill(dc, (x, np.cross(ua, x), ua), np.array([40, 40, 30]),
             lambda L, w=w, d=d, dh=dh: body(L, w * 0.97, d * 0.97, dh + 1.2), 0, TOTAL["intervertebral_discs"])
    # spinal cord through the canal centres, C1 -> conus at about L1/L2
    canal = []
    for n in LEVELS[:21]:
        x, a, u = frames[n]
        off = -14.0 if n == "C1" else -lerp_table(BODY_D, n) / 2 * 0.8 - lerp_table(CANAL_AP, n) / 2 - 0.5
        canal.append((n, cent[n] + a * off))
    pts = [canal[0][1] + frames["C1"][2] * 30] + [p for _, p in canal]
    rad = [6.0] + [5.2 if n.startswith("C") else (4.3 if n not in ("T12", "L1", "L2") else 3.6) for n, _ in canal]
    rad[-1] = 1.2
    I3 = (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))
    sc = np.array([1 / 1.25, 1, 1])  # cord is wider than deep
    for p, q, r0, r1 in zip(pts, pts[1:], rad, rad[1:]):
        mid = (p + q) / 2
        fill(mid, I3, np.abs(q - p) / 2 + 12,
             lambda L, p=p - mid, q=q - mid, r0=r0, r1=r1: capsule(L * sc, p * sc, q * sc, r0, r1), 0, TOTAL["spinal_cord"])
    # erector spinae (autochthon) L/R: tapered columns in the paravertebral gutters, sacrum -> T1
    sm = np.array([1, 1.35, 1])
    for side, lab in ((1, TOTAL["autochthon_right"]), (-1, TOTAL["autochthon_left"])):
        col = []
        for n in ["Sacrum"] + LEVELS[7:][::-1]:
            x, a, u = frames[n]
            if n == "Sacrum":
                col.append((cent[n] + x * side * 26 + a * -42 + u * -30, 13.0))
            else:
                dd = lerp_table(BODY_D, n)
                lat = 22 + (10 if n.startswith("L") else 4)
                r = 17.0 if n.startswith("L") else (12.0 if n in ("T12", "T11", "T10") else 9 - 0.2 * (12 - int(n[1:])))
                col.append((cent[n] + x * side * lat + a * -(dd * 0.4 + 30), r))
        for (p, r0), (q, r1) in zip(col, col[1:]):
            mid = (p + q) / 2
            fill(mid, I3, np.abs(q - p) / 2 + 22,
                 lambda L, p=p - mid, q=q - mid, r0=r0, r1=r1: capsule(L * sm, p * sm, q * sm, r0, r1), 0, lab)
    # a plausible T2-like intensity volume (only used for ingest / provenance)
    img = np.full(shape, 60, np.int16)
    img[total == TOTAL["vertebrae"]] = 420
    img[total == TOTAL["sacrum"]] = 400
    img[total == TOTAL["intervertebral_discs"]] = 900
    img[total == TOTAL["spinal_cord"]] = 520
    img[(total == TOTAL["autochthon_left"]) | (total == TOTAL["autochthon_right"])] = 300
    img = ndi.gaussian_filter(img.astype(np.float32), 0.8).astype(np.int16)
    os.makedirs(os.path.join(out_dir, "seg"), exist_ok=True)
    vol_path = os.path.join(out_dir, "synthetic_spine.nii.gz")
    nib.save(nib.Nifti1Image(img, aff), vol_path)
    nib.save(nib.Nifti1Image(vert, aff), os.path.join(out_dir, "seg", "vertebrae_mr.nii.gz"))
    nib.save(nib.Nifti1Image(total, aff), os.path.join(out_dir, "seg", "total_mr.nii.gz"))
    with open(os.path.join(out_dir, "seg", "seg_manifest.json"), "w") as fh:
        json.dump({"source": "synthetic (scripts/generate_synthetic_demo.py)", "tasks": ["vertebrae_mr", "total_mr"]},
                  fh, indent=1, sort_keys=True)
    return vol_path, os.path.join(out_dir, "seg")


def main():
    ap = argparse.ArgumentParser(description="Generate a synthetic full-spine demo and run mri2spine on it")
    ap.add_argument("--out", default="demo_out")
    ap.add_argument("--inputs-dir", default=None, help="where to write the synthetic inputs (default: <out>/synthetic_inputs)")
    ap.add_argument("--no-run", action="store_true", help="only write the synthetic inputs")
    ap.add_argument("--layers", default="bones,discs,cord,muscles")
    a = ap.parse_args()
    inp = a.inputs_dir or os.path.join(a.out, "synthetic_inputs")
    vol, seg = make(inp)
    print("wrote", vol, "and", seg)
    if a.no_run:
        return 0
    from mri_spine_pipeline.pipeline import run_extract
    res = run_extract([vol], a.out, layers=a.layers, seg_dir=seg, threads=1)
    print("QC", res["qc"]["status"].upper(), "->", os.path.join(a.out, "viewer.html"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
