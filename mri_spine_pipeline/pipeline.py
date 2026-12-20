"""End-to-end orchestration: ingest -> segment -> structures -> meshes -> analysis -> QC -> outputs."""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
from scipy import ndimage as ndi

from . import __version__
from .analysis import measure, regional_angles, textbook, NORMS, NORMAL_RANGES
from .ingest import ingest
from .meshes import (LAYER_ORDER, LAYER_STYLE, LEVEL_ORDER, MESH_PARAMS, Structure, build_meshes, keep_components,
                     vox_to_mm)
from .qc import run_qc
from .segment import (MUSCLES, ORGANS, OTHER_BONES, installed_info, label_hash, load_segmentations, parse_layers,
                      plan_tasks, segment)
from .viewer import render_viewer

SCHEMA = "mri2spine/1"


def _clean(o, nd=4):
    if isinstance(o, dict):
        return {str(k): _clean(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v, nd) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist(), nd)
    if isinstance(o, (np.floating, float)):
        v = round(float(o), nd)
        return 0.0 if v == 0 else v
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def dumps(obj) -> str:
    return json.dumps(_clean(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_file(p: str) -> str:
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _vert_name(cls: str) -> str | None:
    if cls == "sacrum":
        return "Sacrum"
    if cls.startswith("vertebrae_"):
        n = cls[len("vertebrae_"):]
        return n if n in LEVEL_ORDER else None
    return None


def _structs_from_labelmap(lab: np.ndarray, cmap: dict, wanted: dict) -> list[Structure]:
    """wanted: class name -> (layer, struct name)."""
    out = []
    if lab is None or not cmap:
        return out
    slices = ndi.find_objects(lab)
    for lid in sorted(cmap):
        cls = cmap[lid]
        if cls not in wanted or lid - 1 >= len(slices) or slices[lid - 1] is None:
            continue
        layer, name = wanted[cls]
        s = slices[lid - 1]
        m = lab[s] == lid
        out.append(Structure(name=name, layer=layer, mask=m, offset=np.array([x.start for x in s], np.int64), meta={"class": cls}))
    return out


def build_structures(segs: dict, layers: list[str], affine: np.ndarray) -> tuple[list[Structure], dict, list[str]]:
    notes = []
    vox_vol = abs(float(np.linalg.det(affine[:3, :3])))
    structs: list[Structure] = []
    vlab, vmap = segs.get("vertebrae_mr", (None, {}))
    tlab, tmap = segs.get("total_mr", (None, {}))
    if "merged" in segs:  # loose per-class files
        mlab, mmap = segs["merged"]
        vnames = set(segs.get("_vertebrae_names", []))
        vlab, vmap = mlab, {k: v for k, v in mmap.items() if v in vnames}
        tlab, tmap = mlab, {k: v for k, v in mmap.items() if v not in vnames or v == "sacrum"}
    wanted_v = {c: ("vertebrae", _vert_name(c)) for c in vmap.values() if _vert_name(c)}
    structs += _structs_from_labelmap(vlab, vmap, wanted_v)
    have = {s.name for s in structs}
    if "Sacrum" not in have and "sacrum" in tmap.values():
        structs += _structs_from_labelmap(tlab, tmap, {"sacrum": ("vertebrae", "Sacrum")})
        notes.append("sacrum taken from total_mr")
    noise = {}
    for s in structs:
        s.level = s.name
        m, frac = keep_components(s.mask, 0.0)
        s.mask, noise[s.name] = m, frac
    wanted = {}
    if "bones" in layers:
        wanted.update({c: ("bones_other", c) for c in OTHER_BONES})
    if "cord" in layers:
        wanted["spinal_cord"] = ("cord", "Cord")
    if "muscles" in layers:
        wanted.update({c: ("muscles", c) for c in MUSCLES})
    if "organs" in layers:
        wanted.update({c: ("organs", c) for c in ORGANS})
    extra = _structs_from_labelmap(tlab, tmap, wanted)
    for s in extra:
        m, _ = keep_components(s.mask, MESH_PARAMS[s.layer][3])
        s.mask = m
    # discs: split the single intervertebral_discs label into levels
    discs = []
    if "discs" in layers and "intervertebral_discs" in tmap.values():
        lid = [k for k, v in tmap.items() if v == "intervertebral_discs"][0]
        dm = tlab == lid
        discs = split_discs(dm, structs, affine, vox_vol)
    return structs + discs + extra, noise, notes


def split_discs(dm: np.ndarray, verts: list[Structure], affine: np.ndarray, vox_vol: float) -> list[Structure]:
    cent = {s.name: vox_to_mm(s.points_ijk(), affine).mean(0) for s in verts}
    order = [n for n in LEVEL_ORDER if n in cent]
    pairs = list(zip(order[:-1], order[1:]))
    lab, n = ndi.label(dm)
    if n == 0 or not pairs:
        return []
    slices = ndi.find_objects(lab)
    groups: dict[tuple, list] = {}
    for i in range(1, n + 1):
        s = slices[i - 1]
        m = lab[s] == i
        nv = int(m.sum())
        if nv * vox_vol < 40.0:
            continue
        off = np.array([x.start for x in s], np.int64)
        c = vox_to_mm(np.argwhere(m) + off, affine).mean(0)
        best, bd = None, 1e18
        for a, b in pairs:
            pa, pb = cent[a], cent[b]
            ab = pb - pa
            L2 = float(np.dot(ab, ab))
            t = float(np.dot(c - pa, ab) / L2) if L2 > 0 else 0.0
            if t < -0.25 or t > 1.25:
                continue
            q = pa + np.clip(t, 0, 1) * ab
            d = float(np.linalg.norm(c - q))
            if d < bd and d < 0.75 * np.sqrt(L2) + 10.0:
                best, bd = (a, b), d
        if best is None:
            continue
        groups.setdefault(best, []).append((s, m))
    out = []
    for (a, b), parts in sorted(groups.items(), key=lambda kv: LEVEL_ORDER.index(kv[0][0])):
        lo = np.min([[x.start for x in s] for s, _ in parts], 0)
        hi = np.max([[x.stop for x in s] for s, _ in parts], 0)
        mask = np.zeros(tuple(hi - lo), bool)
        for s, m in parts:
            st = [x.start - l for x, l in zip(s, lo)]
            mask[st[0]:st[0] + m.shape[0], st[1]:st[1] + m.shape[1], st[2]:st[2] + m.shape[2]] |= m
        name = "D_%s-%s" % (a, "S1" if b == "Sacrum" else b)
        out.append(Structure(name=name, layer="discs", mask=mask, offset=lo.astype(np.int64), level=None,
                             meta={"components": len(parts)}))
    return out


def run_extract(inputs, out_dir, layers="all", fast=False, device="auto", series_uid=None, seg_dir=None,
                threads=4, log=print) -> dict:
    import nibabel as nib

    t0 = time.time()
    timings = {}
    os.makedirs(out_dir, exist_ok=True)
    lay = parse_layers(layers)
    log("[1/6] ingest: %s" % ", ".join(inputs))
    img, info = ingest(list(inputs), series_uid=series_uid)
    vol_path = os.path.join(out_dir, "volume.nii.gz")
    nib.save(img, vol_path)
    vol = np.asarray(img.dataobj, dtype=np.float32)
    zooms = [round(float(z), 4) for z in img.header.get_zooms()[:3]]
    log("      selected: %s  shape=%s voxel=%s mm" % (info["selected"].get("description"), img.shape, zooms))
    timings["ingest_s"] = time.time() - t0
    tinfo = installed_info()
    tasks, wired, notes = plan_tasks(lay, tinfo)
    t1 = time.time()
    if seg_dir:
        log("[2/6] segmentation: reusing %s" % seg_dir)
        seg_source = {"mode": "reused", "seg_dir": os.path.basename(os.path.normpath(seg_dir))}
        man = os.path.join(seg_dir, "seg_manifest.json")
        if os.path.isfile(man):
            seg_source["manifest"] = json.load(open(man))
    else:
        seg_dir = os.path.join(out_dir, "seg")
        log("[2/6] segmentation: TotalSegmentator tasks %s" % ", ".join(tasks))
        r = segment(vol_path, seg_dir, lay, device=device, threads=threads, fast=fast, log=log)
        seg_source = {"mode": "fresh", "seg_dir": "seg", "manifest": r["manifest"]}
    timings["segment_s"] = time.time() - t1
    segs = load_segmentations(seg_dir, img, tinfo)
    if not segs:
        raise RuntimeError("no segmentation files found in %s" % seg_dir)
    seg_hashes = {k: label_hash(v[0]) for k, v in sorted(segs.items()) if not k.startswith("_")}
    log("[3/6] structures + meshes")
    t2 = time.time()
    structs, noise, snotes = build_structures(segs, lay, img.affine)
    origin, meshes, pts = build_meshes(structs, img.affine)
    timings["mesh_s"] = time.time() - t2
    log("      %d meshes, %d triangles" % (len(meshes), sum(m["nt"] for m in meshes)))
    log("[4/6] analysis")
    vox_vol = abs(float(np.linalg.det(img.affine[:3, :3])))
    vert_pts = {s.name: vox_to_mm(s.points_ijk(), img.affine) for s in structs if s.layer == "vertebrae"}
    disc_pts = {s.name: vox_to_mm(s.points_ijk(), img.affine) for s in structs if s.layer == "discs"}
    meas = measure(vert_pts, disc_pts, vox_vol, noise)
    angles = regional_angles(meas)
    tb = textbook(meas) if meas["present"] else {}
    log("[5/6] QC")
    q = run_qc(zooms, meas, notes, info.get("reader_warnings"), disc_layer=("discs" in lay))
    log("      QC status: %s" % q["status"])
    # ------------------------------------------------------------------ outputs
    present_layers = [l for l in LAYER_ORDER if any(m["layer"] == l for m in meshes)]
    layer_defs = [dict(id=l, **LAYER_STYLE[l]) for l in present_layers]
    flagged = {}
    for c in q["checks"]:
        for n in c.get("levels", []) or []:
            flagged.setdefault(str(n).split(" ")[0], []).append(c["id"])
    levels = []
    for l in meas["levels"]:
        levels.append({k: (v if k not in ("centroid", "up_axis") else [round(float(x), 3) for x in v]) for k, v in l.items()}
                      | {"qc_flags": flagged.get(l["name"], [])})
    discs_out = [{"name": d["name"], "upper": d["upper"], "lower": d["lower"], "centroid": d["centroid"],
                  "normal": d["normal"], "volume_mm3": d["volume_mm3"], "height_mm": d["height_mm"],
                  "flatness": d["flatness"]} for d in meas["discs"].values()]
    sel = info["selected"]
    data = {
        "schema": SCHEMA, "generator": "mri2spine %s" % __version__, "frame": "RAS", "units": "mm",
        "quant_mm": 0.1, "origin": [float(x) for x in origin],
        "series": {"description": sel.get("description"), "orientation": sel.get("orientation"),
                   "voxel_mm": zooms, "shape": [int(x) for x in img.shape[:3]], "contrast": sel.get("contrast")},
        "layers": layer_defs, "meshes": meshes, "levels": levels, "discs": discs_out,
        "angles": angles, "textbook": tb, "norms": NORMS, "normal_ranges": NORMAL_RANGES, "qc": q,
    }
    data_txt = dumps(data)
    with open(os.path.join(out_dir, "spine_data.json"), "w", encoding="utf-8") as fh:
        fh.write(data_txt)
    log("[6/6] viewer")
    html = render_viewer(data_txt, title="Spine 3D – %s" % (sel.get("description") or "MRI"))
    with open(os.path.join(out_dir, "viewer.html"), "w", encoding="utf-8") as fh:
        fh.write(html)
    report = {
        "schema": SCHEMA, "generator": "mri2spine %s" % __version__,
        "input": {"type": info["input_type"], "name": info["input_name"], "selected_series_sha256": info["source_sha256"]},
        "series_inventory": info["inventory"], "selected_series": sel, "selection_rationale": info["selection_rationale"],
        "volume": {"shape": [int(x) for x in img.shape[:3]], "voxel_mm": zooms, "affine_ras": np.round(img.affine, 5),
                   "data_sha256": hashlib.sha256(np.ascontiguousarray(vol).tobytes()).hexdigest()},
        "segmentation": {"layers_requested": lay, "tasks": tasks, "wired": wired, "notes": notes, "source": seg_source,
                         "totalsegmentator": {k: tinfo.get(k) for k in ("totalsegmentator_version", "nnunetv2_version", "torch_version", "cuda_available", "mr_tasks", "licence")},
                         "label_sha256": seg_hashes, "structure_notes": snotes},
        "meshes": {"count": len(meshes), "triangles": sum(m["nt"] for m in meshes), "vertices": sum(m["nv"] for m in meshes),
                   "by_layer": {l: sum(1 for m in meshes if m["layer"] == l) for l in present_layers}},
        "analysis": {"levels_present": meas["present"], "angles": angles,
                     "textbook": {k: {"targets": v["targets"], "base": v["base"], "continuity_max_gap_mm": v["continuity_max_gap_mm"],
                                      "rms_mm": {mk: mv["rms_mm"] for mk, mv in v["modes"].items()},
                                      "fit": {mk: mv["info"] for mk, mv in v["modes"].items()}} for k, v in tb.items()},
                     "levels": levels},
        "qc": q,
        "outputs": {"spine_data.json": hashlib.sha256(data_txt.encode("utf-8")).hexdigest(),
                    "viewer.html": hashlib.sha256(html.encode("utf-8")).hexdigest()},
    }
    rep_txt = json.dumps(_clean(report), sort_keys=True, indent=1, ensure_ascii=False)
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as fh:
        fh.write(rep_txt)
    timings["total_s"] = time.time() - t0
    # run_log.json holds the non-deterministic bits (timings) so the main outputs stay byte-stable
    with open(os.path.join(out_dir, "run_log.json"), "w") as fh:
        json.dump({k: round(v, 2) for k, v in timings.items()}, fh, indent=1, sort_keys=True)
    log("done: %s (QC %s)" % (os.path.join(out_dir, "viewer.html"), q["status"]))
    return {"out_dir": out_dir, "qc": q, "report": report}
