"""Deterministic DICOM / NIfTI ingestion and spine-series auto-selection.

Everything here is order-independent: files are walked in sorted order, series are
split into geometric stacks with stable keys, and ranking uses a fixed scoring
function with deterministic tie-breakers.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import zipfile
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SKIP_EXT = {
    ".png", ".jpg", ".jpeg", ".gif", ".json", ".txt", ".md", ".py", ".pyc", ".npy", ".npz",
    ".pkl", ".pdf", ".html", ".htm", ".log", ".zip", ".nii", ".gz", ".csv", ".tsx", ".ts",
    ".js", ".xml", ".ds_store", ".exe", ".dll", ".inf", ".ini", ".bat", ".sh",
}
NIFTI_SUFFIXES = (".nii", ".nii.gz")


class IngestError(RuntimeError):
    pass


def _r(x: float, nd: int = 4) -> float:
    return float(round(float(x), nd))


def iter_files(root: str):
    """Yield files under root in a fully deterministic order."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != "__MACOSX" and not d.startswith("."))
        for f in sorted(filenames):
            if f.startswith("."):
                continue
            yield os.path.join(dirpath, f)


def _looks_like_dicom(path: str) -> bool:
    low = path.lower()
    if low.endswith(".dcm"):
        return True
    ext = os.path.splitext(low)[1]
    if ext in SKIP_EXT:
        return False
    try:
        with open(path, "rb") as fh:
            head = fh.read(132)
        if len(head) == 132 and head[128:132] == b"DICM":
            return True
    except OSError:
        return False
    return ext == ""  # preamble-less files without extension: let pydicom decide


@dataclass
class Stack:
    key: str
    series_uid: str
    files: list = field(default_factory=list)   # (sort_tuple, path)
    meta: dict = field(default_factory=dict)
    score: float = 0.0
    score_parts: dict = field(default_factory=dict)
    rejected: str | None = None
    warnings: list = field(default_factory=list)


def _orient_label(normal: np.ndarray) -> str:
    a = int(np.argmax(np.abs(normal)))
    return ("sagittal", "coronal", "axial")[a]


def _contrast_guess(d) -> str:
    desc = " ".join(str(d.get(k, "")) for k in ("SeriesDescription", "ProtocolName", "SequenceName")).lower()
    itype = [str(x).upper() for x in d.get("ImageType", [])]
    te = float(d.get("EchoTime", 0) or 0)
    tr = float(d.get("RepetitionTime", 0) or 0)
    ti = float(d.get("InversionTime", 0) or 0)
    if "stir" in desc or (0 < ti < 250):
        return "STIR"
    if "_w" in desc or "water" in desc or "W" in itype:
        return "DIXON_W"
    if "_f" in desc.split(" ")[0][-2:] or "fat" in desc or "F" in itype:
        return "DIXON_F"
    if "t2" in desc or (te >= 60 and tr >= 1500):
        return "T2"
    if "t1" in desc or (0 < te < 30 and 0 < tr < 1000):
        return "T1"
    if "pd" in desc:
        return "PD"
    if "scout" in desc or "localizer" in desc or "LOCALIZER" in itype:
        return "SCOUT"
    return "OTHER"


def scan_dicoms(paths: list[str]) -> dict[str, Stack]:
    import pydicom
    from pydicom.errors import InvalidDicomError

    stacks: dict[str, Stack] = {}
    raw: dict[tuple, list] = {}
    for root in paths:
        it = [root] if os.path.isfile(root) else iter_files(root)
        for p in it:
            if not _looks_like_dicom(p):
                continue
            try:
                d = pydicom.dcmread(p, stop_before_pixels=True, force=False)
            except (InvalidDicomError, OSError, Exception):
                continue
            if "SeriesInstanceUID" not in d or "Rows" not in d:
                continue
            iop = d.get("ImageOrientationPatient")
            ipp = d.get("ImagePositionPatient")
            if iop is None or ipp is None:
                okey = ("noorient",)
            else:
                okey = tuple(int(round(float(v) * 100)) for v in iop)
            gkey = (str(d.SeriesInstanceUID), okey, int(d.Rows), int(d.Columns))
            raw.setdefault(gkey, []).append((p, d))
    by_uid: dict[str, list] = {}
    for gkey in sorted(raw.keys(), key=lambda k: (k[0], str(k[1]), k[2], k[3])):
        by_uid.setdefault(gkey[0], []).append(gkey)
    for uid, gkeys in by_uid.items():
        for i, gkey in enumerate(gkeys):
            key = uid if len(gkeys) == 1 else "%s#%d" % (uid, i + 1)
            st = Stack(key=key, series_uid=uid)
            items = raw[gkey]
            d0 = items[0][1]
            iop = d0.get("ImageOrientationPatient")
            if iop is not None:
                rowc = np.array([float(v) for v in iop[:3]])
                colc = np.array([float(v) for v in iop[3:]])
                normal = np.cross(rowc, colc)
            else:
                rowc = colc = normal = None
            ent = []
            for p, d in items:
                ipp = d.get("ImagePositionPatient")
                pos = float(np.dot(normal, [float(v) for v in ipp])) if (normal is not None and ipp is not None) else 0.0
                inst = int(d.get("InstanceNumber", 0) or 0)
                ent.append(((round(pos, 4), inst, os.path.basename(p), p), p, d))
            ent.sort(key=lambda e: e[0])
            st.files = [(e[0], e[1]) for e in ent]
            st.meta = _stack_meta(ent, rowc, colc, normal)
            stacks[key] = st
    return stacks


def _stack_meta(ent, rowc, colc, normal) -> dict:
    d = ent[0][2]
    n = len(ent)
    ps = [float(x) for x in d.get("PixelSpacing", [1, 1])]
    rows, cols = int(d.Rows), int(d.Columns)
    pos = np.array([e[0][0] for e in ent], float)
    upos = np.unique(pos)
    dup = n - len(upos)
    gaps = np.diff(upos) if len(upos) > 1 else np.array([float(d.get("SliceThickness", 1) or 1)])
    spacing = float(np.median(gaps)) if len(gaps) else 0.0
    nonuni = float(np.max(np.abs(gaps - spacing))) if len(gaps) else 0.0
    thick = float(d.get("SliceThickness", spacing) or spacing)
    m: dict[str, Any] = {
        "series_number": int(d.get("SeriesNumber", 0) or 0),
        "description": str(d.get("SeriesDescription", "")),
        "protocol": str(d.get("ProtocolName", "")),
        "modality": str(d.get("Modality", "")),
        "body_part": str(d.get("BodyPartExamined", "")),
        "study_uid": str(d.get("StudyInstanceUID", "")),
        "frame_of_reference": str(d.get("FrameOfReferenceUID", "")),
        "image_type": [str(x) for x in d.get("ImageType", [])],
        "acquisition": str(d.get("MRAcquisitionType", "")),
        "n_images": n,
        "n_positions": int(len(upos)),
        "duplicate_positions": int(dup),
        "rows": rows, "cols": cols,
        "pixel_spacing": [_r(ps[0]), _r(ps[1])],
        "slice_spacing": _r(spacing),
        "slice_thickness": _r(thick),
        "spacing_nonuniformity": _r(nonuni),
        "echo_time": _r(float(d.get("EchoTime", 0) or 0), 2),
        "repetition_time": _r(float(d.get("RepetitionTime", 0) or 0), 2),
        "contrast": _contrast_guess(d),
        "frames": int(d.get("NumberOfFrames", 1) or 1),
    }
    if normal is not None:
        m["orientation"] = _orient_label(normal)
        # physical extent of the stack in patient LPS coordinates -> per-axis extents
        corners = []
        for e in (ent[0], ent[-1]):
            ipp = np.array([float(v) for v in e[2].ImagePositionPatient])
            for rr in (0, rows - 1):
                for cc in (0, cols - 1):
                    corners.append(ipp + rowc * cc * ps[1] + colc * rr * ps[0])
        c = np.array(corners)
        ext = c.max(0) - c.min(0)
        thick_pad = np.abs(normal) * max(thick, spacing)
        ext = ext + thick_pad
        m["extent_lr_ap_si_mm"] = [_r(ext[0], 1), _r(ext[1], 1), _r(ext[2], 1)]
        m["voxel_mm"] = [_r(ps[1]), _r(ps[0]), _r(spacing if spacing > 0 else thick)]
    else:
        m["orientation"] = "unknown"
        m["extent_lr_ap_si_mm"] = [0.0, 0.0, 0.0]
        m["voxel_mm"] = [_r(ps[1]), _r(ps[0]), _r(thick)]
    return m


def score_stack(st: Stack) -> None:
    m = st.meta
    parts: dict[str, float] = {}
    if m["modality"] not in ("MR", "CT"):
        st.rejected = "modality %s is not MR/CT" % m["modality"]
    elif m["orientation"] == "unknown":
        st.rejected = "no ImageOrientationPatient/ImagePositionPatient"
    elif m["frames"] > 1:
        st.rejected = "multi-frame (enhanced) DICOM is not supported by the built-in reader"
    elif m["n_positions"] < 8:
        st.rejected = "only %d slice positions (not a volume)" % m["n_positions"]
    lr, ap, si = m["extent_lr_ap_si_mm"]
    vox = m["voxel_mm"]
    maxvox = max(vox)
    parts["si_coverage"] = 40.0 * min(si, 700.0) / 700.0
    parts["through_plane_res"] = 20.0 * float(np.clip((4.0 - maxvox) / 3.0, 0.0, 1.0))
    parts["lateral_coverage"] = 10.0 * float(np.clip(lr / 80.0, 0.0, 1.0))
    parts["ap_coverage"] = 5.0 * float(np.clip(ap / 120.0, 0.0, 1.0))
    parts["slice_count"] = 10.0 * float(np.clip(m["n_positions"] / 40.0, 0.0, 1.0))
    parts["acq_3d"] = 5.0 if m["acquisition"].upper() == "3D" else 0.0
    parts["contrast"] = {"T2": 5.0, "T1": 3.0, "DIXON_W": 3.0, "PD": 2.0, "STIR": 1.0,
                         "SCOUT": 0.0, "OTHER": 0.0, "DIXON_F": -3.0}.get(m["contrast"], 0.0)
    text = (m["description"] + " " + m["protocol"] + " " + m["body_part"]).lower()
    parts["spine_keyword"] = 3.0 if ("spine" in text or "spin" in m["body_part"].lower()) else 0.0
    nonspine = any(k in text for k in ("knee", "brain", "head", "shoulder", "hip", "ankle", "wrist", "acl"))
    parts["non_spine_keyword"] = -25.0 if nonspine and "spine" not in text else 0.0
    parts["nonuniform_spacing"] = -10.0 if m["spacing_nonuniformity"] > 0.1 * max(m["slice_spacing"], 1e-6) else 0.0
    parts["duplicates"] = -5.0 if m["duplicate_positions"] > 0 else 0.0
    st.score_parts = {k: _r(v, 3) for k, v in parts.items()}
    st.score = _r(sum(parts.values()), 3)


def rank_stacks(stacks: dict[str, Stack]) -> list[Stack]:
    for st in stacks.values():
        score_stack(st)
    return sorted(stacks.values(), key=lambda s: (s.rejected is not None, -s.score, s.meta["series_number"], s.key))


def read_stack_volume(st: Stack):
    """Reconstruct a stack into a canonical RAS nibabel image (float32)."""
    import nibabel as nib
    import pydicom

    seen = set()
    slices = []
    for (pos, inst, base, p), path in st.files:
        if pos in seen:
            st.warnings.append("duplicate slice position %.3f: kept the lowest InstanceNumber" % pos)
            continue
        seen.add(pos)
        slices.append(pydicom.dcmread(path))
    d0 = slices[0]
    iop = np.array([float(v) for v in d0.ImageOrientationPatient])
    rowc, colc = iop[:3], iop[3:]
    ps = [float(x) for x in d0.PixelSpacing]
    arr = []
    for d in slices:
        a = d.pixel_array.astype(np.float32)
        slope = float(d.get("RescaleSlope", 1) or 1)
        inter = float(d.get("RescaleIntercept", 0) or 0)
        arr.append(a * slope + inter)
    vol = np.stack([a.T for a in arr], axis=2)  # (cols, rows, slices)
    p0 = np.array([float(v) for v in slices[0].ImagePositionPatient])
    p1 = np.array([float(v) for v in slices[-1].ImagePositionPatient])
    n = len(slices)
    step = (p1 - p0) / (n - 1) if n > 1 else np.cross(rowc, colc) * float(d0.get("SliceThickness", 1))
    aff = np.eye(4)
    aff[:3, 0] = rowc * ps[1]
    aff[:3, 1] = colc * ps[0]
    aff[:3, 2] = step
    aff[:3, 3] = p0
    lps2ras = np.diag([-1.0, -1.0, 1.0, 1.0])
    aff = lps2ras @ aff
    img = nib.Nifti1Image(vol, np.round(aff, 6))
    img = nib.as_closest_canonical(img)
    data = np.ascontiguousarray(np.asarray(img.dataobj, dtype=np.float32))
    out = nib.Nifti1Image(data, np.round(img.affine, 6))
    out.header.set_xyzt_units("mm")
    return out


def selected_series_hash(st: Stack) -> str:
    h = hashlib.sha256()
    for _, p in st.files:
        with open(p, "rb") as fh:
            h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def _safe_extract(zpath: str, dest: str) -> None:
    with zipfile.ZipFile(zpath) as z:
        for info in sorted(z.infolist(), key=lambda i: i.filename):
            name = info.filename
            if info.is_dir() or name.startswith("__MACOSX") or "/." in "/" + name:
                continue
            target = os.path.realpath(os.path.join(dest, name))
            if not target.startswith(os.path.realpath(dest) + os.sep):
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                dst.write(src.read())


def describe_stack(st: Stack, rank: int | None = None) -> dict:
    d = {"key": st.key, "series_uid": st.series_uid, "score": st.score, "score_parts": st.score_parts,
         "rejected": st.rejected}
    d.update(st.meta)
    d.pop("study_uid", None)
    if rank is not None:
        d["rank"] = rank
    return d


def ingest(inputs: list[str], series_uid: str | None = None):
    """Return (nibabel image, info dict) for the best spine volume among inputs."""
    import nibabel as nib

    inputs = [os.path.abspath(p) for p in inputs]
    for p in inputs:
        if not os.path.exists(p):
            raise IngestError("input does not exist: %s" % p)
    if len(inputs) == 1 and inputs[0].lower().endswith(NIFTI_SUFFIXES):
        img = nib.as_closest_canonical(nib.load(inputs[0]))
        data = np.ascontiguousarray(np.asarray(img.dataobj, dtype=np.float32))
        out = nib.Nifti1Image(data, np.round(img.affine, 6))
        out.header.set_xyzt_units("mm")
        zooms = [float(z) for z in out.header.get_zooms()[:3]]
        h = hashlib.sha256(open(inputs[0], "rb").read()).hexdigest()
        info = {"input_type": "nifti", "input_name": os.path.basename(inputs[0]),
                "inventory": [], "selected": {"key": "nifti", "description": os.path.basename(inputs[0]),
                                              "voxel_mm": [_r(z) for z in zooms]},
                "selection_rationale": "single NIfTI volume supplied; no series selection needed",
                "source_sha256": h}
        return out, info

    tmp = None
    scan_paths = []
    try:
        for p in inputs:
            if p.lower().endswith(".zip"):
                if tmp is None:
                    tmp = tempfile.TemporaryDirectory(prefix="mri2spine_zip_")
                dest = os.path.join(tmp.name, "z%d" % len(scan_paths))
                os.makedirs(dest)
                _safe_extract(p, dest)
                scan_paths.append(dest)
            else:
                scan_paths.append(p)
        stacks = scan_dicoms(scan_paths)
        if not stacks:
            raise IngestError("no readable DICOM images found in %s" % ", ".join(inputs))
        ranked = rank_stacks(stacks)
        inventory = [describe_stack(s, i + 1) for i, s in enumerate(ranked)]
        if series_uid:
            cands = [s for s in ranked if s.key == series_uid or s.series_uid == series_uid]
            if not cands:
                raise IngestError("--series-uid %s not found" % series_uid)
            chosen = cands[0]
            why = "user override (--series-uid)"
        else:
            ok = [s for s in ranked if s.rejected is None]
            if not ok:
                raise IngestError("no series usable as a 3D volume: " + "; ".join("%s: %s" % (s.meta["description"], s.rejected) for s in ranked))
            chosen = ok[0]
            top = sorted(chosen.score_parts.items(), key=lambda kv: -kv[1])[:3]
            nxt = ok[1] if len(ok) > 1 else None
            why = "highest score %.1f (%s)" % (chosen.score, ", ".join("%s %+.1f" % kv for kv in top))
            if nxt is not None:
                why += "; runner-up '%s' scored %.1f" % (nxt.meta["description"], nxt.score)
        img = read_stack_volume(chosen)
        info = {"input_type": "dicom", "input_name": ",".join(os.path.basename(p.rstrip("/")) for p in inputs),
                "inventory": inventory, "selected": describe_stack(chosen),
                "selection_rationale": why, "source_sha256": selected_series_hash(chosen),
                "reader_warnings": sorted(set(chosen.warnings))}
        return img, info
    finally:
        if tmp is not None:
            tmp.cleanup()


def list_series(inputs: list[str]) -> list[dict]:
    tmp = None
    try:
        paths = []
        for p in inputs:
            p = os.path.abspath(p)
            if p.lower().endswith(".zip"):
                tmp = tmp or tempfile.TemporaryDirectory(prefix="mri2spine_zip_")
                dest = os.path.join(tmp.name, "z%d" % len(paths)); os.makedirs(dest)
                _safe_extract(p, dest); paths.append(dest)
            else:
                paths.append(p)
        return [describe_stack(s, i + 1) for i, s in enumerate(rank_stacks(scan_dicoms(paths)))]
    finally:
        if tmp is not None:
            tmp.cleanup()
