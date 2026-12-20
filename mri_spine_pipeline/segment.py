"""Deterministic TotalSegmentator MRI runner with layer -> task mapping.

Each TotalSegmentator task runs in a fresh subprocess whose environment pins every
source of nondeterminism we control (hash seed, cuBLAS workspace, RNG seeds,
deterministic algorithms, fixed thread counts).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any

import numpy as np

ALL_LAYERS = ["bones", "discs", "cord", "muscles", "organs"]

OTHER_BONES = ["hip_left", "hip_right", "scapula_left", "scapula_right", "clavicula_left",
               "clavicula_right", "humerus_left", "humerus_right", "femur_left", "femur_right"]
MUSCLES = ["autochthon_left", "autochthon_right", "iliopsoas_left", "iliopsoas_right",
           "gluteus_maximus_left", "gluteus_maximus_right", "gluteus_medius_left",
           "gluteus_medius_right", "gluteus_minimus_left", "gluteus_minimus_right"]
ORGANS = ["brain", "heart", "lung_left", "lung_right", "liver", "spleen", "kidney_left",
          "kidney_right", "stomach", "pancreas", "gallbladder", "adrenal_gland_left",
          "adrenal_gland_right", "esophagus", "small_bowel", "duodenum", "colon",
          "urinary_bladder", "prostate", "aorta", "inferior_vena_cava",
          "portal_vein_and_splenic_vein", "iliac_artery_left", "iliac_artery_right",
          "iliac_vena_left", "iliac_vena_right"]

# layer -> list of (task, classes or None for "all classes")
LAYER_SOURCES: dict[str, list] = {
    "bones": [("vertebrae_mr", None), ("total_mr", ["sacrum"] + OTHER_BONES)],
    "discs": [("total_mr", ["intervertebral_discs"])],
    "cord": [("total_mr", ["spinal_cord"])],
    "muscles": [("total_mr", MUSCLES)],
    "organs": [("total_mr", ORGANS)],
}
# MRI tasks that need a (paid/academic) TotalSegmentator licence
LICENSED_MR_TASKS = {"tissue_types_mr", "appendicular_bones_mr", "thigh_shoulder_muscles_mr", "face_mr"}
NOT_WIRED = {
    "tissue_types_mr": "subcutaneous/torso fat + skeletal muscle (licence required)",
    "thigh_shoulder_muscles_mr": "trapezius, deltoid, rotator cuff, thigh muscles (licence required)",
    "appendicular_bones_mr": "limb bones (licence required)",
    "body_mr": "body outline (not spine-relevant; not wired)",
}

DETERMINISTIC_ENV = {
    "PYTHONHASHSEED": "0",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "OMP_NUM_THREADS": None,      # filled with the thread count
    "MKL_NUM_THREADS": None,
    "OPENBLAS_NUM_THREADS": None,
    "KMP_DETERMINISTIC_REDUCTION": "1",
    "TOTALSEG_DETERMINISTIC": "1",
    "nnUNet_def_n_proc": None,   # nnU-Net caps torch threads at this value
}


def parse_layers(spec: str | None) -> list[str]:
    if not spec or spec.strip().lower() == "all":
        return list(ALL_LAYERS)
    out = []
    for tok in spec.split(","):
        t = tok.strip().lower()
        if not t:
            continue
        t = {"bone": "bones", "disc": "discs", "spinal_cord": "cord", "muscle": "muscles", "organ": "organs"}.get(t, t)
        if t not in out:
            out.append(t)
    if "bones" not in out:
        out.insert(0, "bones")  # vertebrae are always needed for the analysis
    return [l for l in ALL_LAYERS if l in out] + sorted(l for l in out if l not in ALL_LAYERS)


def installed_info() -> dict:
    info: dict[str, Any] = {"available": False}
    try:
        import importlib.metadata as md
        from totalsegmentator.map_to_binary import class_map
        info["available"] = True
        info["totalsegmentator_version"] = md.version("TotalSegmentator")
        try:
            info["nnunetv2_version"] = md.version("nnunetv2")
        except Exception:
            pass
        import torch
        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["mr_tasks"] = sorted(t for t in class_map if t.endswith("_mr"))
        info["class_map"] = {t: {int(k): v for k, v in class_map[t].items()} for t in ("vertebrae_mr", "total_mr") if t in class_map}
        try:
            from totalsegmentator.config import has_valid_license_offline
            lic = has_valid_license_offline()
            info["licence"] = bool(lic[0] if isinstance(lic, tuple) else lic)
        except Exception:
            info["licence"] = False
    except Exception as e:  # pragma: no cover
        info["error"] = "%s: %s" % (type(e).__name__, e)
    return info


def plan_tasks(layers: list[str], tinfo: dict) -> tuple[list[str], dict, list[dict]]:
    """Return (tasks to run, layer->sources actually wired, notes about unsupported layers)."""
    tasks: list[str] = []
    wired: dict[str, list] = {}
    notes: list[dict] = []
    mr_tasks = set(tinfo.get("mr_tasks", []))
    for layer in layers:
        srcs = LAYER_SOURCES.get(layer)
        if srcs is None:
            notes.append({"layer": layer, "status": "unsupported", "reason": "unknown layer; supported: " + ",".join(ALL_LAYERS)})
            continue
        ok = []
        for task, classes in srcs:
            if task not in mr_tasks:
                notes.append({"layer": layer, "status": "unsupported", "reason": "task %s not in installed TotalSegmentator" % task})
                continue
            if task in LICENSED_MR_TASKS and not tinfo.get("licence"):
                notes.append({"layer": layer, "status": "unsupported", "reason": "task %s needs a licence" % task})
                continue
            ok.append([task, classes])
            if task not in tasks:
                tasks.append(task)
        if ok:
            wired[layer] = ok
    for t, why in sorted(NOT_WIRED.items()):
        notes.append({"layer": None, "task": t, "status": "not_wired", "reason": why})
    order = ["vertebrae_mr", "total_mr"]
    tasks.sort(key=lambda t: (order.index(t) if t in order else 99, t))
    return tasks, wired, notes


def _det_env(threads: int) -> dict:
    env = dict(os.environ)
    for k, v in DETERMINISTIC_ENV.items():
        env[k] = str(threads) if v is None else v
    return env


def run_task(volume_path: str, task: str, out_path: str, device: str, threads: int, fast: bool, log=print) -> None:
    cmd = [sys.executable, "-m", "mri_spine_pipeline.seg_worker", "--input", volume_path, "--task", task,
           "--output", out_path, "--device", device, "--threads", str(threads)]
    if fast:
        cmd.append("--fast")
    log("  running TotalSegmentator task %s (device=%s, threads=%d%s)" % (task, device, threads, ", fast" if fast else ""))
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = _det_env(threads)
    env["PYTHONPATH"] = pkg_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        tail = (p.stderr or p.stdout)[-3000:]
        raise RuntimeError("TotalSegmentator task %s failed (exit %d):\n%s" % (task, p.returncode, tail))


def label_hash(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr.astype(np.uint8 if arr.max() < 256 else np.uint16))
    return hashlib.sha256(a.tobytes() + str(a.shape).encode()).hexdigest()


def resolve_device(device: str) -> str:
    if device in (None, "", "auto"):
        try:
            import torch
            return "gpu" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return device


def segment(volume_path: str, seg_dir: str, layers: list[str], device: str = "auto", threads: int = 4,
            fast: bool = False, log=print) -> dict:
    """Run every needed task into seg_dir/<task>.nii.gz (multilabel)."""
    tinfo = installed_info()
    if not tinfo.get("available"):
        raise RuntimeError("TotalSegmentator is not importable: %s" % tinfo.get("error"))
    tasks, wired, notes = plan_tasks(layers, tinfo)
    dev = resolve_device(device)
    os.makedirs(seg_dir, exist_ok=True)
    for t in tasks:
        run_task(volume_path, t, os.path.join(seg_dir, t + ".nii.gz"), dev, threads, fast, log)
    manifest = {"tasks": tasks, "device": dev, "threads": threads, "fast": bool(fast),
                "determinism": {k: (str(threads) if v is None else v) for k, v in DETERMINISTIC_ENV.items()}
                | {"torch.manual_seed": 0, "numpy.random.seed": 0, "use_deterministic_algorithms": "True (warn_only)",
                   "cudnn.benchmark": False, "interop_threads": 1}}
    with open(os.path.join(seg_dir, "seg_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1, sort_keys=True)
    return {"tinfo": tinfo, "tasks": tasks, "wired": wired, "notes": notes, "device": dev, "manifest": manifest}


# --------------------------------------------------------------------------- loading
def _resample_nearest(arr: np.ndarray, src_aff: np.ndarray, dst_aff: np.ndarray, dst_shape) -> np.ndarray:
    from scipy import ndimage as ndi
    M = np.linalg.inv(src_aff) @ dst_aff
    return ndi.affine_transform(arr, M[:3, :3], offset=M[:3, 3], output_shape=tuple(dst_shape), order=0, mode="constant", cval=0)


def _load_canonical(path: str, ref_img) -> np.ndarray:
    import nibabel as nib
    img = nib.as_closest_canonical(nib.load(path))
    arr = np.asarray(img.dataobj)
    arr = np.rint(arr).astype(np.int32)
    if arr.shape != ref_img.shape[:3] or not np.allclose(img.affine, ref_img.affine, atol=1e-3):
        arr = _resample_nearest(arr, img.affine, ref_img.affine, ref_img.shape[:3])
    return arr


def load_segmentations(seg_dir: str, ref_img, tinfo: dict | None = None) -> dict:
    """Load masks from seg_dir.

    Accepts <task>.nii(.gz) multilabel files (our own layout), TotalSegmentator per-class
    folders (<task>/<class>.nii.gz) or loose per-class files in seg_dir itself.
    Returns {"vertebrae_mr": (labelmap, {id:name}), "total_mr": (...)} -- per-class files are
    merged into a synthetic labelmap.
    """
    tinfo = tinfo or installed_info()
    cmaps = tinfo.get("class_map", {})
    out = {}
    for task in ("vertebrae_mr", "total_mr"):
        cmap = cmaps.get(task, {})
        for fn in (task + ".nii.gz", task + ".nii"):
            p = os.path.join(seg_dir, fn)
            if os.path.isfile(p):
                out[task] = (_load_canonical(p, ref_img), dict(cmap))
                break
        else:
            folder = os.path.join(seg_dir, task)
            if os.path.isdir(folder):
                out[task] = _merge_class_files(folder, list(cmap.values()), ref_img)
    if not out:
        # loose per-class files (e.g. TotalSegmentator default output folder)
        names = sorted(set(cmaps.get("vertebrae_mr", {}).values()) | set(cmaps.get("total_mr", {}).values()))
        merged = _merge_class_files(seg_dir, names, ref_img)
        if merged[1]:
            vnames = set(cmaps.get("vertebrae_mr", {}).values())
            out["merged"] = merged
            out["_vertebrae_names"] = sorted(vnames)
    return out


def _merge_class_files(folder: str, names: list[str], ref_img):
    lab = None
    cmap = {}
    i = 0
    for name in sorted(names):
        for ext in (".nii.gz", ".nii"):
            p = os.path.join(folder, name + ext)
            if os.path.isfile(p):
                m = _load_canonical(p, ref_img) > 0
                if not m.any():
                    break
                i += 1
                if lab is None:
                    lab = np.zeros(ref_img.shape[:3], np.int32)
                lab[m & (lab == 0)] = i
                cmap[i] = name
                break
    return (lab if lab is not None else np.zeros(ref_img.shape[:3], np.int32), cmap)
