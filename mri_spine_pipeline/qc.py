"""Confidence and sanity checks. Flags problems instead of silently guessing."""
from __future__ import annotations

import numpy as np

from .meshes import LEVEL_ORDER, VERT_ORDER
from .analysis import REGIONS

SEVERITY = {"pass": 0, "info": 0, "warn": 1, "review": 2}


def _chk(cid, status, message, **extra):
    d = {"id": cid, "status": status, "message": message}
    d.update(extra)
    return d


def run_qc(voxel_mm, measurements: dict, seg_notes: list | None = None, reader_warnings: list | None = None,
           disc_layer: bool = True) -> dict:
    checks = []
    vox = [float(v) for v in voxel_mm]
    mx, mn = max(vox), min(vox)
    # 1. slice thickness / anisotropy
    if mx > 5.0:
        checks.append(_chk("voxel_size", "review", "Largest voxel side is %.1f mm; vertebra shapes and angles will be coarse." % mx, voxel_mm=vox))
    elif mx > 3.0:
        checks.append(_chk("voxel_size", "warn", "Largest voxel side is %.1f mm (thick slices); expect blocky meshes and +-3-5 deg angle error." % mx, voxel_mm=vox))
    else:
        checks.append(_chk("voxel_size", "pass", "Voxel size %s mm." % " x ".join("%.2f" % v for v in vox), voxel_mm=vox))
    ratio = mx / max(mn, 1e-6)
    if ratio > 3.0:
        checks.append(_chk("anisotropy", "warn", "Voxels are %.1fx longer in one direction; 3D surfaces are interpolated across slices." % ratio, ratio=round(ratio, 2)))
    else:
        checks.append(_chk("anisotropy", "pass", "Anisotropy ratio %.2f." % ratio, ratio=round(ratio, 2)))

    present = measurements["present"]
    pv = [n for n in present if n != "Sacrum"]
    # 2. coverage
    cov = {r: [n for n in names if n in present] for r, names in REGIONS.items()}
    regions_full = [r for r, names in REGIONS.items() if len(cov[r]) == len(names)]
    regions_part = [r for r in REGIONS if 0 < len(cov[r]) < len(REGIONS[r])]
    full = len(regions_full) == 4
    if not pv:
        checks.append(_chk("coverage", "review", "No vertebrae were segmented.", regions={}))
    else:
        checks.append(_chk("coverage", "pass" if full else "info",
                           ("Full spine C1-sacrum present." if full else
                            "Partial coverage: %s to %s (%d vertebrae). Complete regions: %s; partial: %s. Analysis is limited to what is present."
                            % (pv[0], pv[-1], len(pv), ", ".join(regions_full) or "none", ", ".join(regions_part) or "none")),
                           first=pv[0], last=pv[-1], regions_complete=regions_full, regions_partial=regions_part))
    # 3. gaps in the sequence
    if pv:
        i0, i1 = VERT_ORDER.index(pv[0]), VERT_ORDER.index(pv[-1])
        missing = [n for n in VERT_ORDER[i0:i1 + 1] if n not in present]
        if missing:
            checks.append(_chk("sequence_gaps", "review", "Missing vertebrae inside the covered range: %s." % ", ".join(missing), missing=missing))
        else:
            checks.append(_chk("sequence_gaps", "pass", "No gaps between %s and %s." % (pv[0], pv[-1])))
    # 4. ordering / spacing sanity (catches label swaps, duplicates, merged levels)
    cent = measurements["centroids"]
    if len(pv) >= 3:
        z = np.array([cent[n][2] for n in pv])
        nonmono = [pv[i + 1] for i in range(len(pv) - 1) if not z[i + 1] < z[i]]
        d = np.array([np.linalg.norm(cent[pv[i]] - cent[pv[i + 1]]) for i in range(len(pv) - 1)])
        bad = []
        for i in range(len(d)):
            lo_i, hi_i = max(0, i - 3), min(len(d), i + 4)
            ref = float(np.median(np.delete(d[lo_i:hi_i], i - lo_i))) if hi_i - lo_i > 1 else float(d[i])
            if ref > 0 and (d[i] > 1.6 * ref or d[i] < 0.55 * ref):
                bad.append({"pair": "%s-%s" % (pv[i], pv[i + 1]), "distance_mm": round(float(d[i]), 1), "local_median_mm": round(ref, 1)})
        if nonmono:
            checks.append(_chk("level_order", "review", "Vertebra labels are not in head-to-foot order at %s (possible label swap)." % ", ".join(nonmono), levels=nonmono))
        if bad:
            checks.append(_chk("level_spacing", "warn", "Unusual centre-to-centre spacing: %s (possible missed, merged or split level)." % ", ".join(b["pair"] for b in bad), pairs=bad))
        if not nonmono and not bad:
            checks.append(_chk("level_order", "pass", "Levels ordered head-to-foot with regular spacing."))
    # 5. numbering / transitional anatomy
    has_top = "C1" in present or "C2" in present
    has_sac = "Sacrum" in present
    lv = {l["name"]: l for l in measurements["levels"]}
    if pv and not has_top and not has_sac:
        checks.append(_chk("numbering", "review", "Neither C1/C2 nor the sacrum is in view, so level numbers cannot be anchored and may be off by one."))
    elif pv and not has_sac and any(n.startswith("L") for n in pv):
        checks.append(_chk("numbering", "warn", "Lumbar levels present but no sacrum: lumbar numbering is counted from above only."))
    elif pv and not has_top and any(n.startswith("C") for n in pv):
        checks.append(_chk("numbering", "warn", "C1/C2 not in view: cervical numbering is counted from below only."))
    else:
        checks.append(_chk("numbering", "pass", "Numbering anchored at %s." % (" and ".join(x for x, ok in (("C1/C2", has_top), ("sacrum", has_sac)) if ok))))
    trans = []
    if "L5" in lv and "L4" in lv and has_sac:
        if disc_layer and "D_L5-S1" not in measurements["discs"]:
            trans.append("no L5-S1 disc detected (possible sacralised L5 or thin disc)")
        h5, h4 = lv["L5"]["height_mm"], lv["L4"]["height_mm"]
        if h4 > 0 and h5 < 0.7 * h4:
            trans.append("L5 is %.0f%% the height of L4 (possible transitional L5)" % (100 * h5 / h4))
    if "L5" in lv and not has_sac and "L4" in lv:
        trans.append("sacrum not segmented below L5")
    if "T12" in lv and "L1" in lv and "T11" in lv:
        if lv["T12"]["volume_mm3"] > 1.25 * lv["L1"]["volume_mm3"]:
            trans.append("T12 larger than L1 (check thoracolumbar numbering)")
    if "C1" in lv and "C2" in lv and lv["C1"]["volume_mm3"] > lv["C2"]["volume_mm3"] * 1.3:
        trans.append("C1 larger than C2 (check upper cervical labels)")
    if trans:
        checks.append(_chk("transitional_anatomy", "warn", "Possible transitional anatomy / numbering ambiguity: %s. Ribs are not segmented on MRI, so T12/L1 relies on the model." % "; ".join(trans), findings=trans))
    else:
        checks.append(_chk("transitional_anatomy", "info", "No transitional pattern detected. Note: ribs are not segmented on MRI, so the T12/L1 boundary relies on the model."))
    # 6. per-level voxel count / noise
    small, noisy = [], []
    for i, n in enumerate(pv):
        neigh = [lv[x]["volume_mm3"] for x in pv[max(0, i - 2):i + 3] if x != n and x in lv and x not in ("C1", "C2")]
        if n not in ("C1",) and neigh and lv[n]["volume_mm3"] < 0.45 * float(np.median(neigh)):
            small.append(n)
        if lv[n]["voxels"] < 150:
            small.append(n)
        if lv[n].get("discarded_fraction", 0) > 0.10:
            noisy.append("%s (%.0f%% in stray fragments)" % (n, 100 * lv[n]["discarded_fraction"]))
    small = sorted(set(small), key=VERT_ORDER.index)
    if small:
        checks.append(_chk("level_volume", "warn", "Low voxel count / small volume for %s (partial view or under-segmentation)." % ", ".join(small), levels=small))
    if noisy:
        checks.append(_chk("segmentation_noise", "warn", "Fragmented segmentation: %s." % ", ".join(noisy), levels=noisy))
    if not small and not noisy and pv:
        checks.append(_chk("level_volume", "pass", "Per-level voxel counts look consistent."))
    # 7. orientation sources
    fallback = [l["name"] for l in measurements["levels"] if l["up_axis_source"].startswith(("centroid", "default"))]
    if fallback:
        checks.append(_chk("axis_source", "info", "Tilt for %d level(s) estimated from the centre-line instead of disc planes: %s." % (len(fallback), ", ".join(fallback)), levels=fallback))
    flat_bad = [k for k, d in measurements["discs"].items() if d["flatness"] >= 0.6]
    if flat_bad:
        checks.append(_chk("disc_shape", "info", "Disc masks not flat enough to define a plane: %s." % ", ".join(flat_bad), discs=flat_bad))
    for w in reader_warnings or []:
        checks.append(_chk("reader", "warn", w))
    for n in seg_notes or []:
        if n.get("status") == "unsupported":
            checks.append(_chk("layer_" + str(n.get("layer")), "info", "Layer '%s' not produced: %s." % (n.get("layer"), n.get("reason"))))
    worst = max((SEVERITY[c["status"]] for c in checks), default=0)
    status = {0: "pass", 1: "warn", 2: "review"}[worst]
    counts = {s: sum(1 for c in checks if c["status"] == s) for s in ("pass", "info", "warn", "review")}
    return {"status": status, "counts": counts, "checks": checks}
