"""Command-line interface: mri2spine extract | serve | list-series."""
from __future__ import annotations

import argparse
import json
import sys


def _extract(a) -> int:
    if a.list_series:
        from .ingest import list_series
        rows = list_series(a.input)
        if a.json:
            print(json.dumps(rows, indent=1, sort_keys=True))
            return 0
        print("%-4s %-7s %-34s %-9s %-7s %-6s %-20s %-22s %s" % ("rank", "score", "description", "orient", "contr", "slices", "voxel mm", "extent LR/AP/SI mm", "key / rejected"))
        for r in rows:
            print("%-4d %-7.1f %-34s %-9s %-7s %-6d %-20s %-22s %s" % (
                r["rank"], r["score"], r["description"][:34], r["orientation"], r["contrast"], r["n_positions"],
                "x".join("%.2f" % v for v in r["voxel_mm"]), "/".join("%.0f" % v for v in r["extent_lr_ap_si_mm"]),
                r["rejected"] or r["key"]))
        return 0
    if not a.out:
        print("--out is required", file=sys.stderr)
        return 2
    from .pipeline import run_extract
    res = run_extract(a.input, a.out, layers=a.layers, fast=a.fast, device=a.device, series_uid=a.series_uid,
                      seg_dir=a.seg_dir, threads=a.threads)
    q = res["qc"]
    print("QC %s: %s" % (q["status"].upper(), ", ".join("%d %s" % (v, k) for k, v in q["counts"].items() if v)))
    for c in q["checks"]:
        if c["status"] in ("warn", "review"):
            print("  [%s] %s" % (c["status"], c["message"]))
    return 0


def _serve(a) -> int:
    from .server import serve
    serve(a.host, a.port, a.work_dir, threads=a.threads)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mri2spine", description="Deterministic MRI -> 3D spine extraction")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="run the pipeline on a DICOM folder, .zip or NIfTI")
    e.add_argument("input", nargs="+", help="DICOM directory, .zip of DICOMs, or .nii/.nii.gz (several DICOM inputs allowed)")
    e.add_argument("--out", help="output directory")
    e.add_argument("--layers", default="all", help="comma list of bones,discs,cord,muscles,organs or 'all' (bones always included)")
    e.add_argument("--fast", action="store_true", help="pass --fast to TotalSegmentator (lower resolution models where available)")
    e.add_argument("--device", default="auto", help="auto | cpu | gpu | gpu:N | mps")
    e.add_argument("--threads", type=int, default=4, help="fixed CPU thread count (keep constant for byte-identical results)")
    e.add_argument("--series-uid", help="force a SeriesInstanceUID (or stack key from --list-series)")
    e.add_argument("--seg-dir", help="reuse an existing segmentation directory instead of running TotalSegmentator")
    e.add_argument("--list-series", action="store_true", help="only list and rank the series found, then exit")
    e.add_argument("--json", action="store_true", help="with --list-series: print JSON")
    e.set_defaults(func=_extract)
    s = sub.add_parser("serve", help="local drag-and-drop web UI")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--work-dir", default="mri2spine_jobs")
    s.add_argument("--threads", type=int, default=4)
    s.set_defaults(func=_serve)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
