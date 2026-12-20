# mri-spine-pipeline (`mri2spine`)

**Drop in a spine MRI, get an interactive 3D spine.** A deterministic pipeline that turns a DICOM folder, DICOM `.zip` or NIfTI into per-vertebra 3D meshes, discs, spinal cord and soft-tissue layers, measures the curves, compares them with a textbook spine and writes a single offline viewer file.

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green) ![Built with Grok Bot](https://img.shields.io/badge/built%20with-Grok%20Bot-black)

![Side-by-side view: spine vs textbook reference, L4 selected in the inspector](docs/viewer-side-by-side.png)

*Side by side: extracted spine (left) vs a continuous textbook reference built from the same vertebrae (right), with L4 selected in the inspector, discs and spinal cord visible, and the QC banner on top.*

![Overlay view at a 3/4 angle with the layers panel](docs/viewer-overlay.png)

*Overlay at a 3/4 angle: the spine with the textbook reference (orange) laid over it, plus discs, cord and erector spinae layers.*

> All screenshots are generated from a **synthetic** spine (`scripts/generate_synthetic_demo.py`). No patient data is used or shipped in this repository.

## What you get

- `viewer.html`: one offline file (WebGL, no CDN, no network) with the spine, extra layers, a textbook reference spine, a level inspector, curve table and QC banner
- `spine_data.json`: meshes (0.1 mm quantised, base64), per-level measurements, curve angles, textbook transforms and QC
- `report.json`: series inventory and why a series was picked, segmentation provenance and label hashes, analysis, QC and output SHA-256s
- `volume.nii.gz`: the canonical RAS volume that was segmented; `seg/` holds the label maps
- `run_log.json`: timings only (the one non-deterministic file)

## Install

```bash
git clone https://github.com/exurocommits/mri-spine-pipeline.git
cd mri-spine-pipeline
pip install -e .              # core: numpy, scipy, scikit-image, nibabel, pydicom
pip install -e ".[seg]"       # + TotalSegmentator and torch (needed to segment new scans)
pip install -e ".[test,render,decimate]"   # optional: pytest, Playwright screenshots, mesh decimation
```

TotalSegmentator downloads its model weights on first use.

## Quick start (synthetic demo, no scan needed)

```bash
python scripts/generate_synthetic_demo.py --out demo_out
open demo_out/viewer.html      # or xdg-open / start
```

This builds a parametric C1–sacrum spine (vertebral bodies, arches, processes, 23 discs, spinal cord, erector spinae) as TotalSegmentator-style label maps, then runs the real meshing, analysis, QC and viewer stages on it with `--seg-dir`. It needs the class maps from the `[seg]` extra installed.

## Usage

### CLI

```bash
mri2spine extract <dicom_dir|study.zip|volume.nii.gz> --out out/       # full run (all layers)
mri2spine extract <input> --list-series                                # rank the series and stop
mri2spine extract <input> --out out/ --layers bones,discs,cord         # choose layers (bones always included)
mri2spine extract <input> --out out/ --series-uid 1.3.12...            # force a series
mri2spine extract <input> --out out2/ --seg-dir out/seg                # reuse a segmentation (re-mesh in seconds)
mri2spine extract <input> --out out/ --device gpu --threads 4 --fast
python scripts/render_preview.py out/viewer.html out/preview.png --view overlay --cam q34
```

You can pass several DICOM inputs at once (for example separate neck, thoracic and lumbar exports). Every series is scored and the best one is used.

### Local drag-and-drop web UI

```bash
mri2spine serve --host 127.0.0.1 --port 8765
```

![Local drag-and-drop web UI](docs/web-ui.png)

Drop a DICOM `.zip` or `.nii/.nii.gz`, pick layers, and the viewer opens when the job finishes. Everything runs on your machine; nothing is uploaded anywhere.

## How it works

1. **ingest.py** walks files in sorted order and splits each SeriesInstanceUID into geometric stacks by orientation and matrix size. Slices are sorted by position along the normal, then InstanceNumber, then filename. Each stack is scored on head-to-foot coverage (40), through-plane resolution (20), lateral coverage (10), slice count (10), AP coverage (5), 3D acquisition (5), contrast (T2 > T1/Dixon-W > PD > STIR; fat-only penalised), a spine-keyword bonus, and penalties for non-spine body parts (-25), non-uniform spacing (-10) and duplicate positions (-5). Stacks with fewer than 8 positions, multi-frame or non-MR/CT data are rejected with a reason. Ties break on series number, then key. The chosen stack is rebuilt into canonical RAS float32.
2. **segment.py** runs each TotalSegmentator task in its own subprocess with fixed seeds and deterministic settings (see below).
3. **meshes.py**: crop → largest component (vertebrae, cord) or components ≥10% (other layers) → fixed Gaussian σ → marching cubes (Lewiner) → quadric decimation to a fixed triangle budget → Taubin smoothing (fixed schedule) → RAS mm, int16 at 0.1 mm. Discs are split from the single disc label into levels by position between vertebra centroids.
4. **analysis.py** measures each level (centroid, volume, height/width/depth along the vertebra's own axes, sagittal and coronal tilt, with axes from the adjacent disc normals), regional Cobb-style angles (C2–C7, T4–T12, L1–S1) and a coronal summary. The **textbook spine** is one continuous kinematic chain built from the spine's own vertebrae, tipped to normative segment angles (supine C 18°, T 30°, L 42°; standing C 30°, T 35°, L 50°) and aligned by best fit, per region, or anchored to the lowest level.
5. **qc.py** returns `pass | warn | review`.
6. **viewer.py** writes the offline viewer: side-by-side (scissor-clipped), overlay and single views, alignment and norm toggles, camera presets, drag/pan/zoom/pinch, layer toggles with opacity, hover/click inspector, QC banner and curves table.

## QC checks

- voxel size and anisotropy
- coverage and gaps in the level sequence
- head-to-foot ordering and spacing outliers (label swaps, missed or merged levels)
- numbering anchor (C1/C2 and sacrum present)
- transitional-anatomy hints: missing L5–S1 disc, short L5, T12 larger than L1, C1 larger than C2
- low-volume and fragmented levels
- fallback axis sources and layers that could not be produced

## Layers → TotalSegmentator MRI tasks

| layer | task / classes |
|---|---|
| bones | `vertebrae_mr` (C1–L5 + sacrum, per level); `total_mr` hip, scapula, clavicle, humerus, femur ("Pelvis & other bones", off by default) |
| discs | `total_mr` `intervertebral_discs`, split per level |
| cord | `total_mr` `spinal_cord` |
| muscles | `total_mr` autochthon (erector spinae), iliopsoas, gluteus max/med/min, L/R |
| organs | `total_mr` remaining classes (brain, heart, lungs, liver, kidneys, aorta, IVC...) |

Not wired: `tissue_types_mr`, `thigh_shoulder_muscles_mr` (trapezius, deltoid, rotator cuff) and `appendicular_bones_mr`, which need a TotalSegmentator licence, and `body_mr`. Any layer the installed version can't produce is listed in `report.json` and in QC.

## Determinism

The same input, library versions, device and `--threads` give **byte-identical** `spine_data.json`, `report.json`, `viewer.html` and segmentation masks:

- series selection is rule-based with fixed tie-breaks; files are walked in sorted order
- segmentation runs with `PYTHONHASHSEED=0`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, seed 0 for `random`/NumPy/torch, `torch.use_deterministic_algorithms(True, warn_only=True)`, cuDNN deterministic with benchmark off, fixed OMP/MKL/OpenBLAS threads and `nnUNet_def_n_proc`, and 1 interop thread
- post-processing uses fixed parameters; outputs have no timestamps, random IDs or absolute paths, sorted keys and rounded floats

Changing the thread count, device (CPU vs GPU) or library versions can change floating-point results.

## Limitations

- Angles come from automatic segmentation of whichever series is chosen. A coarse composite scout gives about ±3–5°; hand-measured endplate angles on high-resolution sagittal T2 are more accurate.
- End levels (C2, L5) and C1 have only one neighbouring disc, so their axes are less certain.
- Ribs aren't segmented on MRI, so T12/L1 numbering relies on the model; transitional checks are heuristics.
- Thick-slice 2D sagittal series (4–5 mm) make poor 3D meshes; the scorer prefers near-isotropic 3D volumes.
- Multi-frame (enhanced) DICOM isn't read by the built-in reader; convert it to NIfTI first.
- This is a visualisation and research tool, not a medical device, and is not for diagnosis.

## Development

```bash
pip install -e ".[test]"
pytest                                   # unit tests use synthetic spines and DICOMs only
python scripts/generate_synthetic_demo.py --out demo_out
python scripts/capture_docs.py demo_out/viewer.html --docs docs   # regenerate README screenshots
```

## Credits

Built with **[Grok Bot](https://grok.com)**. Segmentation by [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) (MRI tasks) on [nnU-Net](https://github.com/MIC-DKFZ/nnUNet).

## License

[MIT](LICENSE) © 2026 exurocommits
