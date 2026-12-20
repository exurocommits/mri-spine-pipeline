"""Synthetic spines and DICOM series for tests (no real patient data needed)."""
import math
import os

import numpy as np

from mri_spine_pipeline.meshes import LEVEL_ORDER


def _ellipsoid_points(center, up, rx, ry, rz, step=1.5):
    up = np.asarray(up, float) / np.linalg.norm(up)
    lat = np.array([1.0, 0, 0])
    ap = np.cross(up, lat)
    g = np.arange(-max(rx, ry, rz), max(rx, ry, rz) + 1e-9, step)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    keep = (X / rx) ** 2 + (Y / ry) ** 2 + (Z / rz) ** 2 <= 1.0
    loc = np.stack([X[keep], Y[keep], Z[keep]], 1)
    return center + loc[:, :1] * lat + loc[:, 1:2] * ap + loc[:, 2:3] * up


def synth_spine(levels=None, profile=None, lateral=None, step=1.5):
    """Return (vert_pts, disc_pts, thetas). profile: level -> sagittal tilt (deg)."""
    levels = levels or LEVEL_ORDER
    lateral = lateral or {}
    if profile is None:
        profile = {}
        for i, n in enumerate(LEVEL_ORDER):
            profile[n] = 25.0 * math.sin(i / 24.0 * 2.2 * math.pi)  # wavy S-curve
    order = [n for n in reversed(LEVEL_ORDER)]  # bottom -> top
    cent, ups = {}, {}
    pos = np.array([0.0, 0.0, 0.0])
    prev = None
    for n in order:
        th = math.radians(profile[n])
        up = np.array([0.0, math.sin(th), math.cos(th)])
        if prev is not None:
            pos = pos + 13.0 * ups[prev] + 13.0 * up
        cent[n] = pos.copy() + np.array([lateral.get(n, 0.0), 0, 0])
        ups[n] = up
        prev = n
    vert, disc = {}, {}
    for n in levels:
        rz = 9.0 if n != "Sacrum" else 14.0
        vert[n] = _ellipsoid_points(cent[n], ups[n], 18.0, 14.0, rz, step)
    for i, n in enumerate(LEVEL_ORDER[:-1]):
        lo = LEVEL_ORDER[i + 1]
        if n in levels and lo in levels and n != "C1":
            u = ups[n] + ups[lo]
            u = u / np.linalg.norm(u)
            c = (cent[n] + cent[lo]) / 2
            disc["D_%s-%s" % (n, "S1" if lo == "Sacrum" else lo)] = _ellipsoid_points(c, u, 16.0, 13.0, 2.2, 1.0)
    return vert, disc, profile


def write_dicom_series(folder, uid, n, iop, spacing, pixel_spacing, rows, cols, desc, te=100.0, tr=3000.0,
                       acq="2D", series_number=1, origin=(0.0, 0.0, 0.0), body_part="SPINE", names=None,
                       image_type=("ORIGINAL", "PRIMARY", "M", "NORM")):
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage

    os.makedirs(folder, exist_ok=True)
    rowc = np.array(iop[:3], float)
    colc = np.array(iop[3:], float)
    normal = np.cross(rowc, colc)
    rng = np.random.RandomState(sum(map(ord, uid)) % (2 ** 31))
    for k in range(n):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = MRImageStorage
        meta.MediaStorageSOPInstanceUID = "%s.%d" % (uid, k + 1)
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        fn = os.path.join(folder, names[k] if names else "IM%04d.dcm" % k)
        ds = FileDataset(fn, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = MRImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID = "1.2.3.999"
        ds.SeriesInstanceUID = uid
        ds.FrameOfReferenceUID = "1.2.3.998"
        ds.Modality = "MR"
        ds.SeriesNumber = series_number
        ds.InstanceNumber = k + 1
        ds.SeriesDescription = desc
        ds.BodyPartExamined = body_part
        ds.MRAcquisitionType = acq
        ds.ImageType = list(image_type)
        ds.EchoTime = te
        ds.RepetitionTime = tr
        ds.SliceThickness = spacing
        ds.PixelSpacing = [pixel_spacing, pixel_spacing]
        ds.ImageOrientationPatient = [float(v) for v in iop]
        ds.ImagePositionPatient = [float(v) for v in (np.array(origin) + normal * spacing * k)]
        ds.Rows, ds.Columns = rows, cols
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        arr = (rng.rand(rows, cols) * 1000).astype(np.uint16)
        arr[0, 0] = k  # slice marker for orientation tests
        ds.PixelData = arr.tobytes()
        ds.save_as(fn, enforce_file_format=True)
