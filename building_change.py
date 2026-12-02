"""
building_change.py  -  Before/After building change detection for georeferenced
orthophotos (ECW / GeoTIFF).

Pipeline
  1. ECW -> downsampled GeoTIFF (gdal_translate, same as your old code)
  2. Overlap check using GEOREFERENCING (stops if both files are different areas)
  3. Align `after` onto `before` grid (rasterio reproject)
  4. Sub-pixel co-registration (ECC) + scikit-image Lab histogram matching
  5. Building-likeness score per pixel (edge density x not-vegetation)
  6. Reject road-like elongated components and weak roof-to-ground candidates
  7. Change = colour change AND building-score change, crop/vegetation change removed
  7. Each blob classified: DEMOLISHED (building before, gone now) / NEW (built after)
  8. Outputs: GeoJSON, georeferenced class raster, overlay PNG, before/after montage, report.json
"""
import os
import re
import csv
import json
import argparse
import subprocess
import numpy as np
import cv2
try:
    from skimage.exposure import match_histograms
except ImportError:
    match_histograms = None  # fallback keeps the pipeline usable if scikit-image is unavailable
import rasterio
from rasterio.warp import reproject, Resampling, transform_geom, transform_bounds
from rasterio.features import shapes
from rasterio.transform import from_origin, Affine
try:
    from .polygon_refine import refine_polygon, overlay_graphics_mask
except ImportError:
    from polygon_refine import refine_polygon, overlay_graphics_mask

# ----------------------------------------------------------------------------
# Config (override with environment variables if your QGIS path is different)
# ----------------------------------------------------------------------------
GDAL_TRANSLATE = os.environ.get(
    "GDAL_TRANSLATE", r"C:\Program Files\QGIS 4.2.2\bin\gdal_translate.exe"
)
GDAL_PLUGIN_PATH = os.environ.get(
    "GDAL_DRIVER_PATH", r"C:\Program Files\QGIS 4.2.2\apps\gdal\lib\gdalplugins"
)

DEFAULTS = dict(
    scale_pct=10,          # ECW downsample (10% ~ 0.34 m/pixel for your data)
    min_area_m2=15.0,      # ignore changes smaller than this
    color_thr=12.0,        # Lab colour distance threshold
    bscore_thr=0.22,       # building-score change threshold (0..1)
    veg_thr=0.06,          # ExG vegetation threshold
    min_side_score=0.30,   # building side must have at least this score
    max_shift_m=10.0,      # max allowed co-registration shift
    min_overlap=0.05,      # min valid overlap (fraction of smaller image)
    poly_full_pct=40.0,    # polygon is 'demolished'/'new_building' if >= this % of it changed
    poly_part_pct=10.0,    # 'partly_*' if >= this %
    rgb_bands=(1, 2, 3),   # which file bands are Red, Green, Blue (1-based)
    nir_band=None,         # optional near-infrared band (1-based) -> NDVI for vegetation
    target_res_m=None,     # optional: force a coarser common pixel size (saves memory)
    max_pixels=80_000_000, # safety limit for the analysis grid
    max_change_area_m2=100000.0,  # a single 'change' bigger than this is almost surely a misalignment, not a building
    building_model="auto",       # "edge" (drone / same season), "roof" (different seasons) or "auto"
    seasonal_diff_frac=0.35,     # auto: use the roof model when more than this fraction of the picture changed colour
    roof_thr=0.35,               # roof model: minimum change in roof score
    roof_dem_other_max=0.30,     # roof model: for DEMOLISHED the current date must have less than this roof score and edge density
    roof_dem_min_area_m2=35.0,   # roof model: keep medium roofs; still require strong before/after evidence
    roof_min_contrast=0.20,      # roof model: a rectangle must stand out from the ground around it by at least this (roof score)
    roof_min_texture=0.10,       # roof model: and show at least this much roof texture (brightness spread inside)
    roof_min_edge=0.40,          # roof model: a NEW building must have at least this edge density now
    roof_other_max=0.50,         # roof model: the other date must have less than this roof score AND edge density
    roof_edge_thr=0.10,          # roof model: minimum change in edge density (a new building adds edges and shadows)
    min_align_score=0.30,        # warn if the two images could not be lined up better than this (0..1)
    blue_roofs=True,             # roof model: also detect NEW / REMOVED blue (painted / GI-sheet) roofs by colour
    blue_min_area_m2=40.0,       # blue roofs: smallest footprint kept
    blue_max_area_m2=4000.0,     # blue roofs: larger blue things are more likely water or a tarpaulin field
    blue_min_fill=0.55,          # blue roofs: the blob must fill at least this share of its bounding rectangle
    mask_overlays=None,    # screenshots: ignore the yellow road overlay (None = automatic: on for JPG/PNG, off for TIF/ECW)
    refine_polygons=True,  # snap each rectangle to the real building outline (GrabCut + right angles); falls back to the rectangle
    edge_norm="common",    # roof model: "common" (original) or "per_image" (try it when one date is much sharper/hazier; not validated)
    parts="auto",          # "auto" (choose by image size and number of changes), a number such as 6, or 0 = off
    part_target_m=300.0,   # auto: wanted part width on the ground in metres (a house is then clearly visible)
    part_min_px=400,       # auto: never make a part smaller than about this (it would look blurry)
    part_max_changes=20,   # auto: split further while a part holds more rectangles than this (too crowded to read)
    part_max_parts=24,     # auto: never make more parts than this
    centre=None,           # JPG/PNG screenshots only: 'lat, lon' of the middle of the view
    pixel_size_m=None,     # JPG/PNG screenshots only: metres per pixel (default guess 0.8)
    width_m=None,          # JPG/PNG screenshots only: real width of the view in metres (better than a guess)
)

# Starting-point presets. Anything you pass explicitly overrides them.
SENSOR_PROFILES = {
    "drone": {},                                   # the defaults above (tested)
    "satellite": dict(min_area_m2=30.0, max_shift_m=20.0),
}

CLS_NAME = {1: "demolished", 2: "new_building"}


class NoOverlapError(Exception):
    pass


# ----------------------------------------------------------------------------
# 1. Input handling
# ----------------------------------------------------------------------------
def ecw_to_tif(src, dst, scale_pct=10):
    """ECW -> GeoTIFF (RGB, downsampled) using QGIS gdal_translate."""
    cmd = [GDAL_TRANSLATE, "-outsize", f"{scale_pct}%", f"{scale_pct}%",
           "-of", "GTiff", src, dst]
    # ECW plugin needs NCSEcw.dll from QGIS\bin on PATH
    q_bin = os.path.dirname(GDAL_TRANSLATE)
    q_root = os.path.dirname(q_bin)
    extra = os.pathsep.join([q_bin, os.path.join(q_root, "apps", "gdal", "bin")])
    env = {**os.environ, "GDAL_DRIVER_PATH": GDAL_PLUGIN_PATH,
           "PATH": extra + os.pathsep + os.environ.get("PATH", "")}
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
    except FileNotFoundError:
        raise RuntimeError(f"gdal_translate.exe not found: {GDAL_TRANSLATE}")
    except subprocess.CalledProcessError as e:
        raise RuntimeError("gdal_translate failed: " + (e.stderr or e.stdout or "").strip())
    return dst


def ensure_tif(path, work_dir, scale_pct):
    if path.lower().endswith((".tif", ".tiff")):
        return path
    out = os.path.join(work_dir, os.path.splitext(os.path.basename(path))[0] + f"_{scale_pct}pct.tif")
    return ecw_to_tif(path, out, scale_pct)


# ----------------------------------------------------------------------------
# 2/3. Georeferenced overlap + alignment
# ----------------------------------------------------------------------------
def load_aligned(before_tif, after_tif, rgb_bands=(1, 2, 3), nir_band=None,
                 target_res_m=None, max_pixels=80_000_000):
    """Return (before_bgr, after_bgr, valid_mask, transform, crs, res, info, ndvi_before, ndvi_after).

    Works for 8-bit drone orthophotos and for 16-bit / multi-band satellite images: both are put on
    one common grid, converted to 8-bit RGB, and (optionally) an NDVI layer is made from a NIR band."""
    with rasterio.open(before_tif) as B, rasterio.open(after_tif) as A:
        if B.crs is None or A.crs is None:
            raise ValueError("One of the files has no georeferencing (CRS), so they cannot be compared")
        a_bounds = transform_bounds(A.crs, B.crs, *A.bounds)
        l = max(B.bounds.left, a_bounds[0])
        r = min(B.bounds.right, a_bounds[2])
        b = max(B.bounds.bottom, a_bounds[1])
        t = min(B.bounds.top, a_bounds[3])
        if l >= r or b >= t:
            raise NoOverlapError(
                "Before and After cover different places - their coordinates do not overlap. "
                f"before={tuple(round(v) for v in B.bounds)}, after={tuple(round(v) for v in a_bounds)}"
            )
        b_res = float(B.res[0])
        a_res = float(A.res[0]) if A.crs == B.crs else (a_bounds[2] - a_bounds[0]) / A.width
        # common pixel size = the coarser of the two (or the user's target)
        res = max(b_res, a_res, float(target_res_m or 0))
        w, h = int(round((r - l) / res)), int(round((t - b) / res))
        if w * h > max_pixels:
            raise ValueError(
                f"Overlap area would be {w}x{h} pixels ({w*h/1e6:.0f} million) - too large. "
                "Clip both images to your area of interest in QGIS first, or set a coarser --res.")
        tr = from_origin(l, t, res, res)
        crs = B.crs
        want = list(rgb_bands) + ([nir_band] if nir_band else [])

        def read(ds, ds_res):
            if max(want) > ds.count:
                raise ValueError(f"{os.path.basename(ds.name)} has only {ds.count} band(s) but band {max(want)} "
                                 "was requested (check --bands / --nir-band)")
            is8 = ds.dtypes[0] == "uint8"
            rs = Resampling.average if res / ds_res > 1.5 else Resampling.bilinear
            arr = np.full((len(want), h, w), np.nan, np.float32)
            for k, bi in enumerate(want):
                kw = {} if (is8 or ds.nodata is not None) else {"src_nodata": 0}   # 16-bit: 0 = no data
                reproject(rasterio.band(ds, bi), arr[k], dst_transform=tr, dst_crs=crs,
                          dst_nodata=np.nan, resampling=rs, **kw)
            rgb = arr[:3]
            ndvi = None
            if nir_band:
                red, nir = arr[0], arr[3]
                ndvi = np.nan_to_num((nir - red) / (nir + red + 1e-6)).astype(np.float32)
            if is8:                                           # drone-style 8-bit: white/black = no data
                img = np.nan_to_num(rgb, nan=0).round().clip(0, 255).astype(np.uint8)
                img = img.transpose(1, 2, 0)[..., ::-1].copy()
                ok = ~(np.all(img > 245, axis=2) | np.all(img < 3, axis=2))
            else:                                             # 16-bit satellite: stretch 2-98% per band
                ok = ~np.isnan(rgb).any(axis=0)
                out = np.zeros(rgb.shape, np.uint8)
                for k in range(3):
                    v = rgb[k][ok]
                    if v.size == 0:
                        continue
                    if v.size > 2_000_000:
                        v = v[:: v.size // 2_000_000]
                    lo, hi = np.percentile(v, (2, 98))
                    out[k] = np.clip((np.nan_to_num(rgb[k]) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
                img = out.transpose(1, 2, 0)[..., ::-1].copy()
            return img, ok, ndvi

        bef, vb, ndvi_b = read(B, b_res)
        aft, va, ndvi_a = read(A, a_res)

    valid = vb & va
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    frac = valid.sum() / max(1, min(vb.sum(), va.sum()))
    info = {"overlap_fraction": round(float(frac), 4),
            "overlap_area_m2": round(float(valid.sum() * res * res), 1),
            "before_pixel_size_m": round(b_res, 3), "after_pixel_size_m": round(a_res, 3)}
    return bef, aft, valid, tr, crs, res, info, ndvi_b, ndvi_a, vb, va


# ----------------------------------------------------------------------------
# 4. Co-registration + radiometric normalisation
# ----------------------------------------------------------------------------
def _grad_mag(bgr, f=0.5):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (0, 0), 1.5).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))


def align_score(bef, aft, valid):
    """How well the two images line up: correlation (0..1) of their edge maps over valid pixels."""
    f = 0.5
    m = cv2.resize(valid.astype(np.uint8), None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST).astype(bool)
    if m.sum() < 1000:
        return 0.0
    a, b = _grad_mag(bef, f)[m], _grad_mag(aft, f)[m]
    a = a - a.mean(); b = b - b.mean()
    d = a.std() * b.std()
    return float((a * b).mean() / d) if d > 0 else 0.0


def _ecc_translation(bef, aft, valid, res, max_shift_m):
    """Forward matrix (after -> before) for a pure shift, or None."""
    f = max(0.25, min(1.0, 200.0 / min(bef.shape[:2])))
    g1 = cv2.GaussianBlur(cv2.cvtColor(bef, cv2.COLOR_BGR2GRAY), (0, 0), 2)
    g2 = cv2.GaussianBlur(cv2.cvtColor(aft, cv2.COLOR_BGR2GRAY), (0, 0), 2)
    s1 = cv2.resize(g1, None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.float32)
    s2 = cv2.resize(g2, None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.float32)
    m = cv2.resize(valid.astype(np.uint8), (s1.shape[1], s1.shape[0]), interpolation=cv2.INTER_NEAREST)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
        _, warp = cv2.findTransformECC(s1, s2, warp, cv2.MOTION_TRANSLATION, crit, m, 5)
    except cv2.error:
        return None
    dx, dy = float(warp[0, 2] / f), float(warp[1, 2] / f)
    if max(abs(dx), abs(dy)) * res > max_shift_m:
        return None
    return np.array([[1, 0, -dx], [0, 1, -dy]], np.float32)


def _feature_similarity(bef, aft, vb, va):
    """Find scale + rotation + shift between the images from matching features (SIFT). Returns
    (forward matrix after->before, scale, rotation_deg, inliers) or None."""
    f = min(1.0, 1600.0 / max(bef.shape[:2]))

    def prep(img, v):
        g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)
        m = cv2.resize(v.astype(np.uint8) * 255, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
        return g, m

    gb, mb = prep(bef, vb)
    ga, ma = prep(aft, va)
    try:
        det = cv2.SIFT_create(nfeatures=5000)
        norm = cv2.NORM_L2
    except AttributeError:                                  # very old OpenCV
        det = cv2.ORB_create(5000)
        norm = cv2.NORM_HAMMING
    kb, db = det.detectAndCompute(gb, mb)
    ka, da = det.detectAndCompute(ga, ma)
    if db is None or da is None or len(kb) < 20 or len(ka) < 20:
        return None
    knn = cv2.BFMatcher(norm).knnMatch(da, db, k=2)
    good = [p[0] for p in knn if len(p) == 2 and p[0].distance < 0.78 * p[1].distance]
    if len(good) < 12:
        return None
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0,
                                         maxIters=4000, confidence=0.995)
    if M is None or int(inl.sum()) < 12 or inl.mean() < 0.2:
        return None
    scale = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    if not (0.6 < scale < 1.7) or abs(rot) > 15:
        return None
    M = M.astype(np.float32)
    M[:, 2] /= f                                            # back to full resolution
    return M, scale, rot, int(inl.sum())


def register(bef, aft, vb, va, ndvi_a, res, max_shift_m):
    """Line `aft` up with `bef`. Tries: no change, a small shift (ECC), and a feature-based
    scale/rotation/shift (for screenshots that were not saved from exactly the same view).
    Keeps whichever lines up best. Returns (aft, ndvi_a, valid, info)."""
    H, W = bef.shape[:2]
    ker = np.ones((5, 5), np.uint8)

    def apply(M):
        a2 = cv2.warpAffine(aft, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        va2 = cv2.warpAffine(va.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        v2 = cv2.erode((vb & va2).astype(np.uint8), ker).astype(bool)
        return a2, v2

    ident = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
    cands = {"none": (ident, {})}
    Mt = _ecc_translation(bef, aft, vb & va, res, max_shift_m)
    if Mt is not None:
        cands["translation"] = (Mt, {})
    scores, outs = {}, {}
    for name, (M, ex) in cands.items():
        a2, v2 = apply(M)
        scores[name] = align_score(bef, a2, v2)
        outs[name] = (a2, v2)
    best = max(scores, key=scores.get)

    feat = _feature_similarity(bef, aft, vb, va)
    if feat is not None:
        M, scale, rot, inl = feat
        a2, v2 = apply(M)
        sc = align_score(bef, a2, v2)
        scores["features"] = sc
        outs["features"] = (a2, v2)
        cands["features"] = (M, {"scale": scale, "rotation_deg": rot, "inliers": inl})
        current_score = scores[best]
        feature_extra = cands["features"][1]
        strong_geometry = int(feature_extra.get("inliers", 0)) >= 25
        if sc > current_score + 0.02 or (strong_geometry and sc >= current_score - 0.02):
            best = "features"

    M, extra = cands[best]
    a2, v2 = outs[best]
    nd2 = None
    if ndvi_a is not None:
        nd2 = cv2.warpAffine(ndvi_a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    info = {"method": best, "score": round(float(scores[best]), 3),
            "scores_tried": {k: round(float(v), 3) for k, v in scores.items()},
            "shift_px": (round(float(M[0, 2]), 2), round(float(M[1, 2]), 2)) if best == "features" else
                        (round(float(-M[0, 2]), 2), round(float(-M[1, 2]), 2)),
            "registration_note": "Feature registration is evaluated even when the initial edge score looks acceptable."}
    info.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in extra.items()})
    return a2, nd2, v2, info


def to_lab(bgr):
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def normalise_colour(lab_a, lab_b, valid):
    if valid is None or not np.any(valid):
        return lab_a.copy()

    valid = valid.astype(bool)
    out = lab_a.copy()

    if match_histograms is not None:
        matched = match_histograms(lab_a, lab_b, channel_axis=-1)
        matched = np.asarray(matched, dtype=np.float32)
        for c in range(3):
            channel = out[..., c]
            channel[valid] = 0.30 * lab_a[..., c][valid] + 0.70 * matched[..., c][valid]
            out[..., c] = channel
        return out

    src_q = np.linspace(0.02, 0.98, 49, dtype=np.float32)
    for c in range(3):
        src = lab_a[..., c][valid]
        ref = lab_b[..., c][valid]
        if src.size < 100 or ref.size < 100:
            continue
        src_vals = np.quantile(src, src_q).astype(np.float32)
        ref_vals = np.quantile(ref, src_q).astype(np.float32)
        src_vals = np.maximum.accumulate(
            src_vals + np.arange(src_vals.size, dtype=np.float32) * 1e-5
        )
        mapped = np.interp(
            lab_a[..., c].ravel(), src_vals, ref_vals,
            left=ref_vals[0], right=ref_vals[-1]
        ).reshape(lab_a.shape[:2])
        out[..., c][valid] = 0.70 * mapped[valid] + 0.30 * lab_a[..., c][valid]
    return out


# ----------------------------------------------------------------------------
# 5. Building-likeness
# ----------------------------------------------------------------------------
def exg(bgr):
    f = bgr.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    return (2 * g - r - b) / (r + g + b + 1e-6)


def edge_raw(bgr, res):
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    k = max(5, int(round(5.0 / res)) | 1)
    return cv2.boxFilter(mag, -1, (k, k))


def roof_score(bgr, valid):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat, val = hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    f = bgr.astype(np.float32)
    exg_ = (2 * f[..., 1] - f[..., 2] - f[..., 0]) / (f.sum(axis=2) + 1e-6)

    low_sat = np.clip((0.38 - sat) / 0.22, 0, 1)
    brightness = np.clip((val - 0.20) / 0.32, 0, 1)
    vegetation = np.clip((exg_ - 0.01) / 0.10, 0, 1)
    colour = low_sat * brightness * (1.0 - vegetation)

    # Blue painted / GI-sheet roofs are very common and are strongly coloured, so the "low saturation" rule above
    # gives them a score of about 0 and they were never detected.  A saturated, not-too-dark BLUE (OpenCV hue
    # about 95 - 130) is treated as a roof too.  Water is excluded by brightness (it is darker) and by the
    # structure term below (it has almost no edges).
    hue = hsv[..., 0]
    blue = (np.clip((hue - 88.0) / 8.0, 0, 1) * np.clip((135.0 - hue) / 8.0, 0, 1)
            * np.clip((sat - 0.30) / 0.15, 0, 1) * np.clip((val - 0.30) / 0.15, 0, 1))
    colour = np.maximum(colour, blue * (1.0 - vegetation))

    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.boxFilter(cv2.magnitude(gx, gy), -1, (15, 15))
    edge_scale = float(np.percentile(edge[valid], 95)) if np.any(valid) else 1.0
    edge = np.clip(edge / max(edge_scale, 1e-6), 0, 1)

    structure = 0.20 + 0.80 * edge
    score = cv2.GaussianBlur(colour * structure, (0, 0), 1.0)
    score[~valid] = 0
    return score


def building_score(bgr, valid, res, veg_thr, ndvi=None):
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    k = max(5, int(round(5.0 / res)) | 1)
    E = cv2.boxFilter(mag, -1, (k, k))
    E = np.clip(E / (np.percentile(E[valid], 95) + 1e-6), 0, 1)
    if ndvi is not None:
        veg = np.clip((ndvi - 0.15) / 0.20, 0, 1)
    else:
        veg = np.clip((exg(bgr) - (veg_thr - 0.04)) / 0.10, 0, 1)
    veg = cv2.GaussianBlur(veg, (0, 0), 2)
    return E * (1 - veg), veg


# ----------------------------------------------------------------------------
# Polygon overlay (plots / building footprints)
# ----------------------------------------------------------------------------
def load_polygons(path, target_crs):
    feats = []
    if path.lower().endswith((".geojson", ".json")):
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        crs_name = (doc.get("crs") or {}).get("properties", {}).get("name", "") if isinstance(doc, dict) else ""
        src_crs = "EPSG:" + crs_name.split(":")[-1] if "EPSG" in crs_name.upper() and crs_name.split(":")[-1].isdigit() else "EPSG:4326"
        if doc.get("type") == "FeatureCollection":
            raw = doc["features"]
        elif doc.get("type") == "Feature":
            raw = [doc]
        else:
            raw = [{"type": "Feature", "geometry": doc, "properties": {}}]
        for ft in raw:
            if ft.get("geometry"):
                feats.append((ft["geometry"], ft.get("properties") or {}, src_crs))
    else:
        try:
            import geopandas as gpd
        except ImportError:
            raise RuntimeError("To read shapefile/GPKG polygons run: pip install geopandas  "
                               "(or convert the layer to GeoJSON in QGIS)")
        gdf = gpd.read_file(path)
        if gdf.crs is None:
            raise ValueError("Polygon file has no CRS")
        src = gdf.crs.to_string()
        for _, row in gdf.iterrows():
            props = {k: (None if v is None else (v if isinstance(v, (int, float, str, bool)) else str(v)))
                     for k, v in row.items() if k != "geometry"}
            feats.append((json.loads(json.dumps(row.geometry.__geo_interface__)), props, src))
    polys = []
    for geom, props, src in feats:
        if geom["type"] not in ("Polygon", "MultiPolygon"):
            continue
        polys.append({"geom": transform_geom(src, target_crs, geom), "props": props})
    if not polys:
        raise ValueError("No polygon features found in the polygon file")
    return polys


def polygon_stats(polys, cls_img, valid, tr, full_pct, part_pct, res):
    from rasterio.features import rasterize
    n = len(polys)
    labels = rasterize([(p["geom"], i + 1) for i, p in enumerate(polys)], out_shape=cls_img.shape,
                       transform=tr, fill=0, dtype="int32")
    labels[~valid] = 0
    tot = np.bincount(labels.ravel(), minlength=n + 1)
    dem = np.bincount(labels[cls_img == 1], minlength=n + 1)
    new = np.bincount(labels[cls_img == 2], minlength=n + 1)
    out = []
    for i, p in enumerate(polys):
        t = int(tot[i + 1])
        dp = float(dem[i + 1]) / t * 100 if t else 0.0
        npct = float(new[i + 1]) / t * 100 if t else 0.0
        if t < 10:
            st = "outside_image"
        elif dp >= full_pct:
            st = "demolished"
        elif npct >= full_pct:
            st = "new_building"
        elif dp >= part_pct:
            st = "partly_demolished"
        elif npct >= part_pct:
            st = "partly_new"
        else:
            st = "unchanged"
        out.append({"index": i + 1, "props": p["props"], "geom": p["geom"], "area_m2": round(t * res * res, 1),
                    "demolished_pct": round(dp, 1), "new_pct": round(npct, 1), "status": st})
    return out


STATUS_COL = {"unchanged": (60, 180, 60), "demolished": (0, 0, 255), "partly_demolished": (0, 140, 255),
              "new_building": (255, 120, 0), "partly_new": (255, 200, 80), "outside_image": (160, 160, 160)}


def _poly_label(r):
    pr = r["props"]
    for k in ("name", "plot_id", "id", "ID", "Name"):
        if pr.get(k) not in (None, ""):
            return str(pr[k])[:14]
    return str(r["index"])


def _polygon_overlay(bef, aft, results, tr, path, panel_w=1000):
    inv = ~tr
    s = panel_w / bef.shape[1]
    B = cv2.resize(bef, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    A = cv2.resize(aft, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    def rings(geom):
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polys:
            ring = poly[0]
            yield np.array([[(inv * (c[0], c[1]))[0] * s, (inv * (c[0], c[1]))[1] * s] for c in ring], np.int32)

    for r in results:
        col = STATUS_COL[r["status"]]
        for pts in rings(r["geom"]):
            cv2.polylines(B, [pts], True, (0, 255, 255), 2)
            cv2.polylines(A, [pts], True, col, 3)
        c = pts.mean(axis=0).astype(int)
        lab = _poly_label(r)
        cv2.putText(A, lab, (int(c[0]) - 14, int(c[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(A, lab, (int(c[0]) - 14, int(c[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(B, lab, (int(c[0]) - 14, int(c[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(B, lab, (int(c[0]) - 14, int(c[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    for im, title in ((B, "BEFORE  (polygon layer)"), (A, "AFTER  (coloured by status)")):
        cv2.rectangle(im, (0, 0), (im.shape[1], 34), (30, 30, 30), -1)
        cv2.putText(im, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    counts = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    bar = np.full((70, B.shape[1] + A.shape[1], 3), 245, np.uint8)
    x = 15
    for st, col in STATUS_COL.items():
        if st not in counts:
            continue
        text = f"{st.replace('_', ' ')}: {counts[st]}"
        cv2.rectangle(bar, (x, 22), (x + 22, 44), col, -1)
        cv2.putText(bar, text, (x + 30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 1)
        x += 60 + int(cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)[0][0])
    cv2.imwrite(path, np.vstack([bar, np.hstack([B, A])]))
    return path


def _write_polygon_outputs(results, out_dir):
    keys = []
    for r in results:
        for k in r["props"]:
            if k not in keys:
                keys.append(k)
    csv_path = os.path.join(out_dir, "polygon_report.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index"] + keys + ["area_m2_in_image", "demolished_pct", "new_pct", "status"])
        for r in results:
            w.writerow([r["index"]] + [r["props"].get(k, "") for k in keys] +
                       [r["area_m2"], r["demolished_pct"], r["new_pct"], r["status"]])
    feats = [{"type": "Feature", "geometry": transform_geom(CRS_HOLDER["crs"], "EPSG:4326", r["geom"]),
              "properties": {**r["props"], "area_m2_in_image": r["area_m2"], "demolished_pct": r["demolished_pct"],
                             "new_pct": r["new_pct"], "status": r["status"]}} for r in results]
    gj_path = os.path.join(out_dir, "polygons_result.geojson")
    with open(gj_path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)
    return csv_path, gj_path


CRS_HOLDER = {}


# ----------------------------------------------------------------------------
# Main routine
# ----------------------------------------------------------------------------
def is_plain_image(path):
    return str(path).lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))


_GEMINI_NON_BUILDING = {"road", "vegetation", "bare_ground", "shadow", "water", "other"}


def _gemini_use_thinking_off(model_name):
    m = (model_name or "").lower()
    return "2.5" in m and "flash" in m


def _gemini_config(types, model_name, max_tokens=1024):
    kw = dict(response_mime_type="application/json", temperature=0.0, max_output_tokens=max_tokens)
    if _gemini_use_thinking_off(model_name):
        try:
            kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        except Exception:
            pass
    return types.GenerateContentConfig(**kw)


def _parse_json_loose(text):
    t = (text or "").strip()
    if not t:
        raise ValueError("empty answer from Gemini")
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S).strip()
    try:
        return json.loads(t)
    except ValueError:
        m = re.search(r"\{.*\}", t, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def _gemini_is_fatal(exc):
    if isinstance(exc, ImportError):
        return True
    msg = (type(exc).__name__ + " " + str(exc)).lower()
    return bool(re.search(r"\b(401|403)\b", msg)) or any(
        k in msg for k in ("api key not valid", "api_key_invalid", "permission_denied", "unauthenticated",
                           "api key was reported", "no api key", "default credentials"))


# def _gemini_generate(api, model_name, contents, config, tries=3):
#     import time
#     last = None
#     for k in range(tries):
#         try:
#             return api.models.generate_content(model=model_name, contents=contents, config=config)
#         except Exception as exc:
#             last = exc
#             msg = (type(exc).__name__ + " " + str(exc)).lower()
#             transient = any(t in msg for t in ("429", "500", "503", "unavailable", "overloaded",
#                                                "resource_exhausted", "timeout", "deadline"))
#             if _gemini_is_fatal(exc) or not transient or k == tries - 1:
#                 raise
#             time.sleep(float(os.environ.get("GEMINI_RETRY_BASE", "1.5")) * (2 ** k))
#     raise last

def _gemini_generate(api, model_name, contents, config, tries=3):
    import time

    last = None

    for k in range(tries):
        try:
            return api.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            last = exc
            msg = (type(exc).__name__ + " " + str(exc)).lower()

            # Quota exhaustion: retries won't restore the available quota.
            quota_exhausted = any(
                token in msg
                for token in (
                    "resource_exhausted",
                    "quota exceeded",
                    "quota limit",
                    "daily limit",
                    "rate limit reached",
                )
            )

            if quota_exhausted:
                raise

            transient = any(
                token in msg
                for token in (
                    "429",
                    "500",
                    "503",
                    "unavailable",
                    "overloaded",
                    "timeout",
                    "deadline",
                )
            )

            if _gemini_is_fatal(exc) or not transient or k == tries - 1:
                raise

            time.sleep(
                float(os.environ.get("GEMINI_RETRY_BASE", "1.5"))
                * (2 ** k)
            )

    raise last


def _as_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return {"true": True, "false": False}.get(v.strip().lower())
    return None


def gemini_selfcheck(model_name=None):
    out = {"ok": False, "model": None, "steps": []}

    def step(name, ok, msg=""):
        out["steps"].append({"step": name, "ok": bool(ok), "message": msg})
        return bool(ok)

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        step("google-genai package installed", False, f"Run: pip install google-genai   ({exc})")
        return out
    step("google-genai package installed", True)
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not step("API key visible to this process", key,
                "" if key else 'Set it in the SAME terminal that starts the app, e.g. PowerShell:  $env:GEMINI_API_KEY = "your key"'):
        return out
    model_name = model_name or os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
    out["model"] = model_name
    try:
        api = genai.Client()
        r = _gemini_generate(api, model_name, ['Return ONLY this JSON: {"reply": "OK"}'],
                             _gemini_config(types, model_name, 128), tries=1)
        step(f"text call to {model_name}", True, (r.text or "").strip()[:80])
    except Exception as exc:
        step(f"text call to {model_name}", False, f"{type(exc).__name__}: {str(exc)[:300]}")
        return out
    try:
        img = np.full((160, 320, 3), 90, np.uint8)
        cv2.rectangle(img, (30, 40), (150, 120), (205, 205, 215), -1)
        ok, enc = cv2.imencode(".jpg", img)
        r = _gemini_generate(
            api, model_name,
            ['Return ONLY JSON {"has_bright_rectangle": true or false}: is there a bright rectangle in this picture?',
             types.Part.from_bytes(data=enc.tobytes(), mime_type="image/jpeg")],
            _gemini_config(types, model_name, 128), tries=1)
        data = _parse_json_loose(r.text)
        step("image + JSON call", "has_bright_rectangle" in data, str(data)[:100])
    except Exception as exc:
        step("image + JSON call", False, f"{type(exc).__name__}: {str(exc)[:300]}")
    out["ok"] = all(s_["ok"] for s_ in out["steps"])
    return out


def _gemini_verify_candidate(before_bgr, after_bgr, polygon, expected_class, model_name=None):
    from google import genai
    from google.genai import types

    model_name = model_name or os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
    api = genai.Client()
    h, w = before_bgr.shape[:2]
    pts = np.round(np.asarray(polygon, dtype=np.float32)).astype(np.int32)
    x, y, bw, bh = cv2.boundingRect(pts)
    pad = max(16, min(96, int(round(max(bw, bh) * 0.30))))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
    b_crop = before_bgr[y0:y1, x0:x1].copy()
    a_crop = after_bgr[y0:y1, x0:x1].copy()
    if b_crop.size == 0 or a_crop.size == 0:
        raise ValueError("empty candidate crop")

    local_pts = pts - np.array([x0, y0], dtype=np.int32)
    cv2.polylines(b_crop, [local_pts], True, (255, 255, 0), 2, cv2.LINE_AA)
    cv2.polylines(a_crop, [local_pts], True, (255, 255, 0), 2, cv2.LINE_AA)
    scale = min(1.0, 768.0 / max(b_crop.shape[0], b_crop.shape[1], 1))
    if scale < 1.0:
        size = (max(1, int(round(b_crop.shape[1] * scale))), max(1, int(round(b_crop.shape[0] * scale))))
        b_crop = cv2.resize(b_crop, size, interpolation=cv2.INTER_AREA)
        a_crop = cv2.resize(a_crop, size, interpolation=cv2.INTER_AREA)
    cv2.putText(b_crop, "PREVIOUS", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(a_crop, "CURRENT", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", np.hstack([b_crop, a_crop]), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise ValueError("could not encode candidate crop")

    prompt = (
        "You review ONE candidate building change between two dates of aerial/satellite imagery. "
        "The picture shows PREVIOUS (left) and CURRENT (right) of the same place; the candidate is outlined in cyan "
        "in both panels. The two dates often differ in sharpness, haze, colour, season and viewing angle: ignore "
        "those differences and judge only whether a BUILDING (a compact man-made structure with a roof, roof edges "
        "or walls) is present inside the cyan outline in each panel. Roads, lanes, footpaths, gaps between houses, "
        "grass, trees, bare soil, water, shadows, vehicles, map labels and map road overlays are NOT buildings. "
        "The detector expects: " + expected_class + ". "
        "Answer ONLY with JSON having these keys: "
        "previous_has_building (true or false), current_has_building (true or false), "
        "category (one of building_roof, road, vegetation, bare_ground, shadow, water, other, uncertain; "
        "describe what is inside the outline on the date where something is visible), "
        "confidence (0 to 1), reason (at most 20 words). "
        "If you cannot tell, use category uncertain and a confidence below 0.5."
    )
    response = _gemini_generate(
        api, model_name,
        [prompt, types.Part.from_bytes(data=encoded.tobytes(), mime_type="image/jpeg")],
        _gemini_config(types, model_name, 1024))
    data = _parse_json_loose(response.text)
    category = str(data.get("category", "uncertain")).strip().lower()
    try:
        confidence = float(np.clip(float(data.get("confidence", 0.0)), 0.0, 1.0))
    except (TypeError, ValueError):
        confidence = 0.0
    prev_b, cur_b = _as_bool(data.get("previous_has_building")), _as_bool(data.get("current_has_building"))
    is_new = "new" in expected_class
    why = ""
    if confidence >= 0.70:
        if is_new:
            if cur_b is False or category in _GEMINI_NON_BUILDING:
                why = "no building on the current date"
            elif prev_b is True:
                why = "building already existed on the previous date"
        else:
            if prev_b is False or category in _GEMINI_NON_BUILDING:
                why = "no building on the previous date"
            elif cur_b is True:
                why = "building still standing on the current date"
    return ("reject" if why else "keep"), {
        "previous_has_building": prev_b, "current_has_building": cur_b,
        "category": category, "confidence": round(confidence, 2),
        "reason": str(data.get("reason", ""))[:240], "reject_because": why or None,
    }


def _blue_mask(bgr):
    """Saturated, not-too-dark blue (OpenCV hue 95 - 130): painted / GI-sheet roofs.  Water is darker and greener."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, sat, val = hsv[..., 0], hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    m = ((h >= 95) & (h <= 130) & (sat >= 0.45) & (val >= 0.30) & (val <= 0.92)).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))


def blue_roof_candidates(bef, aft, valid, res, p, taken, alignment_factor):
    """Blue roofs that appear (new building) or disappear (demolished) between the two dates.

    The ordinary roof model asks for lots of edges inside a roof, which a big flat blue shed does not have, so it
    was missed.  Here the evidence is simply: strongly blue now and not blue before (or the opposite) in a compact,
    rectangle-like blob of a sensible size.  `taken` = mask of areas already covered by other candidates.
    """
    out = []
    mb, ma = _blue_mask(bef).astype(bool), _blue_mask(aft).astype(bool)
    gap = max(3, int(round(3.0 / res)) | 1)                      # tolerate ~3 m of mis-registration
    near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap))
    close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(2.0 / res)) | 1),) * 2)
    for cls, now, then in ((2, ma, mb), (1, mb, ma)):
        diff = now & ~cv2.dilate(then.astype(np.uint8), near).astype(bool) & valid
        diff = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_CLOSE, close)
        diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, near)
        n, lbl, st, _ = cv2.connectedComponentsWithStats(diff, connectivity=8)
        for i in range(1, n):
            area_m2 = float(st[i, cv2.CC_STAT_AREA]) * res * res
            if not p["blue_min_area_m2"] <= area_m2 <= p["blue_max_area_m2"]:
                continue
            m = lbl == i
            ys, xs = np.where(m)
            (_, _), (rw, rh), _ = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.int32))
            if rw * rh <= 0 or st[i, cv2.CC_STAT_AREA] / (rw * rh) < p["blue_min_fill"]:
                continue
            if max(rw, rh) / max(min(rw, rh), 1e-6) > 4.0:        # long thin strips are not roofs
                continue
            if float((m & taken).sum()) > 0.3 * float(m.sum()):    # already found by the normal detector
                continue
            for box in regularize(m, res, p["min_area_m2"]):
                out.append(dict(c=cls, box=np.asarray(box, np.float32), confidence=float(0.62 * alignment_factor),
                                mb=0.0 if cls == 2 else 0.7, ma=0.7 if cls == 2 else 0.0, direction_consistency=1.0))
    return out


def detect_building_changes(before_path, after_path, out_dir, polygons=None, sensor=None, **kw):
    plain = is_plain_image(before_path) or is_plain_image(after_path)
    if sensor is None:
        sensor = "satellite" if plain else "drone"
    if sensor not in SENSOR_PROFILES:
        raise ValueError(f"sensor must be one of {list(SENSOR_PROFILES)}")
    p = {**DEFAULTS, **SENSOR_PROFILES[sensor], **kw}
    os.makedirs(out_dir, exist_ok=True)
    work = os.path.join(out_dir, "_work")
    os.makedirs(work, exist_ok=True)

    notes = []
    if plain:
        if not (is_plain_image(before_path) and is_plain_image(after_path)):
            raise ValueError("Give two JPG/PNG screenshots, or two georeferenced files (TIF/ECW), not a mix.")
        import shutil
        try:
            from .georef_helper import quick_georeference, parse_latlon
        except ImportError:
            from georef_helper import quick_georeference, parse_latlon
        b_in = os.path.join(work, "before_in" + os.path.splitext(before_path)[1].lower())
        a_in = os.path.join(work, "after_in" + os.path.splitext(after_path)[1].lower())
        shutil.copyfile(before_path, b_in)
        shutil.copyfile(after_path, a_in)
        centre = parse_latlon(p["centre"]) if p.get("centre") else None
        g = quick_georeference([b_in, a_in], work, centre=centre, pixel_size=p.get("pixel_size_m") or 0.8,
                               width_m=p.get("width_m"))
        before_tif, after_tif = g["files"]
        if p.get("width_m"):
            notes.append(f"Screenshots: pixel size {g['pixel_size_m']} m, from the view width you gave.")
        else:
            notes.append(f"Screenshots: the pixel size was guessed as {g['pixel_size_m']} m, so areas in m2 are only "
                         "approximate. Give the real metres-per-pixel (from the scale bar) for better results.")
        if not g["placed"]:
            notes.append("No location was given, so the result is not placed on the real map. Detection is not affected. "
                         "Give 'latitude, longitude' of the middle of the view to place it.")
    else:
        before_tif = ensure_tif(before_path, work, p["scale_pct"])
        after_tif = ensure_tif(after_path, work, p["scale_pct"])

    bef, aft, valid, tr, crs, res, info, ndvi_b, ndvi_a, vb_raw, va_raw = load_aligned(
        before_tif, after_tif, rgb_bands=tuple(p["rgb_bands"]), nir_band=p["nir_band"],
        target_res_m=p["target_res_m"], max_pixels=p["max_pixels"])
    warnings = []

    def warn(msg):
        warnings.append(msg)
        print("WARNING:", msg)

    gemini_key_present = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    gemini_enabled = os.environ.get("GEMINI_VERIFY_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"}
    try:
        gemini_max_candidates = max(0, int(os.environ.get("GEMINI_VERIFY_MAX_CANDIDATES", "120")))
    except ValueError:
        gemini_max_candidates = 25
    gemini_stats = {"enabled": bool(gemini_enabled and gemini_key_present), "model": os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"),
                    "max_candidates": gemini_max_candidates, "attempted": 0, "checked": 0, "rejected": 0,
                    "kept": 0, "fallback_errors": 0, "consecutive_errors": 0, "skipped_limit": 0, "status": "disabled",
                    "last_error": None, "decisions": []}
    poly_stats = {"enabled": bool(p["refine_polygons"]), "refined": 0, "kept_rectangle": 0}
    if gemini_enabled and gemini_key_present:
        gemini_stats["status"] = "ready"
    elif not gemini_enabled:
        gemini_stats["status"] = "disabled_by_environment"
    else:
        gemini_stats["status"] = "no_api_key_fallback"
        warn("Gemini review is OFF: no GEMINI_API_KEY / GOOGLE_API_KEY in the environment of this process "
             "(set it in the same terminal that starts the app). Only the normal detector is used.")
    if gemini_stats["enabled"]:
        try:
            from google import genai as _genai_probe
        except ImportError as exc:
            gemini_stats.update(enabled=False, status="sdk_missing", last_error=f"ImportError: {exc}")
            warn("Gemini review is OFF: the 'google-genai' package is not installed in this Python. "
                 "Run: pip install google-genai")

    if res > 5:
        warnings.append(f"Pixel size is {res:.1f} m: single buildings cannot be resolved. Treat the result only "
                        "as a rough sign of built-up change, not a list of buildings.")
    elif res > 2:
        warnings.append(f"Pixel size is {res:.1f} m: houses are only a few pixels wide, so expect missed small "
                        "buildings and more false alarms. Imagery of 1 m or finer works best.")
    for w_ in list(warnings):
        print("WARNING:", w_)
    if info["overlap_fraction"] < p["min_overlap"]:
        raise NoOverlapError(
            f"Valid overlap is only {info['overlap_fraction']*100:.1f}% - "
            "both images must cover the same area")

    aft, ndvi_a, valid, align = register(bef, aft, vb_raw, va_raw, ndvi_a, res, p["max_shift_m"])
    shift = align["shift_px"]
    if p["mask_overlays"] if p["mask_overlays"] is not None else plain:
        ov = overlay_graphics_mask(bef, res) | overlay_graphics_mask(aft, res)
        valid = valid & ~ov
        notes.append(f"The yellow road overlay of the screenshots ({ov.mean() * 100:.0f}% of the picture) was ignored.")
    if align["score"] < p["min_align_score"]:
        warn(f"The two images could not be lined up well (match score {align['score']:.2f}). "
             "Were both saved from the same view (same area, same zoom)? Results will probably be wrong.")
    elif align["method"] == "features":
        print(f"NOTE: the images were not from exactly the same view. Corrected scale x{align.get('scale')}, "
              f"rotation {align.get('rotation_deg')} deg.")

    lab_b, lab_a = to_lab(bef), to_lab(aft)
    lab_a = normalise_colour(lab_a, lab_b, valid)
    aft_matched = np.clip(
        cv2.cvtColor(lab_a.astype(np.float32), cv2.COLOR_Lab2BGR) * 255.0,
        0, 255
    ).astype(np.uint8)
    dE = cv2.GaussianBlur(np.sqrt(((lab_a - lab_b) ** 2).sum(axis=2)), (0, 0), 1.5)

    diff_frac = float((valid & (dE >= p["color_thr"])).sum() / max(1, valid.sum()))
    model = p["building_model"]
    if model == "auto":
        model = "roof" if diff_frac > p["seasonal_diff_frac"] else "edge"
    if model == "roof":
        Bb, Ba = roof_score(bef, valid), roof_score(aft_matched, valid)
        Vb_ = cv2.cvtColor(bef, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32) / 255.0
        Va_ = cv2.cvtColor(aft_matched, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32) / 255.0
        veg_b = veg_a = np.zeros(valid.shape, np.float32)
        dB = cv2.GaussianBlur(Ba - Bb, (0, 0), 1.5)
        both_veg = np.zeros(valid.shape, bool)
        if p["edge_norm"] == "per_image":
            Eb_r, Ea_r = edge_raw(bef, res), edge_raw(aft_matched, res)
            scb = np.percentile(Eb_r[valid], 95) + 1e-6
            sca = np.percentile(Ea_r[valid], 95) + 1e-6
            Eb, Ea = np.clip(Eb_r / scb, 0, 1), np.clip(Ea_r / sca, 0, 1)
        else:
            Eb_r, Ea_r = edge_raw(bef, res), edge_raw(aft, res)
            sc = np.percentile(np.concatenate([Eb_r[valid], Ea_r[valid]]), 95) + 1e-6
            Eb, Ea = np.clip(Eb_r / sc, 0, 1), np.clip(Ea_r / sc, 0, 1)
        dEd = cv2.GaussianBlur(Ea - Eb, (0, 0), 1.5)
        t, te = p["roof_thr"], p["roof_edge_thr"]
        cand = (((dB > t) & (dEd > te)) | ((dB < -t) & (dEd < -te))) & valid
        grow = (((dB > 0.5 * t) & (dEd > 0.5 * te)) | ((dB < -0.5 * t) & (dEd < -0.5 * te))) & valid
        notes.append("The two images differ strongly in colour (different season or imagery), so roofs were found by "
                     "colour (grey/white, not green or brown) instead of by edges.")
    else:
        Bb, veg_b = building_score(bef, valid, res, p["veg_thr"], ndvi_b)
        Ba, veg_a = building_score(aft_matched, valid, res, p["veg_thr"], ndvi_a)
        dB = cv2.GaussianBlur(Ba - Bb, (0, 0), 1.5)
        both_veg = (veg_b > 0.5) & (veg_a > 0.5)
        cand = (dE > p["color_thr"]) & (np.abs(dB) > p["bscore_thr"]) & ~both_veg & valid
        directional_change = (dB > 0.5 * p["bscore_thr"]) | (dB < -0.5 * p["bscore_thr"])
        grow = (dE > p["color_thr"] * 0.75) & directional_change & ~both_veg & valid

    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(1.5 / res)) | 1),) * 2)
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, se)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, se)

    seeds = cand.astype(bool)
    r_px = max(2, int(round((2.0 if model == "roof" else 6.0) / res)))
    zone = cv2.dilate(seeds.astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1,) * 2)).astype(bool)
    region = (grow & zone) | seeds
    se2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(3.0 / res)) | 1),) * 2)
    region = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_CLOSE, se2)
    region = cv2.morphologyEx(region, cv2.MORPH_OPEN, se)

    nr, lr, st_r, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    kept = np.zeros_like(region)
    for j in range(1, nr):
        area_px = int(st_r[j, cv2.CC_STAT_AREA])
        if area_px < 12:
            continue
        ys_, xs_ = np.where(lr == j)
        if len(xs_) < 12:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(np.column_stack([xs_, ys_]).astype(np.int32))
        short, long_ = min(rw, rh) * res, max(rw, rh) * res
        area_m2 = area_px * res * res
        ratio = long_ / max(short, 1e-6)
        # Roads/lanes are commonly long and thin. Reject these before candidate generation;
        # do not use colour alone because road and roof colours overlap in screenshots.
        if long_ > 18.0 and ratio > (4.2 if model == "roof" else 5.5):
            continue
        if area_m2 < 250.0 and long_ > 12.0 and ratio > 5.0:
            continue
        if model == "roof" and area_m2 > 2500.0 and ratio > 2.5:
            continue
        if model == "edge" and area_m2 > 5000.0 and ratio > 3.5:
            continue
        kept[lr == j] = 1
    region = kept.astype(np.uint8)

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    cls_img = np.zeros(region.shape, np.uint8)
    lab_img = np.zeros(region.shape, np.int32)
    comps = []
    cands = []
    too_big = []
    valid_area_m2 = float(valid.sum()) * res * res
    for i in range(1, n):
        area_px = stats[i, cv2.CC_STAT_AREA]
        area_m2 = area_px * res * res
        if area_m2 < p["min_area_m2"]:
            continue
        if area_m2 > p["max_change_area_m2"] or area_m2 > 0.25 * valid_area_m2:
            too_big.append(area_m2)
            continue
        m = lbl == i
        if model == "roof":
            ys_, xs_ = np.where(m)
            if len(xs_) >= 12:
                (_, _), (rw, rh), _ = cv2.minAreaRect(
                    np.column_stack([xs_, ys_]).astype(np.int32)
                )
                long_, short = max(rw, rh) * res, max(min(rw, rh) * res, 1e-6)
                ratio = long_ / short
                if long_ > 18.0 and ratio > 4.2:
                    continue
        sm = m & seeds
        if sm.sum() < 5:
            continue
        mb, ma = float(Bb[sm].mean()), float(Ba[sm].mean())
        d = ma - mb
        if d < 0 and mb >= p["min_side_score"]:
            c = 1
        elif d > 0 and ma >= p["min_side_score"]:
            c = 2
        else:
            continue

        delta_seed = (Ba - Bb)[sm]
        expected = delta_seed < 0 if c == 1 else delta_seed > 0
        direction_consistency = float(expected.mean()) if expected.size else 0.0
        if direction_consistency < 0.65:
            continue

        if model == "roof":
            edge_delta_seed = dEd[sm]
            edge_expected = edge_delta_seed < 0 if c == 1 else edge_delta_seed > 0
            edge_consistency = float(edge_expected.mean()) if edge_expected.size else 0.0
            if edge_consistency < 0.60:
                continue
            om = p["roof_other_max"]
            if c == 1 and (ma > p["roof_dem_other_max"] or float(Ea[m].mean()) > p["roof_dem_other_max"]
                           or area_m2 < p["roof_dem_min_area_m2"]):
                continue
            if c == 2 and (mb > om or float(Eb[m].mean()) > om):
                continue
            if c == 2 and float(Ea[m].mean()) < p["roof_min_edge"]:
                continue
            # A genuine roof should have a compact footprint, visible texture and a clear
            # directional change. Reject long low-texture strips that often correspond to roads.
            ys_shape, xs_shape = np.where(m)
            if len(xs_shape) >= 12:
                contour_area = float(cv2.countNonZero(m.astype(np.uint8)))
                perimeter = 0.0
                cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    perimeter = float(sum(cv2.arcLength(cc, True) for cc in cnts))
                compactness = (4.0 * np.pi * contour_area / (perimeter * perimeter)) if perimeter > 0 else 0.0
                if area_m2 < 500.0 and compactness < 0.08:
                    continue
            direction_consistency = min(direction_consistency, edge_consistency)

        magnitude_score = float(np.clip(abs(d) / 0.5, 0.0, 1.0))
        alignment_factor = float(np.clip((align["score"] - 0.15) / 0.70, 0.25, 1.0))
        confidence = magnitude_score * direction_consistency * alignment_factor
        for box in regularize(m, res, p["min_area_m2"]):
            if model == "roof":
                a_box = _poly_area(box) * res * res
                contrast, texture = rect_quality(box, Ba if c == 2 else Bb, Va_ if c == 2 else Vb_, res)
                need_c, need_t = p["roof_min_contrast"], p["roof_min_texture"]
                if a_box < 150.0:
                    need_c, need_t = max(need_c, 0.25), max(need_t, 0.12)
                elif a_box < 500.0:
                    need_c, need_t = max(need_c, 0.22), max(need_t, 0.11)
                if a_box >= 1500.0:
                    need_c = min(need_c, 0.08)
                if contrast < need_c or texture < need_t:
                    continue
            cands.append(dict(c=c, box=np.asarray(box, np.float32), confidence=float(confidence),
                              mb=mb, ma=ma, direction_consistency=direction_consistency))

    if model == "roof" and p["blue_roofs"]:
        taken = np.zeros(valid.shape, np.uint8)
        for cd in cands:
            cv2.fillPoly(taken, [np.round(cd["box"]).astype(np.int32)], 1)
        extra = blue_roof_candidates(bef, aft, valid, res, p, taken.astype(bool),
                                     float(np.clip((align["score"] - 0.15) / 0.70, 0.25, 1.0)))
        if extra:
            notes.append(f"{len(extra)} blue-roof candidate(s) were found by colour (new or removed blue roofs).")
            # The bright wall / shadow strips right next to a blue roof are not separate buildings: drop them.
            zone = np.zeros(valid.shape, np.uint8)
            for cd in extra:
                cv2.fillPoly(zone, [np.round(cd["box"]).astype(np.int32)], 1)
            k = max(3, int(round(8.0 / res)) | 1)
            zone = cv2.dilate(zone, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)   # ~4 m around
            keep = []
            for cd in cands:
                m_ = np.zeros(valid.shape, np.uint8)
                cv2.fillPoly(m_, [np.round(cd["box"]).astype(np.int32)], 1)
                if float((m_.astype(bool) & zone).sum()) > 0.5 * max(1.0, float(m_.sum())):
                    continue
                keep.append(cd)
            cands = keep
        cands.extend(extra)

    cands.sort(key=lambda d: -d["confidence"])
    reviews = {}
    if gemini_stats["enabled"] and cands:
        # one request reviews many candidates (see gemini_review.py): stays inside the free Gemini quota
        try:
            from .gemini_review import review_candidates
        except ImportError:
            from gemini_review import review_candidates
        reviews = review_candidates(cands[:gemini_max_candidates], bef, aft, gemini_stats["model"], gemini_stats)
    for cd in cands:
        c, box, confidence = cd["c"], cd["box"], cd["confidence"]
        mb, ma, direction_consistency = cd["mb"], cd["ma"], cd["direction_consistency"]
        gemini_demolition_confirmed = False
        rv = reviews.get(id(cd))
        if rv is not None and gemini_stats["enabled"]:
            gemini_stats["attempted"] += 1
            result, exc = rv
            if exc is None:
                decision, gemini_detail = result
                gemini_demolition_confirmed = (
    c == 1
    and decision == "confirmed"
    and str(gemini_detail.get("category", "")).strip().lower() == "building_roof"
    and gemini_detail.get("previous_has_building") is True
    and gemini_detail.get("current_has_building") is False
    and float(gemini_detail.get("confidence", 0.0) or 0.0) >= 0.75
)
                gemini_stats["checked"] += 1
                gemini_stats["consecutive_errors"] = 0
                gemini_stats["decisions"].append({
                    "area_m2": round(_poly_area(box) * res * res, 1),
                    "expected_change": CLS_NAME[c], "decision": decision, **gemini_detail})
                category = str(gemini_detail.get("category", "uncertain")).strip().lower()
                gconf = float(gemini_detail.get("confidence", 0.0) or 0.0)
                prev_has = gemini_detail.get("previous_has_building")
                curr_has = gemini_detail.get("current_has_building")
                non_building = {"road", "vegetation", "bare_ground", "shadow", "water", "other"}
                # Reject clear road/ground/vegetation answers and logically inconsistent changes.
                semantic_reject = (gconf >= 0.55 and category in non_building)
                if c == 2 and gconf >= 0.60 and (curr_has is False or prev_has is True):
                    semantic_reject = True
                if c == 1 and gconf >= 0.60 and (prev_has is False or curr_has is True):
                    semantic_reject = True
                # If Gemini is unsure, only retain a candidate with strong image evidence.
                uncertain_weak = (category == "uncertain" and gconf < 0.50 and confidence < 0.55)
                if decision == "reject" or semantic_reject or uncertain_weak:
                    gemini_stats["rejected"] += 1
                    continue
                gemini_stats["kept"] += 1
            else:
                msg = f"{type(exc).__name__}: {str(exc)[:300]}"
                gemini_stats["fallback_errors"] += 1
                gemini_stats["consecutive_errors"] += 1
                gemini_stats["last_error"] = msg
                gemini_stats["status"] = "fallback_after_error"
                if _gemini_is_fatal(exc) or gemini_stats["consecutive_errors"] >= 3:
                    gemini_stats["enabled"] = False
                    warn("Gemini review stopped (the remaining candidates use the normal detector only). Reason: " + msg)
                else:
                    print("WARNING: Gemini failed for one candidate, it was kept:", msg)
        elif gemini_stats["enabled"]:
            gemini_stats["skipped_limit"] += 1
            # Keep the existing API quota cap, but don't let low-evidence unreviewed candidates
            # create blue/red polygons just because they fell beyond the cap.
            if confidence < (0.42 if model == "roof" else 0.50):
                gemini_stats.setdefault("skipped_weak_rejected", 0)
                gemini_stats["skipped_weak_rejected"] += 1
                continue

        if p["refine_polygons"]:
            rp = refine_polygon(aft if c == 2 else bef, box, res)
            if rp is not None:
                box = rp
                poly_stats["refined"] += 1
            else:
                poly_stats["kept_rectangle"] += 1
                # A failed roof-boundary segmentation usually means the candidate is not a
                # clearly separable roof. Drop weak candidates instead of drawing a rectangle
                # across road/ground. Strong candidates retain the legacy rectangle fallback.
                # if model == "roof" and confidence < 0.58:
                #     poly_stats.setdefault("weak_refinement_rejected", 0)
                #     poly_stats["weak_refinement_rejected"] += 1
                #     continue
                if model == "roof" and confidence < 0.58 and not gemini_demolition_confirmed:
                      poly_stats.setdefault("weak_refinement_rejected", 0)
                      poly_stats["weak_refinement_rejected"] += 1
                      continue

        cid = len(comps) + 1
        ipts = np.round(box).astype(np.int32)
        cv2.fillPoly(cls_img, [ipts], int(c))
        cv2.fillPoly(lab_img, [ipts], int(cid))
        bx, by_, bw, bh = cv2.boundingRect(ipts)
        comps.append(dict(id=cid, cls=c, poly=box,
                          area_m2=round(_poly_area(box) * res * res, 1),
                          confidence=round(float(confidence), 2),
                          bbox=(int(bx), int(by_), int(bw), int(bh)),
                          score_before=round(mb, 2), score_after=round(ma, 2),
                          direction_consistency=round(direction_consistency, 2)))
    if gemini_stats["skipped_limit"]:
        warn(f"Gemini reviewed {gemini_stats['checked']} candidates; {gemini_stats['skipped_limit']} candidates hit the review limit. "
             "Weak unreviewed candidates were filtered; stronger ones still use the image detector. Raise the limit if quota allows: "
             "$env:GEMINI_VERIFY_MAX_CANDIDATES = \"200\"")

    files = {}
    cls_tif = os.path.join(out_dir, "change_class.tif")
    with rasterio.open(cls_tif, "w", driver="GTiff", height=cls_img.shape[0], width=cls_img.shape[1],
                       count=1, dtype="uint8", crs=crs, transform=tr, compress="deflate") as dst:
        dst.write(cls_img, 1)
    files["class_raster"] = cls_tif

    feats, native = [], []
    for c in comps:
        geom = _poly_geom(c["poly"], tr)
        native.append((geom, c))
        feats.append({"type": "Feature",
                      "geometry": transform_geom(crs, "EPSG:4326", geom),
                      "properties": {"id": c["id"], "change": CLS_NAME[c["cls"]],
                                     "area_m2": c["area_m2"], "confidence": c["confidence"],
                                     # pixel ring of the analysis grid: lets the results page put the clickable
                                     # polygon exactly on the picture (no guessing from the map extent)
                                     "px": [[[round(float(x), 2), round(float(y), 2)] for x, y in
                                             list(c["poly"]) + [c["poly"][0]]]]}})
    gj = os.path.join(out_dir, "changes.geojson")
    with open(gj, "w") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)
    files["geojson"] = gj
    files["shapefile"], files["shapefile_zip"] = _write_shapefile(native, crs, out_dir)

    files["difference"] = _diff_heatmap(dE, valid, os.path.join(out_dir, "difference.png"))
    files["overlay"] = _overlay(aft, comps, os.path.join(out_dir, "overlay.png"))
    files["montage"] = _montage(bef, aft, comps, os.path.join(out_dir, "top_changes.png"))

    dem = [c for c in comps if c["cls"] == 1]
    new = [c for c in comps if c["cls"] == 2]
    diff_pct = float((valid & (dE >= p["color_thr"])).sum() / max(1, valid.sum()) * 100)
    if too_big:
        warn(f"{len(too_big)} huge change region(s) ({sum(too_big):,.0f} m2) were ignored. A change that big is not a "
             "building: the two images differ over a large area (different view, zoom, season or image quality).")
    if diff_pct > 35 and model != "roof":
        warn(f"{diff_pct:.0f}% of the picture differs between the two images. Results are unreliable unless the "
             "two images show the same view at the same scale.")
    poly_summary = None
    if polygons:
        CRS_HOLDER["crs"] = crs
        polys = load_polygons(polygons, crs)
        pres = polygon_stats(polys, cls_img, valid, tr, p["poly_full_pct"], p["poly_part_pct"], res)
        files["polygon_overlay"] = _polygon_overlay(bef, aft, pres, tr, os.path.join(out_dir, "polygon_overlay.png"))
        files["polygon_report"], files["polygons_result"] = _write_polygon_outputs(pres, out_dir)
        poly_summary = {"total": len(pres)}
        for r in pres:
            poly_summary[r["status"]] = poly_summary.get(r["status"], 0) + 1

    files["comparison"] = _comparison(bef, aft, dE, valid, cls_img, dem, new, p["color_thr"],
                                      os.path.join(out_dir, "comparison.png"))
    parts_info = []
    if p["parts"]:
        parts_info, parts_grid = _make_parts(
            bef, aft, dE, valid, cls_img, comps, tr, crs, res, p["color_thr"], out_dir, p["parts"],
            dict(target_m=p["part_target_m"], min_px=p["part_min_px"],
                 max_changes=p["part_max_changes"], max_parts=p["part_max_parts"]))
        pj = os.path.join(out_dir, "parts.json")
        with open(pj, "w", encoding="utf-8") as f:
            json.dump({"grid": parts_grid, "parts": parts_info}, f, indent=2)
        files["parts_json"] = pj
    report = {
        "status": "success",
        "sensor": sensor,
        "building_model": model,
        "confidence_method": "heuristic evidence score (change magnitude x directional consistency x alignment quality); not a calibrated probability",
        "input_type": "screenshots" if plain else "georeferenced",
        "notes": notes,
        "warnings": warnings,
        "gemini_verification": gemini_stats,
        "polygon_refine": poly_stats,
        "overlap": info,
        "coregistration_shift_px": shift,
        "alignment": align,
        "pixel_size_m": round(res, 3),
        "similar_percent": round(float((valid & (dE < p["color_thr"])).sum() / valid.sum() * 100), 1),
        "different_percent": round(float((valid & (dE >= p["color_thr"])).sum() / valid.sum() * 100), 1),
        "demolished_count": len(dem),
        "demolished_area_m2": round(sum(c["area_m2"] for c in dem), 1),
        "new_building_count": len(new),
        "new_building_area_m2": round(sum(c["area_m2"] for c in new), 1),
        "changes": [{"id": c["id"], "change": CLS_NAME[c["cls"]], "area_m2": c["area_m2"],
                     "confidence": c["confidence"]} for c in sorted(comps, key=lambda c: -c["area_m2"])],
        "parts": parts_info,
        "files": files,
    }
    if poly_summary:
        report["polygons"] = poly_summary
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    if gemini_stats["checked"] > 0 and gemini_stats["status"] in ("ready", "fallback_after_error"):
        report["gemini_verification"]["status"] = "working" if gemini_stats["fallback_errors"] == 0 else "working_with_errors"
        with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    return report


# ----------------------------------------------------------------------------
# Visual outputs
# ----------------------------------------------------------------------------
COL = {1: (0, 0, 255), 2: (0, 220, 0)}


def _diff_heatmap(dE, valid, path, max_w=3000):
    g = np.clip(dE / 40.0 * 255.0, 0, 255).astype(np.uint8)
    img = cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)
    img[~valid] = 255
    if img.shape[1] > max_w:
        s = max_w / img.shape[1]
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, img)
    return path


def _poly_area(poly):
    p = np.asarray(poly, np.float64)
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def _poly_geom(poly_px, tr):
    pts = [tuple(tr * (float(x), float(y))) for x, y in poly_px]
    pts.append(pts[0])
    return {"type": "Polygon", "coordinates": [pts]}


def _clip_poly(poly, x0, y0, x1, y1):
    pts = [tuple(map(float, p)) for p in poly]

    def clip(pts, inside, cut):
        out = []
        for i in range(len(pts)):
            a, b = pts[i - 1], pts[i]
            ia, ib = inside(a), inside(b)
            if ib:
                if not ia:
                    out.append(cut(a, b))
                out.append(b)
            elif ia:
                out.append(cut(a, b))
        return out

    X = lambda v: (lambda a, b: (v, a[1] + (v - a[0]) * (b[1] - a[1]) / (b[0] - a[0])))
    Y = lambda v: (lambda a, b: (a[0] + (v - a[1]) * (b[0] - a[0]) / (b[1] - a[1]), v))
    for inside, cut in ((lambda p: p[0] >= x0, X(x0)), (lambda p: p[0] <= x1, X(x1)),
                        (lambda p: p[1] >= y0, Y(y0)), (lambda p: p[1] <= y1, Y(y1))):
        if not pts:
            break
        pts = clip(pts, inside, cut)
    return pts


def rect_quality(box, R, V, res):
    H, W = R.shape
    ipts = np.round(box).astype(np.int32)
    x, y, w, h = cv2.boundingRect(ipts)
    pad = max(4, int(round(6.0 / res)))
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    sub = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(sub, [ipts - np.array([x0, y0], np.int32)], 1)
    k3 = np.ones((3, 3), np.uint8)
    near = cv2.dilate(sub, k3, iterations=max(1, int(round(1.0 / res))))
    outer = cv2.dilate(sub, k3, iterations=pad)
    inner, ring = sub.astype(bool), (outer > 0) & (near == 0)
    if not inner.any() or not ring.any():
        return 0.0, 0.0
    Rs, Vs = R[y0:y1, x0:x1], V[y0:y1, x0:x1]
    ground = ring & (Rs < 0.35)
    ref = ground if ground.sum() >= 5 else ring
    return float(Rs[inner].mean() - Rs[ref].mean()), float(Vs[inner].std())


def regularize(mask, res, min_area_m2):
    m8 = (mask > 0).astype(np.uint8)
    min_px = max(1.0, float(min_area_m2) / max(float(res) * float(res), 1e-9))
    cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []

    def polygon_from_contour(cnt, offset=(0, 0)):
        area = cv2.contourArea(cnt)
        if area < min_px:
            return None

        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        if min(rw, rh) * float(res) < 2.5:
            return None
        if rw <= 0 or rh <= 0:
            return None

        box = cv2.boxPoints(rect).astype(np.float32)
        box += np.asarray(offset, dtype=np.float32)
        return box

    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < min_px:
            continue
        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        fill_ratio = area / max(rw * rh, 1e-6)
        if fill_ratio >= 0.55:
            poly = polygon_from_contour(cnt)
            if poly is not None:
                out.append(poly)
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        pad = 3
        sub = np.zeros((bh + 2 * pad, bw + 2 * pad), np.uint8)
        shifted = cnt - np.array([x - pad, y - pad])
        cv2.drawContours(sub, [shifted], -1, 1, -1)
        dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
        if dist.max() < 2:
            poly = polygon_from_contour(cnt)
            if poly is not None:
                out.append(poly)
            continue
        core = (dist > 0.55 * dist.max()).astype(np.uint8)
        nc, labels = cv2.connectedComponents(core)
        if nc <= 2:
            poly = polygon_from_contour(cnt)
            if poly is not None:
                out.append(poly)
            continue
        markers = labels.astype(np.int32)
        markers[sub == 0] = nc
        ws_img = cv2.cvtColor(np.clip(255 - dist / dist.max() * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        cv2.watershed(ws_img, markers)
        found = 0
        for k in range(1, nc):
            pm = ((markers == k) & (sub > 0)).astype(np.uint8)
            cs, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cs:
                continue
            c2 = max(cs, key=cv2.contourArea)
            poly = polygon_from_contour(c2, (x - pad, y - pad))
            if poly is not None:
                out.append(poly)
                found += 1
        if found == 0:
            poly = polygon_from_contour(cnt)
            if poly is not None:
                out.append(poly)
    return out


def _comparison(bef, aft, dE, valid, cls_img, dem, new, thr, path, panel_w=1100, return_panel=False):
    RED, BLUE = (0, 0, 255), (255, 120, 0)
    panel_w = int(min(panel_w, max(500, 2.5 * bef.shape[1])))

    def fit(img, w):
        s_ = w / img.shape[1]
        return cv2.resize(img, (w, int(round(img.shape[0] * s_))),
                          interpolation=cv2.INTER_CUBIC if s_ > 1 else cv2.INTER_AREA)

    def titled(img, title):
        cv2.rectangle(img, (0, 0), (img.shape[1], 40), (30, 30, 30), -1)
        cv2.putText(img, title, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        return img

    top = np.hstack([titled(fit(bef, panel_w), "PREVIOUS"), titled(fit(aft, panel_w), "CURRENT")])

    W = 2 * panel_w
    colour_base = cv2.convertScaleAbs(aft, alpha=0.78, beta=18)
    base = fit(colour_base, W)
    sx, sy = base.shape[1] / aft.shape[1], base.shape[0] / aft.shape[0]
    polys = [(c["cls"], np.round(np.asarray(c["poly"], np.float32) * np.array([sx, sy], np.float32)).astype(np.int32))
             for c in list(dem) + list(new)]
    layer = base.copy()
    for cls, pts in polys:
        cv2.fillPoly(layer, [pts], RED if cls == 1 else BLUE)
    base = cv2.addWeighted(layer, 0.45, base, 0.55, 0)
    for cls, pts in polys:
        cv2.polylines(base, [pts], True, RED if cls == 1 else BLUE, 3, cv2.LINE_AA)
    titled(base, "CHANGES ONLY")

    bar = np.full((96, W, 3), 245, np.uint8)
    d_area, n_area = sum(c["area_m2"] for c in dem), sum(c["area_m2"] for c in new)
    cv2.putText(bar, f"Demolished buildings: {len(dem)} ({d_area:.0f} m2)      New buildings: {len(new)} ({n_area:.0f} m2)",
                (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    x = 16
    for col, label in ((RED, "demolished building"), (BLUE, "new building")):
        cv2.rectangle(bar, (x, 58), (x + 26, 84), col, -1)
        cv2.putText(bar, label, (x + 36, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
        x += 80 + int(cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0])
    cv2.imwrite(path, np.vstack([bar, top, base]))
    if not return_panel:
        return path
    total_h = bar.shape[0] + top.shape[0] + base.shape[0]
    # fractions of the whole picture that the CHANGES ONLY panel covers (used by the results page)
    return path, dict(left=0.0, top=round((bar.shape[0] + top.shape[0]) / total_h, 6), width=1.0,
                      height=round(base.shape[0] / total_h, 6))


def _write_shapefile(native, crs, out_dir):
    if not native:
        return None, None
    try:
        import shapefile
    except ImportError:
        print("NOTE: pyshp is not installed, shapefile skipped. Run: pip install pyshp")
        return None, None
    import zipfile
    shp_dir = os.path.join(out_dir, "shapefile")
    os.makedirs(shp_dir, exist_ok=True)
    base = os.path.join(shp_dir, "changes")
    w = shapefile.Writer(base, shapeType=shapefile.POLYGON)
    w.field("ID", "N", 8, 0)
    w.field("CHANGE", "C", 20)
    w.field("AREA_M2", "N", 14, 1)
    w.field("CONF", "N", 6, 2)
    for geom, c in native:
        w.shape(geom)
        w.record(c["id"], CLS_NAME[c["cls"]], c["area_m2"], c["confidence"])
    w.close()
    try:
        from rasterio.enums import WktVersion
        wkt = crs.to_wkt(version=WktVersion.WKT1_ESRI)
    except Exception:
        wkt = crs.to_wkt()
    with open(base + ".prj", "w") as f:
        f.write(wkt)
    zip_path = os.path.join(shp_dir, "changes_shapefile.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
            if os.path.exists(base + ext):
                z.write(base + ext, "changes" + ext)
    return base + ".shp", zip_path


def _grid(n, w, h):
    best = None
    for r in range(1, n + 1):
        if n % r == 0:
            c = n // r
            sc = abs(np.log((w / c) / (h / r)))
            if best is None or sc < best[0]:
                best = (sc, r, c)
    return best[1], best[2]


def auto_grid(W, H, centres, res, target_m=300.0, min_px=400, max_changes=20, max_parts=24):
    cols = max(1, min(int(round(W * res / target_m)), W // min_px))
    rows = max(1, min(int(round(H * res / (0.75 * target_m))), H // min_px))

    def worst(r, c):
        if not len(centres):
            return 0
        xe, ye = np.linspace(0, W, c + 1), np.linspace(0, H, r + 1)
        ci = np.clip(np.searchsorted(xe, centres[:, 0], side="right") - 1, 0, c - 1)
        ri = np.clip(np.searchsorted(ye, centres[:, 1], side="right") - 1, 0, r - 1)
        return int(np.bincount(ri * c + ci, minlength=r * c).max())

    floor_px = 0.8 * min_px
    while rows * cols < max_parts and worst(rows, cols) > max_changes:
        if W / cols >= H / rows and W / (cols + 1) >= floor_px:
            cols += 1
        elif H / (rows + 1) >= floor_px:
            rows += 1
        elif W / (cols + 1) >= floor_px:
            cols += 1
        else:
            break
    return rows, cols


def _make_parts(bef, aft, dE, valid, cls_img, comps_all, tr, crs, res, thr, out_dir, n, grid_opts=None):
    ys, xs = np.where(valid)
    if len(ys) == 0:
        return [], None
    Y0, Y1, X0, X1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    auto = str(n).lower() == "auto"
    if auto:
        go = grid_opts or {}
        centres = np.array([np.mean(np.asarray(c["poly"]), axis=0) - np.array([X0, Y0]) for c in comps_all]) \
            if comps_all else np.zeros((0, 2))
        rows, cols = auto_grid(X1 - X0, Y1 - Y0, centres, res, go.get("target_m", 300.0),
                               go.get("min_px", 400), go.get("max_changes", 20), go.get("max_parts", 24))
        n = rows * cols
    else:
        n = int(n)
        rows, cols = _grid(n, X1 - X0, Y1 - Y0)
    ye = np.linspace(Y0, Y1, rows + 1).astype(int)
    xe = np.linspace(X0, X1, cols + 1).astype(int)
    rel = lambda p: os.path.relpath(p, out_dir).replace(os.sep, "/") if p else None
    parts = []
    for k in range(n):
        r, c = divmod(k, cols)
        y0, y1, x0, x1 = int(ye[r]), int(ye[r + 1]), int(xe[c]), int(xe[c + 1])
        d = os.path.join(out_dir, "parts", f"part_{k + 1}")
        os.makedirs(d, exist_ok=True)
        v = valid[y0:y1, x0:x1]
        info = {"part": k + 1, "row": r + 1, "col": c + 1, "no_data": bool(v.sum() < 1000)}
        info["grid_size"] = {"w": x1 - x0, "h": y1 - y0, "x0": x0, "y0": y0}
        if info["no_data"]:
            parts.append(info)
            continue
        off = np.array([x0, y0], np.float32)
        comps = []
        for cc0 in comps_all:
            cp = _clip_poly(cc0["poly"], x0, y0, x1, y1)
            if len(cp) < 3:
                continue
            a_px = _poly_area(cp)
            if a_px * res * res < 5.0:
                continue
            cc = dict(cc0)
            cc["poly"] = np.array(cp, np.float32) - off
            cc["area_m2"] = round(a_px * res * res, 1)
            comps.append(cc)
        native = [(_poly_geom(cc["poly"] + off, tr), cc) for cc in comps]
        shp, zp = _write_shapefile(native, crs, d)
        dem = [cc for cc in comps if cc["cls"] == 1]
        new = [cc for cc in comps if cc["cls"] == 2]
        dEc = dE[y0:y1, x0:x1]
        cmp_path, panel = _comparison(bef[y0:y1, x0:x1], aft[y0:y1, x0:x1], dEc, v, cls_img[y0:y1, x0:x1],
                                      dem, new, thr, os.path.join(d, "comparison.png"), return_panel=True)
        info.update({"demolished_count": len(dem), "demolished_area_m2": round(sum(cc["area_m2"] for cc in dem), 1),
                     "new_building_count": len(new), "new_building_area_m2": round(sum(cc["area_m2"] for cc in new), 1),
                     "similar_percent": round(float((v & (dEc < thr)).sum() / v.sum() * 100), 1),
                     "comparison": rel(cmp_path), "shapefile": rel(shp), "shapefile_zip": rel(zp),
                     "panel": panel, "grid_size": {"w": x1 - x0, "h": y1 - y0, "x0": x0, "y0": y0}})
        parts.append(info)
    return parts, {"rows": rows, "cols": cols, "mode": "auto" if auto else "fixed"}


def _overlay(after_bgr, comps, path, max_w=3000):
    img = after_bgr.copy()
    layer = img.copy()
    for c in comps:
        cv2.fillPoly(layer, [np.round(np.asarray(c["poly"])).astype(np.int32)], COL[c["cls"]])
    img = cv2.addWeighted(layer, 0.35, img, 0.65, 0)
    for c in comps:
        cv2.polylines(img, [np.round(np.asarray(c["poly"])).astype(np.int32)], True, COL[c["cls"]], 2, cv2.LINE_AA)
    if img.shape[1] > max_w:
        s_ = max_w / img.shape[1]
        img = cv2.resize(img, None, fx=s_, fy=s_, interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, img)
    return path


def _montage(bef, aft, comps, path, n=6, size=260):
    top = sorted(comps, key=lambda c: -c["area_m2"] * c["confidence"])[:n]
    if not top:
        return None
    rows = []
    for c in top:
        x, y, w, h = c["bbox"]
        cx, cy, half = x + w // 2, y + h // 2, max(w, h, 40) // 2 + 30
        y0, y1, x0, x1 = max(0, cy - half), cy + half, max(0, cx - half), cx + half
        pair = []
        for im, tag in ((bef, "BEFORE"), (aft, "AFTER")):
            crop = cv2.resize(im[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)
            cv2.rectangle(crop, (int((x - x0) * size / (x1 - x0)), int((y - y0) * size / (y1 - y0))),
                          (int((x + w - x0) * size / (x1 - x0)), int((y + h - y0) * size / (y1 - y0))),
                          COL[c["cls"]], 2)
            cv2.putText(crop, f"{tag} #{c['id']} {CLS_NAME[c['cls']]} {c['area_m2']:.0f}m2",
                        (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(crop, f"{tag} #{c['id']} {CLS_NAME[c['cls']]} {c['area_m2']:.0f}m2",
                        (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            pair.append(crop)
        rows.append(np.hstack(pair))
    cv2.imwrite(path, np.vstack(rows))
    return path


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Building before/after change detection")
    ap.add_argument("before", nargs="?"); ap.add_argument("after", nargs="?")
    ap.add_argument("--out", default="output/run")
    ap.add_argument("--scale", type=int, default=DEFAULTS["scale_pct"])
    ap.add_argument("--min-area", type=float, default=None,
                    help="ignore changes smaller than this many m2 (default 15 for drone, 30 for satellite)")
    ap.add_argument("--sensor", choices=list(SENSOR_PROFILES), default=None,
                    help="parameter preset: drone or satellite (default: automatic - satellite for JPG/PNG, drone otherwise)")
    ap.add_argument("--building-model", choices=("auto", "edge", "roof"), default=None,
                    help="detection model: auto (default), edge (similar imagery), or roof (season/colour differs)")
    ap.add_argument("--parts", default=None, help="number of parts: auto (default), a number such as 6, or 0 = off")
    ap.add_argument("--centre", default=None, help="JPG/PNG only: lat, lon of the middle of the view")
    ap.add_argument("--pixel-size", type=float, default=None, help="JPG/PNG only: metres per pixel (default guess 0.8)")
    ap.add_argument("--width-m", type=float, default=None, help="JPG/PNG only: real width of the view in metres")
    ap.add_argument("--bands", type=int, nargs=3, metavar=("R", "G", "B"), default=[1, 2, 3],
                    help="band numbers of Red Green Blue in the file (e.g. 3 2 1 for B,G,R,NIR order)")
    ap.add_argument("--nir-band", type=int, default=None, help="band number of near-infrared (optional)")
    ap.add_argument("--res", type=float, default=None, help="force a coarser analysis pixel size in metres")
    ap.add_argument("--polygons", default=None, help="GeoJSON/shapefile/GPKG of plots or building footprints")
    ap.add_argument("--gemini-check", action="store_true",
                    help="test the Gemini set-up (package, API key, live call) and exit")
    ap.add_argument("--no-gemini", action="store_true", help="disable optional Gemini candidate verification")
    ap.add_argument("--gemini-max-candidates", type=int, default=None,
                    help="maximum candidates to send to Gemini (default from GEMINI_VERIFY_MAX_CANDIDATES or 120)")
    a = ap.parse_args()
    if a.gemini_check:
        r_ = gemini_selfcheck()
        print(json.dumps(r_, indent=2, ensure_ascii=False))
        raise SystemExit(0 if r_["ok"] else 1)
    if not (a.before and a.after):
        ap.error("before and after images are required")
    extra = {} if a.min_area is None else {"min_area_m2": a.min_area}
    for k, v in (("parts", (int(a.parts) if a.parts is not None and str(a.parts).isdigit() else a.parts)), ("centre", a.centre), ("pixel_size_m", a.pixel_size), ("width_m", a.width_m),
                 ("building_model", a.building_model)):
        if v is not None:
            extra[k] = v
    if a.no_gemini:
        os.environ["GEMINI_VERIFY_ENABLED"] = "0"
    if a.gemini_max_candidates is not None:
        os.environ["GEMINI_VERIFY_MAX_CANDIDATES"] = str(max(0, a.gemini_max_candidates))
    rep = detect_building_changes(a.before, a.after, a.out, polygons=a.polygons, sensor=a.sensor,
                                  rgb_bands=tuple(a.bands), nir_band=a.nir_band, target_res_m=a.res,
                                  scale_pct=a.scale, **extra)
    print(json.dumps({k: v for k, v in rep.items() if k != "changes"}, indent=2, ensure_ascii=False))