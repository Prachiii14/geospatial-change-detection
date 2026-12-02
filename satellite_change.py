"""Built-up change detection for 10 m Sentinel-2 composites.

Why a separate module?
    building_change.py is tuned for drone orthophotos (edges, roof shapes, 0.1-0.5 m pixels).
    On a 10 m pixel a house is smaller than one pixel, so edge and shape logic has nothing to work with
    (match score 0.00, no polygons).  Sentinel-2 can only show LARGER changes: new colonies, big sheds and
    warehouses, cleared plots, vegetation turned into built-up land (and the reverse).  This module detects
    exactly that, with spectral indices, and says so honestly in the report.

Method (all thresholds are statistics of the scene, not magic numbers):
    1. Both composites come from the same Earth Engine grid, so no image alignment is done.
    2. Per date: NDVI (vegetation), NDBI (built-up / bare), MNDWI (water) and SWIR brightness.
    3. Difference of three signals: built-up index (NDBI - NDVI), vegetation loss, SWIR brightness.
       Each difference is smoothed a little, centred on its median and divided by a robust sigma
       (1.4826 x MAD).  The median removes global radiometric / seasonal offsets; the sigma adapts to
       the noise of the scene.  The three z-scores are summed and standardised again -> one score S.
    4. S >= z_high seeds a change, S >= z_low grows it (hysteresis).  Positive S = more built-up (new),
       negative S = less built-up (demolished / cleared).  State gates remove water and vegetation.
    5. Regions smaller than min_area_m2 are dropped (default 800 m2 = 8 pixels).
    6. Outputs use the same files / report fields as building_change.py, so the dashboard, results page,
       shapefile download and database code keep working.

Known limits (also written to every report): bare / fallow land and built-up land look alike in
Sentinel-2, so cleared plots can be reported as new built-up land and the reverse.  The result is a
screening layer for field verification, not a building inventory.
"""
import json
import os

import cv2
import numpy as np

try:
    from building_change import NoOverlapError
except Exception:                       # building_change needs rasterio etc.; keep this module importable
    class NoOverlapError(Exception):
        pass

CLS_NAME = {1: "demolished", 2: "new_building"}
RED, BLUE = (0, 0, 255), (255, 120, 0)    # BGR, same colours as building_change.py

DEFAULTS = dict(
    min_area_m2=800.0,          # smallest reported region (8 pixels at 10 m)
    max_area_m2=250000.0,       # larger than this is almost surely atmosphere / season, not a building
    z_low=2.5,                  # grow regions down to this score
    z_high=5.0,                 # a region must reach this score somewhere
    min_mean_z=4.5,             # and its mean score must be at least this (noise regions peak near 4.2 in tests)
    veg_ndvi_max=0.35,          # a changed pixel must not be dense vegetation on the "built" date
    water_mndwi_max=0.10,       # ... and must not be water
    min_valid_obs=2,            # clear observations needed per pixel (N band) on BOTH dates
    smooth_sigma_px=0.8,        # light smoothing of the differences (pixels)
    max_changed_frac=0.25,      # warn when more than this share of the scene changed
)
# noise floors so that a very quiet scene does not turn tiny differences into huge z-scores
SIGMA_FLOOR = dict(built=0.03, veg=0.04, swir=0.015)


# ----------------------------------------------------------------------------
# I/O (rasterio is imported lazily so the numeric core can be tested without it)
# ----------------------------------------------------------------------------
def _read_stack(path):
    import rasterio
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32)
        if arr.shape[0] < 5:
            raise ValueError(
                f"{os.path.basename(path)} has {arr.shape[0]} band(s); at least 5 (B2,B3,B4,B8,B11) are needed. "
                "Download the imagery again with the updated gee_service.py.")
        if src.crs is None or src.crs.is_geographic:
            raise ValueError("The image must be in a projected (metre) coordinate system such as UTM.")
        return dict(bands=arr[:5] / 10000.0, n=(arr[5] if arr.shape[0] >= 6 else None),
                    transform=src.transform, crs=src.crs)


def _regrid(stack, ref):
    """Put `stack` on the grid of `ref` (only needed if the two files are not on the same grid)."""
    same = (stack["bands"].shape[1:] == ref["bands"].shape[1:] and stack["transform"] == ref["transform"]
            and stack["crs"] == ref["crs"])
    if same:
        return stack
    from rasterio.warp import reproject, Resampling
    H, W = ref["bands"].shape[1:]
    src = np.concatenate([stack["bands"], (stack["n"] if stack["n"] is not None
                                           else np.full(stack["bands"].shape[1:], 99, np.float32))[None]], 0)
    dst = np.zeros((src.shape[0], H, W), np.float32)
    for i in range(src.shape[0]):
        reproject(src[i], dst[i], src_transform=stack["transform"], src_crs=stack["crs"],
                  dst_transform=ref["transform"], dst_crs=ref["crs"],
                  resampling=Resampling.bilinear if i < 5 else Resampling.nearest)
    return dict(bands=dst[:5], n=dst[5], transform=ref["transform"], crs=ref["crs"])


def _polygons(labels):
    """Pixel-edge polygons (in pixel coordinates col,row) of every labelled region -> [(label, geometry)]."""
    from rasterio import features
    lab = labels.astype(np.int32)
    out = {}
    for geom, val in features.shapes(lab, mask=lab > 0, connectivity=8):
        out.setdefault(int(val), []).append(geom)
    res = []
    for k, geoms in out.items():
        if len(geoms) == 1:
            res.append((k, geoms[0]))
        else:
            res.append((k, {"type": "MultiPolygon", "coordinates": [g["coordinates"] for g in geoms]}))
    return res


def _to_wgs84(geom, crs):
    from rasterio.warp import transform_geom
    return transform_geom(crs, "EPSG:4326", geom)


def _write_class_tif(path, cls_img, transform, crs):
    import rasterio
    with rasterio.open(path, "w", driver="GTiff", height=cls_img.shape[0], width=cls_img.shape[1], count=1,
                       dtype="uint8", crs=crs, transform=transform, nodata=255, compress="deflate") as dst:
        dst.write(cls_img.astype(np.uint8), 1)
    return path


def _write_shapefile(native, crs, out_dir):
    from building_change import _write_shapefile as _ws
    return _ws(native, crs, out_dir)


def _map_geom(geom, fn):
    """Apply fn(x, y) -> (x2, y2) to every coordinate of a Polygon / MultiPolygon."""
    def ring(r):
        return [tuple(float(v) for v in fn(float(x), float(y))) for x, y in r]
    if geom["type"] == "Polygon":
        return {"type": "Polygon", "coordinates": [ring(r) for r in geom["coordinates"]]}
    return {"type": "MultiPolygon", "coordinates": [[ring(r) for r in p] for p in geom["coordinates"]]}


def _px_rings(geom):
    """Rings of a pixel-coordinate geometry as plain lists (stored in the GeoJSON for the results page)."""
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    return [[[[round(float(x), 2), round(float(y), 2)] for x, y in ring] for ring in poly] for poly in polys]


# ----------------------------------------------------------------------------
# Numeric core
# ----------------------------------------------------------------------------
def spectral_indices(b):
    """b = (blue, green, red, nir, swir) reflectance 0..1 -> ndvi, ndbi, mndwi, built."""
    blue, green, red, nir, swir = b
    e = 1e-6
    ndvi = (nir - red) / (nir + red + e)
    ndbi = (swir - nir) / (swir + nir + e)
    mndwi = (green - swir) / (green + swir + e)
    return ndvi, ndbi, mndwi, ndbi - ndvi


def _smooth(x, valid, sigma):
    """Normalised smoothing: invalid pixels do not bleed into their neighbours."""
    if sigma <= 0:
        return x * valid
    v = valid.astype(np.float32)
    num = cv2.GaussianBlur(x * v, (0, 0), sigma)
    den = cv2.GaussianBlur(v, (0, 0), sigma)
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0).astype(np.float32)


def _robust_z(x, valid, floor):
    v = x[valid]
    med = float(np.median(v))
    sigma = max(float(np.median(np.abs(v - med))) * 1.4826, floor)
    return ((x - med) / sigma).astype(np.float32), med, sigma


def change_score(before_bands, after_bands, valid, smooth_sigma_px=0.8):
    """Return (S, parts) where S>0 means more built-up on the after date."""
    nb, bb, wb, builtb = spectral_indices(before_bands)
    na, ba, wa, builta = spectral_indices(after_bands)
    d_built = _smooth(builta - builtb, valid, smooth_sigma_px)
    d_veg = _smooth(-(na - nb), valid, smooth_sigma_px)               # vegetation LOSS is positive
    d_swir = _smooth(after_bands[4] - before_bands[4], valid, smooth_sigma_px)
    z1, m1, s1 = _robust_z(d_built, valid, SIGMA_FLOOR["built"])
    z2, m2, s2 = _robust_z(d_veg, valid, SIGMA_FLOOR["veg"])
    z3, m3, s3 = _robust_z(d_swir, valid, SIGMA_FLOOR["swir"])
    s, m, sg = _robust_z(z1 + z2 + z3, valid, 1.0)
    s = np.where(valid, s, 0).astype(np.float32)
    parts = dict(ndvi_b=nb, ndvi_a=na, mndwi_b=wb, mndwi_a=wa, built_b=builtb, built_a=builta,
                 sigma=dict(built=round(s1, 4), veg=round(s2, 4), swir=round(s3, 4)),
                 median=dict(built=round(m1, 4), veg=round(m2, 4), swir=round(m3, 4)))
    return s, parts


def _hysteresis(score, low, high):
    from skimage.filters import apply_hysteresis_threshold
    return apply_hysteresis_threshold(score, low, high)


def find_changes(before_bands, after_bands, valid, res_m, p):
    """Core detector.  Returns (labels, cls_by_label, comps, S, stats)."""
    S, ex = change_score(before_bands, after_bands, valid, p["smooth_sigma_px"])

    gate_new = valid & (ex["ndvi_a"] < p["veg_ndvi_max"]) & (ex["mndwi_a"] < p["water_mndwi_max"])
    gate_dem = valid & (ex["ndvi_b"] < p["veg_ndvi_max"]) & (ex["mndwi_b"] < p["water_mndwi_max"])

    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    masks = {}
    for cls, sign, gate in ((2, 1.0, gate_new), (1, -1.0, gate_dem)):
        sc = np.where(gate, sign * S, -10.0).astype(np.float32)
        m = _hysteresis(sc, p["z_low"], p["z_high"]).astype(np.uint8)
        masks[cls] = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)

    n_valid = max(1, int(valid.sum()))
    changed_pct = float((valid & (np.abs(S) >= p["z_low"])).sum() / n_valid * 100)

    comps, dropped_big = [], []
    labels = np.zeros(S.shape, np.int32)
    for cls in (1, 2):
        n, lab, st, _ = cv2.connectedComponentsWithStats(masks[cls], connectivity=8)
        for i in range(1, n):
            area_m2 = float(st[i, cv2.CC_STAT_AREA]) * res_m * res_m
            if area_m2 < p["min_area_m2"]:
                continue
            reg = lab == i
            if area_m2 > p["max_area_m2"]:
                dropped_big.append(round(area_m2))
                continue
            zs = (S[reg] if cls == 2 else -S[reg])
            mean_z = float(zs.mean())
            if mean_z < p["min_mean_z"]:
                continue
            conf = float(np.clip(0.35 + 0.08 * (mean_z - p["min_mean_z"]) + 0.01 * (zs.max() - p["z_high"]), 0.10, 0.95))
            comps.append(dict(cls=cls, mask=reg, area_m2=round(area_m2, 1), confidence=round(conf, 2),
                              mean_z=round(mean_z, 2)))
    comps.sort(key=lambda c: -c["area_m2"])
    cls_by_label = {}
    for i, c in enumerate(comps, 1):
        c["id"] = i
        labels[c["mask"]] = i
        cls_by_label[i] = c["cls"]
    stats = dict(changed_pct=round(changed_pct, 1), dropped_big_m2=dropped_big,
                 sigma=ex["sigma"], median=ex["median"])
    return labels, cls_by_label, comps, S, stats


# ----------------------------------------------------------------------------
# Pictures
# ----------------------------------------------------------------------------
def _rgb_pair(before_bands, after_bands, valid):
    """True-colour 8-bit BGR for both dates with ONE common stretch (so they stay comparable)."""
    def vis(b):
        return np.stack([b[0], b[1], b[2]], -1)               # B, G, R reflectance
    vb, va = vis(before_bands), vis(after_bands)
    pool = np.concatenate([vb[valid], va[valid]], 0) if valid.any() else np.zeros((1, 3), np.float32)
    lo, hi = np.percentile(pool, 2), np.percentile(pool, 98)
    hi = max(hi, lo + 1e-3)

    def to8(v):
        o = np.clip((v - lo) / (hi - lo), 0, 1) ** 0.85
        o = (o * 255).astype(np.uint8)
        o[~valid] = 20
        return o
    return to8(vb), to8(va)


def _fit(img, w, interp=None):
    s = w / img.shape[1]
    return cv2.resize(img, (w, int(round(img.shape[0] * s))),
                      interpolation=interp if interp is not None else (cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA))


def _strip(w, text, h=40):
    s = np.full((h, w, 3), 30, np.uint8)
    cv2.putText(s, text, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return s


def _class_img(labels, cls_by_label, valid):
    out = np.zeros(labels.shape, np.uint8)
    for lab, cls in cls_by_label.items():
        out[labels == lab] = cls
    out[~valid] = 255
    return out


def _draw_classes(base, cls_img, alpha=0.45, thickness=2):
    """Fill + outline the change classes on `base` (cls_img is resized with nearest neighbour)."""
    H, W = base.shape[:2]
    big = cv2.resize(cls_img, (W, H), interpolation=cv2.INTER_NEAREST)
    layer = base.copy()
    for cls, col in ((1, RED), (2, BLUE)):
        layer[big == cls] = col
    out = cv2.addWeighted(layer, alpha, base, 1 - alpha, 0)
    for cls, col in ((1, RED), (2, BLUE)):
        cs, _ = cv2.findContours((big == cls).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, col, thickness, cv2.LINE_AA)
    return out


def _comparison(bef8, aft8, cls_img, dem, new, path):
    """Same layout as building_change._comparison, but returns where the CHANGES ONLY panel is,
    so the results page can place clickable polygons exactly on it."""
    H, W = bef8.shape[:2]
    panel_w = int(min(1100, max(500, 3 * W)))
    W2 = 2 * panel_w
    top = np.hstack([np.vstack([_strip(panel_w, "PREVIOUS"), _fit(bef8, panel_w)]),
                     np.vstack([_strip(panel_w, "CURRENT"), _fit(aft8, panel_w)])])
    base = _fit(cv2.convertScaleAbs(aft8, alpha=0.85, beta=15), W2)
    base = _draw_classes(base, cls_img)
    bar = np.full((96, W2, 3), 245, np.uint8)
    d_area, n_area = sum(c["area_m2"] for c in dem), sum(c["area_m2"] for c in new)
    text = f"Demolished / cleared: {len(dem)} ({d_area:.0f} m2)    New built-up: {len(new)} ({n_area:.0f} m2)"
    fs = 1.0                                       # shrink the text until it fits the (narrow) part image
    while fs > 0.4 and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)[0][0] > W2 - 32:
        fs -= 0.05
    cv2.putText(bar, text, (16, 38), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), 2)
    x = 16
    for col, label in ((RED, "demolished / cleared"), (BLUE, "new built-up")):
        cv2.rectangle(bar, (x, 58), (x + 26, 84), col, -1)
        cv2.putText(bar, label, (x + 36, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
        x += 80 + int(cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0])
    title = _strip(W2, "CHANGES ONLY")
    img = np.vstack([bar, top, title, base])
    cv2.imwrite(path, img)
    total_h = img.shape[0]
    y0 = bar.shape[0] + top.shape[0] + title.shape[0]
    panel = dict(left=0.0, top=round(y0 / total_h, 6), width=1.0, height=round(base.shape[0] / total_h, 6))
    return path, panel


def _overlay(aft8, cls_img, path, max_w=1600):
    base = _fit(aft8, min(max_w, max(800, 4 * aft8.shape[1])))
    cv2.imwrite(path, _draw_classes(base, cls_img, alpha=0.25, thickness=2))
    return path


def _diff_heatmap(S, valid, path, max_w=1600):
    v = np.clip(np.abs(S) / 6.0, 0, 1)
    h = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    h[~valid] = 20
    cv2.imwrite(path, _fit(h, min(max_w, max(800, 4 * S.shape[1]))))
    return path


def _montage(bef8, aft8, cls_img, comps, path, n=6, size=260):
    if not comps:
        return None
    H, W = aft8.shape[:2]
    rows = []
    for c in sorted(comps, key=lambda c: -c["area_m2"] * c["confidence"])[:n]:
        ys, xs = np.where(c["mask"])
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        m = max(6, int(0.6 * max(y1 - y0, x1 - x0)))
        y0, y1, x0, x1 = max(0, y0 - m), min(H, y1 + m), max(0, x0 - m), min(W, x1 + m)

        def tile(img, outline):
            t = cv2.resize(img[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_CUBIC)
            if outline:
                mk = cv2.resize(c["mask"][y0:y1, x0:x1].astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
                cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(t, cs, -1, RED if c["cls"] == 1 else BLUE, 2, cv2.LINE_AA)
            return t
        row = np.hstack([tile(bef8, False), tile(aft8, True)])
        cv2.putText(row, f"#{c['id']} {CLS_NAME[c['cls']]} {c['area_m2']:.0f} m2", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        rows.append(row)
    cv2.imwrite(path, np.vstack(rows))
    return path


# ----------------------------------------------------------------------------
# Splitting a big scene into parts (like the drone pipeline), so each part can be viewed zoomed in
# ----------------------------------------------------------------------------
_GRIDS = [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3), (3, 4)]     # (short side, long side)
TARGET_PART_KM2 = 1.5          # auto mode aims for parts of about this ground area
MIN_PART_PX = 90               # never make parts thinner than this many pixels (0.9 km at 10 m)


def grid_for(W, H, res_m, parts="auto"):
    """Return (rows, cols).  parts = "auto" or a number of parts (1 = no split)."""
    if str(parts).strip().lower() in ("", "auto"):
        n = int(np.ceil((W * res_m / 1000.0) * (H * res_m / 1000.0) / TARGET_PART_KM2))
    else:
        n = max(1, int(parts))
    idx = next((i for i, (r, c) in enumerate(_GRIDS) if r * c >= n), len(_GRIDS) - 1)
    while idx > 0:
        r, c = _GRIDS[idx]
        rows, cols = (r, c) if W >= H else (c, r)
        if W / cols >= MIN_PART_PX and H / rows >= MIN_PART_PX:
            break
        idx -= 1
    r, c = _GRIDS[idx]
    return (r, c) if W >= H else (c, r)


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------
def detect_satellite_changes(before_path, after_path, out_dir, **kw):
    """Compare two Sentinel-2 composites (B2,B3,B4,B8,B11[,N]) and write the standard outputs.

    Keyword options: see DEFAULTS.  Returns a report dict compatible with building_change.detect_building_changes.
    """
    unknown = set(kw) - set(DEFAULTS) - {"sensor", "scale_pct", "pixel_size_m", "parts"}
    if unknown:
        raise TypeError("Unknown option(s): " + ", ".join(sorted(unknown)))
    p = {**DEFAULTS, **{k: v for k, v in kw.items() if k in DEFAULTS}}
    parts_opt = kw.get("parts", "auto")
    os.makedirs(out_dir, exist_ok=True)

    ref = _read_stack(before_path)
    aft = _regrid(_read_stack(after_path), ref)
    transform, crs = ref["transform"], ref["crs"]
    res = float(abs(transform.a))
    H, W = ref["bands"].shape[1:]

    warnings, notes = [], []
    finite = np.isfinite(ref["bands"]).all(0) & np.isfinite(aft["bands"]).all(0)
    nonzero = (ref["bands"].sum(0) > 0) & (aft["bands"].sum(0) > 0)
    obs_ok = np.ones((H, W), bool)
    for st in (ref, aft):
        if st["n"] is not None:
            obs_ok &= st["n"] >= p["min_valid_obs"]
    valid = finite & nonzero & obs_ok
    valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)   # drop edge pixels
    valid_frac = float(valid.mean())
    if valid.sum() < 400:
        raise NoOverlapError("Fewer than 400 pixels have clear data on both dates. Use a larger area, a wider cloud "
                             "filter or a different season.")
    if valid_frac < 0.6:
        warnings.append(f"Only {valid_frac * 100:.0f}% of the area has clear data on both dates (clouds / no data). "
                        "Results cover that part only.")
    if W * res < 1500 or H * res < 1500:
        warnings.append(f"The area is only {W * res / 1000:.1f} x {H * res / 1000:.1f} km. A larger area (3 km or more) "
                        "gives the detector more context and a better noise estimate.")

    labels, cls_by_label, comps, S, stats = find_changes(ref["bands"], aft["bands"], valid, res, p)
    dem = [c for c in comps if c["cls"] == 1]
    new = [c for c in comps if c["cls"] == 2]

    if stats["changed_pct"] > p["max_changed_frac"] * 100:
        warnings.append(f"{stats['changed_pct']:.0f}% of the area differs between the dates. That usually means the two "
                        "composites are from different seasons or have haze / cloud residue, not that the area was rebuilt.")
    if stats["dropped_big_m2"]:
        warnings.append(f"{len(stats['dropped_big_m2'])} region(s) larger than {p['max_area_m2']:,.0f} m2 were ignored "
                        "(too large to be a building; likely haze, shadow or a field-wide colour change).")
    notes.append(f"Sentinel-2 pixels are {res:.0f} m. Individual houses cannot be seen; the polygons mark patches of "
                 f"at least {p['min_area_m2']:.0f} m2 where the built-up signal changed (new colonies, large sheds, cleared plots).")
    notes.append("Bare / fallow land and built-up land look similar at this resolution, so check every polygon on the ground "
                 "or on high-resolution imagery before using it.")

    files = {}
    cls_img = _class_img(labels, cls_by_label, valid)
    files["class_raster"] = _write_class_tif(os.path.join(out_dir, "change_class.tif"), cls_img, transform, crs)

    feats, native = [], []
    pxg = {lab: g for lab, g in _polygons(labels)}
    for c in comps:
        g_px = pxg.get(c["id"])
        if g_px is None:
            continue
        g_nat = _map_geom(g_px, lambda x, y: tuple(transform * (x, y)))
        native.append((g_nat, c))
        feats.append({"type": "Feature", "geometry": _to_wgs84(g_nat, crs),
                      "properties": {"id": c["id"], "change": CLS_NAME[c["cls"]], "area_m2": c["area_m2"],
                                     "confidence": c["confidence"], "px": _px_rings(g_px)[0] if g_px["type"] == "Polygon" else None}})
    gj = os.path.join(out_dir, "changes.geojson")
    with open(gj, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)
    files["geojson"] = gj
    files["shapefile"], files["shapefile_zip"] = _write_shapefile(native, crs, out_dir)

    bef8, aft8 = _rgb_pair(ref["bands"], aft["bands"], valid)
    files["difference"] = _diff_heatmap(S, valid, os.path.join(out_dir, "difference.png"))
    files["overlay"] = _overlay(aft8, cls_img, os.path.join(out_dir, "overlay.png"))
    files["montage"] = _montage(bef8, aft8, cls_img, comps, os.path.join(out_dir, "top_changes.png"))
    files["comparison"], panel = _comparison(bef8, aft8, cls_img, dem, new, os.path.join(out_dir, "comparison.png"))

    rel = lambda pth: os.path.relpath(pth, out_dir).replace(os.sep, "/") if pth else None
    similar = round(100.0 - stats["changed_pct"], 1)

    # ---- parts: split the scene so every part is shown zoomed in -------------------------------
    rows, cols = grid_for(W, H, res, parts_opt)
    ys_e = np.linspace(0, H, rows + 1).round().astype(int)
    xs_e = np.linspace(0, W, cols + 1).round().astype(int)
    cent = {}
    for c in comps:
        yy, xx = np.where(c["mask"])
        cent[c["id"]] = (float(yy.mean()), float(xx.mean()))
    part_list = []
    for r_i in range(rows):
        for c_i in range(cols):
            k = r_i * cols + c_i + 1
            y0, y1, x0, x1 = int(ys_e[r_i]), int(ys_e[r_i + 1]), int(xs_e[c_i]), int(xs_e[c_i + 1])
            pc = [c for c in comps if y0 <= cent[c["id"]][0] < y1 and x0 <= cent[c["id"]][1] < x1]
            pd_ = [c for c in pc if c["cls"] == 1]
            pn_ = [c for c in pc if c["cls"] == 2]
            pvalid = valid[y0:y1, x0:x1]
            no_data = bool(pvalid.sum() < 200)
            entry = {"part": k, "row": r_i + 1, "col": c_i + 1, "no_data": no_data,
                     "demolished_count": len(pd_), "demolished_area_m2": round(sum(c["area_m2"] for c in pd_), 1),
                     "new_building_count": len(pn_), "new_building_area_m2": round(sum(c["area_m2"] for c in pn_), 1),
                     "similar_percent": round(100.0 - float((np.abs(S[y0:y1, x0:x1]) >= p["z_low"])[pvalid].mean() * 100), 1) if pvalid.any() else None,
                     "grid_size": {"w": x1 - x0, "h": y1 - y0, "x0": x0, "y0": y0}}
            if rows * cols == 1:
                entry.update(comparison=rel(files["comparison"]), panel=panel,
                             shapefile=rel(files["shapefile"]), shapefile_zip=rel(files["shapefile_zip"]))
            elif not no_data:
                pdir = os.path.join(out_dir, "parts", f"part_{k}")
                os.makedirs(pdir, exist_ok=True)
                cmp_path, pnl = _comparison(bef8[y0:y1, x0:x1], aft8[y0:y1, x0:x1], cls_img[y0:y1, x0:x1], pd_, pn_,
                                            os.path.join(pdir, "comparison.png"))
                shp, shp_zip = _write_shapefile([t for t in native if t[1]["id"] in {c["id"] for c in pc}], crs, pdir)
                entry.update(comparison=rel(cmp_path), panel=pnl, shapefile=rel(shp), shapefile_zip=rel(shp_zip))
            part_list.append(entry)
    pj = os.path.join(out_dir, "parts.json")
    with open(pj, "w", encoding="utf-8") as f:
        json.dump({"grid": {"rows": rows, "cols": cols, "mode": "auto" if str(parts_opt).lower() in ("", "auto") else "manual"},
                   "parts": part_list}, f, indent=2)
    files["parts_json"] = pj

    report = {
        "status": "success",
        "sensor": "satellite",
        "building_model": "spectral_index",
        "confidence_method": "heuristic: mean change score of the region (robust z-score); not a calibrated probability",
        "input_type": "georeferenced",
        "notes": notes,
        "warnings": warnings,
        "gemini_verification": {"enabled": False, "status": "skipped",
                                "reason": "Not used for 10 m imagery: a house is smaller than one pixel, so a visual check is a guess."},
        "polygon_refine": {"enabled": False, "refined": 0, "kept_rectangle": 0},
        "overlap": {"overlap_fraction": round(valid_frac, 4), "overlap_area_m2": round(float(valid.sum()) * res * res, 1),
                    "before_pixel_size_m": res, "after_pixel_size_m": res},
        "coregistration_shift_px": [0.0, 0.0],
        "alignment": {"method": "none (both images share one Earth Engine grid)", "score": None},
        "spectral": {"thresholds": {k: p[k] for k in ("z_low", "z_high", "min_mean_z", "veg_ndvi_max", "water_mndwi_max",
                                                      "min_area_m2", "max_area_m2", "min_valid_obs")},
                     "sigma": stats["sigma"], "median_offset": stats["median"], "image_size_px": [int(W), int(H)]},
        "pixel_size_m": round(res, 3),
        "similar_percent": similar,
        "different_percent": stats["changed_pct"],
        "demolished_count": len(dem),
        "demolished_area_m2": round(sum(c["area_m2"] for c in dem), 1),
        "new_building_count": len(new),
        "new_building_area_m2": round(sum(c["area_m2"] for c in new), 1),
        "changes": [{"id": c["id"], "change": CLS_NAME[c["cls"]], "area_m2": c["area_m2"], "confidence": c["confidence"]}
                    for c in comps],
        "parts": part_list,
        "grid": {"rows": rows, "cols": cols},
        "files": files,
    }
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Built-up change between two Sentinel-2 composites (see gee_service.py)")
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--out", default="output/satellite_run")
    ap.add_argument("--min-area", type=float, default=DEFAULTS["min_area_m2"], help="smallest region in m2")
    ap.add_argument("--z-low", type=float, default=DEFAULTS["z_low"])
    ap.add_argument("--z-high", type=float, default=DEFAULTS["z_high"])
    ap.add_argument("--parts", default="auto", help="auto, or number of parts (1 = no split)")
    a = ap.parse_args()
    r = detect_satellite_changes(a.before, a.after, a.out, min_area_m2=a.min_area, z_low=a.z_low, z_high=a.z_high, parts=a.parts)
    print(json.dumps({k: r[k] for k in ("demolished_count", "demolished_area_m2", "new_building_count",
                                        "new_building_area_m2", "similar_percent", "warnings")}, indent=2))