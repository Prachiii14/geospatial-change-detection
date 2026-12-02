"""Adaptive per-part outputs for the Sentinel-2 detector report.

This post-processing module does not alter the detector or upload route. Call
build_adaptive_parts(before_tif, after_tif, output_dir, report) after
satellite_change.detect_satellite_changes() and before db.save_run().
"""
from __future__ import annotations
import json
import math
import os
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window


def _grid(width, height, resolution_m, target_m=700.0, max_parts=36, min_side_px=80):
    """Choose a balanced grid based on ground dimensions and a maximum tile count."""
    target_px = max(min_side_px, int(round(float(target_m) / max(float(resolution_m), 1e-6))))
    cols = max(1, int(math.ceil(width / target_px)))
    rows = max(1, int(math.ceil(height / target_px)))
    while rows * cols > max_parts:
        # Reduce the split that makes the current cells more elongated.
        cell_w, cell_h = width / cols, height / rows
        if cols > 1 and (rows == 1 or cell_w >= cell_h):
            cols -= 1
        elif rows > 1:
            rows -= 1
        else:
            break
    # Never create tiny strips where avoidable.
    while cols > 1 and width / cols < min_side_px:
        cols -= 1
    while rows > 1 and height / rows < min_side_px:
        rows -= 1
    return rows, cols


def _read_rgb(path, window):
    with rasterio.open(path) as src:
        count = src.count
        if count >= 3:
            # GEE stack is B2, B3, B4, B8, B11, N. Display true colour as B4/B3/B2.
            indexes = [3, 2, 1] if count >= 5 else [1, 2, 3]
            arr = src.read(indexes, window=window).astype(np.float32)
        else:
            one = src.read(1, window=window).astype(np.float32)
            arr = np.stack([one, one, one], axis=0)
    # Percentile stretch per channel; stable on masked/constant windows.
    out = np.zeros_like(arr, dtype=np.uint8)
    for i in range(3):
        band = arr[i]
        finite = np.isfinite(band)
        if not finite.any():
            continue
        lo, hi = np.percentile(band[finite], [2, 98])
        if hi <= lo:
            hi = lo + 1.0
        out[i] = np.clip((band - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    return np.moveaxis(out, 0, -1)[:, :, ::-1].copy()  # RGB -> OpenCV BGR


def _write_comparison(before_path, after_path, class_path, window, out_path, title):
    import cv2
    bef = _read_rgb(before_path, window)
    aft = _read_rgb(after_path, window)
    with rasterio.open(class_path) as src:
        cls = src.read(1, window=window)
    overlay = aft.copy()
    # Red=demolished; blue=construction/new building.
    overlay[cls == 1] = (0.55 * overlay[cls == 1] + 0.45 * np.array([0, 0, 255])).astype(np.uint8)
    overlay[cls == 2] = (0.55 * overlay[cls == 2] + 0.45 * np.array([255, 100, 0])).astype(np.uint8)
    h, w = bef.shape[:2]
    banner = np.full((34, w * 3, 3), 35, np.uint8)
    panels = [bef, aft, overlay]
    labels = ["PREVIOUS", "CURRENT", "CHANGES (RED=DEMOLISHED, BLUE=NEW)"]
    for i, label in enumerate(labels):
        cv2.putText(banner, label, (i * w + 8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    image = np.vstack([banner, np.hstack(panels)])
    cv2.imwrite(str(out_path), image)


def _read_features(report, class_path):
    files = report.get("files") or {}
    geojson_path = files.get("geojson")
    if geojson_path and os.path.isfile(geojson_path):
        try:
            with open(geojson_path, encoding="utf-8") as f:
                return json.load(f).get("features", [])
        except Exception:
            pass
    return []


def _make_part_shapefile(features, out_dir):
    """Write a part shapefile from GeoJSON features using pyshp; preserve WGS84 geometry."""
    if not features:
        return None, None
    try:
        import shapefile
    except ImportError:
        return None, None
    shp_dir = Path(out_dir) / "shapefile"
    shp_dir.mkdir(parents=True, exist_ok=True)
    base = shp_dir / "changes"
    writer = shapefile.Writer(str(base), shapeType=shapefile.POLYGON)
    writer.field("ID", "N", 10, 0)
    writer.field("CHANGE", "C", 24)
    writer.field("AREA_M2", "N", 14, 1)
    writer.field("CONF", "N", 8, 3)
    for feature in features:
        geom = feature.get("geometry") or {}
        props = feature.get("properties") or {}
        if geom.get("type") != "Polygon":
            continue
        rings = geom.get("coordinates") or []
        if not rings:
            continue
        writer.poly(rings)
        writer.record(int(props.get("id", 0) or 0), str(props.get("change", "unknown"))[:24],
                      float(props.get("area_m2", 0) or 0), float(props.get("confidence", 0) or 0))
    writer.close()
    (Path(str(base) + ".prj")).write_text(
        'GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],'
        'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]', encoding="utf-8")
    (Path(str(base) + ".cpg")).write_text("UTF-8", encoding="ascii")
    zip_path = shp_dir / "changes_shapefile.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
            p = Path(str(base) + ext)
            if p.exists():
                archive.write(p, "changes" + ext)
    return str(base) + ".shp", str(zip_path)


def build_adaptive_parts(before_path, after_path, output_dir, report, *, target_m=700.0,
                         max_parts=36, min_side_px=80):
    """Generate adaptive per-part comparisons and shapefiles, updating report['parts'].

    The class raster is the authoritative detector output. This function does not
    rerun detection or invent changes; it only splits the valid raster extent into
    tiles and assigns each detected feature to the tile containing its centroid.
    """
    files = report.get("files") or {}
    class_path = files.get("class_raster")
    if not class_path or not os.path.isfile(class_path):
        report.setdefault("warnings", []).append("Adaptive parts skipped: class_raster was not present in detector report.")
        return report
    out = Path(output_dir)
    parts_root = out / "parts"
    parts_root.mkdir(parents=True, exist_ok=True)
    with rasterio.open(class_path) as cls_src:
        width, height = cls_src.width, cls_src.height
        transform, crs = cls_src.transform, cls_src.crs
        res = max(abs(transform.a), abs(transform.e))
        cls = cls_src.read(1)
        valid = cls_src.read_masks(1) > 0
        # If the class raster has no mask, zero means unchanged/no change.
        valid = valid & (cls >= 0)
    rows, cols = _grid(width, height, res, target_m=target_m, max_parts=max_parts, min_side_px=min_side_px)
    x_edges = np.linspace(0, width, cols + 1).round().astype(int)
    y_edges = np.linspace(0, height, rows + 1).round().astype(int)
    features = _read_features(report, class_path)
    # Transform feature centroids from WGS84 into the raster CRS to assign exactly one part.
    from rasterio.warp import transform as transform_coords
    try:
        from shapely.geometry import shape
        from shapely.ops import transform as shp_transform
        from pyproj import Transformer
        to_raster = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    except Exception:
        shape = None
        to_raster = None
    parts = []
    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        x0, x1 = int(x_edges[c]), int(x_edges[c + 1])
        y0, y1 = int(y_edges[r]), int(y_edges[r + 1])
        w, h = max(0, x1 - x0), max(0, y1 - y0)
        win = Window(x0, y0, w, h)
        local_cls = cls[y0:y1, x0:x1]
        local_valid = valid[y0:y1, x0:x1]
        dem_count = int(np.count_nonzero((local_cls == 1) & local_valid))
        new_count = int(np.count_nonzero((local_cls == 2) & local_valid))
        part_dir = parts_root / f"part_{idx + 1}"
        part_dir.mkdir(parents=True, exist_ok=True)
        part_features = []
        for feature in features:
            geom = feature.get("geometry") or {}
            if not geom:
                continue
            try:
                if shape is not None and to_raster is not None:
                    g = shp_transform(to_raster, shape(geom))
                    cx, cy = g.centroid.x, g.centroid.y
                    px, py = (~transform) * (cx, cy)
                else:
                    # Without shapely, use geometry bbox centre after WGS84->raster conversion.
                    coords = geom.get("coordinates", [[]])[0]
                    if not coords:
                        continue
                    lon = sum(float(p[0]) for p in coords) / len(coords)
                    lat = sum(float(p[1]) for p in coords) / len(coords)
                    if crs and crs.to_epsg() != 4326:
                        xx, yy = transform_coords("EPSG:4326", crs, [lon], [lat])
                        px, py = (~transform) * (xx[0], yy[0])
                    else:
                        px, py = (~transform) * (lon, lat)
                if x0 <= px < x1 and y0 <= py < y1:
                    part_features.append(feature)
            except Exception:
                continue
        shp, shp_zip = _make_part_shapefile(part_features, part_dir)
        cmp_path = part_dir / "comparison.png"
        _write_comparison(before_path, after_path, class_path, win, cmp_path, f"PART {idx + 1}")
        # Pixel area statistics are deliberately labelled pixel-derived; use detector report's
        # per-feature areas for the part-level area to avoid assuming all pixels are valid.
        dem_area = sum(float((f.get("properties") or {}).get("area_m2", 0) or 0)
                       for f in part_features if str((f.get("properties") or {}).get("change", "")).lower() in ("demolished", "demolition"))
        new_area = sum(float((f.get("properties") or {}).get("area_m2", 0) or 0)
                       for f in part_features if str((f.get("properties") or {}).get("change", "")).lower() in ("new_building", "new building", "new"))
        part = {
            "part": idx + 1, "row": r + 1, "col": c + 1,
            "no_data": bool(local_valid.sum() < 10),
            "demolished_count": sum(1 for f in part_features if str((f.get("properties") or {}).get("change", "")).lower() in ("demolished", "demolition")),
            "demolished_area_m2": round(dem_area, 1),
            "new_building_count": sum(1 for f in part_features if str((f.get("properties") or {}).get("change", "")).lower() in ("new_building", "new building", "new")),
            "new_building_area_m2": round(new_area, 1),
            "similar_percent": round(float(np.count_nonzero(local_valid & (local_cls == 0)) / max(1, np.count_nonzero(local_valid)) * 100), 1),
            "comparison": os.path.relpath(cmp_path, out).replace(os.sep, "/"),
            "shapefile": os.path.relpath(shp, out).replace(os.sep, "/") if shp else None,
            "shapefile_zip": os.path.relpath(shp_zip, out).replace(os.sep, "/") if shp_zip else None,
        }
        parts.append(part)
    parts_json = out / "parts.json"
    parts_json.write_text(json.dumps({"grid": {"rows": rows, "cols": cols, "mode": "adaptive", "target_m": target_m}, "parts": parts}, indent=2), encoding="utf-8")
    files["parts_json"] = str(parts_json)
    report["files"] = files
    report["parts"] = parts
    report.setdefault("adaptive_parts", {}).update({"rows": rows, "cols": cols, "count": len(parts), "target_m": target_m, "max_parts": max_parts})
    return report
