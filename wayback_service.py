"""High-resolution imagery by year from Esri World Imagery Wayback (about 0.3 - 0.6 m per pixel in most cities).

Same job as gee_service.py, but the images are sharp enough for building_change.py (the drone / screenshot
pipeline): give latitude, longitude, area and a year -> get a georeferenced RGB GeoTIFF in a metric UTM CRS.

How it works
    1. waybackconfig.json (published by Esri) lists every release of the World Imagery basemap with its date.
    2. For a year we pick the release closest to a target date (default mid-February = dry, clear season).
    3. The 256 x 256 px web-map tiles covering the area are downloaded, stitched, cropped to the exact square and
       re-projected from Web Mercator (which stretches areas by 1/cos(latitude), about 9 % at Ranchi) to UTM,
       so the m2 values in the reports are true ground areas.

THINGS YOU MUST KNOW
    * TERMS OF USE.  The imagery belongs to Esri and its providers and is covered by the Esri Master Agreement /
      Terms of Use.  Esri says the plain World Imagery layer is not meant for exporting tiles; check with Esri
      or your office GIS / IT team that automatic download is allowed for your use.  Keep the attribution.
    * A release date is the date the BASEMAP was published, not the date the photo was taken.  The real capture
      date differs by place.  Read it in the Wayback app (livingatlas.arcgis.com/wayback) for your ward.
    * Releases are chained: if nothing was re-photographed near you between two releases, both years return the
      SAME picture.  download_wayback_image() returns a content hash so the caller can detect that and stop.
    * Different years often come from different cameras / seasons / sun angles.  Expect some false changes;
      every polygon needs a visual check.
    * Not run against the live Esri servers while writing this file (no internet in the build environment).
      The tile maths and stitching were tested with a fake tile server; try it once on your machine.
"""
import datetime as _dt
import hashlib
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

try:
    import requests
except ImportError:          # pragma: no cover
    requests = None

CONFIG_URL = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
TILE_URL = ("https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/"
            "GoogleMapsCompatible/MapServer/tile/{rel}/{z}/{y}/{x}")
ATTRIBUTION = "Esri, Maxar, Earthstar Geographics, and the GIS User Community (World Imagery Wayback)"

TILE_PX = 256
ORIGIN = 20037508.342789244          # half the width of the Web Mercator world, metres
MAX_AREA_KM = 4.0
MAX_TILES = 3000                      # per image; at zoom 18 that is a 4 km square at 23 N
MAX_MISSING_FRAC = 0.15
class NoTilesError(RuntimeError):
    """The server has no (usable) imagery for this release / zoom / place."""


HEADERS = {"User-Agent": "gis-ai-change-detection/1.0 (municipal ward change screening)"}


# ----------------------------------------------------------------------------
# releases
# ----------------------------------------------------------------------------
def list_releases(get_json=None, timeout=30):
    """[(date, release_number, title)] sorted by date, from Esri's waybackconfig.json."""
    if get_json is None:
        if requests is None:
            raise RuntimeError("The 'requests' package is not installed. Run: pip install requests")
        r = requests.get(CONFIG_URL, headers=HEADERS, timeout=timeout)
        r.raise_for_status()
        cfg = r.json()
    else:
        cfg = get_json()
    out = []
    for key, item in cfg.items():
        title = str((item or {}).get("itemTitle", ""))
        m = re.search(r"(\d{4}-\d{2}-\d{2})", title)
        if not m:
            continue
        try:
            out.append((_dt.date.fromisoformat(m.group(1)), int(key), title))
        except ValueError:
            continue
    if not out:
        raise RuntimeError("waybackconfig.json had no usable releases (format changed?).")
    return sorted(out)


def pick_release(releases, year, month=2):
    """Release whose date is closest to the 15th of `month` of `year`."""
    target = _dt.date(int(year), int(month), 15)
    today = _dt.date.today()
    usable = [r for r in releases if r[0] <= today]
    return min(usable, key=lambda r: abs((r[0] - target).days))


# ----------------------------------------------------------------------------
# tile maths (Web Mercator / "Google" tiling)
# ----------------------------------------------------------------------------
def lonlat_to_merc(lon, lat):
    x = lon * ORIGIN / 180.0
    y = math.log(math.tan((90.0 + lat) * math.pi / 360.0)) * ORIGIN / math.pi
    return x, y


def merc_resolution(zoom):
    """Metres per pixel (in Mercator metres) at a zoom level."""
    return 2 * ORIGIN / (TILE_PX * (2 ** zoom))


def _is_placeholder(img):
    """Esri sometimes answers 200 with a flat grey 'Map data not yet available' tile instead of a 404."""
    f = img.astype(np.float32)
    m = f.reshape(-1, 3).mean(0)
    return bool(f.std() < 2.0 and abs(m[0] - m[1]) < 6 and abs(m[1] - m[2]) < 6 and 90 < m.mean() < 250)


def _fetch_tile(session, rel, z, x, y, retries=3, timeout=30):
    """RGB uint8 tile or None if the server has no tile there."""
    url = TILE_URL.format(rel=rel, z=z, y=y, x=x)
    last = None
    for _ in range(retries):
        try:
            r = session.get(url, headers=HEADERS, timeout=timeout)
            if r.status_code in (400, 404):
                return None
            r.raise_for_status()
            img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return None
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return None if _is_placeholder(img) else img
        except Exception as exc:               # network hiccup: try again
            last = exc
    raise RuntimeError(f"Tile {z}/{y}/{x} of release {rel} could not be downloaded: {last}")


# ----------------------------------------------------------------------------
# mosaic (no file I/O, so it can be tested without rasterio or the internet)
# ----------------------------------------------------------------------------
def build_mosaic(latitude, longitude, area_km, release, zoom, fetch, workers=8):
    """Download + stitch + crop.  fetch(rel, z, x, y) -> RGB uint8 (256,256,3) or None.

    Returns (rgb HxWx3 uint8, (xmin, ymin, xmax, ymax) in Web Mercator metres, info dict).
    """
    lat = float(latitude)
    stretch = 1.0 / math.cos(math.radians(lat))          # Mercator metres per ground metre
    half = area_km * 500.0 * stretch
    cx, cy = lonlat_to_merc(float(longitude), lat)
    res = merc_resolution(zoom)
    x0, x1, y0, y1 = cx - half, cx + half, cy - half, cy + half

    span = TILE_PX * res
    tx0, tx1 = int(math.floor((x0 + ORIGIN) / span)), int(math.floor((x1 + ORIGIN) / span))
    ty0, ty1 = int(math.floor((ORIGIN - y1) / span)), int(math.floor((ORIGIN - y0) / span))
    n_x, n_y = tx1 - tx0 + 1, ty1 - ty0 + 1
    if n_x * n_y > MAX_TILES:
        raise ValueError(f"{n_x * n_y} tiles would be needed (limit {MAX_TILES}). Use a smaller area or a lower zoom.")

    coords = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
    ctx, cty = int(math.floor((cx + ORIGIN) / span)), int(math.floor((ORIGIN - cy) / span))
    if fetch(release, zoom, ctx, cty) is None:         # one request tells us if this zoom exists here at all
        raise NoTilesError(f"Wayback release {release} has no imagery at zoom {zoom} here.")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tiles = list(pool.map(lambda c: fetch(release, zoom, c[0], c[1]), coords))

    big = np.zeros((n_y * TILE_PX, n_x * TILE_PX, 3), np.uint8)
    missing = 0
    for (tx, ty), t in zip(coords, tiles):
        if t is None or t.shape[:2] != (TILE_PX, TILE_PX):
            missing += 1
            continue
        r0, c0 = (ty - ty0) * TILE_PX, (tx - tx0) * TILE_PX
        big[r0:r0 + TILE_PX, c0:c0 + TILE_PX] = t[..., :3]
    if missing == len(coords):
        raise NoTilesError(f"Wayback release {release} has no imagery at zoom {zoom} here.")
    if missing / len(coords) > MAX_MISSING_FRAC:
        raise NoTilesError(f"{missing} of {len(coords)} tiles are missing at zoom {zoom}.")

    left, top = -ORIGIN + tx0 * span, ORIGIN - ty0 * span
    c_a, c_b = int(round((x0 - left) / res)), int(round((x1 - left) / res))
    r_a, r_b = int(round((top - y1) / res)), int(round((top - y0) / res))
    rgb = np.ascontiguousarray(big[r_a:r_b, c_a:c_b])
    bounds = (left + c_a * res, top - r_b * res, left + c_b * res, top - r_a * res)
    info = {"tiles": len(coords), "missing_tiles": missing, "mercator_res_m": res,
            "ground_res_m": res / stretch, "width_px": rgb.shape[1], "height_px": rgb.shape[0],
            "content_hash": hashlib.sha1(rgb.tobytes()).hexdigest()}
    return rgb, bounds, info


def mosaic_with_fallback(latitude, longitude, area_km, release, zoom, min_zoom, fetch):
    """Try `zoom`, then lower zooms down to `min_zoom`.  Returns (rgb, bounds, info, zoom_used, skipped_zooms)."""
    skipped = []
    for z in range(int(zoom), int(min_zoom) - 1, -1):
        try:
            rgb, bounds, info = build_mosaic(latitude, longitude, area_km, release, z, fetch)
            return rgb, bounds, info, z, skipped
        except NoTilesError:
            skipped.append(z)
    raise NoTilesError(f"Release {release} has no imagery here at zoom {min_zoom}-{zoom}.")


def probe(latitude, longitude, year, month=2, zooms=range(13, 20), session=None):
    """Print what the server answers for the centre tile at each zoom (for troubleshooting)."""
    sess = session or requests.Session()
    rels = list_releases()
    picks = [pick_release(rels, year, month), rels[-1]]
    cx, cy = lonlat_to_merc(float(longitude), float(latitude))
    for date, rel, _ in picks:
        print(f"--- release {rel} ({date})")
        for z in zooms:
            span = TILE_PX * merc_resolution(z)
            x, y = int((cx + ORIGIN) // span), int((ORIGIN - cy) // span)
            url = TILE_URL.format(rel=rel, z=z, y=y, x=x)
            try:
                r = sess.get(url, headers=HEADERS, timeout=30)
                img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR) if r.status_code == 200 else None
                note = ""
                if img is not None:
                    note = f"decoded {img.shape[1]}x{img.shape[0]} std={img.std():.1f} placeholder={_is_placeholder(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))}"
                print(f"zoom {z}: HTTP {r.status_code} {r.headers.get('Content-Type', '')} {len(r.content)} bytes {note}")
            except Exception as exc:
                print(f"zoom {z}: ERROR {exc}")


def scan(latitude, longitude, from_year=2014, zooms=(18, 17), raw_get=None, workers=8):
    """For every Wayback release: highest zoom that exists at this place, and whether the picture really changed.

    Prints one line per release.  'NEW' = the centre tile differs from the previous release (a real new photo),
    'same' = nothing was re-photographed (so that release is useless for change detection).
    raw_get(rel, z, x, y) -> bytes or None; defaults to a plain HTTP download.
    """
    if raw_get is None:
        sess = requests.Session()

        def raw_get(rel, z, x, y):
            r = sess.get(TILE_URL.format(rel=rel, z=z, y=y, x=x), headers=HEADERS, timeout=30)
            return r.content if r.status_code == 200 else None
    cx, cy = lonlat_to_merc(float(longitude), float(latitude))

    def tile_xy(z):
        span = TILE_PX * merc_resolution(z)
        return int((cx + ORIGIN) // span), int((ORIGIN - cy) // span)

    def one(item):
        date, rel, _ = item
        for z in zooms:
            x, y = tile_xy(z)
            try:
                data = raw_get(rel, z, x, y)
            except Exception:
                data = None
            if data:
                return date, rel, z, hashlib.md5(data).hexdigest()[:8]
        return date, rel, None, "-"

    rels = [r for r in list_releases() if r[0].year >= from_year]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, rels))
    prev, out = {}, []
    for date, rel, z, h in rows:
        status = "no imagery" if z is None else ("NEW " if prev.get(z) != h else "same")
        if z is not None:
            prev[z] = h
        out.append((date, rel, z, h, status))
        print(f"{date}  release {rel:<6}  zoom {z if z else '-'}  tile {h}  {status}")
    return out


# ----------------------------------------------------------------------------
# GeoTIFF in UTM (needs rasterio, which the project already uses)
# ----------------------------------------------------------------------------
def utm_epsg(latitude, longitude):
    zone = max(1, min(60, int((float(longitude) + 180.0) // 6) + 1))
    return (32600 if float(latitude) >= 0 else 32700) + zone


def write_utm_geotiff(rgb, bounds, ground_res_m, latitude, longitude, output_path):
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.warp import calculate_default_transform, reproject, Resampling

    epsg = utm_epsg(latitude, longitude)
    h, w = rgb.shape[:2]
    xmin, ymin, xmax, ymax = bounds
    src_tr = from_bounds(xmin, ymin, xmax, ymax, w, h)
    dst_tr, dw, dh = calculate_default_transform("EPSG:3857", f"EPSG:{epsg}", w, h,
                                                 left=xmin, bottom=ymin, right=xmax, top=ymax,
                                                 resolution=ground_res_m)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with rasterio.open(output_path, "w", driver="GTiff", height=dh, width=dw, count=3, dtype="uint8",
                       crs=f"EPSG:{epsg}", transform=dst_tr, compress="deflate", nodata=0) as dst:
        for b in range(3):
            out = np.zeros((dh, dw), np.uint8)
            reproject(rgb[..., b], out, src_transform=src_tr, src_crs="EPSG:3857",
                      dst_transform=dst_tr, dst_crs=f"EPSG:{epsg}", resampling=Resampling.bilinear)
            dst.write(out, b + 1)
    return epsg, (dw, dh)


# ----------------------------------------------------------------------------
# public entry point (mirrors gee_service.download_sentinel2_composite)
# ----------------------------------------------------------------------------
def download_wayback_image(latitude, longitude, year, output_path, area_km=2.0, zoom=18, month=2,
                           releases=None, fetch=None, min_zoom=16):
    """Download the Wayback imagery of `year` around (latitude, longitude) as a georeferenced RGB GeoTIFF."""
    latitude, longitude, year, area_km, zoom = float(latitude), float(longitude), int(year), float(area_km), int(zoom)
    if not -85 <= latitude <= 85:
        raise ValueError("Latitude must be between -85 and 85.")
    if not -180 <= longitude <= 180:
        raise ValueError("Longitude must be between -180 and 180.")
    if not 2014 <= year <= _dt.date.today().year:
        raise ValueError("Year must be between 2014 (first Wayback release) and this year.")
    if not 0.2 <= area_km <= MAX_AREA_KM:
        raise ValueError(f"area_km must be between 0.2 and {MAX_AREA_KM:g}.")
    if not 15 <= zoom <= 19:
        raise ValueError("zoom must be between 15 and 19 (18 = about 0.55 m per pixel at 23 N).")

    rels = releases or list_releases()
    date, rel, title = pick_release(rels, year, month)

    own_session = None
    if fetch is None:
        if requests is None:
            raise RuntimeError("The 'requests' package is not installed. Run: pip install requests")
        own_session = requests.Session()
        fetch = lambda r, z, x, y: _fetch_tile(own_session, r, z, x, y)
    try:
        rgb, bounds, info, zoom_used, skipped = mosaic_with_fallback(
            latitude, longitude, area_km, rel, zoom, min(int(min_zoom), zoom), fetch)
    finally:
        if own_session is not None:
            own_session.close()

    epsg, (w, h) = write_utm_geotiff(rgb, bounds, info["ground_res_m"], latitude, longitude, output_path)

    warnings = [
        f"Release {date.isoformat()} is the date the basemap was published, not the photo date. Check the real "
        "capture date in the Wayback app before relying on this year.",
        "Imagery: " + ATTRIBUTION + ". Use is subject to Esri's terms.",
    ]
    if abs((date - _dt.date(year, month, 15)).days) > 200:
        warnings.append(f"The closest Wayback release to {year} is {date.isoformat()}: that is far from the year you asked for.")
    if skipped:
        warnings.append(f"No imagery at zoom {', '.join(map(str, skipped))} for this place and year; used zoom {zoom_used} "
                        f"({info['ground_res_m']:.2f} m per pixel). Small buildings may not be visible.")
    if info["missing_tiles"]:
        warnings.append(f"{info['missing_tiles']} of {info['tiles']} tiles were missing and are black.")
    return {
        "status": "success", "year": year, "release_date": date.isoformat(), "release_number": rel,
        "release_title": title, "zoom": zoom_used, "zoom_requested": zoom, "pixel_size_m": round(info["ground_res_m"], 3),
        "crs": f"EPSG:{epsg}", "size_px": [w, h], "tiles": info["tiles"], "missing_tiles": info["missing_tiles"],
        "content_hash": info["content_hash"], "output_path": os.path.abspath(output_path),
        "attribution": ATTRIBUTION, "warnings": warnings,
        "message": "Wayback imagery downloaded locally.",
    }


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(description="Download Esri Wayback imagery for one year (GeoTIFF, UTM)")
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--year", type=int)
    ap.add_argument("--area-km", type=float, default=2.0)
    ap.add_argument("--zoom", type=int, default=18)
    ap.add_argument("--out", default="wayback.tif")
    ap.add_argument("--list", action="store_true", help="only list the available release dates")
    ap.add_argument("--scan", action="store_true", help="list every release: best zoom here and whether the picture is new")
    ap.add_argument("--from-year", type=int, default=2017)
    ap.add_argument("--diagnose", action="store_true", help="show what the server answers for this place, per zoom level")
    ap.add_argument("--min-zoom", type=int, default=16, help="lowest zoom to fall back to (16 = about 2 m per pixel)")
    a = ap.parse_args()
    if a.scan:
        scan(a.lat, a.lon, a.from_year)
    elif a.diagnose:
        probe(a.lat, a.lon, a.year)
    elif a.list:
        for d, n, t in list_releases():
            print(d, n)
    else:
        print(json.dumps(download_wayback_image(a.lat, a.lon, a.year, a.out, a.area_km, a.zoom, min_zoom=a.min_zoom), indent=2))