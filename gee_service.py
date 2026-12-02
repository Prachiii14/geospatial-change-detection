"""Sentinel-2 download from Google Earth Engine for building / built-up change detection.

What changed compared with the first version (and why):

* Bands: B2, B3, B4 (visible) + B8 (NIR) + B11 (SWIR1) + N (number of clear observations).
  NIR and SWIR are needed for vegetation and built-up indices; RGB alone cannot separate a new roof
  from a harvested field.  N tells the detector which pixels were never seen clearly.
* Season: both dates are built from the SAME season window (default: winter, Nov-Feb).  The old code
  used the whole calendar year, so a partly finished current year (monsoon included) was compared with a
  full previous year, which makes almost everything look "changed".
* Area: default 3 km (about 300 x 300 pixels).  50 x 50 pixels (0.5 km) leaves nothing to analyse.
* Grid: the request region is a rectangle in the UTM zone itself, snapped to the 10 m grid.  Both dates
  therefore have exactly the same pixel grid (no black wedges at the edges, no re-alignment needed).
* UTM zone is computed from the longitude.  The old rule (EPSG:32645 for 83-90 E) was wrong for 84 E
  and below and for every place outside eastern India.
"""
import datetime as _dt
import io
import os
import zipfile

import requests

try:                      # Earth Engine is only needed when this module is actually used
    import ee
except ImportError:       # pragma: no cover
    ee = None


DEFAULT_PROJECT = "forward-script-512605-f8"
S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
BANDS = ["B2", "B3", "B4", "B8", "B11"]       # blue, green, red, NIR, SWIR1
OUT_BANDS = BANDS + ["N"]                      # N = clear observations per pixel
PIXEL_M = 10
MAX_AREA_KM = 10.0                              # 1000 x 1000 px x 6 bands x 2 bytes = 12 MB (EE limit is 32 MB)
SEASONS = ("winter", "summer", "postmonsoon", "full_year")


def initialize_gee():
    """Initialize Google Earth Engine."""
    if ee is None:
        raise RuntimeError("The 'earthengine-api' package is not installed. Run: pip install earthengine-api")
    try:
        ee.Initialize(project=os.getenv("EE_PROJECT", DEFAULT_PROJECT))
    except Exception as exc:
        raise RuntimeError(
            "Google Earth Engine initialization failed. "
            f"Details: {exc}"
        ) from exc


def utm_epsg(latitude, longitude):
    """EPSG code of the UTM zone that contains the point (WGS84)."""
    zone = int((float(longitude) + 180.0) // 6) + 1
    zone = max(1, min(60, zone))
    return (32600 if float(latitude) >= 0 else 32700) + zone


def season_window(year, season="winter", today=None):
    """Return (start_date, end_date_exclusive, label, incomplete) for one year and season.

    winter       Nov 1 of (year-1) to Mar 1 of year      dry, clear sky, fewest crop changes
    summer       Mar 1 to Jun 1 of year                  pre-monsoon, hot and dusty, many fallow fields
    postmonsoon  Oct 1 to Dec 1 of year
    full_year    Jan 1 to Jan 1 of year+1                mixes all seasons; use only if nothing else works
    """
    year = int(year)
    today = today or _dt.date.today()
    if season == "winter":
        start, end = _dt.date(year - 1, 11, 1), _dt.date(year, 3, 1)
    elif season == "summer":
        start, end = _dt.date(year, 3, 1), _dt.date(year, 6, 1)
    elif season == "postmonsoon":
        start, end = _dt.date(year, 10, 1), _dt.date(year, 12, 1)
    elif season == "full_year":
        start, end = _dt.date(year, 1, 1), _dt.date(year + 1, 1, 1)
    else:
        raise ValueError(f"season must be one of {', '.join(SEASONS)}")
    if start >= today:
        raise ValueError(f"The {season} window for {year} ({start} to {end}) has not started yet.")
    incomplete = end > today + _dt.timedelta(days=1)
    if incomplete:
        end = today + _dt.timedelta(days=1)
    return start.isoformat(), end.isoformat(), f"{season} {year}", incomplete


def _utm_region(latitude, longitude, area_km, epsg):
    """Square region (area_km x area_km) in UTM metres, snapped to the 10 m grid.

    Returns (ee.Geometry, (x0, y0, x1, y1)).  Falls back to a lon/lat box if the UTM
    conversion is not available.
    """
    half = area_km * 500.0
    try:
        from rasterio.warp import transform as _tx
        xs, ys = _tx("EPSG:4326", f"EPSG:{epsg}", [float(longitude)], [float(latitude)])
        cx, cy = xs[0], ys[0]
        snap = lambda v: round(v / PIXEL_M) * PIXEL_M
        x0, x1 = snap(cx - half), snap(cx + half)
        y0, y1 = snap(cy - half), snap(cy + half)
        geom = ee.Geometry.Rectangle([x0, y0, x1, y1], proj=f"EPSG:{epsg}", geodesic=False)
        return geom, (x0, y0, x1, y1)
    except Exception:
        point = ee.Geometry.Point([float(longitude), float(latitude)])
        return point.buffer(half).bounds(), None


def download_sentinel2_composite(
    latitude: float,
    longitude: float,
    year: int,
    output_path: str,
    area_km: float = 3.0,
    cloud_percentage: int = 60,
    season: str = "winter",
):
    """Download a cloud-masked, season-matched Sentinel-2 median composite as a 6-band GeoTIFF.

    Bands (uint16): B2, B3, B4, B8, B11 = surface reflectance x 10000, N = clear observations.
    area_km is the width and height of the square area (max 10).
    cloud_percentage is only a coarse scene filter; the real cloud removal is done per pixel (SCL).
    """
    latitude = float(latitude)
    longitude = float(longitude)
    year = int(year)
    area_km = float(area_km)
    cloud_percentage = int(cloud_percentage)

    if not -90 <= latitude <= 90:
        raise ValueError("Latitude must be between -90 and 90.")
    if not -180 <= longitude <= 180:
        raise ValueError("Longitude must be between -180 and 180.")
    if not 2017 <= year <= 2100:
        raise ValueError("Year must be 2017 or later (Sentinel-2 surface reflectance is not available earlier).")
    if not 0.3 <= area_km <= MAX_AREA_KM:
        raise ValueError(f"area_km must be between 0.3 and {MAX_AREA_KM:g}.")
    if not 0 <= cloud_percentage <= 100:
        raise ValueError("cloud_percentage must be between 0 and 100.")

    start, end, label, incomplete = season_window(year, season)
    initialize_gee()

    epsg = utm_epsg(latitude, longitude)
    region, utm_box = _utm_region(latitude, longitude, area_km, epsg)

    collection = (
        ee.ImageCollection(S2_COLLECTION)
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", cloud_percentage))
    )
    image_count = int(collection.size().getInfo())
    if image_count == 0:
        raise RuntimeError(
            f"No Sentinel-2 images found for {label} ({start} to {end}) with scene cloud <= "
            f"{cloud_percentage}%. Increase the cloud percentage or choose another season. "
            "(Sentinel-2 surface-reflectance coverage is patchy before Dec 2018, so use 2020 or later for reliable results.)"
        )

    def mask_clouds(image):
        scl = image.select("SCL")
        # 0 no data, 1 saturated, 3 cloud shadow, 8/9 cloud, 10 cirrus, 11 snow
        bad = (scl.eq(0).Or(scl.eq(1)).Or(scl.eq(3)).Or(scl.eq(8))
               .Or(scl.eq(9)).Or(scl.eq(10)).Or(scl.eq(11)))
        return image.updateMask(bad.Not()).select(BANDS)

    masked = collection.map(mask_clouds)
    median = masked.median()
    clear_count = masked.select("B4").count().rename("N")
    composite = (
        median.addBands(clear_count)
        .select(OUT_BANDS)
        .clip(region)
        .unmask(0)
        .toUint16()
    )

    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Direct download (no Google Drive).  Same region + crs + scale for every date, so the pixel
    # grid is identical for before and after.
    download_url = composite.getDownloadURL({
        "name": f"sentinel2_{year}",
        "region": region,
        "scale": PIXEL_M,
        "crs": f"EPSG:{epsg}",
        "format": "GEO_TIFF",
        "filePerBand": False,
    })

    response = requests.get(download_url, timeout=(30, 600))
    response.raise_for_status()
    content = response.content

    # Earth Engine may return a ZIP containing the GeoTIFF.
    if zipfile.is_zipfile(io.BytesIO(content)):
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            tif_files = [
                n for n in archive.namelist()
                if n.lower().endswith((".tif", ".tiff")) and not n.endswith("/")
            ]
            if not tif_files:
                raise RuntimeError("Earth Engine returned a ZIP without a GeoTIFF.")
            with archive.open(tif_files[0]) as source, open(output_path, "wb") as destination:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    destination.write(chunk)
    else:
        with open(output_path, "wb") as destination:
            destination.write(content)

    if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
        raise RuntimeError("The downloaded GeoTIFF is missing or empty.")

    warnings = []
    if image_count < 3:
        warnings.append(
            f"Only {image_count} Sentinel-2 image(s) found for {label}. A composite of so few scenes is noisy; "
            "try a wider cloud filter or another season."
        )
    if incomplete:
        warnings.append(
            f"{label} is not finished yet (data only up to {end}). Compare it with the same part of the "
            "previous year only if both windows are similar in length."
        )

    return {
        "status": "success",
        "year": year,
        "season": season,
        "window": {"start": start, "end_exclusive": end, "label": label, "incomplete": incomplete},
        "image_count": image_count,
        "crs": f"EPSG:{epsg}",
        "utm_box": utm_box,
        "bands": OUT_BANDS,
        "output_path": output_path,
        "file_size_bytes": os.path.getsize(output_path),
        "warnings": warnings,
        "message": "Sentinel-2 composite downloaded locally.",
    }