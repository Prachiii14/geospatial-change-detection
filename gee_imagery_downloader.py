"""Download two georeferenced satellite composites from Google Earth Engine.

This is an imagery-input module only. It does not modify or replace building_change.py.
For a true ward boundary, pass a GeoJSON polygon using --boundary-geojson. If omitted,
Nominatim geocoding is used and a bounding box around the search result is used instead.

Important: Google Earth historical high-resolution imagery is NOT exposed as a general
public API. This script uses catalogued Earth Engine datasets (Sentinel-2 or Landsat).
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

import ee
import requests

SENTINEL_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
LANDSAT_COLLECTION = "LANDSAT/LC08/C02/T1_L2"


def resolve_area(address: str, boundary_geojson: str | None):
    if boundary_geojson:
        data = json.loads(Path(boundary_geojson).read_text(encoding="utf-8"))
        if data.get("type") == "FeatureCollection":
            features = data.get("features", [])
            if not features:
                raise ValueError("Boundary GeoJSON has no features")
            geom = features[0].get("geometry")
        elif data.get("type") == "Feature":
            geom = data.get("geometry")
        else:
            geom = data
        if not geom or geom.get("type") not in ("Polygon", "MultiPolygon"):
            raise ValueError("Boundary GeoJSON must contain a Polygon or MultiPolygon")
        return ee.Geometry(geom), "provided GeoJSON boundary"

    if not address:
        raise ValueError("Provide --address or --boundary-geojson")
    # Nominatim geocoding is used only to locate the search result; it may return
    # a place bounding box, not the official ward boundary.
    response = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": address, "format": "jsonv2", "limit": 1, "polygon_geojson": 1},
        headers={"User-Agent": "GIS-Building-Change-Detection/1.0 (geocoding request)"},
        timeout=30,
    )
    response.raise_for_status()
    results = response.json()
    if not results:
        raise ValueError(f"Address/ward not found: {address}")
    item = results[0]
    gj = item.get("geojson")
    if gj and gj.get("type") in ("Polygon", "MultiPolygon"):
        return ee.Geometry(gj), item.get("display_name", address)
    # Nominatim bbox is [south, north, west, east].
    south, north, west, east = map(float, item["boundingbox"])
    return ee.Geometry.Rectangle([west, south, east, north]), item.get("display_name", address) + " (bounding box; verify boundary)"


def sentinel_composite(region, year: int):
    start, end = f"{year}-01-01", f"{year + 1}-01-01"
    col = (ee.ImageCollection(SENTINEL_COLLECTION)
           .filterBounds(region)
           .filterDate(start, end)
           .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", 35)))
    count = col.size().getInfo()
    if not count:
        raise ValueError(f"No Sentinel-2 scenes found for {year} in this area")
    # Cloud/shadow masking using SCL; retain vegetation, bare ground, built-up, water.
    def prep(img):
        scl = img.select("SCL")
        mask = (scl.neq(3).And(scl.neq(8)).And(scl.neq(9))
                .And(scl.neq(10)).And(scl.neq(11)))
        return img.updateMask(mask).select(["B4", "B3", "B2"], ["red", "green", "blue"]).multiply(0.0001)
    composite = col.map(prep).median().clip(region).toFloat()
    return composite, count, 10, "Sentinel-2 SR Harmonized"


def landsat_composite(region, year: int):
    start, end = f"{year}-01-01", f"{year + 1}-01-01"
    col = (ee.ImageCollection(LANDSAT_COLLECTION)
           .filterBounds(region)
           .filterDate(start, end)
           .filter(ee.Filter.lte("CLOUD_COVER", 50)))
    count = col.size().getInfo()
    if not count:
        raise ValueError(f"No Landsat 8 scenes found for {year} in this area")
    def prep(img):
        qa = img.select("QA_PIXEL")
        # Bits 1 (dilated cloud), 2 (cirrus), 3 (cloud), 4 (cloud shadow), 5 (snow).
        mask = (qa.bitwiseAnd(1 << 1).eq(0)
                .And(qa.bitwiseAnd(1 << 2).eq(0))
                .And(qa.bitwiseAnd(1 << 3).eq(0))
                .And(qa.bitwiseAnd(1 << 4).eq(0))
                .And(qa.bitwiseAnd(1 << 5).eq(0)))
        return (img.updateMask(mask)
                .select(["SR_B4", "SR_B3", "SR_B2"], ["red", "green", "blue"])
                .multiply(0.0000275).add(-0.2))
    composite = col.map(prep).median().clip(region).toFloat()
    return composite, count, 30, "Landsat 8 Collection 2 Level 2"


def download_image(image, region, scale: int, destination: Path):
    # Earth Engine direct-download request. Small AOIs are recommended due to request limits.
    url = image.getDownloadURL({
        "name": destination.stem,
        "scale": scale,
        "region": region,
        "crs": "EPSG:32645",  # UTM 45N suitable for Ranchi/Jharkhand; change for other regions.
        "format": "GEO_TIFF",
        "filePerBand": False,
    })
    with requests.get(url, stream=True, timeout=180) as response:
        response.raise_for_status()
        with destination.open("wb") as out:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    out.write(chunk)


def main():
    parser = argparse.ArgumentParser(description="Fetch two years of satellite imagery from Google Earth Engine")
    parser.add_argument("--address", help="Ward/address search, e.g. 'Ward 12, Ranchi, Jharkhand, India'")
    parser.add_argument("--boundary-geojson", help="Official ward Polygon/MultiPolygon GeoJSON (preferred)")
    parser.add_argument("--old-year", type=int, required=True)
    parser.add_argument("--new-year", type=int, required=True)
    parser.add_argument("--out", default="gee_downloads", help="Output directory")
    parser.add_argument("--ee-project", default=os.getenv("EE_PROJECT_ID"), help="Registered Google Cloud project ID")
    args = parser.parse_args()

    if args.old_year >= args.new_year:
        parser.error("--old-year must be earlier than --new-year")
    if not args.ee_project:
        parser.error("Set EE_PROJECT_ID or provide --ee-project with your registered Earth Engine project ID")

    ee.Initialize(project=args.ee_project)
    region, area_label = resolve_area(args.address or "", args.boundary_geojson)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sentinel-2 starts in 2015. Use the same dataset and scale for both years whenever possible.
    if args.old_year >= 2015 and args.new_year >= 2015:
        provider = sentinel_composite
    else:
        provider = landsat_composite

    report = {"area": area_label, "old_year": args.old_year, "new_year": args.new_year,
              "dataset": None, "resolution_m": None, "scene_counts": {},
              "old_image": None, "new_image": None,
              "warning": "Earth Engine catalog imagery is not the same as Google Earth's proprietary high-resolution historical layer."}
    for year, label in ((args.old_year, "before"), (args.new_year, "after")):
        print(f"Searching {year} imagery...")
        image, count, scale, dataset = provider(region, year)
        target = out_dir / f"{label}_{year}.tif"
        print(f"Downloading {dataset}; scenes={count}; pixel size≈{scale} m ...")
        download_image(image, region, scale, target)
        report[f"{label}_image"] = str(target)
        report["scene_counts"][str(year)] = count
        report["dataset"] = dataset
        report["resolution_m"] = scale

    (out_dir / "gee_imagery_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("\nDone. Review the GeoTIFFs before passing them into building_change.py.")
    if report["resolution_m"] == 30:
        print("WARNING: 30 m Landsat imagery is generally too coarse for individual-building polygon detection.")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)