# Documentation

Building change detection for georeferenced aerial imagery.

## Contents

1. [Overview](#1-overview)
2. [Project layout](#2-project-layout)
3. [Installation](#3-installation)
4. [ECW setup](#4-ecw-setup)
5. [Usage](#5-usage)
6. [How it works](#6-how-it-works)
7. [Parameters and tuning](#7-parameters-and-tuning)
8. [Outputs](#8-outputs)
9. [API reference](#9-api-reference)
10. [Limitations](#10-limitations)
11. [Troubleshooting](#11-troubleshooting)
12. [Polygon overlay](#12-polygon-overlay)
13. [Drone and satellite imagery](#13-drone-and-satellite-imagery)
14. [Georeferencing screenshots](#14-georeferencing-screenshots-georef_helperpy)
15. [Sentinel-2 via Earth Engine (10 m)](#15-sentinel-2-via-earth-engine-10-m)

---

## 1. Overview

**Goal:** given a *before* and an *after* image of the same place, find where a building existed before and
does not exist now (**demolished**), or did not exist before and exists now (**new_building**).

**Approach:** classical computer vision (OpenCV + rasterio). No deep-learning model is used.
The method combines a colour-change signal with a "building-likeness" score, so that changes in crops,
grass and lighting are not reported as building changes.

**Input requirement:** both images must be georeferenced (have a coordinate system) and must overlap
on the ground. The code checks this and stops with a clear error if they do not.

## 2. Project layout

```
gis_ai_change_detection/
├── building_change.py   Core pipeline and command-line tool
├── main.py              FastAPI web service (POST /detect-change)
├── requirements.txt
├── data/                Your input images (.ecw / .tif)
└── output/              Results
```

Older files from the first version (`change_detection.py`, `add_test_change.py`, `test_opencv.py`) are not
used by the new code and can be deleted.

## 3. Installation

```powershell
cd gis_ai_change_detection
venv\Scripts\activate
pip install -r requirements.txt
```

Packages: `fastapi`, `uvicorn[standard]`, `python-multipart`, `opencv-python`, `numpy`, `rasterio`, `pyshp`
(`pyshp` writes the shapefile; if it is missing the run still works and only the shapefile is skipped).

## 4. ECW setup

ECW is a proprietary format. Reading it needs QGIS's GDAL ECW plugin. If you use GeoTIFF files you can skip
this section.

The code calls QGIS's `gdal_translate.exe` to convert each ECW to a down-sampled GeoTIFF. Defaults:

| Setting | Default |
|---|---|
| `GDAL_TRANSLATE` | `C:\Program Files\QGIS 4.2.2\bin\gdal_translate.exe` |
| `GDAL_DRIVER_PATH` | `C:\Program Files\QGIS 4.2.2\apps\gdal\lib\gdalplugins` |

The code also adds `<QGIS>\bin` and `<QGIS>\apps\gdal\bin` to `PATH` for that call, which the ECW plugin
needs to find `NCSEcw.dll`.

If your QGIS is installed elsewhere, set these **before** running (PowerShell syntax):

```powershell
$env:GDAL_TRANSLATE   = "C:\Program Files\QGIS 3.40\bin\gdal_translate.exe"
$env:GDAL_DRIVER_PATH = "C:\Program Files\QGIS 3.40\apps\gdal\lib\gdalplugins"
```

To check that ECW is available:

```powershell
$q = "C:\Program Files\QGIS 4.2.2"
$env:PATH = "$q\bin;$q\apps\gdal\bin;$env:PATH"
$env:GDAL_DRIVER_PATH = "$q\apps\gdal\lib\gdalplugins"
& "$q\bin\gdal_translate.exe" --formats | Select-String ECW
```

You should see a line starting with `ECW -raster-`.

**Alternative:** in QGIS, export each ECW to GeoTIFF and pass the `.tif` files. The code uses `.tif` / `.tiff`
inputs as they are and skips the conversion.

## 5. Usage

### Command line

```powershell
python building_change.py BEFORE AFTER --out OUTPUT_FOLDER [--scale 10] [--min-area 15]
```

| Option | Default | Meaning |
|---|---|---|
| `BEFORE`, `AFTER` | required | Earlier and later image (`.ecw`, `.tif`, `.tiff`) |
| `--out` | `output/run` | Folder for results |
| `--scale` | `10` | ECW down-sampling in percent (higher = more detail, slower) |
| `--min-area` | `15` (drone), `30` (satellite) | Ignore changes smaller than this many m². Only overrides the preset if you set it |
| `--sensor` | `drone` | Parameter preset: `drone` or `satellite` (section 13) |
| `--bands R G B` | `1 2 3` | Which band numbers hold Red, Green, Blue. Example: `3 2 1` for files stored as B,G,R,NIR |
| `--nir-band N` | none | Band number of near-infrared. Enables NDVI vegetation detection |
| `--res M` | none | Force a coarser common pixel size in metres (saves memory on big scenes) |
| `--polygons FILE` | none | Optional polygon layer (section 12) |
| `--parts N` | `auto` | Number of parts: `auto`, a number, or `0` for none |

Example:

```powershell
python building_change.py data\2020.ecw data\2025.ecw --out output\run1
```

### From Python

```python
from building_change import detect_building_changes

report = detect_building_changes(
    "data/2020.tif", "data/2025.tif", "output/run1",
    min_area_m2=20, color_thr=14,        # any parameter in section 7
)
print(report["demolished_count"], report["new_building_count"], report["similar_percent"])
```

### API

```powershell
uvicorn main:app --reload
```

Then open <http://127.0.0.1:8000/docs>. See [section 9](#9-api-reference).

## 6. How it works

1. **Convert.** ECW inputs are converted to GeoTIFF at the chosen scale (10% is about 0.34 m per pixel for
   the sample data). GeoTIFF inputs are used directly.
2. **Overlap check.** Bounding boxes are compared in map coordinates. If they do not overlap, the run
   stops with `NoOverlapError`. After alignment, the valid overlapping area must be at least 5% of the
   smaller image.
3. **Alignment.** The After image is re-projected onto the Before image's pixel grid, so both have the
   same size, projection and resolution.
4. **Valid mask.** For 8-bit images, pure white (outside the survey boundary) and pure black (no data) pixels are excluded. For 16-bit images, the file's nodata value (or 0) marks no data instead.
5. **Alignment.** The After image is lined up with the Before image. Three options are tried and the one with the best
   edge-map correlation (the *match score*, 0 to 1) is kept: no change, a small shift (ECC), and, if the match is still
   poor, a feature-based fit (SIFT + RANSAC) that corrects **scale, rotation and shift**. The last one rescues
   screenshots that were not saved from exactly the same view. A good match scores about 0.85 or more.
6. **Colour normalisation.** The After image's Lab colour channels are matched to the Before image's mean
   and spread. This removes most brightness and exposure differences.
7. **Colour change (dE).** Distance in Lab colour space between the two images, lightly smoothed.
8. **Building score (0 to 1).** For each image: edge density in a roughly 5 m window, multiplied by
   `(1 - vegetation)`. Vegetation uses the Excess Green index. Flat roofs score on their edges and walls;
   vegetation and bare smooth ground score low.
9. **Seed pixels.** A pixel is a seed if `dE > color_thr` **and** the building score changed by more than
   `bscore_thr`, and it is not vegetation in both images (this removes crop and grass changes).
10. **Region growing.** Seeds only catch building edges, so each seed region is grown to the full footprint
    using the colour change (within about 6 m of the seeds), then holes are filled.
11. **Classification.** For each region, the building score at the seed pixels is compared:
    - score fell and was high before: **demolished**
    - score rose and is high after: **new_building**
    - anything else is dropped
12. **Filtering.** Regions smaller than `min_area_m2` are dropped.
13. **Rectangles.** Each change region becomes a clean rotated rectangle (`regularize`). A compact region becomes one rectangle; an irregular or merged
    region is split into building-sized parts (distance transform + watershed) first. Rectangles narrower than 4 m or longer than 5 times their width
    are dropped. Shapefile, GeoJSON and pictures are built from the exact corners, so edges are straight. Per-part shapefiles cut the rectangles cleanly at the part border.
13. **Outputs** are written (section 8).

Confidence is a heuristic evidence score: change strength x how consistently the pixels of the region changed in the same
direction x image alignment quality. It is not a calibrated probability.

## 7. Parameters and tuning

Pass these as keyword arguments to `detect_building_changes(...)`. The command line and API expose only
`scale` and `min_area`.

| Parameter | Default | Meaning |
|---|---|---|
| `scale_pct` | 10 | ECW down-sampling percent |
| `min_area_m2` | 15.0 (drone), 30.0 (satellite) | Smallest change reported |
| `color_thr` | 12.0 | Lab colour distance that counts as a change |
| `bscore_thr` | 0.22 | Minimum change in building score |
| `veg_thr` | 0.06 | Excess Green threshold for vegetation |
| `min_side_score` | 0.30 | The "building" side must score at least this |
| `max_shift_m` | 10.0 | Largest co-registration shift accepted |
| `min_overlap` | 0.05 | Minimum valid overlap (fraction of smaller image) |
| `rgb_bands` | (1, 2, 3) | Band numbers of Red, Green, Blue |
| `nir_band` | None | Band number of near-infrared (optional) |
| `target_res_m` | None | Coarser common pixel size in metres (optional) |
| `max_pixels` | 80,000,000 | Safety limit for the analysis grid. Larger overlaps stop with a message |
| `parts` | `"auto"` | `"auto"` (choose by ground size and number of changes), a number such as `6`, or `0` for no parts |
| `part_target_m` | 300 | Auto parts: wanted part width on the ground, in metres |
| `part_min_px` | 400 | Auto parts: never smaller than about this many pixels |
| `part_max_changes` | 20 | Auto parts: split further while a part holds more rectangles than this |
| `part_max_parts` | 24 | Auto parts: never more than this many parts |
| `building_model` | `"auto"` | `"edge"`, `"roof"` or `"auto"`. Auto uses the colour-based roof model when more than `seasonal_diff_frac` of the picture changed colour |
| `seasonal_diff_frac` | 0.35 | Auto switch point for the roof model |
| `roof_thr` | 0.35 | Roof model: minimum change in roof score (grey/white, not green or brown) |
| `roof_edge_thr` | 0.10 | Roof model: minimum change in edge density. A new building adds edges and shadows |
| `roof_other_max` | 0.50 | Roof model: the other date must score below this for roof and for edges |
| `roof_min_edge` | 0.40 | Roof model: a new building must have at least this edge density now (a demolished one before) |
| `roof_min_contrast` | 0.20 | Roof model: a rectangle must stand out from the bare ground around it by at least this (roof score). Pale field patches do not. Small rectangles (under 150 m2) need 0.25; large blocks (over 1500 m2) are judged by texture only |
| `roof_min_texture` | 0.10 | Roof model: a rectangle must show at least this much brightness spread inside (roofs have structure, flat patches do not). Small rectangles need 0.12 |
| `roof_dem_other_max` | 0.30 | Roof model: for a DEMOLISHED building, the current date must score below this for roof and for edges. This removes buildings that are still standing but changed roof colour |
| `roof_dem_min_area_m2` | 60 | Roof model: ignore demolished regions smaller than this |
| `max_change_area_m2` | 15,000 | A single change region larger than this (or over 25% of the picture) is ignored as a misalignment, not a building |
| `min_align_score` | 0.30 | Warn if the two images could not be lined up better than this match score |
| `sensor` (argument) | `"drone"` | `"drone"` or `"satellite"` preset |

**Too many false detections** (shadows, vehicles, small sheds):
raise `min_area_m2`, then `bscore_thr`, then `color_thr`.

**Real changes are missed:**
lower `bscore_thr` (for example 0.15), then `color_thr` (for example 9), or lower `min_side_score`.

**Footprints look too small:** use a higher `--scale` such as 20 for more detail.

**Crop fields flagged as buildings:** lower `veg_thr` slightly so more of the field counts as vegetation.

## 8. Outputs

All files are written to the output folder.

| File | Description |
|---|---|
| `comparison.png` | Top: Previous and Current images. Bottom: a grey copy of the current image with only the changes drawn, red = demolished and blue = new. The header shows the counts and areas |
| `overlay.png` | After image with changes tinted: red = demolished, green = new |
| `difference.png` | Colour-difference heatmap (dark = same, bright = large change) |
| `top_changes.png` | Up to 6 largest changes as before/after crops |
| `changes.geojson` | One polygon per change, in WGS84 (EPSG:4326). Properties: `id`, `change`, `area_m2`, `confidence` |
| `change_class.tif` | Georeferenced raster in the Before image's CRS: `0` none, `1` demolished, `2` new |
| `shapefile/changes.shp` (+ `.shx`, `.dbf`, `.prj`) | The change polygons as an ESRI shapefile, in the **Before image's CRS** (metres, for example UTM), so areas are correct in QGIS/ArcGIS. Fields: `ID`, `CHANGE` (`demolished` / `new_building`), `AREA_M2`, `CONF` |
| `shapefile/changes_shapefile.zip` | The four shapefile parts in one zip, for sharing |
| `report.json` | Summary (below) |
| `_work/` | Converted GeoTIFFs. Created by the command line; removed automatically by the API |

`report.json` fields:

```json
{
  "status": "success",
  "sensor": "drone",
  "warnings": [],
  "overlap": {"overlap_fraction": 0.98, "overlap_area_m2": 105419.4,
              "before_pixel_size_m": 0.34, "after_pixel_size_m": 0.34},
  "coregistration_shift_px": [2.85, 1.86],
  "alignment": {"method": "translation", "score": 0.925, "scores_tried": {"none": 0.66, "translation": 0.925}},
  "pixel_size_m": 0.34,
  "similar_percent": 95.8,
  "different_percent": 4.2,
  "demolished_count": 8,
  "demolished_area_m2": 5283.8,
  "new_building_count": 0,
  "new_building_area_m2": 0,
  "changes": [{"id": 7, "change": "demolished", "area_m2": 352.6, "confidence": 1.0}],
  "files": {"comparison": "...", "overlay": "..."}
}
```

`similar_percent` is the share of valid pixels whose colour changed by less than `color_thr`. It measures
how much of the image is unchanged, not how accurate the detection is.

**Opening in QGIS:** drag `shapefile/changes.shp` (or `changes.geojson`) and `change_class.tif` onto the map, above your imagery.
Keep the `.shp`, `.shx`, `.dbf` and `.prj` files together in the same folder, since a shapefile needs all of them.
If no changes are found, no shapefile is written.

## 9. API reference

Start with `uvicorn main:app --reload`. Interactive docs: `http://127.0.0.1:8000/docs`.

### `GET /`

Health check. Returns `{"status": "success", "message": "..."}`.

### `POST /detect-change`

`multipart/form-data`

| Field | Type | Default | Description |
|---|---|---|---|
| `before` | file | required | Earlier image (`.ecw`, `.tif`) |
| `after` | file | required | Later image |
| `scale_pct` | int | 10 | ECW down-sampling percent |
| `sensor` | string | `drone` | `drone` or `satellite` |
| `rgb_bands` | string | `1,2,3` | Band numbers of Red,Green,Blue, for example `3,2,1` |
| `nir_band` | int | none | Near-infrared band number (optional) |
| `target_res_m` | float | none | Coarser analysis pixel size in metres (optional) |
| `min_area_m2` | float | 15 / 30 | Smallest change reported. Default depends on `sensor` |

**Success (200):** the contents of `report.json`, plus `run_id`, and `files` as URLs, for example
`/results/<run_id>/comparison.png`.

**Errors:**

| Code | Meaning |
|---|---|
| 422 | The images do not overlap (not the same place) |
| 500 | Any other failure. `message` has the reason, including `gdal_translate` errors |

### `GET /results/<run_id>/<file>`

Serves the result files. Files are stored in `output/api_runs/<run_id>/`.

### Example (curl)

```powershell
curl -X POST http://127.0.0.1:8000/detect-change `
  -F "before=@dummy2_before.tif" -F "after=@dummy2_after.tif" -F "min_area_m2=20"
```

## 10. Limitations

- **Heuristic method.** Building-likeness comes from edge density and colour, not from a trained model.
  Tune the thresholds on your real data.
- **Possible false detections:** shadows, vehicles, tin sheds, construction material, and strong seasonal
  change on bare ground.
- **Possible misses:** very small buildings (below `min_area_m2`), buildings next to vegetation, and
  roofs that look like the ground around them.
- **Needs a true pair.** Both images must cover the same area. Two copies of the same file give zero change.
- **Alignment.** A shift, or a feature-based scale/rotation/shift, is corrected. Scale must be within 0.6x to 1.7x and
  rotation within 15 degrees. Local distortions (for example different orthorectification between two years, or leaning
  buildings) are not corrected and can create false edges.
- **White and black pixels are treated as "no data" in 8-bit images.** Very bright white roofs or cars can be masked out
  as small holes. 16-bit images use their nodata value instead.
- **Area units.** Areas are computed from the pixel size, which is correct for projected CRSs in metres
  (such as UTM). Geographic CRSs in degrees will give wrong m² values.
- **Footprint size.** Grown footprints can be slightly larger or smaller than the real building
  (about 90% of the true area on the test data).
- **Tested on synthetic data.** The test pairs were made by editing real imagery. Real demolitions leave
  rubble and shadows, so expect noisier results.

The usual next step for higher accuracy is to replace the building score with the output of a trained
building-segmentation model, keeping the rest of the pipeline.

## 11. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `Before and After cover different places` | The files do not overlap. Use two dates of the same area. |
| `One of the files has no georeferencing (CRS)` | The file has no coordinates. Export it from QGIS with its CRS. |
| `Valid overlap is only X%` | Images overlap too little. Use images covering the same area. |
| `gdal_translate.exe not found` | Wrong path. Set `$env:GDAL_TRANSLATE`. |
| `... plugin gdal_ECW_JP2ECW.dll is not available` | PATH was missing QGIS `bin`, or the ECW plugin is not installed. See section 4, or use GeoTIFF. |
| `'set' is not recognized` or variables not applied | In PowerShell, use `$env:NAME = "value"`. `set NAME=value` is cmd syntax. |
| `dir /s /b` fails in PowerShell | Use `Get-ChildItem -Recurse -Filter "name"`. |
| `comparison.png` missing | An older `building_change.py` is in use. Replace it with the latest file. |
| Very slow on large ECW | Lower `--scale` (for example 5). Smaller scale is faster but less detailed. |
| `... has only N band(s) but band M was requested` | `--bands` or `--nir-band` points to a band the file does not have. Check the band count in QGIS (Layer Properties, Information). |
| `Overlap area would be ... too large` | Clip both images to your area in QGIS first, or add `--res 1` (or larger). |
| `WARNING: Pixel size is X m` | Imagery is too coarse for reliable building detection. See section 13. |
| `The two images could not be lined up well` | The two images are not from the same view. Save both years again without moving or zooming. The tool already corrects moderate zoom/rotation/shift, but not a very different view. |
| `huge change region(s) ... were ignored` | The two images differ over a large area, so a "change" covering most of the picture was dropped. Same cause as above, or very different image quality or season. |
| `% of the picture differs between the two images` | Results are unreliable. Check `comparison.png`: are the two panels really the same place at the same scale? |
| 0 changes on two different files | Check the files really differ: identical copies always give 0. |

## 12. Polygon overlay

Optional feature. You supply a polygon layer (for example plot boundaries or building footprints). The tool
overlays it on the images and links each detected change to the polygon it falls in.

### Input

| Format | Notes |
|---|---|
| GeoJSON (`.geojson`, `.json`) | Works with no extra install. Assumed to be EPSG:4326 unless the file declares another CRS. |
| Shapefile, GeoPackage | Needs `pip install geopandas`. The layer must have a CRS. |

Polygons are reprojected to the image CRS automatically. Only `Polygon` and `MultiPolygon` features are used.
All attributes (name, owner, type, ...) are carried through to the results. If a feature has a `name`,
`plot_id` or `id` attribute, it is used as the label on the image; otherwise the row number is used.

### Run

```powershell
python building_change.py before.tif after.tif --out output\poly_run --polygons plots.geojson
```

In Python: `detect_building_changes(before, after, out, polygons="plots.geojson")`.
In the API: add an optional `polygons` file to `POST /detect-change` (GeoJSON or GeoPackage; a shapefile has
several files, so convert it to GeoJSON first).

### How each polygon is classified

The detected change raster (section 6) is compared with every polygon, on the Before image grid. For each
polygon the tool computes the percentage of its pixels that were detected as demolished and as new, using
only valid (non-white, non-black) pixels.

| Status | Rule (defaults) |
|---|---|
| `demolished` | 40% or more of the polygon is demolished |
| `new_building` | 40% or more is new |
| `partly_demolished` | 10% to 40% demolished |
| `partly_new` | 10% to 40% new |
| `unchanged` | less than 10% changed |
| `outside_image` | the polygon has fewer than 10 valid pixels inside the images |

Change the limits with `poly_full_pct` and `poly_part_pct`.

### Outputs

| File | Description |
|---|---|
| `polygon_overlay.png` | Left: Before with all polygons in yellow. Right: After with polygons coloured by status (green unchanged, red demolished, orange partly demolished, blue new, light blue partly new, grey outside). A header counts each status |
| `polygon_report.csv` | One row per polygon: original attributes, `area_m2_in_image`, `demolished_pct`, `new_pct`, `status` |
| `polygons_result.geojson` | Your polygons in WGS84 with the same fields added, ready for QGIS |
| `report.json` | Gets a `polygons` section with the count per status |

### Notes

- Results depend on the change detection. A polygon is only `demolished` if the detector found it.
- With a **building-footprint** layer, `demolished` means the footprint's building is gone. With a **plot**
  layer, `new_building` means construction appeared on the plot.
- `area_m2_in_image` is the part of the polygon inside the valid image area, not the legal plot area.

## 13. Drone and satellite imagery

The tool works on both. The drone settings are the default and are unchanged. Use `--sensor satellite`
(API: `sensor=satellite`) for satellite scenes.

### What the satellite mode handles

- **16-bit and multi-band files.** Values are stretched (2% to 98%) to 8-bit per image. No-data pixels are taken
  from the file's nodata value, or 0 if none is set.
- **Band order.** Use `--bands R G B` to say which band numbers are Red, Green and Blue. Many files are stored as
  Blue, Green, Red, NIR, which is `--bands 3 2 1`.
- **NIR.** With `--nir-band`, vegetation is detected with NDVI instead of the colour-only test, which separates
  crops and grass from roofs more reliably.
- **Different pixel sizes.** The two images are put on one grid at the coarser of the two pixel sizes, so a drone
  image can be compared with a satellite image. Use `--res` to force an even coarser grid for very large scenes.
- **Small shifts.** Misregistration of a few metres between dates is corrected (up to 20 m in satellite mode).
- **Presets.** `satellite` raises the minimum change size to 30 m² and the allowed shift to 20 m. Everything
  can still be overridden. Do not set `min_area` far below 30 for satellite imagery: in the test, 10 m² gave
  extra false detections.

### Pixel size guide

| Pixel size | Result |
|---|---|
| 0.5 m or finer | Reliable on test data |
| about 1 m | Works on test data, rougher outlines |
| 2 m to 5 m | A warning is printed. Small buildings merge or are missed |
| above 5 m | A stronger warning. Single buildings cannot be resolved, only rough built-up change |

### Test results (simulated satellite data)

Test pairs were made from the dummy2 drone pair by resampling to a coarser pixel size, converting to 16-bit,
adding a NIR band, reordering bands, and misaligning one image by about 1.5 m. Planted changes: 5 removed
buildings and 2 new ones.

| Test | Demolished | New |
|---|---|---|
| 0.5 m, 16-bit, B,G,R,NIR with NDVI | 5 | 2 |
| 0.5 m, 16-bit, RGB only | 5 | 2 |
| 1 m, 16-bit, B,G,R,NIR with NDVI | 5 | 2 |
| 1 m, 16-bit, RGB only | 5 | 2 |
| Drone (0.34 m) before, satellite (0.5 m) after | 5 | 2 |
| 3 m, 16-bit, RGB only | 3 (merged) | 2 |

### What this does not cover

These tests used simulated data. Real satellite scenes add problems that are not tested here:
buildings that lean because of the viewing angle, long shadows from low sun, haze and clouds, seasonal changes,
and different sensors on the two dates. Expect to tune `color_thr`, `bscore_thr` and `min_area_m2` on real scenes.
Satellite data at 10 m (Sentinel-2) cannot show single buildings.

## 14. Georeferencing screenshots (`georef_helper.py`)

Turns plain JPG/PNG images, for example saved from Google Earth Pro (File > Save > Save Image), into
georeferenced GeoTIFFs that `building_change.py` can read. It is a separate script and does not change the
detector.

### Saving the screenshots

- Set the view straight down with north up (tilt 0). Turn off labels, 3D buildings and terrain.
- Save the older year, then change only the time slider to the newer year **without moving or zooming**, and save again.
  Both images then cover the same area and have the same pixel size. The helper gives them the same map
  transform, so the two years line up exactly with each other.
- Use the highest save resolution. If the final pixel size is above 2 m the helper warns you, because small
  buildings will not be found.

### Three ways to georeference

| Mode | You provide | Accuracy |
|---|---|---|
| `--quick` | Nothing (optional `--centre "lat, lon"`, `--pixel-size M` or `--width-m M`) | The pixel size is a guess (default 0.3 m). Map position is only real if `--centre` is given. Areas are approximate |
| `--corners "lat,lon, lat,lon"` | Latitude/longitude of the top-left and bottom-right corner of the saved view | Good: about 1 m position error and a correct pixel size in the test |
| 4 points (clicking, or `--gcps`) | 4 points: pixel position and latitude/longitude | Best, and it checks for wrong points |

All three give both images the **same transform**, so the two years line up exactly with each other.

**How wrong can the `--quick` pixel size guess be?** Test on a 0.34 m/pixel pair:

| Assumed pixel size | Ratio to real | Result (5 demolished and 2 new planted) |
|---|---|---|
| 0.10 m | 0.3x | 2 demolished (misses changes) |
| 0.15 to 0.5 m | 0.45x to 1.5x | 5 demolished, 2 new (correct) |
| 0.7 m | 2x | 7 demolished, 4 new (false alarms) |
| 1.0 m | 3x | 9 demolished, 11 new (many false alarms) |

So the guess must be within about 0.5x to 1.5x of the real pixel size. Areas in m2 scale with the square of the
pixel size. If a result shows far too many tiny boxes or none, use `--corners` or `--width-m`.

### Points

You give 2 or more points (4 is best): where each point is in the picture, and its latitude and longitude.

- Pick fixed features visible in both the picture and Google Earth: road junctions, building corners.
  Spread them out, ideally near the four corners of the picture.
- Read the coordinates in Google Earth Pro by hovering over the same spot (shown at the bottom of the window).
  Set *Tools > Options > 3D View > Show Lat/Long* to Decimal Degrees. Degrees-minutes-seconds also works.
- Latitude comes first, then longitude, for example `23.3441, 85.3096`.

### Usage

```powershell
# click the points on the first image, then type their coordinates
python georef_helper.py area_2019.jpg area_2025.jpg --out data --save-gcps points.csv

# or give the points in a file (no window needed)
python georef_helper.py area_2019.jpg area_2025.jpg --out data --gcps points.csv
```

`points.csv`:

```
px,py,lat,lon
120,150,23.344100,85.309600
880,140,23.344300,85.313900
870,860,23.340800,85.314000
130,850,23.340700,85.309700
```

| Option | Meaning |
|---|---|
| `--out` | Folder for the `*_georef.tif` files |
| `--gcps FILE` | Read points from a CSV instead of clicking |
| `--save-gcps FILE` | Save the clicked points so you can re-run without clicking again |
| `--affine` | Use a full affine fit for rotated screenshots (needs 3 or more points) |
| `--epsg N` | Force a metric CRS, for example `32645`. By default the UTM zone of your points is used |

### Output and checks

- `<name>_georef.tif`: 3-band 8-bit GeoTIFF in a metric UTM CRS, north-up.
- The helper prints **where the images were placed**. Check that this is the right place. It stops if the latitude
  is above 80, which usually means latitude and longitude were swapped.
- It prints the error of each point in metres and the RMSE. With 3 or more points and an RMSE above 3 m it names the
  point that is probably wrong.
- By default the fit is one scale plus a shift (right for a north-up view). With 2 points there is no error check.

### Test results

On simulated data (2 JPGs made from the dummy pair, point coordinates with about 1 m of noise):

| Test | Result |
|---|---|
| 4 points, north-up fit | map position error 0.2 to 0.5 m at test pixels |
| One point 100 m off | the wrong point was identified correctly |
| Latitude and longitude swapped | stopped with a clear message |
| Screenshot rotated 12 degrees | accurate with `--affine` (0.3 m), 36 m error without it |
| JPGs, then helper, then detector | 5 demolished and 2 new buildings, as with the original files |

### Limits
- Georeferencing error only moves the result on the map by a few metres. It does not create false changes, because
  both years share the same transform.
- Everything in section 13 still applies: pixel size, leaning buildings, shadows, and different dates or sensors.
- Check Google's permissions (google.com/permissions) before using results for anything official or commercial.

## 15. Sentinel-2 via Earth Engine (10 m)

The **Google Earth Engine** option on the satellite page does not use the drone pipeline (`building_change.py`).
A 10 m pixel is larger than a house, so edge and roof-shape logic finds nothing (the old runs showed match
score 0.00 and zero polygons). It uses `satellite_change.py`, which looks for patches where the *built-up
signal* changed.

### Download (`gee_service.py`)

| Setting | Default | Why |
|---|---|---|
| Bands | B2, B3, B4, B8 (NIR), B11 (SWIR) + `N` | NIR and SWIR give vegetation and built-up indices. `N` = number of clear observations per pixel |
| Season | `winter` (Nov of the year before to Feb) | Same season on both dates. Whole-year composites mix monsoon, dust and crops and make everything look changed. `summer`, `postmonsoon`, `full_year` are available |
| Area | 3 km (0.3 to 10 km) | 0.5 km is only 50 x 50 pixels: no context, no noise estimate |
| Cloud | 60 % scene filter + per-pixel SCL mask | Clouds, shadows, cirrus, snow and saturated pixels are masked, then the median of all clear scenes is used |
| Grid | UTM rectangle snapped to 10 m, UTM zone from the longitude | Before and after are on exactly the same grid; no alignment step; no black wedges at the edges |

Data before Dec 2018 is patchy in Earth Engine (surface reflectance); use 2020 or later.

### Detection (`satellite_change.py`)

1. NDVI, NDBI, MNDWI and SWIR brightness for both dates.
2. Three differences: built-up index (NDBI - NDVI), vegetation loss, SWIR brightness. Each is lightly smoothed,
   centred on its median (removes global seasonal / haze offsets) and divided by a robust sigma (1.4826 x MAD).
   The three z-scores are summed and standardised again to one score S.
3. S >= 5 starts a region, S >= 2.5 extends it (hysteresis). S > 0 = **new built-up**, S < 0 = **demolished / cleared**.
   Water and dense vegetation are excluded on the relevant date.
4. Regions below 800 m² (8 pixels) or above 250,000 m² are dropped; a region must also have a mean score of 4.5.
5. Outputs use the same files and fields as the drone pipeline (`comparison.png`, `overlay.png`, `changes.geojson`,
   shapefile, `report.json`, `parts.json`), so the results page and database keep working. `changes.geojson`
   also stores each polygon in image-pixel coordinates (`properties.px`) and `parts.json` stores where the
   CHANGES ONLY panel is, so clickable polygons sit exactly on the picture.

Gemini verification is **not** used for 10 m imagery.

### Parts (big scenes are split automatically)

A 3 km x 3 km scene is one image of 300 x 300 pixels, so a 10 m change is only a few pixels wide.
Like the drone pipeline, the result is split into parts and every part gets its own zoomed `comparison.png`,
counts and shapefile (`parts/part_N/`). `auto` aims for about 1.5 km² per part (3 km x 3 km = 6 parts as 2 x 3,
larger areas up to 12 parts); parts are never thinner than 90 pixels. Choose 1 to 12 parts on the satellite page, or
`--parts N` on the command line. A change is counted in the part that contains its centre, so the part counts always
add up to the totals; a polygon that crosses a border is drawn (clipped) in both parts. The whole-area picture is
still saved as `comparison.png`.

Command line: `python satellite_change.py before.tif after.tif --out output/sat1 [--min-area 800 --z-low 2.5 --z-high 5]`

### Tuning

| Symptom | Change |
|---|---|
| Too many small regions | raise `min_area_m2` (1500-3000) or `z_high` / `min_mean_z` |
| Known change missed | lower `z_high` to 4 and `min_mean_z` to 3.5 (expect more false regions) |
| Many regions along fields | use `winter` for both years; fields change with crops |
| Warning "x % of the area differs" | the two composites are from different seasons or have haze; change season or widen the cloud filter |

### Limits (also written to every report)

- Individual houses cannot be seen. Regions are patches of at least ~800 m².
- Bare / fallow land and built-up land have similar spectra, so a cleared plot can be reported as new built-up
  land and the reverse. Treat polygons as candidates for field or high-resolution verification.
- The defaults were tuned on simulated scenes (added noise, a 7 % brightness shift and spatially correlated
  texture; 40 of 40 planted changes found, 0 to 1 false regions per scene). They have **not** been validated on
  real Ranchi data. Run a few known wards and tune `z_high`, `min_mean_z` and `min_area_m2`.
- For individual buildings use drone or commercial high-resolution imagery with the drone pipeline.