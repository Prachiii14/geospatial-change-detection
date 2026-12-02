# GIS AI Building Change Detection

Compare two georeferenced aerial images (ECW or GeoTIFF) of the **same area on different dates** and find
buildings that were **removed (demolished)** or **newly built**.

For every run you get one summary image showing what changed and what stayed the same, plus a GeoJSON
you can open in QGIS.

> Full details are in [DOCUMENTATION.md](DOCUMENTATION.md).

---

## What you need

- Windows with Python 3.10+ (tested with 3.13)
- QGIS installed, only if you want to read `.ecw` files directly (its `gdal_translate` is used)
- Two images of the **same place**, taken on different dates

If your QGIS has no ECW support, export each ECW to GeoTIFF in QGIS
(*right-click layer → Export → Save As… → GeoTIFF*) and use the `.tif` files instead.

## Install

```powershell
cd gis_ai_change_detection
venv\Scripts\activate
pip install -r requirements.txt
```

## Run

**Command line**

```powershell
python building_change.py data\old.ecw data\new.ecw --out output\run1
```

`.tif` files work the same way:

```powershell
python building_change.py dummy2_before.tif dummy2_after.tif --out output\dummy2_run
```

**API**

```powershell
uvicorn main:app --reload
```

Open <http://127.0.0.1:8000/docs>, choose `POST /detect-change`, upload `before` and `after`, press **Execute**.

## Polygon overlay (optional)

Give a polygon layer (plots or building footprints) and the tool reports, for **each polygon**, whether it was
demolished, has a new building, or is unchanged.

```powershell
python building_change.py dummy2_before.tif dummy2_after.tif --out output\poly_run --polygons dummy2_polygons.geojson
```

Extra outputs: `polygon_overlay.png`, `polygon_report.csv`, `polygons_result.geojson`.
GeoJSON works out of the box. For shapefile or GeoPackage, run `pip install geopandas` first.

## Drone or satellite images

The same tool handles both. **Drone is the default and nothing changes for it.** For satellite imagery add
`--sensor satellite`:

```powershell
# 3-band RGB satellite GeoTIFFs
python building_change.py sat_2021.tif sat_2025.tif --out output\sat_run --sensor satellite

# 4-band file in Blue, Green, Red, NIR order (e.g. PlanetScope): say which band is which
python building_change.py sat_2021.tif sat_2025.tif --out output\sat_run --sensor satellite --bands 3 2 1 --nir-band 4
```

- 16-bit values, nodata, and different band orders are handled automatically.
- A NIR band (`--nir-band`) improves crop/grass rejection a lot. It is optional.
- You can even compare a **drone image against a satellite image**. The tool uses the coarser pixel size for both.
- Very large scenes: clip both to your area in QGIS first (or add `--res 1`).

| Pixel size | What to expect |
|---|---|
| 0.5 m or finer (drone, WorldView, Pleiades, SkySat) | Works well on test data |
| 1 m | Works on test data, slightly rougher outlines |
| about 3 m (PlanetScope) | Unreliable: small buildings merge or are missed. A warning is printed |
| 10 m (Sentinel-2) | Cannot resolve single buildings. Not suitable |

Tested only on **simulated** satellite data made from your drone images, not on real satellite scenes.

## Google Earth screenshots (JPG)

A JPG saved from Google Earth Pro has no map coordinates, so it must be georeferenced first.
`georef_helper.py` does that from a few points you read in Google Earth. No extra packages are needed.

**Easiest way (no points, no coordinates):**

```powershell
python georef_helper.py data\2014.jpg data\2022.jpg --out data --quick
python building_change.py data\2014_georef.tif data\2022_georef.tif --out output\ge_run --sensor satellite
```

`--quick` places both JPGs with the same transform and **guesses** the pixel size (0.3 m). Detection works if the
guess is within about 0.5x to 1.5x of the real value. If `comparison.png` shows far too many tiny boxes, or none,
use the more exact option below. Map position and areas (m2) are only approximate in this mode.

**More exact, still light:** read the latitude/longitude of the TOP-LEFT and BOTTOM-RIGHT corner of the Google Earth
view (hover the mouse over each corner) and run:

```powershell
python georef_helper.py data\2014.jpg data\2022.jpg --out data --corners "23.3441,85.3096, 23.3401,85.3139"
```

**Most exact:** the 4-point method below.

1. Save both years from the **same view** (do not move or zoom between the two saves). Both JPGs then match pixel for pixel.
2. In Google Earth Pro: *Tools > Options > 3D View > Show Lat/Long > Decimal Degrees*.
3. Run the helper:
   ```powershell
   python georef_helper.py data\area_2019.jpg data\area_2025.jpg --out data
   ```
4. A window shows the first picture. Click **4 fixed points** (road junctions, building corners), spread out, near the corners of the picture. Press **Enter**.
5. For each point, type its `latitude, longitude`, which you read at the bottom of Google Earth when you hover over the same spot.
6. The helper prints where the images were placed and the point errors, then writes `area_2019_georef.tif` and `area_2025_georef.tif`.
7. Run the detector on them (the helper prints the exact line):
   ```powershell
   python building_change.py data\area_2019_georef.tif data\area_2025_georef.tif --out output\ge_run --sensor satellite
   ```

If the click window does not open, give the points in a CSV instead: `--gcps points.csv` with lines `px,py,lat,lon`
(read the pixel position of a point in Paint, bottom-left corner of the window).
If the screenshot is rotated (north not up), add `--affine` (needs 3 or more points).

## Database (PostgreSQL / pgAdmin) and media folder

Every run from the web page is saved automatically.

1. In pgAdmin create a database named `gis_change_detection`. (Optional: run `schema.sql` in its Query Tool. The app also creates the tables itself.)
2. `pip install psycopg2-binary`
3. Set your password and start the app (PowerShell):
   ```powershell
   $env:PGPASSWORD = "your pgAdmin password"
   uvicorn main:app --reload
   ```
   Other settings (optional): `PGHOST` (localhost), `PGPORT` (5432), `PGDATABASE` (gis_change_detection), `PGUSER` (postgres), `MEDIA_ROOT` (media).

**Tables:** `change_master` has one row per run (ULB, ward, image type `satellite`/`drone`, before and after year, counts and areas, paths of the whole-area files). `change_part` has one row per part 1 to 6 (counts, comparison image path, shapefile path).

**Media folder:** `media\satellite\...` and `media\drone\...`. Each run gets its own folder with the comparison, overlay, difference, top changes, GeoJSON, whole-area shapefile, `report.json`, and `parts\part_1 ... part_6` (comparison + shapefile of that part). The database stores the paths relative to `media`.

If the database is not reachable the comparison still works and the page still shows the result. The terminal prints `WARNING: database not available`.

## Google Earth screenshots from different seasons

When the two screenshots differ strongly in colour (for example green crops in one year and dry fields in the other),
the tool switches automatically to a **colour-based roof detector**: roofs are grey/white, soil is brown and crops are
green or yellow. A change is only reported when roof colour **and** edge structure both appear (new building) or both
disappear (demolished). Same-season pairs still use the edge-based detector.

- **Tell it the scale.** Screenshots have no scale, so the tool guesses 0.8 m per pixel. Read the scale bar in
  Google Earth (for example 200 m is 260 px wide, so 200 / 260 = 0.77) and type it in the "Metres per pixel" box, or use
  `--pixel-size 0.77` on the command line. A guess that is far off (more than about 2 times) gives poor results.
- **Known limits.** Repaved roads and light bare soil can still be reported as new. A roof that only changed colour
  (for example a dark shed) can be reported as demolished. Dark roofs and roofs the colour of soil are missed. In an oblique
  (tilted) view the areas in m2 are only approximate.
- Always look at `comparison.png` and check the marked buildings by eye.

## Placing the result on the real map (QGIS)

A screenshot has no coordinates, so the tool needs to be told where it is. **Type the location of the middle of the
picture** (latitude, longitude) in the page, or use `--centre "24.6005, 80.8322"` on the command line. The shapefile and
GeoJSON are then written in the correct UTM zone and open at the right place in QGIS. Without a location the result is placed
at a fake spot in the sea (detection is not affected, but QGIS will not show it on your area).

- Get the numbers in Google Earth Pro: put the mouse in the middle of the view and read the bottom bar
  (Tools > Options > 3D View > Show Lat/Long = Decimal Degrees). Latitude comes first.
- **Save the screenshots top-down.** Press **U** (top-down) and **N** (north up) in Google Earth Pro before saving. A tilted view
  cannot be placed exactly (buildings lean and the scale changes across the picture), and top-down also gives better detection.
- Position accuracy is roughly the accuracy of your location plus your scale error. For survey-grade placement use
  `georef_helper.py` with 4 ground points.

## Automatic parts

The compared area is split into parts **automatically**; you do not choose a number. The tool makes each part about 300 m wide on the
ground (so a house is clearly visible), never smaller than about 400 pixels (it would look blurry), and splits further while a part holds
more than 20 rectangles (too crowded to read). It never makes more than 24 parts. A big, mostly empty area gets only a few parts, a small
dense one gets more. Each part has its own comparison picture and its own shapefile.

Force a fixed number if you want: `--parts 6` (command line), or turn parts off with `--parts 0`.

## Where are the results?

| How you ran it | Results folder |
|---|---|
| Command line | the folder after `--out` (default `output\run`) |
| API | `output\api_runs\<run_id>\` (the `run_id` is in the response) |

Open `comparison.png` first.

| File | What it shows |
|---|---|
| `comparison.png` | Previous and Current images, plus a changes-only picture in red (demolished) and blue (new) |
| `overlay.png` | Detected changes drawn on the After image (red = removed, green = new) |
| `difference.png` | Plain colour-difference heatmap |
| `top_changes.png` | Before/after crops of the largest changes |
| `changes.geojson` | Change polygons (WGS84) for QGIS or web maps |
| `change_class.tif` | Georeferenced raster: 0 = none, 1 = removed, 2 = new |
| `shapefile\changes.shp` | The change polygons as an ESRI shapefile (in the image's own metric CRS). `shapefile\changes_shapefile.zip` has all its parts in one zip |
| `report.json` | Counts, areas, similarity percentage, overlap, file paths |
| `polygon_overlay.png` | Only with `--polygons`: your polygons on Before and After, coloured by status |
| `polygon_report.csv` | Only with `--polygons`: one row per polygon with % demolished, % new and status |
| `polygons_result.geojson` | Only with `--polygons`: your polygons with the results added, for QGIS |

## Reading `comparison.png`

- Top row: the **previous** and **current** images, plain.
- Bottom: **changes only**, a grey copy of the current image with just two colours:
  **blue** = new building, **red** = demolished building.
- The header gives the number and area of demolished and new buildings.
- Every change is a clean rotated **rectangle**. Merged or irregular regions are split into building-sized parts first.
  The shapefile and GeoJSON contain the same rectangles (4 corners each), so they stay straight in QGIS.
## Common problems

| Message | Fix |
|---|---|
| `Before and After cover different places` | The two files are not the same area. Use a real before/after pair. |
| `ECW ... plugin gdal_ECW_JP2ECW.dll is not available` | Set the QGIS path (see DOCUMENTATION.md, section *ECW setup*), or convert to GeoTIFF first. |
| `gdal_translate.exe not found` | Set `$env:GDAL_TRANSLATE` to the correct path. |
| `WARNING: The two images could not be lined up well` | The two images are not from the same view. Save both years again from the same view without moving or zooming. |
| One huge "demolished" area | Same cause. The tool now ignores a giant region and prints a warning, but the result is not reliable. |
| Too many false detections | Raise `--min-area`, or see *Tuning* in DOCUMENTATION.md. |

## Test data

`dummy_before.tif` / `dummy_after.tif` and `dummy2_before.tif` / `dummy2_after.tif` are synthetic pairs made
from your own imagery with buildings removed or added by hand. Use them to check that your setup works.