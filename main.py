import os
import json
import shutil
import tempfile
import uuid

from fastapi import FastAPI, UploadFile, File, Form, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from building_change import detect_building_changes, NoOverlapError, gemini_selfcheck
from gee_service import download_sentinel2_composite, SEASONS, MAX_AREA_KM
from satellite_change import detect_satellite_changes
from wayback_service import download_wayback_image, MAX_AREA_KM as WAYBACK_MAX_KM
import db

app = FastAPI(title="GIS AI Building Change Detection API")

OUTPUT_ROOT = "output/api_runs"
os.makedirs(OUTPUT_ROOT, exist_ok=True)
app.mount("/results", StaticFiles(directory=OUTPUT_ROOT), name="results")
db.ensure_media()
app.mount("/media", StaticFiles(directory=db.MEDIA_ROOT), name="media")


@app.on_event("startup")
def _startup():
    try:
        db.init_db()
        print("Database connected, tables ready.")
    except Exception as e:
        print("WARNING: database not available:", e)


@app.get("/ui")
def ui():
    return FileResponse(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html"))


@app.get("/ui/results")
def ui_results():
    return FileResponse(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.html"))
@app.get("/ui/new-comparison")
def new_comparison():
    return FileResponse(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "comparison_type.html"
        )
    )
@app.get("/ui/satellite")
def ui_satellite():
    return FileResponse(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "satellite.html"
        )
    )

@app.get("/")
def dashboard():
    return FileResponse(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html"))


@app.get("/gemini-check")
def gemini_check():
    return gemini_selfcheck()


@app.get("/health")
def health():
    return {"status": "success", "message": "GIS AI Building Change Detection API is running"}


@app.get("/api/runs")
def api_runs():
    try:
        return db.list_runs()
    except Exception as e:
        return JSONResponse(status_code=503, content={"status": "error", "message": "Database not available: " + str(e).splitlines()[0]})


@app.get("/api/property")
def api_get_property(
    polygon_id: int = Query(..., ge=1),
    run_id: str | None = Query(None),
    folder: str | None = Query(None),
):
    try:
        details = db.get_property_details(polygon_id, run_id=run_id, folder=folder)
        if details is None:
            return JSONResponse(status_code=404, content={"status": "error", "message": "Comparison run not found in database"})
        return details
    except Exception as e:
        return JSONResponse(status_code=503, content={"status": "error", "message": "Could not read property details: " + str(e).splitlines()[0]})


@app.get("/api/polygons")
def api_polygons(run_id: str | None = Query(None), folder: str | None = Query(None)):
    """Every polygon of a saved run with its mapping status (mapped / not mapped, owner, property number)."""
    try:
        data = db.list_polygons(run_id=run_id, folder=folder)
        if data is None:
            return JSONResponse(status_code=404, content={"status": "error", "message": "Comparison run not found in database"})
        return data
    except Exception as e:
        return JSONResponse(status_code=503, content={"status": "error", "message": "Could not read polygons: " + str(e).splitlines()[0]})


@app.post("/api/property")
async def api_save_property(request: Request):
    try:
        data = await request.json()
        run_id = (data.get("run_id") or "").strip() or None
        folder = (data.get("folder") or "").strip() or None
        polygon_id = int(data.get("polygon_id"))
        owner_name = str(data.get("owner_name") or "").strip()
        property_number = str(data.get("property_number") or "").strip()
        change_type = str(data.get("change_type") or "").strip() or None
        area_value = data.get("area_m2")
        area_m2 = float(area_value) if area_value not in (None, "") else None
        if polygon_id < 1:
            raise ValueError("polygon_id must be a positive integer")
        if not owner_name or not property_number:
            raise ValueError("Owner name and property number are required")
        if len(owner_name) > 200 or len(property_number) > 100:
            raise ValueError("Owner name or property number is too long")
        if not run_id and not folder:
            raise ValueError("run_id or folder is required")
        saved = await run_in_threadpool(
            db.save_property_details, polygon_id, owner_name, property_number,
            change_type, area_m2, run_id, folder)
        return saved
    except (ValueError, TypeError) as e:
        return JSONResponse(status_code=422, content={"status": "error", "message": str(e)})
    except LookupError as e:
        return JSONResponse(status_code=404, content={"status": "error", "message": str(e)})
    except Exception as e:
        return JSONResponse(status_code=503, content={"status": "error", "message": "Could not save property details: " + str(e).splitlines()[0]})


def _save_upload(upload: UploadFile, folder: str, name: str) -> str:
    ext = os.path.splitext(upload.filename or "")[1].lower() or ".ecw"
    path = os.path.join(folder, name + ext)
    with open(path, "wb") as f:
        shutil.copyfileobj(upload.file, f)
    return path


@app.post("/detect-change-gee")
async def detect_change_gee(
    latitude: float = Form(...),
    longitude: float = Form(...),
    before_year: int = Form(...),
    after_year: int = Form(...),
    area_km: float = Form(3.0),
    cloud_percentage: int = Form(60),
    season: str = Form("winter"),
    parts: str = Form("auto"),
    ulb: str = Form(""),
    ward: str = Form(""),
):
    run_id = uuid.uuid4().hex[:8]
    out_dir = os.path.join(OUTPUT_ROOT, run_id)
    input_dir = os.path.join(out_dir, "_gee_inputs")
    os.makedirs(input_dir, exist_ok=True)

    try:
        if before_year >= after_year:
            raise ValueError("after_year must be later than before_year.")
        if season not in SEASONS:
            raise ValueError("season must be one of: " + ", ".join(SEASONS))
        parts = (parts or "auto").strip().lower()
        if parts != "auto" and not (parts.isdigit() and 1 <= int(parts) <= 12):
            raise ValueError("parts must be 'auto' or a number from 1 to 12.")
        if not 0.3 <= area_km <= MAX_AREA_KM:
            raise ValueError(f"Area must be between 0.3 and {MAX_AREA_KM:g} km.")

        before_path = os.path.join(input_dir, f"before_{before_year}.tif")
        after_path = os.path.join(input_dir, f"after_{after_year}.tif")

        before_info = await run_in_threadpool(
            download_sentinel2_composite,
            latitude,
            longitude,
            before_year,
            before_path,
            area_km,
            cloud_percentage,
            season,
        )

        after_info = await run_in_threadpool(
            download_sentinel2_composite,
            latitude,
            longitude,
            after_year,
            after_path,
            area_km,
            cloud_percentage,
            season,
        )

        # Sentinel-2 is 10 m: use the spectral-index detector, not the drone edge/roof pipeline.
        report = await run_in_threadpool(
            detect_satellite_changes,
            before_path,
            after_path,
            out_dir,
            parts=parts,
        )

        report["warnings"] = list(report.get("warnings") or []) + \
            list(before_info.get("warnings") or []) + list(after_info.get("warnings") or [])
        report["run_id"] = run_id
        report["meta"] = {
            "source": "Google Earth Engine",
            "ulb": ulb,
            "ward": ward,
            "before_year": before_year,
            "after_year": after_year,
            "sensor": "satellite",
            "latitude": latitude,
            "longitude": longitude,
            "area_km": area_km,
            "pixel_size_m": 10.0,
            "season": season,
            "before_window": before_info.get("window"),
            "after_window": after_info.get("window"),
            "before_scenes": before_info.get("image_count"),
            "after_scenes": after_info.get("image_count"),
        }
        report["gee_downloads"] = {
            "before": before_info,
            "after": after_info,
        }

        with open(
            os.path.join(out_dir, "meta.json"),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(report["meta"], f, ensure_ascii=False, indent=2)

        # shutil.rmtree(input_dir, ignore_errors=True)
        shutil.rmtree(os.path.join(out_dir, "_work"), ignore_errors=True)

        try:
            report["master_id"] = await run_in_threadpool(
                db.save_run,
                report,
                out_dir,
                run_id,
                ulb,
                ward,
                "satellite",
                str(before_year),
                str(after_year),
            )
        except Exception as exc:
            report["db_error"] = str(exc)
            print("WARNING: could not save GEE run to database:", exc)

        report["files"] = {
            key: (
                "/results/" + run_id + "/"
                + os.path.relpath(path, out_dir).replace(os.sep, "/")
                if path else None
            )
            for key, path in report["files"].items()
        }

        return report

    except (ValueError, RuntimeError, NoOverlapError) as exc:
        # shutil.rmtree(out_dir, ignore_errors=True)
        return JSONResponse(
            status_code=422,
            content={"status": "error", "message": str(exc)},
        )

    except Exception as exc:
        # shutil.rmtree(out_dir, ignore_errors=True)
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(exc)},
        )

@app.post("/detect-change-wayback")
async def detect_change_wayback(
    latitude: float = Form(...),
    longitude: float = Form(...),
    before_year: int = Form(...),
    after_year: int = Form(...),
    area_km: float = Form(2.0),
    zoom: int = Form(18),
    ulb: str = Form(""),
    ward: str = Form(""),
):
    """High-resolution (about 0.5 m) change detection from Esri World Imagery Wayback.

    Same inputs as /detect-change-gee, but the pictures are sharp enough for the building pipeline
    (building_change.py), so the polygons are real building footprints instead of 10 m patches.
    """
    run_id = uuid.uuid4().hex[:8]
    out_dir = os.path.join(OUTPUT_ROOT, run_id)
    input_dir = os.path.join(out_dir, "_wayback_inputs")
    os.makedirs(input_dir, exist_ok=True)
    try:
        if before_year >= after_year:
            raise ValueError("after_year must be later than before_year.")
        if not 0.2 <= area_km <= WAYBACK_MAX_KM:
            raise ValueError(f"Area must be between 0.2 and {WAYBACK_MAX_KM:g} km.")
        before_path = os.path.join(input_dir, f"before_{before_year}.tif")
        after_path = os.path.join(input_dir, f"after_{after_year}.tif")
        before_info = await run_in_threadpool(
            download_wayback_image, latitude, longitude, before_year, before_path, area_km, zoom)
        after_info = await run_in_threadpool(
            download_wayback_image, latitude, longitude, after_year, after_path, area_km, zoom)

        # The two years can end up at different zoom levels (older releases are often coarser). Compare like with like.
        if before_info["zoom"] != after_info["zoom"]:
            zz = min(before_info["zoom"], after_info["zoom"])
            if before_info["zoom"] > zz:
                before_info = await run_in_threadpool(
                    download_wayback_image, latitude, longitude, before_year, before_path, area_km, zz, 2, None, None, zz)
            else:
                after_info = await run_in_threadpool(
                    download_wayback_image, latitude, longitude, after_year, after_path, area_km, zz, 2, None, None, zz)

        # Wayback releases are chained: if nothing was re-photographed here, both years are the same picture.
        if before_info["content_hash"] == after_info["content_hash"]:
            raise ValueError(
                f"Wayback has no different imagery for {before_year} and {after_year} at this place "
                f"(both map to release {before_info['release_date']}). Pick other years or use the GEE option.")

        report = await run_in_threadpool(
            detect_building_changes, before_path, after_path, out_dir,
            sensor="satellite", rgb_bands=(1, 2, 3))

        report["warnings"] = list(report.get("warnings") or []) + \
            list(before_info.get("warnings") or []) + list(after_info.get("warnings") or [])
        report["run_id"] = run_id
        report["meta"] = {
            "source": "Esri World Imagery Wayback", "ulb": ulb, "ward": ward,
            "before_year": before_year, "after_year": after_year, "sensor": "satellite",
            "latitude": latitude, "longitude": longitude, "area_km": area_km,
            "pixel_size_m": before_info.get("pixel_size_m"),
            "before_release": before_info.get("release_date"), "after_release": after_info.get("release_date"),
            "attribution": before_info.get("attribution"),
        }
        with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(report["meta"], f, ensure_ascii=False, indent=2)
        report["wayback_downloads"] = {"before": before_info, "after": after_info}
        shutil.rmtree(os.path.join(out_dir, "_work"), ignore_errors=True)

        try:
            report["master_id"] = await run_in_threadpool(
                db.save_run, report, out_dir, run_id, ulb, ward,
                report.get("sensor", "satellite"), str(before_year), str(after_year))
        except Exception as exc:
            report["db_error"] = str(exc)
            print("WARNING: could not save Wayback run to database:", exc)

        report["files"] = {
            key: ("/results/" + run_id + "/" + os.path.relpath(path, out_dir).replace(os.sep, "/") if path else None)
            for key, path in report["files"].items()
        }
        return report
    except (ValueError, RuntimeError, NoOverlapError) as exc:
        return JSONResponse(status_code=422, content={"status": "error", "message": str(exc)})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@app.post("/detect-change")
async def detect_change(
    before: UploadFile = File(...),
    after: UploadFile = File(...),
    scale_pct: int = Form(10),
    sensor: str = Form("drone"),
    rgb_bands: str = Form("1,2,3"),
    nir_band: int | None = Form(None),
    target_res_m: float | None = Form(None),
    pixel_size_m: float | None = Form(None),
    width_m: float | None = Form(None),
    centre: str | None = Form(None),
    min_area_m2: float | None = Form(None),
    ulb: str | None = Form(None),
    ward: str | None = Form(None),
    before_year: str | None = Form(None),
    after_year: str | None = Form(None),
    polygons: UploadFile | None = File(None),
):
    try:
        bands = tuple(int(x) for x in rgb_bands.split(","))
        if len(bands) != 3:
            raise ValueError
    except ValueError:
        return JSONResponse(status_code=422, content={"status": "error", "message": "rgb_bands must be three numbers like 1,2,3 (Red,Green,Blue)"})
    if sensor not in ("drone", "satellite"):
        return JSONResponse(status_code=422, content={"status": "error", "message": "sensor must be 'drone' or 'satellite'"})
    run_id = uuid.uuid4().hex[:8]
    out_dir = os.path.join(OUTPUT_ROOT, run_id)
    os.makedirs(out_dir, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        b_path = _save_upload(before, tmp, "before")
        a_path = _save_upload(after, tmp, "after")
        poly_path = _save_upload(polygons, tmp, "polygons") if polygons is not None and polygons.filename else None
        try:
            report = await run_in_threadpool(
                detect_building_changes, b_path, a_path, out_dir,
                polygons=poly_path, sensor=sensor, rgb_bands=bands, nir_band=nir_band,
                target_res_m=target_res_m, scale_pct=scale_pct,
                **{k: v for k, v in (("min_area_m2", min_area_m2), ("pixel_size_m", pixel_size_m),
                                     ("width_m", width_m), ("centre", centre or None)) if v is not None},
            )
        except NoOverlapError as e:
            return JSONResponse(status_code=422, content={"status": "error", "message": str(e)})
        except ValueError as e:
            return JSONResponse(status_code=422, content={"status": "error", "message": str(e)})
        except Exception as e:
            return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

    report["run_id"] = run_id
    report["meta"] = {"ulb": ulb, "ward": ward, "before_year": before_year, "after_year": after_year,
                      "sensor": sensor, "centre": (centre or None), "pixel_size_m": pixel_size_m}
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(report["meta"], f, ensure_ascii=False, indent=2)
    shutil.rmtree(os.path.join(out_dir, "_work"), ignore_errors=True)

    try:
        report["master_id"] = await run_in_threadpool(
            db.save_run, report, out_dir, run_id, ulb, ward, report.get("sensor", sensor), before_year, after_year)
    except Exception as e:
        report["db_error"] = str(e)
        print("WARNING: could not save to the database:", e)

    report["files"] = {k: (f"/results/{run_id}/" + os.path.relpath(v, out_dir).replace(os.sep, "/") if v else None)
                       for k, v in report["files"].items()}
    return report