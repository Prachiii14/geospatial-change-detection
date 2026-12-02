"""
change_router.py - plug building change detection into an existing FastAPI app.

    from change_router import router          # or: from <your_package>.change_router import router
    app.include_router(router)

Adds two endpoints (no static-file mount needed):
    POST /change/detect                         upload before + after (+ optional polygons)
    GET  /change/results/{run_id}/{file_path}   download any result file

Results are stored under CHANGE_OUTPUT_DIR (default: output/api_runs).
"""
import os
import shutil
import tempfile
import uuid

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, FileResponse

try:                                    # works inside a package ...
    from .building_change import detect_building_changes, NoOverlapError
except ImportError:                     # ... and as a flat file next to main.py
    from building_change import detect_building_changes, NoOverlapError

OUTPUT_ROOT = os.path.abspath(os.environ.get("CHANGE_OUTPUT_DIR", os.path.join("output", "api_runs")))

router = APIRouter(prefix="/change", tags=["building-change-detection"])


def _save_upload(upload: UploadFile, folder: str, name: str) -> str:
    ext = os.path.splitext(upload.filename or "")[1].lower() or ".ecw"
    path = os.path.join(folder, name + ext)
    with open(path, "wb") as f:
        shutil.copyfileobj(upload.file, f)
    return path


@router.post("/detect")
async def detect(
    before: UploadFile = File(...),
    after: UploadFile = File(...),
    scale_pct: int = Form(10),                       # ECW down-sampling percent
    sensor: str = Form("drone"),                      # "drone" (default) or "satellite"
    rgb_bands: str = Form("1,2,3"),                   # band numbers of Red,Green,Blue in the file
    nir_band: int | None = Form(None),                # optional near-infrared band number
    target_res_m: float | None = Form(None),
    pixel_size_m: float | None = Form(None),          # JPG/PNG screenshots: metres per pixel (default guess 0.8)
    width_m: float | None = Form(None),
    centre: str | None = Form(None),          # optional coarser analysis pixel size (m)
    min_area_m2: float | None = Form(None),          # default depends on sensor (15 drone / 30 satellite)                 # ignore changes smaller than this
    polygons: UploadFile | None = File(None),        # optional GeoJSON / GPKG plots or footprints
):
    try:
        bands = tuple(int(x) for x in rgb_bands.split(","))
        if len(bands) != 3:
            raise ValueError
    except ValueError:
        return JSONResponse(status_code=422, content={"status": "error",
                            "message": "rgb_bands must be three numbers like 1,2,3 (Red,Green,Blue)"})
    if sensor not in ("drone", "satellite"):
        return JSONResponse(status_code=422, content={"status": "error",
                            "message": "sensor must be 'drone' or 'satellite'"})
    run_id = uuid.uuid4().hex[:8]
    out_dir = os.path.join(OUTPUT_ROOT, run_id)
    os.makedirs(out_dir, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        b_path = _save_upload(before, tmp, "before")
        a_path = _save_upload(after, tmp, "after")
        p_path = _save_upload(polygons, tmp, "polygons") if polygons is not None and polygons.filename else None
        try:
            report = await run_in_threadpool(
                detect_building_changes, b_path, a_path, out_dir,
                polygons=p_path, sensor=sensor, rgb_bands=bands, nir_band=nir_band,
                target_res_m=target_res_m, scale_pct=scale_pct,
                **{k: v for k, v in (("min_area_m2", min_area_m2), ("pixel_size_m", pixel_size_m), ("width_m", width_m),
                                     ("centre", centre or None)) if v is not None},
            )
        except NoOverlapError as e:
            return JSONResponse(status_code=422, content={"status": "error", "message": str(e)})
        except ValueError as e:                      # bad input (for example a location typed wrongly)
            return JSONResponse(status_code=422, content={"status": "error", "message": str(e)})
        except Exception as e:
            return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

    report["files"] = {
        k: (f"/change/results/{run_id}/" + os.path.relpath(v, out_dir).replace(os.sep, "/") if v else None)
        for k, v in report["files"].items()
    }
    report["run_id"] = run_id
    shutil.rmtree(os.path.join(out_dir, "_work"), ignore_errors=True)
    return report


@router.get("/results/{run_id}/{file_path:path}")
def results(run_id: str, file_path: str):
    base = os.path.realpath(os.path.join(OUTPUT_ROOT, run_id))
    full = os.path.realpath(os.path.join(base, file_path))
    if not full.startswith(base + os.sep) or not os.path.isfile(full):     # block ../ tricks
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(full)