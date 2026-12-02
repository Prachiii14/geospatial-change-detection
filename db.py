"""PostgreSQL persistence for GIS building-change runs and per-polygon property details."""
import json
import os
import re
import shutil
import psycopg2
from psycopg2.extras import Json

MEDIA_ROOT = os.path.abspath(os.environ.get("MEDIA_ROOT", "media"))
IMAGE_TYPES = ("satellite", "drone")
CHANGE_TYPES = ("demolished", "new_building")


def ensure_media():
    for t in IMAGE_TYPES:
        os.makedirs(os.path.join(MEDIA_ROOT, t), exist_ok=True)


def connect():
    return psycopg2.connect(
        host=os.environ.get("PGHOST", "localhost"), port=os.environ.get("PGPORT", "5432"),
        dbname=os.environ.get("PGDATABASE", "gis_change_detection"),
        user=os.environ.get("PGUSER", "postgres"), password=os.environ.get("PGPASSWORD"),
        connect_timeout=5)


def init_db():
    """Create tables from schema.sql, including the additive property-details table."""
    schema_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema.sql")
    with open(schema_path, encoding="utf-8") as f:
        sql = f.read()
    with connect() as c, c.cursor() as cur:
        cur.execute(sql)


def list_runs():
    """Rows for the dashboard, newest first."""
    with connect() as c, c.cursor() as cur:
        cur.execute("SELECT run_id, ulb, ward, before_year, after_year, image_type, media_folder "
                    "FROM change_master ORDER BY id DESC")
        keys = ("run_id", "ulb", "ward", "before_year", "after_year", "image_type", "media_folder")
        return [dict(zip(keys, r)) for r in cur.fetchall()]


def _slug(text):
    return re.sub(r"[^\w]+", "-", str(text or ""), flags=re.UNICODE).strip("-").lower() or "x"


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _centroid(ring):
    pts = [(float(x), float(y)) for x, y in ring]
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def _part_of(px, parts):
    """Part number whose pixel window contains the polygon's centre (None if it cannot be told)."""
    try:
        cx, cy = _centroid(px[0])
    except Exception:
        return None
    for part in parts or []:
        g = part.get("grid_size")
        if not g or part.get("no_data"):
            continue
        x0, y0 = g.get("x0", 0), g.get("y0", 0)
        if x0 <= cx < x0 + g["w"] and y0 <= cy < y0 + g["h"]:
            return part.get("part")
    return None


def _store_polygons(cur, run_id, folder_path, parts):
    """Insert every feature of <folder>/changes.geojson into building_polygon (same IDs as the shapefile)."""
    gj = os.path.join(folder_path, "changes.geojson")
    if not os.path.isfile(gj):
        return 0
    with open(gj, encoding="utf-8") as f:
        feats = json.load(f).get("features", [])
    n = 0
    for ft in feats:
        pr = ft.get("properties") or {}
        pid, change = _int(pr.get("id")), str(pr.get("change") or "")
        if pid is None or change not in CHANGE_TYPES or not ft.get("geometry"):
            continue
        cur.execute(
            """INSERT INTO building_polygon (run_id, polygon_id, change_type, area_m2, confidence, part_no, geometry)
               VALUES (%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (run_id, polygon_id) DO UPDATE SET
                 change_type=EXCLUDED.change_type, area_m2=EXCLUDED.area_m2, confidence=EXCLUDED.confidence,
                 part_no=EXCLUDED.part_no, geometry=EXCLUDED.geometry""",
            (run_id, pid, change, pr.get("area_m2"), pr.get("confidence"),
             _part_of(pr.get("px"), parts) if pr.get("px") else None, Json(ft["geometry"])))
        n += 1
    return n


def _ensure_polygons(cur, run_id):
    """Back-fill building_polygon for a run saved before the table existed (reads the files in media)."""
    cur.execute("SELECT 1 FROM building_polygon WHERE run_id = %s LIMIT 1", (run_id,))
    if cur.fetchone():
        return
    cur.execute("SELECT media_folder FROM change_master WHERE run_id = %s", (run_id,))
    row = cur.fetchone()
    if not row:
        return
    folder_path = os.path.join(MEDIA_ROOT, *row[0].split("/"))
    parts = []
    pj = os.path.join(folder_path, "parts.json")
    if os.path.isfile(pj):
        try:
            with open(pj, encoding="utf-8") as f:
                parts = json.load(f).get("parts", [])
        except (OSError, ValueError):
            parts = []
    _store_polygons(cur, run_id, folder_path, parts)


def save_run(report, out_dir, run_id, ulb, ward, image_type, before_year, after_year):
    """Copy run files into media and insert master + part rows. Returns master id."""
    if image_type not in IMAGE_TYPES:
        raise ValueError(f"image_type must be one of {IMAGE_TYPES}")
    ulb = (ulb or "").strip() or "unknown"
    ward = (ward or "").strip() or "unknown"
    ensure_media()
    folder = f"{image_type}/{_slug(ulb)}_{_slug(ward)}_{before_year or 'x'}-{after_year or 'x'}_{run_id}"
    dest = os.path.join(MEDIA_ROOT, *folder.split("/"))
    shutil.copytree(out_dir, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("_work"))

    def rel(p):
        if not p:
            return None
        ap, ao = os.path.abspath(p), os.path.abspath(out_dir)
        inside = os.path.relpath(ap, ao) if ap.startswith(ao + os.sep) else p
        return f"{folder}/{inside.replace(os.sep, '/')}"

    f = report.get("files", {})
    with connect() as c, c.cursor() as cur:
        cur.execute(
            """INSERT INTO change_master (run_id, ulb, ward, image_type, before_year, after_year, media_folder,
                   pixel_size_m, demolished_count, demolished_area_m2, new_building_count, new_building_area_m2,
                   similar_percent, comparison_path, overlay_path, difference_path, top_changes_path, geojson_path,
                   shapefile_path, shapefile_zip_path, class_raster_path, report_path, warnings, notes)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
            (run_id, ulb, ward, image_type, _int(before_year), _int(after_year), folder,
             report.get("pixel_size_m"), report.get("demolished_count"), report.get("demolished_area_m2"),
             report.get("new_building_count"), report.get("new_building_area_m2"), report.get("similar_percent"),
             rel(f.get("comparison")), rel(f.get("overlay")), rel(f.get("difference")), rel(f.get("montage")),
             rel(f.get("geojson")), rel(f.get("shapefile")), rel(f.get("shapefile_zip")), rel(f.get("class_raster")),
             rel("report.json"), Json(report.get("warnings") or []), Json(report.get("notes") or [])))
        master_id = cur.fetchone()[0]
        for p in report.get("parts", []):
            cur.execute(
                """INSERT INTO change_part (master_id, part_no, no_data, demolished_count, demolished_area_m2,
                       new_building_count, new_building_area_m2, similar_percent, comparison_path,
                       shapefile_path, shapefile_zip_path)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (master_id, p["part"], bool(p.get("no_data")), p.get("demolished_count"), p.get("demolished_area_m2"),
                 p.get("new_building_count"), p.get("new_building_area_m2"), p.get("similar_percent"),
                 rel(p.get("comparison")), rel(p.get("shapefile")), rel(p.get("shapefile_zip"))))
        _store_polygons(cur, run_id, dest, report.get("parts", []))
    return master_id


def _resolve_run(cur, run_id=None, folder=None):
    if run_id:
        cur.execute("SELECT run_id FROM change_master WHERE run_id = %s", (run_id,))
    elif folder:
        cur.execute("SELECT run_id FROM change_master WHERE media_folder = %s", (folder.strip("/\\"),))
    else:
        raise ValueError("run_id or folder is required")
    row = cur.fetchone()
    if not row:
        return None
    return row[0]


def _polygon_row(cur, run_id, polygon_id):
    cur.execute("""SELECT change_type, area_m2, confidence, part_no FROM building_polygon
                   WHERE run_id=%s AND polygon_id=%s""", (run_id, polygon_id))
    r = cur.fetchone()
    return None if not r else {"change_type": r[0], "area_m2": r[1], "confidence": r[2], "part_no": r[3]}


def get_property_details(polygon_id, run_id=None, folder=None):
    """One polygon of one saved run: what the detector found + the owner it is mapped to (if any)."""
    with connect() as c, c.cursor() as cur:
        resolved = _resolve_run(cur, run_id, folder)
        if not resolved:
            return None
        _ensure_polygons(cur, resolved)
        poly = _polygon_row(cur, resolved, polygon_id)
        cur.execute("""SELECT owner_name, property_number, change_type, area_m2, updated_at
                       FROM building_property WHERE run_id=%s AND polygon_id=%s""", (resolved, polygon_id))
        row = cur.fetchone()
        out = {"run_id": resolved, "polygon_id": polygon_id, "polygon": poly, "exists": bool(row)}
        if row:
            out.update(owner_name=row[0], property_number=row[1], change_type=row[2], area_m2=row[3],
                       updated_at=row[4].isoformat() if row[4] else None)
        return out


def list_polygons(run_id=None, folder=None):
    """All polygons of a run with their mapping status (used to mark mapped polygons on the map)."""
    with connect() as c, c.cursor() as cur:
        resolved = _resolve_run(cur, run_id, folder)
        if not resolved:
            return None
        _ensure_polygons(cur, resolved)
        cur.execute("""SELECT g.polygon_id, g.change_type, g.area_m2, g.confidence, g.part_no,
                              p.owner_name, p.property_number, p.change_type
                       FROM building_polygon g
                       LEFT JOIN building_property p ON p.run_id = g.run_id AND p.polygon_id = g.polygon_id
                       WHERE g.run_id=%s ORDER BY g.polygon_id""", (resolved,))
        return {"run_id": resolved, "polygons": [
            {"polygon_id": r[0], "change_type": r[1], "area_m2": r[2], "confidence": r[3], "part_no": r[4],
             "mapped": r[5] is not None, "owner_name": r[5], "property_number": r[6], "mapped_change_type": r[7]}
            for r in cur.fetchall()]}


def save_property_details(polygon_id, owner_name, property_number, change_type=None,
                          area_m2=None, run_id=None, folder=None):
    """Map owner / property number to a polygon of a saved run.  The polygon must exist in that run."""
    if change_type is not None and change_type not in CHANGE_TYPES:
        raise ValueError(f"change_type must be one of {CHANGE_TYPES}")
    with connect() as c, c.cursor() as cur:
        resolved = _resolve_run(cur, run_id, folder)
        if not resolved:
            raise LookupError("Comparison run was not found in the database")
        _ensure_polygons(cur, resolved)
        poly = _polygon_row(cur, resolved, polygon_id)
        if not poly:
            raise LookupError(f"Polygon {polygon_id} does not belong to this run")
        change_type = change_type or poly["change_type"]
        area_m2 = poly["area_m2"] if poly["area_m2"] is not None else area_m2
        cur.execute("""INSERT INTO building_property
                       (run_id, polygon_id, owner_name, property_number, change_type, area_m2, updated_at)
                       VALUES (%s,%s,%s,%s,%s,%s,now())
                       ON CONFLICT (run_id, polygon_id) DO UPDATE SET
                         owner_name=EXCLUDED.owner_name,
                         property_number=EXCLUDED.property_number,
                         change_type=EXCLUDED.change_type,
                         area_m2=EXCLUDED.area_m2,
                         updated_at=now()
                       RETURNING polygon_id, owner_name, property_number, change_type, area_m2, updated_at""",
                    (resolved, polygon_id, owner_name.strip(), property_number.strip(), change_type, area_m2))
        row = cur.fetchone()
        return {"run_id": resolved, "polygon_id": row[0], "exists": True, "polygon": poly,
                "owner_name": row[1], "property_number": row[2], "change_type": row[3], "area_m2": row[4],
                "updated_at": row[5].isoformat() if row[5] else None}