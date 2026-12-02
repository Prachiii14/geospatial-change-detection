"""
gemini_detect.py - Gemini as the change DETECTOR.

Why: on screenshots from different imagery vendors (different sharpness, shadows, re-roofed buildings, tilted view) the
colour/edge candidates are mostly wrong, and a reviewer can only remove wrong ones - it can never add a change the
detector missed. Here Gemini looks at the two dates directly and lists the buildings that are new or demolished.

How
  1. The aligned images are cut into overlapping TILES (GEMINI_TILE_PX, default 768 px).
  2. For every tile, PREVIOUS and CURRENT are sent as two pictures; Gemini answers with boxes (0-1000 coordinates) and a
     confidence, and says when a shadow / haze makes it doubtful.
  3. Boxes are turned back into full-image pixels, filtered (size, shape, valid area), and the duplicates that appear
     in two overlapping tiles are merged.
  4. building_change.py then snaps each box to the real outline with GrabCut (polygon_refine.py).

States (same three as the reviewer)
  confirmed : confidence >= GEMINI_DETECT_CONFIRM_CONF (0.60) and no shadow/haze doubt
  uncertain : confidence between GEMINI_DETECT_MIN_CONF (0.35) and that, a shadow/haze doubt flag, or a box larger than
              8000 m2 (probably a whole block) - shown in yellow, but not counted
  dropped   : below GEMINI_DETECT_MIN_CONF

Reuses the quota handling of gemini_review.py (pacing, 429 waits, model fallback, 404 skip) and its answer cache.
"""
import os
import hashlib

import numpy as np
import cv2

try:
    from .gemini_review import (_Session, _env_float, _parse_json_loose, _as_bool, _cache_load, _cache_save,
                                _classify, _Quota, models_for)
except ImportError:
    from gemini_review import (_Session, _env_float, _parse_json_loose, _as_bool, _cache_load, _cache_save,
                               _classify, _Quota, models_for)

PROMPT_VERSION = "detect-v1"
MAX_AREA_M2 = 8000.0
MAX_ASPECT = 8.0


# ----------------------------------------------------------------------------
# tiles
# ----------------------------------------------------------------------------
def plan_tiles(h, w, tile=768, overlap=0.18):
    """Overlapping tiles (x0, y0, x1, y1) that cover the whole image. Images not much bigger than one tile stay whole."""
    def axis(n):
        if n <= tile * 1.15:
            return [(0, n)]
        step = max(1, int(tile * (1.0 - overlap)))
        k = int(np.ceil((n - tile) / float(step))) + 1
        starts = [int(round(v)) for v in np.linspace(0, n - tile, k)]
        return [(s, s + tile) for s in starts]
    return [(x0, y0, x1, y1) for (y0, y1) in axis(h) for (x0, x1) in axis(w)]


def _tile_images(bef, aft, rect, lo=640, hi=1024):
    """The same tile of both dates, scaled identically so the long side is between lo and hi pixels."""
    x0, y0, x1, y1 = rect
    out = []
    for im in (bef, aft):
        c = im[y0:y1, x0:x1]
        long_ = max(c.shape[:2])
        s = 1.0
        if long_ < lo:
            s = lo / float(long_)
        elif long_ > hi:
            s = hi / float(long_)
        if s != 1.0:
            c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        out.append(c)
    return out


def _jpg(im, q=88):
    return cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), q])[1].tobytes()


# ----------------------------------------------------------------------------
# prompt
# ----------------------------------------------------------------------------
def _prompt():
    return (
        "You compare two aerial/satellite images of the SAME place. IMAGE 1 is the PREVIOUS date, IMAGE 2 is the CURRENT "
        "date; both show exactly the same area at the same size. List every BUILDING that is NEW (absent in IMAGE 1, "
        "present in IMAGE 2) or DEMOLISHED (present in IMAGE 1, gone in IMAGE 2) - and nothing else.\n"
        "Rules:\n"
        "- A building that stands in BOTH images is NOT a change, even if its roof changed colour or material (blue tin "
        "sheet, paint, solar panels, new roofing), even if one picture is sharper, hazier or taken from a slightly "
        "different angle.\n"
        "- SHADOWS: a dark shadow, haze or tree cover can hide a building in one image. If you cannot clearly see bare "
        "ground (or rubble) where you think a building appeared or disappeared, either skip it or set "
        "\"shadow_or_haze_doubt\": true.\n"
        "- Roads, lanes, parked vehicles, vegetation, water, piles of material, map labels and map overlays (coloured "
        "road lines, pins, text) are not buildings.\n"
        "- A rebuilt site (old structure gone, a different structure now): report the old footprint as demolished and "
        "the new footprint as new.\n"
        "- One box per building roof, drawn tightly around that roof; for a complex with several roofs give one box per "
        "building, not one box for the whole block.\n"
        "Answer ONLY with JSON: {\"changes\": [{\"change\": \"new\" or \"demolished\", \"box_2d\": [ymin, xmin, ymax, "
        "xmax], \"confidence\": 0 to 1, \"shadow_or_haze_doubt\": true or false, \"reason\": \"at most 15 words\"}]}. "
        "box_2d uses coordinates from 0 to 1000 relative to the image size (the same in both images). "
        "If there are no changes return {\"changes\": []}."
    )


# ----------------------------------------------------------------------------
# boxes
# ----------------------------------------------------------------------------
def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_iou(a, b):
    """IoU of two axis-aligned boxes (x0, y0, x1, y1)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-9, _area(a) + _area(b) - inter)


def _overlap_min(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-9, min(_area(a), _area(b)))


def _merge(dets):
    """Merge same-class boxes that are the same building seen in two overlapping tiles (or cut by a tile edge)."""
    dets = list(dets)
    merged_count = 0
    changed = True
    while changed:
        changed = False
        for i in range(len(dets)):
            for j in range(i + 1, len(dets)):
                a, b = dets[i], dets[j]
                if a["c"] != b["c"]:
                    continue
                if box_iou(a["xyxy"], b["xyxy"]) > 0.4 or _overlap_min(a["xyxy"], b["xyxy"]) > 0.6:
                    best = a if a["confidence"] >= b["confidence"] else b
                    xyxy = (min(a["xyxy"][0], b["xyxy"][0]), min(a["xyxy"][1], b["xyxy"][1]),
                            max(a["xyxy"][2], b["xyxy"][2]), max(a["xyxy"][3], b["xyxy"][3]))
                    dets[i] = dict(best, xyxy=xyxy)
                    del dets[j]
                    merged_count += 1
                    changed = True
                    break
            if changed:
                break
    return dets, merged_count


# ----------------------------------------------------------------------------
# public function
# ----------------------------------------------------------------------------
def detect_changes(bef, aft, res, model_name, stats, min_area_m2, valid=None):
    """Ask Gemini for new / demolished buildings, tile by tile.

    Returns (candidates, detector_stats). Each candidate is a dict like the classical ones ("c": 1 demolished /
    2 new, "box": 4x2 float32 pixel polygon, "confidence") plus "source": "gemini", "review": "confirmed" |
    "uncertain" and "reason". detector_stats["tiles_ok"] == 0 means nothing could be analysed: the caller should
    fall back to the colour/edge detector.
    """
    from google import genai
    from google.genai import types

    H, W = bef.shape[:2]
    try:
        tile = max(256, int(os.environ.get("GEMINI_TILE_PX", "768")))
    except ValueError:
        tile = 768
    min_conf = _env_float("GEMINI_DETECT_MIN_CONF", 0.35)
    confirm_conf = _env_float("GEMINI_DETECT_CONFIRM_CONF", 0.60)
    rects = plan_tiles(H, W, tile)
    ds = {"tiles": len(rects), "tiles_ok": 0, "tiles_failed": 0, "cache_hits": 0, "raw": 0, "dropped_low_conf": 0,
          "dropped_filters": 0, "merged": 0, "confirmed": 0, "uncertain": 0, "tile_px": tile}

    sess = _Session(genai.Client(), types, models_for(model_name), stats)
    stats.setdefault("requests", 0)
    stats.setdefault("cache_hits", 0)
    cache = _cache_load()
    prompt = _prompt()
    dets = []

    for rect in rects:
        x0, y0, x1, y1 = rect
        pc, cc = _tile_images(bef, aft, rect)
        h_ = hashlib.sha1()
        h_.update(_jpg(pc, 80))
        h_.update(_jpg(cc, 80))
        h_.update(PROMPT_VERSION.encode())
        key = h_.hexdigest()
        items = cache.get(key)
        if items is not None:
            ds["cache_hits"] += 1
            stats["cache_hits"] += 1
        else:
            try:
                resp = sess.generate([prompt, "IMAGE 1 = PREVIOUS date:",
                                      types.Part.from_bytes(data=_jpg(pc), mime_type="image/jpeg"),
                                      "IMAGE 2 = CURRENT date:",
                                      types.Part.from_bytes(data=_jpg(cc), mime_type="image/jpeg")], max_tokens=4096)
                data = _parse_json_loose(resp.text)
                items = data.get("changes", []) if isinstance(data, dict) else data
                if not isinstance(items, list):
                    raise ValueError("answer has no 'changes' list")
                cache[key] = items
                _cache_save(cache)
            except Exception as exc:
                ds["tiles_failed"] += 1
                stats["last_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                kind, _ = ("daily", 0) if isinstance(exc, _Quota) else _classify(exc)
                if isinstance(exc, _Quota) or kind == "fatal":
                    break                                   # nothing more can be done in this run
                continue
        ds["tiles_ok"] += 1

        for it in items:
            try:
                ch = str(it.get("change", "")).strip().lower()
                c = 2 if ch.startswith("new") else 1 if ch.startswith("demol") else 0
                ymin, xmin, ymax, xmax = [float(np.clip(float(v), 0, 1000)) for v in it["box_2d"]]
                conf = float(np.clip(float(it.get("confidence", 0.0)), 0.0, 1.0))
            except (KeyError, TypeError, ValueError, AttributeError):
                ds["dropped_filters"] += 1
                continue
            ds["raw"] += 1
            if c == 0 or ymax <= ymin or xmax <= xmin:
                ds["dropped_filters"] += 1
                continue
            if conf < min_conf:
                ds["dropped_low_conf"] += 1
                continue
            bx0, by0 = x0 + xmin / 1000.0 * (x1 - x0), y0 + ymin / 1000.0 * (y1 - y0)
            bx1, by1 = x0 + xmax / 1000.0 * (x1 - x0), y0 + ymax / 1000.0 * (y1 - y0)
            w_m, h_m = (bx1 - bx0) * res, (by1 - by0) * res
            area_m2 = w_m * h_m
            if (area_m2 < 0.6 * min_area_m2
                    or max(w_m, h_m) / max(1e-6, min(w_m, h_m)) > MAX_ASPECT):
                ds["dropped_filters"] += 1
                continue
            too_large = area_m2 > MAX_AREA_M2              # a real complex can be this big, but a box this big is
            if too_large:                                   # usually a whole block: show it as uncertain, never drop it
                ds["too_large"] = ds.get("too_large", 0) + 1
            if valid is not None:
                sub = valid[int(by0):int(np.ceil(by1)), int(bx0):int(np.ceil(bx1))]
                if sub.size == 0 or float(sub.mean()) < 0.4:           # mostly outside the usable image (overlay, no data)
                    ds["dropped_filters"] += 1
                    continue
            doubt = bool(_as_bool(it.get("shadow_or_haze_doubt")))
            why = str(it.get("reason", ""))[:200] + (" (very large box: check it covers ONE building)" if too_large else "")
            dets.append(dict(c=c, xyxy=(bx0, by0, bx1, by1), confidence=conf, doubt=doubt or too_large, reason=why,
                             shadow_doubt=doubt))

    dets, ds["merged"] = _merge(dets)
    cands = []
    for d in dets:
        x0_, y0_, x1_, y1_ = d["xyxy"]
        box = np.array([[x0_, y0_], [x1_, y0_], [x1_, y1_], [x0_, y1_]], np.float32)
        confirmed = d["confidence"] >= confirm_conf and not d["doubt"]
        ds["confirmed" if confirmed else "uncertain"] += 1
        note = d["reason"] + (" (shadow/haze doubt)" if d.get("shadow_doubt") else "")
        cands.append(dict(c=d["c"], box=box, confidence=d["confidence"], mb=0.0, ma=0.0, direction_consistency=0.0,
                          source="gemini", review="confirmed" if confirmed else "uncertain", reason=note.strip()))
    return cands, ds