"""
gemini_review.py - ask Gemini to double-check change candidates WITHOUT burning the free quota.

Why this exists: the free Gemini tier allows only a few requests per minute and per day, and every model has its own
counters. Sending one request per candidate (up to 120 per comparison) hits "429 RESOURCE_EXHAUSTED" at once.

What it does instead
  * BATCHING   : many candidates are drawn on ONE picture ("contact sheet") and reviewed in ONE request.
  * PACING     : a minimum time between requests (GEMINI_MIN_INTERVAL seconds), automatically slower after a 429.
  * 429 SMARTS : waits the time Google asks for ("retryDelay"); when a model's DAILY quota is used up (or its limit is 0)
                 it moves on to the next model in GEMINI_MODELS, because each model has its own counters.
  * CACHE      : answers are remembered in a file, so running the same comparison again costs zero requests.
  * SAFE       : any failure keeps the candidate (the normal detector's answer), exactly like before.

Environment variables (all optional)
  GEMINI_MODELS         comma list tried in order, e.g. "gemini-3.8-flash,gemini-3.7-flash,gemini-3.5-flash-lite"
  GEMINI_BATCH_SIZE     candidates per request (default 8)
  GEMINI_MIN_INTERVAL   seconds between requests (default 6; use 13 if your limit is 5 requests per minute)
  GEMINI_CACHE          cache file (default output/gemini_cache.json, "off" to disable)
"""
import os
import re
import json
import time
import hashlib

import numpy as np
import cv2

NON_BUILDING = {"road", "vegetation", "bare_ground", "shadow", "water", "other"}
UNSEEN = {"shadow", "haze", "blocked", "unclear"}      # the ground inside the outline cannot be seen on that date
PROMPT_VERSION = "v2-three-state"                      # part of the cache key: changing the prompt invalidates old answers
# Tried in this order when GEMINI_MODELS is not set. (gemini-2.5-flash is closed to new users: it answers 404.)
DEFAULT_FALLBACKS = ("gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite")


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def _env_int(name, default):
    try:
        return max(1, int(os.environ.get(name, default)))
    except ValueError:
        return default


def _env_float(name, default):
    try:
        return max(0.0, float(os.environ.get(name, default)))
    except ValueError:
        return default


def _as_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return {"true": True, "false": False}.get(v.strip().lower())
    return None


def _parse_json_loose(text):
    t = (text or "").strip()
    if not t:
        raise ValueError("empty answer from Gemini")
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S).strip()
    try:
        return json.loads(t)
    except ValueError:
        m = re.search(r"(\{.*\}|\[.*\])", t, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def _decide(expected_class, prev_b, cur_b, category, confidence, prev_view="clear", cur_view="clear"):
    """Three-state answer: "confirmed" | "uncertain" | "rejected", plus a short reason.

    rejected  : Gemini is clearly sure (confidence >= 0.70) that the change is not real
    confirmed : Gemini is clearly sure it is real AND the date that must be 'empty' can actually be seen
    uncertain : everything else - low confidence, 'uncertain' category, or shadow / haze / trees hiding the ground
                on the date that should show no building (a shadow can hide an existing building)
    """
    is_new = "new" in expected_class
    if category == "uncertain" or confidence < 0.70:
        return "uncertain", "Gemini was not sure"
    if category == "shadow":
        return "uncertain", "a shadow covers the spot where the building should be visible"
    if is_new:
        if cur_b is False or category in NON_BUILDING:
            return "rejected", "no building on the current date"
        if prev_b is True:
            return "rejected", "building already existed on the previous date"
        if prev_b is False and cur_b is True:
            if prev_view in UNSEEN:
                return "uncertain", f"previous date is hidden by {prev_view}: cannot prove the building was absent"
            return "confirmed", None
    else:
        if prev_b is False or category in NON_BUILDING:
            return "rejected", "no building on the previous date"
        if cur_b is True:
            return "rejected", "building still standing on the current date"
        if prev_b is True and cur_b is False:
            if cur_view in UNSEEN:
                return "uncertain", f"current date is hidden by {cur_view}: cannot prove the building is gone"
            return "confirmed", None
    return "uncertain", "answer was incomplete"


# ----------------------------------------------------------------------------
# the contact sheet
# ----------------------------------------------------------------------------
def _crops(before, after, polygon, size):
    """Square crops (previous, current) around the candidate, with the candidate outlined. Plain crops are returned too
    (used for the cache key)."""
    h, w = before.shape[:2]
    pts = np.round(np.asarray(polygon, np.float32)).astype(np.int32)
    x, y, bw, bh = cv2.boundingRect(pts)
    half = max(bw, bh) // 2 + max(16, int(max(bw, bh) * 0.5))
    cx, cy = x + bw // 2, y + bh // 2
    X0, Y0, X1, Y1 = cx - half, cy - half, cx + half, cy + half
    padl, padt, padr, padb = max(0, -X0), max(0, -Y0), max(0, X1 - w), max(0, Y1 - h)
    plain, drawn = [], []
    for im in (before, after):
        c = im[max(0, Y0):min(h, Y1), max(0, X0):min(w, X1)]
        c = cv2.copyMakeBorder(c, padt, padb, padl, padr, cv2.BORDER_CONSTANT, value=(128, 128, 128))
        interp = cv2.INTER_CUBIC if c.shape[0] < size else cv2.INTER_AREA
        c = cv2.resize(c, (size, size), interpolation=interp)
        plain.append(c)
        d = c.copy()
        s = size / float(2 * half)
        local = np.round((pts.astype(np.float32) - np.array([X0, Y0], np.float32)) * s).astype(np.int32)
        cv2.polylines(d, [local], True, (255, 255, 0), 2, cv2.LINE_AA)
        drawn.append(d)
    return plain, drawn


def _sheet(cells, size, cols=2):
    """cells: list of (number, drawn_pair). Returns a JPEG-ready BGR picture."""
    rows = []
    for r in range(0, len(cells), cols):
        row = []
        for number, (prev, cur) in cells[r:r + cols]:
            strip = np.full((26, 2 * size, 3), 35, np.uint8)
            cv2.putText(strip, f"#{number}   PREVIOUS | CURRENT", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
            row.append(np.vstack([strip, np.hstack([prev, cur])]))
        while len(row) < cols:
            row.append(np.full_like(row[0], 60))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def _prompt(items):
    lines = "\n".join(f"  #{n}: the detector says this is a {cls}" for n, cls in items)
    return (
        "You review building changes between two dates of aerial/satellite imagery. The picture is a contact sheet: "
        "every cell has a number (#1, #2, ...), the PREVIOUS date on the left and the CURRENT date on the right, and the "
        "candidate outlined in cyan in both. The two dates often differ in sharpness, haze, colour, season and viewing "
        "angle: ignore those differences and judge only whether a BUILDING (a compact man-made structure with a roof, roof "
        "edges or walls) is present inside the cyan outline on each date. A building whose roof only changed colour or "
        "material (blue tin sheet, paint, solar panels) is the SAME building. Roads, lanes, footpaths, gaps between "
        "houses, grass, trees, bare soil, water, vehicles, map labels and map road overlays are NOT buildings.\n"
        "SHADOWS: a dark shadow, haze or tree cover can hide a building. If you cannot clearly see the ground inside the "
        "outline on a date, do NOT guess: set that date's view to shadow, haze or blocked and use category uncertain.\n"
        "CATEGORY means what is inside the outline on the date where a building is EXPECTED to be: the CURRENT date for a "
        "new candidate, the PREVIOUS date for a demolished one. If a shadow covers that spot, the category is shadow.\n"
        "Candidates:\n" + lines + "\n"
        "Answer ONLY with JSON of this shape: {\"items\": [{\"id\": 1, \"previous_has_building\": true or false, "
        "\"current_has_building\": true or false, \"previous_view\": one of clear, shadow, haze, blocked, "
        "\"current_view\": one of clear, shadow, haze, blocked, \"category\": one of building_roof, road, vegetation, "
        "bare_ground, shadow, water, other, uncertain, \"confidence\": 0 to 1, \"reason\": at most 15 words}, ...]} "
        "with exactly one entry per candidate number. If you cannot tell, use category uncertain and confidence below 0.5."
    )


# ----------------------------------------------------------------------------
# talking to Gemini: pacing + 429 handling + model fallback
# ----------------------------------------------------------------------------
class _Quota(Exception):
    pass


def _classify(exc):
    """-> (kind, wait_seconds). kind: fatal | daily | minute | transient | other"""
    msg = (type(exc).__name__ + " " + str(exc)).lower()
    if re.search(r"\b(401|403)\b", msg) or any(k in msg for k in (
            "api key not valid", "api_key_invalid", "permission_denied", "unauthenticated", "api key was reported",
            "no api key", "default credentials")):
        return "fatal", 0.0
    if re.search(r"\b404\b", msg) or "not_found" in msg or "no longer available" in msg or "is not found" in msg:
        return "model_gone", 0.0                       # this model name does not exist (any more) for this key
    if "429" in msg or "resource_exhausted" in msg or "exceeded your current quota" in msg:
        m = re.search(r"retrydelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)\s*s", msg) or \
            re.search(r"retry in (\d+(?:\.\d+)?)\s*s", msg)
        wait = float(m.group(1)) + 1.0 if m else None
        if "perday" in msg or "per day" in msg or "requests_per_day" in msg or "limit: 0" in msg:
            return "daily", 0.0
        return "minute", (wait if wait is not None else 20.0)
    if any(k in msg for k in ("500", "503", "unavailable", "overloaded", "timeout", "deadline")):
        return "transient", 3.0
    return "other", 0.0


def _config(types, model, max_tokens, thinking=True):
    """Thinking tokens are taken from max_output_tokens, so keep thinking small or the JSON answer is cut off.
    Gemini 3.x: thinking_level "low" ("minimal" is not supported on 3.8 Flash). Gemini 2.5 Flash: budget 0.
    Needs a recent SDK:  pip install -U google-genai"""
    kw = dict(response_mime_type="application/json", temperature=0.0, max_output_tokens=max_tokens)
    m = model.lower()
    if thinking:
        try:
            if "gemini-3" in m:
                kw["thinking_config"] = types.ThinkingConfig(thinking_level="low")
            elif "2.5" in m and "flash" in m:
                kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        except Exception:
            pass                                       # old SDK without these fields: the model default is used
    return types.GenerateContentConfig(**kw)


class _Session:
    def __init__(self, api, types, models, stats):
        self.api, self.types, self.models, self.stats = api, types, list(models), stats
        self.i = 0
        self.last = 0.0
        self.interval = _env_float("GEMINI_MIN_INTERVAL", 6.0)
        self.minute_hits = {}
        self.no_thinking = set()

    @property
    def model(self):
        return self.models[self.i] if self.i < len(self.models) else None

    def _pace(self):
        gap = self.interval - (time.time() - self.last)
        if gap > 0:
            time.sleep(gap)
        self.last = time.time()

    def generate(self, contents, max_tokens=4096):
        while True:
            model = self.model
            if model is None:
                gone = self.stats.get("models_unavailable", [])
                if gone and len(gone) >= len(self.models):
                    raise _Quota("none of these models exists for your API key (404): " + ", ".join(self.models) +
                                 ". Set GEMINI_MODELS to a model your key can use (list: ai.google.dev/gemini-api/docs/models).")
                raise _Quota("every model in GEMINI_MODELS has used up its quota right now. "
                             "Wait for the quota to reset, add another model to GEMINI_MODELS, or enable billing.")
            self._pace()
            try:
                resp = self.api.models.generate_content(model=model, contents=contents,
                                                        config=_config(self.types, model, max_tokens,
                                                                        thinking=model not in self.no_thinking))
                self.stats["requests"] = self.stats.get("requests", 0) + 1
                used = self.stats.setdefault("models_used", [])
                if model not in used:
                    used.append(model)
                self.stats["model"] = model
                return resp
            except Exception as exc:
                kind, wait = _classify(exc)
                if kind == "model_gone":
                    print(f"NOTE: Gemini model {model} is not available for this key (404); trying the next model.")
                    self.stats.setdefault("models_unavailable", []).append(model)
                    self.i += 1
                    continue
                if kind == "other" and "thinking" in str(exc).lower() and model not in self.no_thinking:
                    print(f"NOTE: {model} rejected the thinking setting; retrying it without.")
                    self.no_thinking.add(model)
                    continue
                if kind in ("fatal", "other"):
                    raise
                # if kind == "daily":
                #     print(f"NOTE: Gemini model {model} has no quota left (daily limit or limit 0); trying the next model.")
                #     self.i += 1
                #     continue
                # hits = self.minute_hits[model] = self.minute_hits.get(model, 0) + 1
                if kind == "daily":
                    print(
                        f"WARNING: Gemini quota exhausted for model {model}. "
                        "Stopping Gemini verification; remaining candidates will use fallback."
                    )
                    self.i = len(self.models)
                    raise _Quota(
                        f"Gemini quota exhausted for model {model}; "
                        "normal detector fallback will be used."
                    )

                hits = self.minute_hits[model] = self.minute_hits.get(model, 0) + 1
                if kind == "minute":
                    self.interval = min(30.0, max(self.interval * 1.5, 8.0))
                if hits > 3:                                                       # keeps failing: treat as used up
                    print(f"NOTE: Gemini model {model} keeps refusing; trying the next model.")
                    self.i += 1
                    continue
                print(f"NOTE: Gemini asked to slow down ({kind}); waiting {wait:.0f}s then retrying.")
                time.sleep(min(wait, 75.0))


# ----------------------------------------------------------------------------
# cache
# ----------------------------------------------------------------------------
def _cache_path():
    p = os.environ.get("GEMINI_CACHE", os.path.join("output", "gemini_cache.json"))
    return None if str(p).lower() in ("off", "0", "false", "") else p


def _cache_load():
    p = _cache_path()
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _cache_save(cache):
    p = _cache_path()
    if not p:
        return
    try:
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(cache, f)
    except Exception:
        pass


def _key(plain_pair, expected_class):
    h = hashlib.sha1()
    for im in plain_pair:
        h.update(cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), 80])[1].tobytes())
    h.update(expected_class.encode())
    h.update(PROMPT_VERSION.encode())
    return h.hexdigest()


# ----------------------------------------------------------------------------
# public function
# ----------------------------------------------------------------------------
def models_for(model_name):
    """Models to try, in order: GEMINI_MODELS if set, else the configured model followed by the fallbacks."""
    models = [m.strip() for m in os.environ.get("GEMINI_MODELS", "").split(",") if m.strip()]
    if not models:
        models = [model_name] + [m for m in DEFAULT_FALLBACKS if m != model_name]
    return models


def review_candidates(cands, before_bgr, after_bgr, model_name, stats, size=224):
    """Review candidates in batches. `cands` are dicts with "c" (1 demolished / 2 new) and "box" (pixel polygon).
    Returns {id(candidate): (result, error)} where result = (decision, detail) like the single-candidate review, or
    (None, exception) for candidates of a batch that could not be reviewed (the caller keeps those)."""
    from google import genai
    from google.genai import types

    out = {}
    if not cands:
        return out
    models = models_for(model_name)
    batch = _env_int("GEMINI_BATCH_SIZE", 8)
    api = genai.Client()
    sess = _Session(api, types, models, stats)
    cache = _cache_load()
    stats.setdefault("requests", 0)
    stats.setdefault("cache_hits", 0)
    stats["batch_size"] = batch
    stats["models_tried_order"] = models

    jobs = []
    for cd in cands:
        expected = "demolished building" if cd["c"] == 1 else "new building"
        plain, drawn = _crops(before_bgr, after_bgr, cd["box"], size)
        k = _key(plain, expected)
        hit = cache.get(k)
        if hit:
            stats["cache_hits"] += 1
            out[id(cd)] = ((hit["decision"], hit["detail"]), None)
        else:
            jobs.append((cd, expected, drawn, k))

    for s in range(0, len(jobs), batch):
        chunk = jobs[s:s + batch]
        cells = [(n + 1, drawn) for n, (_, _, drawn, _) in enumerate(chunk)]
        sheet = _sheet(cells, size)
        ok, enc = cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        try:
            resp = sess.generate([_prompt([(n + 1, e) for n, (_, e, _, _) in enumerate(chunk)]),
                                  types.Part.from_bytes(data=enc.tobytes(), mime_type="image/jpeg")])
            data = _parse_json_loose(resp.text)
            items = data.get("items", []) if isinstance(data, dict) else data
            by_id = {}
            for it in items:
                try:
                    by_id[int(it.get("id"))] = it
                except (TypeError, ValueError, AttributeError):
                    continue
        except Exception as exc:
            for cd, _, _, _ in chunk:
                out[id(cd)] = (None, exc)
            stats["last_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            kind, _ = _classify(exc) if not isinstance(exc, _Quota) else ("daily", 0)
            if isinstance(exc, _Quota) or kind in ("fatal",):
                break                                   # nothing more can be done in this run
            continue                                    # a bad answer for one batch: keep going with the next
        for n, (cd, expected, _, k) in enumerate(chunk, start=1):
            it = by_id.get(n)
            if it is None:
                stats["unanswered"] = stats.get("unanswered", 0) + 1
                detail = {"previous_has_building": None, "current_has_building": None, "category": "uncertain",
                          "confidence": 0.0, "reason": "not answered", "note": "Gemini did not answer for this candidate",
                          "reject_because": None}
                out[id(cd)] = (("uncertain", detail), None)
                continue
            category = str(it.get("category", "uncertain")).strip().lower()
            try:
                conf = float(np.clip(float(it.get("confidence", 0.0)), 0.0, 1.0))
            except (TypeError, ValueError):
                conf = 0.0
            pb, cb = _as_bool(it.get("previous_has_building")), _as_bool(it.get("current_has_building"))
            pv = str(it.get("previous_view", "clear")).strip().lower()
            cv_ = str(it.get("current_view", "clear")).strip().lower()
            decision, why = _decide(expected, pb, cb, category, conf, pv, cv_)
            detail = {"previous_has_building": pb, "current_has_building": cb, "previous_view": pv, "current_view": cv_,
                      "category": category, "confidence": round(conf, 2), "reason": str(it.get("reason", ""))[:240],
                      "note": why, "reject_because": why if decision == "rejected" else None}
            out[id(cd)] = ((decision, detail), None)
            cache[k] = {"decision": decision, "detail": detail}
        _cache_save(cache)
    stats["batches"] = -(-len(jobs) // batch) if jobs else 0
    return out