"""
polygon_refine.py - helpers that make the change polygons follow the real building outline
and keep map graphics (road lines, labels, pins) out of the comparison.

Only needs OpenCV + NumPy (already in requirements.txt).

  overlay_graphics_mask(bgr, res)   True where a screenshot shows the yellow highway overlay
  refine_polygon(img, box, res)     rectangle -> real footprint (GrabCut + right-angle snapping);
                                    returns None when the result is not trustworthy, so the caller
                                    keeps the original rectangle
"""
import cv2
import numpy as np


# ----------------------------------------------------------------------------
# 1. Map-overlay graphics (Google Earth / Maps screenshots)
# ----------------------------------------------------------------------------
def overlay_graphics_mask(bgr, res, grow_m=1.0):
    """Boolean mask of the saturated-yellow highway overlay that Google Earth / Maps draws on screenshots.

    That overlay is the same on both dates but its edges differ a little, which creates fake changes
    along the road. (Thin light-grey road lines are NOT masked here: they look like roof edges and
    removing them also removes real buildings. Switch the Roads/Labels layers off in Google Earth
    before saving the screenshots instead.)
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    yellow = ((h >= 16) & (h <= 36) & (s >= 70) & (v >= 140)).astype(np.uint8)
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # keep only big yellow areas (the road), not a few yellow roof pixels
    n, lab, st, _ = cv2.connectedComponentsWithStats(yellow, connectivity=8)
    keep = np.zeros_like(yellow)
    min_px = max(200, int(round(60.0 / max(res * res, 1e-6))))
    for j in range(1, n):
        if st[j, cv2.CC_STAT_AREA] >= min_px:
            keep[lab == j] = 1
    g = max(1, int(round(grow_m / max(res, 1e-6))))
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1)))
    return keep.astype(bool)


# ----------------------------------------------------------------------------
# 2. Polygon helpers
# ----------------------------------------------------------------------------
def _area(p):
    p = np.asarray(p, np.float64)
    return float(abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))) / 2.0)


def _seg_cross(a, b, c, d):
    def ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0])
    return (ccw(a, c, d) * ccw(b, c, d) < 0) and (ccw(a, b, c) * ccw(a, b, d) < 0)


def is_simple(pts):
    """True if the polygon does not cross itself."""
    n = len(pts)
    if n < 3:
        return False
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        for j in range(i + 1, n):
            if abs(i - j) <= 1 or (i == 0 and j == n - 1):
                continue
            if _seg_cross(a, b, pts[j], pts[(j + 1) % n]):
                return False
    return True


def snap_rectilinear(pts):
    """Make every edge exactly horizontal or vertical (polygon already rotated to the building axes).
    Consecutive edges of the same direction are merged. Returns Nx2 or None."""
    n = len(pts)
    edges = []
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = float(np.hypot(dx, dy))
        if L < 1e-6:
            continue
        edges.append(['H', (a[1] + b[1]) / 2.0, L] if abs(dx) >= abs(dy) else ['V', (a[0] + b[0]) / 2.0, L])
    merged = []
    for e in edges:
        if merged and merged[-1][0] == e[0]:
            m = merged[-1]
            tot = m[2] + e[2]
            m[1] = (m[1] * m[2] + e[1] * e[2]) / tot
            m[2] = tot
        else:
            merged.append(e)
    if len(merged) > 1 and merged[0][0] == merged[-1][0]:
        e = merged.pop()
        m = merged[0]
        tot = m[2] + e[2]
        m[1] = (m[1] * m[2] + e[1] * e[2]) / tot
        m[2] = tot
    if len(merged) < 4 or len(merged) % 2:
        return None
    out = []
    for i in range(len(merged)):
        e0, e1 = merged[i - 1], merged[i]
        if e0[0] == 'H' and e1[0] == 'V':
            out.append((e1[1], e0[1]))
        elif e0[0] == 'V' and e1[0] == 'H':
            out.append((e0[1], e1[1]))
        else:
            return None
    return np.asarray(out, np.float64)


# ----------------------------------------------------------------------------
# 3. Rectangle -> real footprint
# ----------------------------------------------------------------------------
def refine_polygon(img, box, res, min_area_ratio=0.55, max_area_ratio=1.45, min_iou=0.45, max_vertices=14):
    """Snap a detected rectangle to the real roof outline.

    img  : BGR image of the date where the building is visible (After for new, Before for demolished)
    box  : Nx2 pixel polygon from the detector
    res  : metres per pixel
    Returns an Nx2 float32 right-angled polygon in full-image pixels, or None to keep the rectangle.
    """
    try:
        H, W = img.shape[:2]
        pts = np.asarray(box, np.float32)
        a0 = _area(pts)
        if a0 < 12:
            return None
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts)
        pad = int(max(8, round(max(rw, rh) * 0.45)))
        x, y, w, h = cv2.boundingRect(np.round(pts).astype(np.int32))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        roi = img[y0:y1, x0:x1]
        if roi.shape[0] < 12 or roi.shape[1] < 12:
            return None
        loc = pts - np.array([x0, y0], np.float32)
        c = loc.mean(axis=0)

        def poly_mask(scale):
            mm = np.zeros(roi.shape[:2], np.uint8)
            cv2.fillPoly(mm, [np.round(c + (loc - c) * scale).astype(np.int32)], 1)
            return mm

        gc = np.full(roi.shape[:2], cv2.GC_BGD, np.uint8)
        gc[poly_mask(1.0 + 2.0 * pad / max(rw, rh, 1.0)) > 0] = cv2.GC_PR_BGD   # ring around: probably ground
        gc[poly_mask(1.0) > 0] = cv2.GC_PR_FGD                                  # the detection: probably building
        gc[poly_mask(0.45) > 0] = cv2.GC_FGD                                    # its core: surely building
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(roi, gc, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
        fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)

        # keep the piece that holds the core, fill holes, remove thin spurs
        k = max(3, int(round(1.6 / max(res, 1e-6))) | 1)
        k = min(k, 15)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        if n < 2:
            return None
        core = poly_mask(0.45)
        best = max(range(1, n), key=lambda j: int(((lab == j) & (core > 0)).sum()))
        if int(((lab == best) & (core > 0)).sum()) == 0:
            return None
        comp = (lab == best).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        comp = np.zeros_like(comp)
        cv2.drawContours(comp, cnts, -1, 1, -1)                                  # fill holes

        # rotate to the building axes, trace, snap to right angles, rotate back
        cnt = max(cnts, key=cv2.contourArea)
        (_, _), (_, _), ang2 = cv2.minAreaRect(cnt)
        Hh, Ww = comp.shape
        D = int(np.ceil(np.hypot(Hh, Ww))) + 6
        M = cv2.getRotationMatrix2D((Ww / 2.0, Hh / 2.0), ang2, 1.0)
        M[0, 2] += D / 2.0 - Ww / 2.0
        M[1, 2] += D / 2.0 - Hh / 2.0
        rot = cv2.warpAffine(comp, M, (D, D), flags=cv2.INTER_NEAREST)
        rc, _ = cv2.findContours(rot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not rc:
            return None
        rc = max(rc, key=cv2.contourArea)
        eps = max(1.5, 0.9 / max(res, 1e-6))
        approx = cv2.approxPolyDP(rc, eps, True).reshape(-1, 2).astype(np.float64)
        if len(approx) < 4:
            return None
        sq = snap_rectilinear(approx)
        if sq is None or len(sq) > max_vertices:
            return None
        Minv = cv2.invertAffineTransform(M)
        back = (Minv @ np.vstack([sq.T, np.ones(len(sq))])).T
        out = back + np.array([x0, y0])
        out[:, 0] = np.clip(out[:, 0], 0, W - 1)
        out[:, 1] = np.clip(out[:, 1], 0, H - 1)

        a1 = _area(out)
        if not (min_area_ratio * a0 <= a1 <= max_area_ratio * a0) or not is_simple(out):
            return None
        m0 = np.zeros((H, W), np.uint8)
        m1 = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m0, [np.round(pts).astype(np.int32)], 1)
        cv2.fillPoly(m1, [np.round(out).astype(np.int32)], 1)
        inter = float((m0 & m1).sum())
        iou = inter / max(1.0, float((m0 | m1).sum()))
        if iou < min_iou:
            return None
        return out.astype(np.float32)
    except cv2.error:
        return None