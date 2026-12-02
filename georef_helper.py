"""
georef_helper.py - turn plain JPG/PNG screenshots (e.g. saved from Google Earth Pro) into
georeferenced GeoTIFFs that building_change.py can read.

You tell it a few points: where they are in the picture (pixel) and their latitude/longitude
(read from Google Earth). It fits the map coordinates and writes a GeoTIFF in a metric UTM CRS.

Both images saved from the SAME Google Earth view share the same transform, so give them together:

    python georef_helper.py area_2019.jpg area_2025.jpg --out data

Then run the detector:

    python building_change.py data\\area_2019_georef.tif data\\area_2025_georef.tif --out output\\ge_run --sensor satellite

Points can be clicked on the first image (default), or given in a CSV file with --gcps:
    px,py,lat,lon
    120,150,23.344100,85.309600
    880,140,23.344300,85.313900
"""
import os
import re
import csv
import sys
import argparse

import numpy as np
import cv2
import rasterio
from rasterio.transform import Affine, from_origin
from rasterio.warp import reproject, Resampling, transform as warp_transform

MIN_POINTS = 2


# ----------------------------------------------------------------------------
# Coordinates
# ----------------------------------------------------------------------------
def _dms_to_deg(text):
    """'23°20'38.76"N' -> 23.3441"""
    t = text.strip().upper().replace("''", '"').replace("′", "'").replace("″", '"')
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*[°D\s]\s*(?:(\d+(?:\.\d+)?)\s*['M\s]\s*)?(?:(\d+(?:\.\d+)?)\s*[\"S]?\s*)?([NSEW])?\s*$", t)
    if not m:
        raise ValueError(f"Cannot read coordinate: {text!r}")
    d, mi, se, hemi = m.groups()
    val = abs(float(d)) + float(mi or 0) / 60 + float(se or 0) / 3600
    if float(d) < 0 or hemi in ("S", "W"):
        val = -val
    return val


def parse_latlon(text):
    """Accept '23.3441, 85.3096'  or  '23°20'38.76"N 85°18'34.56"E'. Returns (lat, lon)."""
    s = text.strip()
    if any(ch in s for ch in "°'\""):
        parts = re.findall(r"[^NSEW]+[NSEW]", s.upper())
        if len(parts) != 2:
            raise ValueError("Write both values, e.g. 23°20'38.76\"N 85°18'34.56\"E")
        a, b = _dms_to_deg(parts[0]), _dms_to_deg(parts[1])
        # hemisphere letters decide which is lat / lon
        if parts[0].strip().endswith(("E", "W")):
            a, b = b, a
        lat, lon = a, b
    else:
        nums = re.findall(r"-?\d+(?:\.\d+)?", s)
        if len(nums) != 2:
            raise ValueError("Write latitude and longitude, e.g. 23.3441, 85.3096")
        lat, lon = float(nums[0]), float(nums[1])
        if abs(lat) > 90 and abs(lon) <= 90:      # typed lon,lat by mistake
            lat, lon = lon, lat
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"Latitude/longitude out of range: {lat}, {lon}")
    return lat, lon


def utm_epsg(lat, lon):
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


# ----------------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------------
def fit_transform(px, py, E, N, affine=False):
    """Fit pixel -> map coordinates (metres).
    Default (north-up view, as saved from Google Earth with tilt 0): one scale + a shift, found by least squares
    from any number of points >= 2. A wrong point then shows up clearly in the residuals.
    affine=True (rotated screenshots, needs >= 3 points): full 6-parameter affine.
    Returns (Affine, residuals_in_metres)."""
    px, py, E, N = (np.asarray(v, float) for v in (px, py, E, N))
    n = len(px)
    if n < MIN_POINTS:
        raise ValueError(f"Need at least {MIN_POINTS} points (4 is best), got {n}")
    if affine:
        if n < 3:
            raise ValueError("--affine needs at least 3 points")
        M = np.c_[px, py, np.ones(n)]
        (a, b, c), *_ = np.linalg.lstsq(M, E, rcond=None)
        (d, e, f), *_ = np.linalg.lstsq(M, N, rcond=None)
        T = Affine(a, b, c, d, e, f)
    else:
        # E = e0 + s*px ;  N = n0 - s*py   (3 unknowns, 2n equations)
        A = np.zeros((2 * n, 3)); y = np.zeros(2 * n)
        A[:n] = np.c_[np.ones(n), px, np.zeros(n)]; y[:n] = E
        A[n:] = np.c_[np.zeros(n), -py, np.ones(n)]; y[n:] = N
        (e0, s, n0), *_ = np.linalg.lstsq(A, y, rcond=None)
        T = Affine(s, 0, e0, 0, -s, n0)
    pe, pn = T * (px, py)
    res = np.hypot(pe - E, pn - N)
    return T, res


# ----------------------------------------------------------------------------
# Point picking (interactive)
# ----------------------------------------------------------------------------
class PointPicker:
    """Left-click adds a point, right-click removes the last one, Enter/Esc finishes."""
    def __init__(self, img, max_w=1400, max_h=850):
        self.img = img
        self.scale = min(1.0, max_w / img.shape[1], max_h / img.shape[0])
        self.view = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        self.points = []                                    # in ORIGINAL pixel coordinates

    def on_mouse(self, event, x, y, flags=0, param=None):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x / self.scale, y / self.scale))
        elif event == cv2.EVENT_RBUTTONDOWN and self.points:
            self.points.pop()

    def render(self):
        v = self.view.copy()
        for i, (x, y) in enumerate(self.points, 1):
            c = (int(x * self.scale), int(y * self.scale))
            cv2.circle(v, c, 7, (0, 0, 255), 2)
            cv2.circle(v, c, 1, (0, 255, 255), -1)
            cv2.putText(v, str(i), (c[0] + 9, c[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(v, str(i), (c[0] + 9, c[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        msg = f"Click fixed points (road junctions, building corners). Points: {len(self.points)}   Enter = done   Right-click = undo"
        cv2.rectangle(v, (0, 0), (v.shape[1], 28), (30, 30, 30), -1)
        cv2.putText(v, msg, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        return v

    def run(self):
        win = "Click points - Enter when done"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, self.on_mouse)
        while True:
            cv2.imshow(win, self.render())
            k = cv2.waitKey(30) & 0xFF
            if k in (13, 27, 10):                          # Enter / Esc
                break
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()
        return self.points


def ask_coordinates(points):
    print("\nNow type the latitude, longitude of each point (read them in Google Earth Pro by hovering the")
    print("mouse over the SAME spot; the numbers are at the bottom of the window).")
    print("Tip: Tools > Options > 3D View > 'Show Lat/Long' = Decimal Degrees. DMS also works.\n")
    out = []
    for i, (x, y) in enumerate(points, 1):
        while True:
            try:
                lat, lon = parse_latlon(input(f"  Point {i} (pixel {x:.0f},{y:.0f})  lat, lon: "))
                break
            except ValueError as e:
                print("   ", e)
        out.append((x, y, lat, lon))
    return out


def read_gcp_csv(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.reader(f):
            if not r or r[0].strip().lower().startswith(("px", "#")):
                continue
            rows.append((float(r[0]), float(r[1]), float(r[2]), float(r[3])))
    return rows


# ----------------------------------------------------------------------------
# Writing the GeoTIFFs
# ----------------------------------------------------------------------------
def georeference(images, gcps, out_dir, epsg=None, affine=False):
    """images: list of file paths (same view / same size). gcps: [(px, py, lat, lon), ...]"""
    px, py, lat, lon = (np.array(c, float) for c in zip(*gcps))
    if abs(lat.mean()) > 80:
        raise ValueError(f"Average latitude is {lat.mean():.2f}, which is not usable. Did you swap latitude and "
                         "longitude? Google Earth shows latitude first (north-south), then longitude.")
    epsg = epsg or utm_epsg(lat.mean(), lon.mean())
    crs = f"EPSG:{epsg}"
    E, N = warp_transform("EPSG:4326", crs, list(lon), list(lat))
    T, res = fit_transform(px, py, E, N, affine=affine)

    pix = float(np.sqrt(abs(T.a * T.e - T.b * T.d)))
    info = {"centre_lat": round(float(lat.mean()), 5), "centre_lon": round(float(lon.mean()), 5), "model": "affine" if affine else "north-up",
            "epsg": epsg, "pixel_size_m": round(pix, 3), "residuals_m": [round(float(r), 2) for r in res],
            "rmse_m": round(float(np.sqrt((res ** 2).mean())), 2), "files": []}

    info["files"] = write_geotiffs(images, T, crs, pix, out_dir)
    return info


def write_geotiffs(images, T, crs, pix, out_dir):
    """Resample each image onto a north-up grid using transform T and write <name>_georef.tif."""
    first = cv2.imread(images[0], cv2.IMREAD_COLOR)
    if first is None:
        raise FileNotFoundError(images[0])
    H, W = first.shape[:2]
    corners = [T * (0, 0), T * (W, 0), T * (W, H), T * (0, H)]
    xs, ys = zip(*corners)
    dst_w = int(np.ceil((max(xs) - min(xs)) / pix))
    dst_h = int(np.ceil((max(ys) - min(ys)) / pix))
    dst_tr = from_origin(min(xs), max(ys), pix, pix)

    os.makedirs(out_dir, exist_ok=True)
    files = []
    for path in images:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        if bgr.shape[:2] != (H, W):
            if abs(bgr.shape[1] / bgr.shape[0] - W / H) > 0.01:
                raise ValueError(f"{os.path.basename(path)} has a different shape ({bgr.shape[1]}x{bgr.shape[0]}) "
                                 f"from the first image ({W}x{H}). Both must be saved from the same view.")
            print(f"NOTE: resizing {os.path.basename(path)} to {W}x{H}")
            bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
        rgb = bgr[..., ::-1].transpose(2, 0, 1)
        out_path = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + "_georef.tif")
        with rasterio.open(out_path, "w", driver="GTiff", height=dst_h, width=dst_w, count=3, dtype="uint8",
                           crs=crs, transform=dst_tr, compress="deflate") as dst:
            for b in range(3):
                reproject(np.ascontiguousarray(rgb[b]), rasterio.band(dst, b + 1),
                          src_transform=T, src_crs=crs, dst_transform=dst_tr, dst_crs=crs,
                          resampling=Resampling.bilinear)
        files.append(out_path)
    return files


def quick_georeference(images, out_dir, centre=None, pixel_size=0.8, width_m=None, epsg=None):
    """No points needed. Both images are placed with the SAME transform around `centre` (lat, lon).
    The two years line up exactly with each other, which is all the detector needs. Absolute
    position is only as good as `centre`; areas are only as good as the pixel size."""
    first = cv2.imread(images[0], cv2.IMREAD_COLOR)
    if first is None:
        raise FileNotFoundError(images[0])
    H, W = first.shape[:2]
    pix = float(width_m) / W if width_m else float(pixel_size)
    placed = centre is not None
    lat, lon = centre if placed else (0.0, 87.0)       # no location given: obviously fake (open sea)
    epsg = epsg or utm_epsg(lat, lon)
    crs = f"EPSG:{epsg}"
    (cE,), (cN,) = warp_transform("EPSG:4326", crs, [lon], [lat])
    T = Affine(pix, 0, cE - pix * W / 2, 0, -pix, cN + pix * H / 2)
    return {"centre_lat": lat, "centre_lon": lon, "placed": placed, "model": "quick", "epsg": epsg,
            "pixel_size_m": round(pix, 3), "residuals_m": [], "rmse_m": 0.0,
            "files": write_geotiffs(images, T, crs, pix, out_dir)}


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Georeference JPG/PNG screenshots (e.g. from Google Earth Pro)")
    ap.add_argument("images", nargs="+", help="one or more images saved from the SAME view (same size)")
    ap.add_argument("--out", default=".", help="folder for the GeoTIFFs")
    ap.add_argument("--quick", action="store_true",
                    help="NO points needed: just place both images with the same transform (see --centre, --pixel-size)")
    ap.add_argument("--centre", help='lat, lon of the middle of the view, e.g. "23.3441, 85.3096" (optional, places it on the map)')
    ap.add_argument("--pixel-size", type=float, default=0.8, help="metres per pixel for --quick (default 0.8)")
    ap.add_argument("--width-m", type=float, help="OR: real width of the saved view in metres (Google Earth ruler)")
    ap.add_argument("--corners", help='lat,lon of the TOP-LEFT and BOTTOM-RIGHT corner of the saved view, '
                                      'e.g. "23.3441,85.3096, 23.3401,85.3139" (no clicking needed)')
    ap.add_argument("--gcps", help="CSV with px,py,lat,lon (skips the click window)")
    ap.add_argument("--save-gcps", help="save the points you clicked to this CSV, to re-use later")
    ap.add_argument("--affine", action="store_true", help="screenshot is rotated: fit a full affine (needs 3+ points)")
    ap.add_argument("--epsg", type=int, help="force a metric CRS, e.g. 32645 (default: UTM zone of your points)")
    a = ap.parse_args()

    if a.quick:
        centre = parse_latlon(a.centre) if a.centre else None
        info = quick_georeference(a.images, a.out, centre, a.pixel_size, a.width_m, a.epsg)
        print(f"\nQUICK mode (no points). Pixel size used: {info['pixel_size_m']} m")
        if info["placed"]:
            print(f"Placed around latitude {info['centre_lat']}, longitude {info['centre_lon']}.")
        else:
            print("NOTE: no --centre given, so the map position is NOT real (the files sit in the open sea).")
            print("      That does not affect change detection. Add --centre \"lat, lon\" to place it properly.")
        print("NOTE: this is a GUESS of the pixel size. Detection works if the guess is within about 0.5x to 1.5x of the")
        print("      real value, and areas (m2) are only approximate. If comparison.png shows far too many tiny boxes, or")
        print("      none, run again with --width-m (real width of the saved view in metres) or --corners.")
        if info["pixel_size_m"] > 2:
            print("WARNING: pixel size is over 2 m - small buildings will not be found.")
        print("\nCreated:")
        for f in info["files"]:
            print("  ", f)
        if len(info["files"]) >= 2:
            print("\nNext, run:\n  python building_change.py", info["files"][0], info["files"][1],
                  "--out output\\ge_run --sensor satellite")
        return

    if a.corners:
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", a.corners)]
        if len(nums) != 4:
            sys.exit('--corners needs 4 numbers: lat1,lon1 (top-left), lat2,lon2 (bottom-right)')
        im0 = cv2.imread(a.images[0], cv2.IMREAD_COLOR)
        if im0 is None:
            sys.exit(f"Cannot open {a.images[0]}")
        h0, w0 = im0.shape[:2]
        gcps = [(0, 0, nums[0], nums[1]), (w0, h0, nums[2], nums[3])]
    elif a.gcps:
        gcps = read_gcp_csv(a.gcps)
    else:
        img = cv2.imread(a.images[0], cv2.IMREAD_COLOR)
        if img is None:
            sys.exit(f"Cannot open {a.images[0]}")
        pts = PointPicker(img).run()
        if len(pts) < MIN_POINTS:
            sys.exit(f"You clicked {len(pts)} point(s). Need at least {MIN_POINTS} (4 is best).")
        gcps = ask_coordinates(pts)
        if a.save_gcps:
            with open(a.save_gcps, "w", newline="") as f:
                w = csv.writer(f); w.writerow(["px", "py", "lat", "lon"]); w.writerows(gcps)
            print("Saved points to", a.save_gcps)

    info = georeference(a.images, gcps, a.out, a.epsg, a.affine)
    print(f"\nPlaced near latitude {info['centre_lat']}, longitude {info['centre_lon']}  (CHECK this is the right place)")
    print(f"CRS: EPSG:{info['epsg']}   pixel size: {info['pixel_size_m']} m   points used: {len(gcps)}   model: {info['model']}")
    print("Point errors (m):", info["residuals_m"], "  RMSE:", info["rmse_m"], "m")
    if len(gcps) == 2 and not a.affine:
        print("NOTE: with only 2 points there is no error check. Use 4 points so a wrong point can be spotted.")
    if len(gcps) >= 3 and info["rmse_m"] > 3:
        worst = int(np.argmax(info["residuals_m"])) + 1
        print(f"WARNING: errors are large. Point {worst} is probably wrong (check its lat/lon or click again).")
    if info["pixel_size_m"] > 2:
        print("WARNING: pixel size is over 2 m - small buildings will not be found. Save the image at a higher resolution.")
    print("\nCreated:")
    for f in info["files"]:
        print("  ", f)
    if len(info["files"]) >= 2:
        print("\nNext, run:\n  python building_change.py", info["files"][0], info["files"][1],
              "--out output\\ge_run --sensor satellite")


if __name__ == "__main__":
    main()