"""Tiled Google Earth Engine GeoTIFF download + mosaic helper.

Designed for use by gee_service.py in the GIS Change Detection project.
It downloads every tile to a temporary folder and mosaics them on one exact
projected grid. The caller supplies the image, projected UTM bounds, CRS EPSG,
output path and nominal pixel size.
"""
from __future__ import annotations

import math
import os
import shutil
import tempfile
from pathlib import Path

import ee
import rasterio
from rasterio.merge import merge
from rasterio.transform import from_origin
import requests


def download_tiled_geotiff(
    image,
    utm_bounds: tuple[float, float, float, float],
    epsg: int,
    output_path: str | os.PathLike,
    *,
    scale: float = 10.0,
    tile_size_m: float = 4000.0,
    timeout: int = 240,
) -> dict:
    """Download an EE image in projected tiles and mosaic without gaps.

    Args:
        image: Earth Engine image already clipped/masked to the complete AOI.
        utm_bounds: (xmin, ymin, xmax, ymax) in the same EPSG projected CRS.
        epsg: UTM EPSG code for the AOI.
        output_path: destination GeoTIFF.
        scale: requested output pixel size in metres (Sentinel-2 normally 10).
        tile_size_m: target tile width/height. Smaller tiles reduce EE request size.

    Returns metadata about the mosaic and downloaded tile count.
    """
    xmin, ymin, xmax, ymax = map(float, utm_bounds)
    if not (xmax > xmin and ymax > ymin):
        raise ValueError("Invalid projected bounds: expected xmin<xmax and ymin<ymax")
    if scale <= 0 or tile_size_m <= 0:
        raise ValueError("scale and tile_size_m must be positive")

    # Snap the full extent to the requested pixel grid so adjacent tiles share
    # exact boundaries and the final mosaic has no fractional-pixel seams.
    xmin = math.floor(xmin / scale) * scale
    ymin = math.floor(ymin / scale) * scale
    xmax = math.ceil(xmax / scale) * scale
    ymax = math.ceil(ymax / scale) * scale
    tile_pixels = max(1, int(tile_size_m // scale))
    tile_m = tile_pixels * scale
    cols = int(math.ceil((xmax - xmin) / tile_m))
    rows = int(math.ceil((ymax - ymin) / tile_m))

    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix="gee_tiles_", dir=str(out.parent)))
    tiles: list[Path] = []
    try:
        for row in range(rows):
            # Iterate from north to south for intuitive tile naming.
            y1 = ymax - row * tile_m
            y0 = max(ymin, y1 - tile_m)
            for col in range(cols):
                x0 = xmin + col * tile_m
                x1 = min(xmax, x0 + tile_m)
                if x1 <= x0 or y1 <= y0:
                    continue
                tile_path = temp_root / f"tile_r{row + 1:03d}_c{col + 1:03d}.tif"
                region = ee.Geometry.Rectangle(
                    coords=[x0, y0, x1, y1],
                    proj=ee.Projection(f"EPSG:{epsg}"),
                    geodesic=False,
                )
                url = image.getDownloadURL({
                    "name": tile_path.stem,
                    "region": region,
                    "crs": f"EPSG:{epsg}",
                    "scale": scale,
                    "format": "GEO_TIFF",
                    "filePerBand": False,
                })
                with requests.get(url, stream=True, timeout=timeout) as response:
                    response.raise_for_status()
                    with tile_path.open("wb") as handle:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                handle.write(chunk)
                # Fail early if EE returned an HTML/empty response instead of TIFF.
                try:
                    with rasterio.open(tile_path) as ds:
                        if ds.count < 1 or ds.width < 1 or ds.height < 1:
                            raise RuntimeError(f"Downloaded tile is empty: {tile_path.name}")
                        if ds.crs is None:
                            raise RuntimeError(f"Downloaded tile has no CRS: {tile_path.name}")
                except Exception as exc:
                    raise RuntimeError(f"Invalid Earth Engine tile {tile_path.name}: {exc}") from exc
                tiles.append(tile_path)

        if not tiles:
            raise RuntimeError("Earth Engine returned no tiles for the requested AOI")

        sources = [rasterio.open(p) for p in tiles]
        try:
            mosaic, transform = merge(
                sources,
                bounds=(xmin, ymin, xmax, ymax),
                res=(scale, scale),
                nodata=None,
            )
            profile = sources[0].profile.copy()
            profile.update(
                driver="GTiff",
                height=mosaic.shape[1],
                width=mosaic.shape[2],
                transform=transform,
                crs=f"EPSG:{epsg}",
                count=mosaic.shape[0],
                compress="deflate",
                tiled=True,
                BIGTIFF="IF_SAFER",
            )
            with rasterio.open(out, "w", **profile) as dst:
                dst.write(mosaic)
        finally:
            for src in sources:
                src.close()

        with rasterio.open(out) as ds:
            return {
                "output_path": str(out),
                "tile_count": len(tiles),
                "tile_rows": rows,
                "tile_cols": cols,
                "tile_size_m": tile_m,
                "pixel_size_m": scale,
                "crs": ds.crs.to_string() if ds.crs else None,
                "width": ds.width,
                "height": ds.height,
                "band_count": ds.count,
                "file_size_bytes": out.stat().st_size,
                "bounds": [float(v) for v in ds.bounds],
            }
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)
