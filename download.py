"""Rebuild data/ from the public sources. Not needed to reproduce the paper: the result is already in data/.

  pip install rasterio pystac-client planetary-computer requests
  python download.py            everything (several hours, mostly CHIRPS)
  python download.py dem et0    some of: modis chirps dem et0

MODIS MOD13Q1 v061 (Microsoft Planetary Computer), CHIRPS v2 daily rain (UCSB), Copernicus DEM GLO-30 (AWS),
ERA5 reference evapotranspiration (Open-Meteo archive).
"""
import gzip
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import planetary_computer
import pystac_client
import rasterio
import requests
from rasterio.io import MemoryFile
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds
from scipy.ndimage import uniform_filter

from data import BOXES, N, RES, ROOT

YEARS = range(2002, 2026)


def update(box, **arrays):
    path = f"{ROOT}/data/{box}.npz"
    old = dict(np.load(path)) if os.path.exists(path) else {}
    np.savez_compressed(path, **(old | arrays))


def get(url, tries=8, **kw):
    for k in range(tries):
        try:
            r = requests.get(url, timeout=120, **kw)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException:
            if k == tries - 1:
                raise
            time.sleep(10 * 2 ** k)


def modis_year(box, year):
    """{date: (NDVI x 10,000, reliability)} for the Terra composites of one year, on the grid."""
    w, s, e, n = BOXES[box]
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=planetary_computer.sign_inplace)
    out = {}
    for item in cat.search(collections=["modis-13Q1-061"], bbox=BOXES[box], datetime=f"{year}-01-01/{year}-12-31").items():
        date = (item.properties.get("start_datetime") or item.properties["datetime"])[:10]
        day = np.datetime64(date)
        if (day - day.astype("datetime64[Y]")).astype(int) % 16:
            continue  # Aqua
        layers = []
        for name in ("250m_16_days_NDVI", "250m_16_days_pixel_reliability"):
            with rasterio.open(item.assets[name].href) as src, \
                    WarpedVRT(src, crs="EPSG:4326", transform=from_origin(w, n, RES, RES), width=N, height=N, nodata=src.nodata) as v:
                z = v.read(1).astype(np.float32)
                layers.append(np.where(z == src.nodata, np.nan, z))
        out.setdefault(date, []).append(layers)
    res = {}
    for date, tiles in out.items():
        ndvi, rel = (np.stack([t[k] for t in tiles]) for k in (0, 1))
        with np.errstate(all="ignore"):
            ndvi, rel = np.nanmean(ndvi, 0), np.nanmin(rel, 0)
        ok = np.isfinite(ndvi) & (ndvi >= -3000) & (ndvi <= 10000)
        res[date] = np.where(ok, np.round(np.nan_to_num(ndvi)), -32768).astype(np.int16), np.nan_to_num(rel, nan=-1).astype(np.int8)
    return res


def modis():
    for box in BOXES:
        steps = {}
        with ThreadPoolExecutor(8) as ex:
            for res in ex.map(lambda y: modis_year(box, y), YEARS):
                steps |= res
        dates = sorted(steps)
        update(box, ndvi_dates=np.array(dates), ndvi=np.stack([steps[d][0] for d in dates]), reliability=np.stack([steps[d][1] for d in dates]))


def chirps_day(day):
    """{box: (rain, transform)} for one day, with a margin around each box."""
    y, m, d = str(day).split("-")
    r = get(f"https://data.chc.ucsb.edu/products/CHIRPS/v2.0/africa_daily/tifs/p05/{y}/chirps-v2.0.{y}.{m}.{d}.tif.gz")
    if r is None:
        return None
    out = {}
    with MemoryFile(gzip.decompress(r.content)) as f, f.open() as src:
        for box, (w, s, e, n) in BOXES.items():
            win = from_bounds(w - 0.05, s - 0.05, e + 0.05, n + 0.05, src.transform).round_offsets().round_lengths()
            z = src.read(1, window=win).astype(np.float32)
            out[box] = np.where(z < 0, np.nan, z), np.array(src.window_transform(win)[:6])
    return out


def chirps():
    days = np.arange(f"{YEARS[0]}-01-01", f"{YEARS[-1] + 1}-01-01", dtype="datetime64[D]")
    with ThreadPoolExecutor(8) as ex:
        res = {str(d): r for d, r in zip(days, ex.map(chirps_day, days)) if r}
    for box in BOXES:
        update(box, rain_dates=np.array(list(res)), rain=np.stack([r[box][0] for r in res.values()]), rain_transform=next(iter(res.values()))[box][1])


def dem():
    """Elevation (km), slope and topographic position (100 m): 9 x 9 block means of the 1-arcsecond DEM."""
    tiles = [f"Copernicus_DSM_COG_10_N00_00_E0{lon}_00_DEM" for lon in (36, 37)]
    for box, (w, s, e, n) in BOXES.items():
        m = 4 * RES  # margin for the neighbourhood mean
        src = [rasterio.open(f"https://copernicus-dem-30m.s3.amazonaws.com/{t}/{t}.tif") for t in tiles]
        z, tr = merge(src, bounds=(w - m, s - m, e + m, n + m), res=RES / 9)
        z = z[0].astype(np.float64)
        lat = tr.f + (np.arange(len(z)) + 0.5) * tr.e
        gy, gx = np.gradient(z)
        slope = np.hypot(gx / (tr.a * 111_320 * np.cos(np.deg2rad(lat))[:, None]), gy / (-tr.e * 111_320))
        mean = lambda v: v[:(N + 8) * 9, :(N + 8) * 9].reshape(N + 8, 9, N + 8, 9).mean((1, 3))
        zb, cut = mean(z), np.s_[4:4 + N, 4:4 + N]
        out = {"elev": zb / 1000, "slope": mean(slope), "tpi": (zb - uniform_filter(zb, 9, mode="nearest")) / 100}
        update(box, **{k: v[cut].astype(np.float32) for k, v in out.items()})


def et0():
    lats, lons = [0.15, 0.35, 0.55], [36.8, 37.0, 37.2, 37.4]
    cols = []
    for la in lats:
        for lo in lons:
            r = get("https://archive-api.open-meteo.com/v1/archive", params=dict(
                latitude=la, longitude=lo, start_date=f"{YEARS[0]}-01-01", end_date=f"{YEARS[-1]}-12-31", daily="et0_fao_evapotranspiration",
                models="era5_seamless", timezone="Africa/Nairobi")).json()["daily"]
            cols.append(np.array(r["et0_fao_evapotranspiration"], np.float32))
            time.sleep(15)  # free-tier rate limit
    np.savez_compressed(f"{ROOT}/data/et0.npz", dates=np.array(r["time"]), lat=np.array(lats), lon=np.array(lons),
                        et0=np.stack(cols, -1).reshape(-1, len(lats), len(lons)))


if __name__ == "__main__":
    for name in sys.argv[1:] or ("modis", "chirps", "dem", "et0"):
        {"modis": modis, "chirps": chirps, "dem": dem, "et0": et0}[name]()
