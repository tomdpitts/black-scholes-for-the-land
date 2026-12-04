"""Study area, splits, and the model-ready arrays, built from the raw inputs in data/.

T 16-day steps, N x N pixels of about 250 m. load(box) returns:
  a      [T,N,N]   NDVI anomaly against the 2003-2018 pixel climatology (gaps interpolated in time)
  obs    [T,N,N]   True where the pixel was observed; only these are used as targets
  r      [T,N,N]   rain in the 16-day window, 100 mm
  rclim  [T,N,N]   normal rain for that window, 100 mm
  ed     [T,N,N]   evaporative demand anomaly in the window, 100 mm
  x      [N,N,6]   static traits: mean NDVI, seasonal amplitude, annual rain, elevation, slope, topographic position
  phase  [T,2]     sine and cosine of the day of year
  dates, year, doy [T]
"""
import functools
import os

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates

ROOT = os.path.dirname(os.path.abspath(__file__))

BOXES = {"A": (37.15, 0.05, 37.55, 0.45),  # west, south, east, north (degrees). Development box
         "B": (36.70, 0.25, 37.10, 0.65)}  # held-out landscape, never used for fitting
RES, N = 0.0025, 160  # grid spacing (degrees) and pixels per side
STEP = 16  # days per step
H = 6  # steps in a season or rollout (about 3 months)

TRAIN, VAL, TEST = range(2003, 2018), range(2018, 2019), range(2019, 2026)
CLIM = range(2003, 2019)  # climatology years: training and validation only


def pixel_centres(box):
    w, s, e, n = BOXES[box]
    k = (np.arange(N) + 0.5) * RES
    return n - k, w + k  # latitude of each row, longitude of each column


def climatology(v, sel, idx):
    """Mean of v over the steps in sel, per 16-day step of the year, repeated along time."""
    out = np.zeros_like(v)
    for k in range(23):
        out[idx == k] = v[sel & (idx == k)].mean(0)
    return out


def interpolate_gaps(a, obs):
    """Linear interpolation in time of the unobserved values of each pixel."""
    T = len(a)
    flat, ok, t = a.reshape(T, -1).copy(), obs.reshape(T, -1), np.arange(T)
    for p in range(flat.shape[1]):
        m = ok[:, p]
        flat[~m, p] = np.interp(t[~m], t[m], flat[m, p])
    return flat.reshape(a.shape)


def window_rain(box, raw, dates):
    """Daily CHIRPS summed over each 16-day window, bilinear onto the grid, mm."""
    days = raw["rain_dates"].astype("datetime64[D]")
    dx, _, west, _, dy, north = raw["rain_transform"]
    lat, lon = pixel_centres(box)
    rc = np.meshgrid((lat - north) / dy - 0.5, (lon - west) / dx - 0.5, indexing="ij")
    return np.stack([map_coordinates(np.nansum(raw["rain"][(days >= d) & (days < d + STEP)], axis=0), rc, order=1, mode="nearest")
                     for d in dates])


def window_et0(box, dates):
    """Daily ERA5 reference evapotranspiration summed over each 16-day window, bilinear onto the grid, mm."""
    e = np.load(f"{ROOT}/data/et0.npz")
    days, la, lo = e["dates"].astype("datetime64[D]"), e["lat"], e["lon"]
    daily = e["et0"]
    lat, lon = pixel_centres(box)
    pts = np.stack(np.meshgrid(np.clip(lat, la[0], la[-1]), np.clip(lon, lo[0], lo[-1]), indexing="ij"), -1)
    return np.stack([RegularGridInterpolator((la, lo), np.nansum(daily[(days >= d) & (days < d + STEP)], 0))(pts)
                     for d in dates]).astype(np.float32)


@functools.lru_cache(None)
def load(box):
    raw = np.load(f"{ROOT}/data/{box}.npz")
    dates = raw["ndvi_dates"].astype("datetime64[D]")
    ndvi = np.where(raw["ndvi"] == -32768, np.nan, raw["ndvi"].astype(np.float32) * 1e-4).astype(np.float32)
    obs = np.isin(raw["reliability"], (0, 1)) & np.isfinite(ndvi)  # drops cloud, snow and fill
    ndvi = np.where(obs, ndvi, np.nan)

    doy = (dates - dates.astype("datetime64[Y]")).astype(int) + 1
    idx = (doy - 1) // STEP  # 16-day step of the year, 0..22
    year = dates.astype("datetime64[Y]").astype(int) + 1970
    clim = np.stack([np.nanmean(ndvi[np.isin(year, CLIM) & (idx == k)], axis=0) for k in range(23)])
    a = ndvi - clim[idx]
    obs &= np.isfinite(a)
    a = interpolate_gaps(np.where(obs, a, 0.0), obs).astype(np.float32)

    days = raw["rain_dates"].astype("datetime64[D]")
    full = np.array([((days >= d) & (days < d + STEP)).sum() == STEP for d in dates])  # windows with rain on every day
    dates, obs, a, idx, doy, year = (v[full] for v in (dates, obs, a, idx, doy, year))
    in_clim = np.isin(year, CLIM)

    r = window_rain(box, raw, dates) / 100
    rclim = climatology(r, in_clim, idx)
    pet = window_et0(box, dates) / 100
    x = np.stack([clim.mean(0) / 0.3, (clim.max(0) - clim.min(0)) / 0.2, rclim[:23].sum(0) / 10,
                  raw["elev"], raw["slope"], raw["tpi"]], -1).astype(np.float32)
    phase = np.stack([np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], 1).astype(np.float32)
    return dict(a=a, obs=obs, r=r, rclim=rclim, ed=pet - climatology(pet, in_clim, idx), x=x, phase=phase, dates=dates, year=year, doy=doy)


# ----------------------------------------------------------------------------- seasons and starts
def season(doy):
    """MAM (March-May) and OND (October-December) are the rainy seasons."""
    return "MAM" if 60 <= doy < 151 else "OND" if 274 <= doy < 366 else "dry"


def season_starts(d, years):
    """{name: t0} for every rainy season, t0 being the last step before it."""
    return {f"{season(d['doy'][t + 1])}{d['year'][t + 1]}": t for t in range(len(d["a"]) - H)
            if d["year"][t + 1] in years and season(d["doy"][t + 1]) != "dry" and season(d["doy"][t]) != season(d["doy"][t + 1])}


def spans_gap(d, t, steps):
    """True if a step longer than 16 days (a missing composite) falls in t..t+steps."""
    return bool((np.diff(d["dates"][t:t + steps + 1]).astype(int) > STEP).any())


def summed(v, h=H):
    """v summed over windows t+1..t+h, for every start t. [T-h,N,N]"""
    c = np.concatenate([np.zeros((1,) + v.shape[1:]), np.cumsum(v, 0, dtype=np.float64)])
    return c[h + 1:] - c[1:-h]


def blocks(v, ok=None, b=8, least=0.0):
    """Means over b x b pixels (2.2 km) of the pixels in ok; NaN where none, or under a share `least`, is observed."""
    ok = np.ones(v.shape, bool) if ok is None else ok
    total = lambda z: z.reshape(N // b, b, N // b, b).sum((1, 3))
    n = total(ok)
    return np.where(n >= max(1, least * b * b), total(np.where(ok, v, 0.0)) / np.maximum(n, 1), np.nan)


def sample_pixels():
    """The 4,000 of 25,600 pixels on which Chronos-2 is scored (flat indices)."""
    return np.sort(np.random.default_rng(0).choice(N * N, 4000, replace=False))
