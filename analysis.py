"""Every analysis in the paper, as functions that return numbers and maps. reproduce.py runs them in order."""
import functools
import json

import jax
import jax.numpy as jnp
import numpy as np

import data
import model as M
from data import H, N, ROOT, TEST, TRAIN, blocks, summed

CACHE = f"{ROOT}/baselines/results"  # outputs of baselines/gbt.py and baselines/chronos2.py


def slope(x, y):
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (x ** 2).sum())


@functools.lru_cache(None)
def restrend(box, h=H):
    """RESTREND: per-pixel least squares of the anomaly h steps on against the rain departure summed over those steps,
    Box A 2003-2017. Returns (alpha, beta, residual sd). Box B's come from a regression of each on three traits, fitted on A."""
    d = data.load("A")
    R, y = summed(d["r"] - d["rclim"], h), d["a"][h:].astype(np.float64)
    ok = d["obs"][:-h] & d["obs"][h:] & np.isin(d["year"][h:], TRAIN)[:, None, None]
    n = ok.sum(0)
    mx, my = (R * ok).sum(0) / n, (y * ok).sum(0) / n
    beta = ((R - mx) * (y - my) * ok).sum(0) / ((R - mx) ** 2 * ok).sum(0)
    alpha = my - beta * mx
    f = [alpha, beta, np.sqrt(((y - alpha - beta * R) ** 2 * ok).sum(0) / (n - 2))]
    if box == "B":
        XA, XB = (np.c_[np.ones(N * N), np.asarray(M.inputs(b, "M2")["x"]).reshape(-1, 3)] for b in "AB")
        with np.errstate(all="ignore"):  # numpy on macOS raises spurious matmul warnings
            f = [(XB @ np.linalg.lstsq(XA, v.ravel(), rcond=None)[0]).reshape(N, N) for v in f]
    return f[0], f[1], np.maximum(f[2], 1e-3)


# ----------------------------------------------------------------------------- skill (Figure 3, Table A1)
def restrend_crps(box):
    d, (alpha, beta, sd) = data.load(box), restrend(box)
    R = summed(d["r"] - d["rclim"])
    num = den = 0
    for t in range(len(R)):
        if d["year"][t + 1] in TEST:
            ok = d["obs"][t] & d["obs"][t + H]
            num += float(np.asarray(M.crps_gauss(alpha + beta * R[t], sd, d["a"][t + H]))[ok].sum())
            den += int(ok.sum())
    return num / den


def skill():
    """{model: [A 16 days, A 3 months, B 16 days, B 3 months]}, % less CRPS than M0 (history alone)."""
    out, gbt, c2, px = {}, json.load(open(f"{CACHE}/gbt.json")), np.load(f"{CACHE}/chronos2_skill.npz"), data.sample_pixels()
    for box in "AB":
        one0, roll0 = M.score_onestep("M0", box, TEST), M.score_rollout("M0", box, TEST)
        res = {"M0": (0.0, 0.0), "RESTREND": (np.nan, 1 - restrend_crps(box) / roll0[-1])}
        for m in ("M1", "M2_norain", "M2", "M3", "M4"):
            roll = M.score_rollout(m, box, TEST)
            one = 1 - M.score_onestep(m, box, TEST) / one0 if M.MODELS[m]["fits"] == 1 else 1 - roll[0] / roll0[0]
            res[m] = (one, 1 - roll[-1] / roll0[-1])
        res["GBT"] = (1 - gbt[box]["onestep_crps"] / one0, 1 - gbt[box]["rollout_crps"][-1] / roll0[-1])
        ref = M.score_rollout("M0", box, TEST, px)  # Chronos-2 is scored on 4,000 pixels: M0 and M4 on the same ones
        res["Chronos-2"] = tuple(1 - c2[f"{box}_num"][:, h].sum() / c2[f"{box}_den"][:, h].sum() / ref[h] for h in (0, H - 1))
        res["M4 (4,000 px)"] = tuple((1 - M.score_rollout("M4", box, TEST, px) / ref)[[0, -1]])
        for m, v in res.items():
            out.setdefault(m, []).extend(100 * z for z in v)
    return out


# ----------------------------------------------------------------------------- the 2022 drought (Figure 2, Table 1, Figure A1)
def shapley(F, normal_rain, normal_ed, normal):
    """Split of the expected anomaly F into baseline, rain and evaporative demand (equation 3)."""
    return normal, 0.5 * ((F - normal_rain) + (normal_ed - normal)), 0.5 * ((F - normal_ed) + (normal_rain - normal))


def drought():
    """Attribution of the March-May 2022 anomaly, Box A: season-end maps per method, and box-mean paths for M4."""
    d, D = data.load("A"), M.inputs("A", "M4")
    t0 = data.season_starts(d, TEST)["MAM2022"]
    train = [t for k, t in data.season_starts(d, TRAIN).items() if k.startswith("MAM")]
    cut = lambda k, t: D[k][t + 1:t + 1 + H]
    r, rc, e, ph = (cut(k, t0) for k in ("r", "rclim", "e", "phase"))
    obs, box = np.asarray(D["a"][t0 + H]), lambda z: np.asarray(z).mean((1, 2))
    roll = jax.jit(M.rollout)

    maps, paths, fits = [], [], []
    for p in M.weights("M4"):
        w = M.water_memory(p, D)
        run = lambda rr, ee: np.asarray(roll(p, D["x"], D["a"][t0], w[t0], rr, ee, ph))
        F = run(r, e)
        maps.append([obs, *shapley(F[-1], run(rc, e)[-1], run(r, 0 * e)[-1], run(rc, 0 * e)[-1]), obs - F[-1]])
        paths.append(box(F))
        eps = [M.implied_residual(p, D["x"], D["a"][t], w[t], cut("a", t), cut("r", t), cut("e", t), cut("phase", t)) for t in train]
        fits.append((p, w[t0], np.stack(eps)))
    weather = [float((m[2] + m[3]).mean()) for m in maps]

    # range of the season along its weather, with whole residual maps from 2003-2017 March-May seasons re-injected
    rng, draws = np.random.default_rng(0), []
    for _ in range(500):
        p, w0, eps = fits[rng.integers(len(fits))]
        pick = rng.integers(0, len(train), H)
        draws.append(box(roll(p, D["x"], D["a"][t0], w0, r, e, ph, jnp.asarray(eps[pick, np.arange(H)]))))

    D0, p0 = M.inputs("A", "M0"), M.weights("M0")[0]
    history = box(M.rollout(p0, D0["x"], D["a"][t0], M.water_memory(p0, D0)[t0], 0 * r, 0 * e, ph))
    c2 = {k: v.reshape(N, N) for k, v in np.load(f"{CACHE}/chronos2_drought.npz").items()}
    rain = restrend("A")[1] * summed(d["r"] - d["rclim"])[t0]
    nil = np.zeros((N, N))
    return {"maps": {"z-score": [obs, nil, nil, nil, obs], "RESTREND": [obs, nil, rain, nil, obs - rain],
                     "Chronos-2": [obs, *shapley(*(c2[k] for k in ("F", "normal_rain", "normal_ed", "normal"))), obs - c2["F"]],
                     "M4": list(np.mean(maps, 0))},
            "weather_by_fit": weather, "ok": d["obs"][t0 + H], "start": float(D["a"][t0].mean()), "observed": box(cut("a", t0)),
            "expected": np.mean(paths, 0), "history": history, "range": np.percentile(draws, [5, 95], axis=0),
            "rain_mm": float((r - rc).mean((1, 2)).sum() * 100), "ed_mm": float(e.mean((1, 2)).sum() * 100)}


# ----------------------------------------------------------------------------- weather left in the residual (Table A2)
def season_residuals():
    """Slope of the season-end residual on the weather, 2.2 km blocks, 13 held-out seasons, with a bootstrap over seasons."""
    d, D = data.load("A"), M.inputs("A", "M4")
    R, E = summed(d["r"] - d["rclim"]), summed(d["ed"])
    alpha, beta, _ = restrend("A")
    ps = [(p, M.water_memory(p, D)) for p in M.weights("M4")]
    roll = jax.jit(M.rollout)
    S = {}
    for name, t in data.season_starts(d, TEST).items():
        sl = slice(t + 1, t + 1 + H)
        F = np.mean([np.asarray(roll(p, D["x"], D["a"][t], w[t], D["r"][sl], D["e"][sl], D["phase"][sl])[-1]) for p, w in ps], 0)
        a, ok = d["a"][t + H], d["obs"][t] & d["obs"][t + H]
        v = {"rain": R[t], "ed": E[t], "z-score": a, "RESTREND": a - alpha - beta * R[t], "M4": a - F}
        v = {k: blocks(z, ok, least=0.5) for k, z in v.items()}
        S[name] = {k: z[np.isfinite(v["M4"])] for k, z in v.items()}
        S[name]["balance"] = S[name]["rain"] - S[name]["ed"]
    names, rng = list(S), np.random.default_rng(0)
    draws = [rng.integers(0, len(names), len(names)) for _ in range(2000)]
    out = {"seasons": {n: {k: float(z.mean()) for k, z in v.items()} for n, v in S.items()}}
    for m in ("z-score", "RESTREND", "M4"):
        for k in ("balance", "rain", "ed"):
            f = lambda idx: slope(np.concatenate([S[names[i]][k] for i in idx]), np.concatenate([S[names[i]][m] for i in idx]))
            out[m, k] = [f(range(len(names))), *np.percentile([f(i) for i in draws], [2.5, 97.5])]
    dep = np.array([[v["rain"], v["ed"]] for v in out["seasons"].values()])
    out["rain_ed_correlation"] = float(np.corrcoef(dep.T)[0, 1])
    out["wettest_training_season"] = max(float(d["a"][t + H].mean()) for t in data.season_starts(d, TRAIN).values())
    return out


# ----------------------------------------------------------------------------- implied residual surface (Figure 4)
EDGES = np.arange(-4.0, 7.01)  # water-balance departure, standard deviations


def surface():
    """{method: [H, bins] mean residual}, over every held-out start, by horizon and water-balance departure."""
    d, D = data.load("A"), M.inputs("A", "M4")
    starts = [t for t in range(len(d["a"]) - H) if d["year"][t + 1] in TEST]
    train = [t for t in range(len(d["a"]) - H) if d["year"][t + 1] in TRAIN]
    rain, dep = d["r"] - d["rclim"], d["r"] - d["rclim"] - d["ed"]
    roll = jax.jit(M.rollout)
    F = np.zeros((len(starts), H, N, N))
    for p in M.weights("M4"):
        w = M.water_memory(p, D)
        for i, t in enumerate(starts):
            sl = slice(t + 1, t + 1 + H)
            F[i] += np.asarray(roll(p, D["x"], D["a"][t], w[t], D["r"][sl], D["e"][sl], D["phase"][sl])) / len(M.weights("M4"))
    out = {m: np.full((H, len(EDGES) - 1), np.nan) for m in ("z-score", "RESTREND", "M4")}
    for h in range(1, H + 1):
        R, W = summed(rain, h), summed(dep, h)
        sd = np.std([blocks(W[t]) for t in train])
        alpha, beta, _ = restrend("A", h)
        cell, year, res = [], [], {m: [] for m in out}
        for i, t in enumerate(starts):
            a, ok = d["a"][t + h], d["obs"][t] & d["obs"][t + h]
            v = {m: blocks(z, ok, least=0.5) for m, z in (("z-score", a), ("RESTREND", a - alpha - beta * R[t]), ("M4", a - F[i, h - 1]))}
            keep = np.isfinite(v["M4"])
            cell.append(np.digitize(blocks(W[t])[keep] / sd, EDGES) - 1)
            year.append(np.full(keep.sum(), d["year"][t + 1]))
            for m in out:
                res[m].append(v[m][keep])
        cell, year = np.concatenate(cell), np.concatenate(year)
        for k in range(len(EDGES) - 1):
            if len(np.unique(year[cell == k])) >= 3:  # cells with fewer than three years are omitted
                for m in out:
                    out[m][h - 1, k] = np.concatenate(res[m])[cell == k].mean()
    return out


# ----------------------------------------------------------------------------- sensitivities (Figure 5, Tables A4, A5)
def delta_maps(box, starts):
    """M4's Delta at each start: NDVI two steps on per 100 mm of extra rain in the next window, under normal weather."""
    D = M.inputs(box, "M4")

    @jax.jit
    def f(p, a0, w0, rc, ph):
        run = lambda r: M.rollout(p, D["x"], a0, w0, r, jnp.zeros_like(r), ph)[-1]
        return jax.jvp(run, (rc,), (jnp.zeros_like(rc).at[0].set(1.0),))[1]
    out = 0
    for p in M.weights("M4"):
        w = M.water_memory(p, D)
        out = out + np.stack([np.asarray(f(p, D["a"][t], w[t], D["rclim"][t + 1:t + 3], D["phase"][t + 1:t + 3])) for t in starts]).astype(np.float64)
    return out / len(M.weights("M4"))


def tercile_test(G, delta, y, x, a0, ok, year, control=None):
    """Observed response (slope of y on x, given a0) in each third of G; gap between top and bottom, bootstrapped over years."""
    third = np.digitize(G, np.quantile(G[ok], [1 / 3, 2 / 3]))
    years, rng = sorted(set(year.tolist())), np.random.default_rng(0)
    cols = [np.ones_like(x), x, a0] + ([] if control is None else [control])
    XX, Xy = np.zeros((len(years), 3, len(cols), len(cols))), np.zeros((len(years), 3, len(cols)))
    for s, yr in enumerate(year):
        for g in range(3):
            m = ok[s] & (third[s] == g)
            X = np.stack([c[s][m] for c in cols], 1)
            XX[years.index(yr), g] += X.T @ X
            Xy[years.index(yr), g] += X.T @ y[s][m]

    def slopes(weight):
        A, b = np.einsum("y,ygij->gij", weight, XX), np.einsum("y,ygi->gi", weight, Xy)
        return np.array([np.linalg.solve(A[g], b[g])[1] for g in range(3)])
    point = slopes(np.ones(len(years)))
    boot = [slopes(np.bincount(rng.integers(0, len(years), len(years)), minlength=len(years)).astype(float)) for _ in range(2000)]
    return {"response": point, "model": [delta[ok & (third == g)].mean() for g in range(3)], "gap": float(point[2] - point[0]),
            "ci": np.percentile([b[2] - b[0] for b in boot], [2.5, 97.5])}


def sensitivities():
    out = {}
    c2, px = np.load(f"{CACHE}/chronos2_sens.npz"), data.sample_pixels()
    for box in "AB":
        d = data.load(box)
        st = [t for t in range(len(d["a"]) - H) if d["year"][t + 1] in TEST and data.season(d["doy"][t + 1]) != "dry"]
        gapfree = np.array([not data.spans_gap(d, t, 2) for t in st])
        st = np.array(st)[gapfree]
        col = lambda f: np.stack([f(t) for t in st])
        delta = delta_maps(box, st)
        out[box, "mean"] = float(delta.mean())
        y, x, a0, e = (col(f).astype(np.float64) for f in (lambda t: d["a"][t + 2] - d["a"][t], lambda t: d["r"][t + 1] - d["rclim"][t + 1],
                                                           lambda t: d["a"][t], lambda t: d["ed"][t + 1]))
        ok, year = col(lambda t: d["obs"][t] & d["obs"][t + 2]), col(lambda t: d["year"][t + 1])
        within = delta - delta.mean(0)
        out[box, "G1"] = tercile_test(within, delta, y, x, a0, ok, year)
        out[box, "G1 given ED"] = tercile_test(within, delta, y, x, a0, ok, year, e)
        out[box, "G2"] = tercile_test(delta, delta, y, x, a0, ok, year)
        if box == "A":
            cd = c2["A_delta"][gapfree].astype(np.float64)
            f = lambda v: v.reshape(len(st), -1)[:, px]
            for m, v in (("Chronos-2", cd), ("M4", f(delta))):
                out[m, "G1, 4,000 px"] = tercile_test(v - v.mean(0), v, f(y), f(x), f(a0), f(ok), year)

            def observed(sel):  # per 2.2 km block: slope of the two-step change on the rain departure, given the start
                m = np.empty((N // 8, N // 8))
                for i, j in np.ndindex(m.shape):
                    b = lambda v: v[sel, i * 8:i * 8 + 8, j * 8:j * 8 + 8].ravel()
                    o = b(ok)
                    m[i, j] = np.linalg.lstsq(np.stack([np.ones(o.sum()), b(x)[o], b(a0)[o]], 1), b(y)[o], rcond=None)[0][1]
                return m
            obs = observed(year > 0)
            full = np.full(N * N, np.nan)
            full[px] = cd.mean(0)
            full = full.reshape(N, N)
            maps = {"Observed": obs, "M4": blocks(delta.mean(0)), "Chronos-2": blocks(full, np.isfinite(full))}
            err = lambda gap: float(100 * np.abs(gap).mean() / np.abs(obs).mean())
            out["maps"] = maps
            out["error"] = {"M4": err(maps["M4"] - obs), "Chronos-2": err(maps["Chronos-2"] - obs), "flat map": err(obs.mean() - obs),
                            "noise floor": err((observed(year % 2 == 1) - observed(year % 2 == 0)) / 2)}
    return out


# ----------------------------------------------------------------------------- the Greeks' approximation (Table A3)
def taylor():
    """{season: (rain departure mm, weather term, first order, second order)}, M4, seasons without a MODIS gap, box means."""
    d, D = data.load("A"), M.inputs("A", "M4")

    @jax.jit
    def terms(p, a0, w0, r, rc, e, ph):
        G = lambda s: M.rollout(p, D["x"], a0, w0, rc + s * (r - rc), s * e, ph)[-1].mean()  # s = 0 normal weather, 1 what fell
        dG = lambda s: jax.jvp(G, (s,), (1.0,))[1]
        return G(1.0) - G(0.0), dG(0.0), dG(0.0) + 0.5 * jax.jvp(dG, (0.0,), (1.0,))[1]
    out = {}
    for name, t in data.season_starts(d, TEST).items():
        if not data.spans_gap(d, t, H):
            sl = slice(t + 1, t + 1 + H)
            v = [terms(p, D["a"][t], M.water_memory(p, D)[t], D["r"][sl], D["rclim"][sl], D["e"][sl], D["phase"][sl]) for p in M.weights("M4")]
            out[name] = (float((d["r"][sl] - d["rclim"][sl]).mean((1, 2)).sum() * 100), *np.mean(v, 0).tolist())
    return out


def driver_spread():
    """16-day windows, Box A: rain-ED correlation, and how much each departure varies across the box (mm)."""
    d = data.load("A")
    r, e = d["r"] - d["rclim"], d["ed"]
    return float(np.corrcoef(r.ravel(), e.ravel())[0, 1]), *(float(np.ptp(v, (1, 2)).mean() * 100) for v in (r, e))
