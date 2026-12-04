"""Gradient-boosted trees given M4's inputs. Writes results/gbt.json (about an hour on a laptop).

  pip install scikit-learn==1.7.2
  python baselines/gbt.py
"""
import json
import os
import sys

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.special import erf
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data  # noqa: E402
from data import H, N, TEST  # noqa: E402

S = 16  # samples per rollout


def features(lags, d, t):
    """Rows predicting step t: the three last anomalies, neighbourhood, phase, traits, and six windows of rain and ED."""
    back = [max(t - k, 0) for k in range(6)]
    cols = [*lags, uniform_filter(lags[0], size=5, mode="nearest", axes=(-2, -1)), *d["phase"][t], *np.moveaxis(d["x"], -1, 0),
            *d["r"][back], d["rclim"][t], *d["ed"][back]]
    return np.stack([np.broadcast_to(c, lags[0].shape).reshape(-1) for c in cols], 1).astype(np.float32)


def last(d, t):
    return [d["a"][max(t - k, 0)] for k in range(3)]


def fit():
    """Trees for the 16-day change (Box A 2003-2017) and for its log squared residual, rescaled on 2018."""
    d, rng = data.load("A"), np.random.default_rng(0)

    def rows(years, most):
        ts = [t for t in range(2, len(d["a"]) - 1) if d["year"][t + 1] in years]
        X, Y = [], []
        for t in ts:
            ok = np.where((d["obs"][t] & d["obs"][t + 1]).ravel())[0]
            ok = rng.choice(ok, min(most // len(ts), len(ok)), replace=False)
            X.append(features(last(d, t), d, t + 1)[ok])
            Y.append((d["a"][t + 1] - d["a"][t]).ravel()[ok])
        return np.concatenate(X), np.concatenate(Y)
    X, Y = rows(data.TRAIN, 3_000_000)
    Xv, Yv = rows(data.VAL, 300_000)
    kw = dict(learning_rate=0.1, early_stopping=True, validation_fraction=0.1, random_state=0)
    mean = HistGradientBoostingRegressor(max_iter=600, max_leaf_nodes=63, min_samples_leaf=200, l2_regularization=1.0, n_iter_no_change=20, **kw).fit(X, Y)
    var = HistGradientBoostingRegressor(max_iter=300, max_leaf_nodes=31, min_samples_leaf=500, **kw).fit(X, np.log((Y - mean.predict(X)) ** 2 + 1e-8))
    c = np.mean((Yv - mean.predict(Xv)) ** 2) / np.mean(np.exp(var.predict(Xv)))
    return lambda X: (mean.predict(X), np.sqrt(np.exp(var.predict(X)) * c))


def crps_gauss(mu, sd, y):
    z = (y - mu) / sd
    return sd * (z * erf(z / np.sqrt(2)) + np.sqrt(2 / np.pi) * np.exp(-0.5 * z ** 2) - 1 / np.sqrt(np.pi))


def crps_samples(s, y):
    return np.abs(s - y).mean(0) - 0.5 * np.abs(s[:, None] - s[None]).mean((0, 1)) * S / (S - 1)


def onestep(predict, box):
    d, num, den = data.load(box), 0.0, 0
    for t in range(len(d["a"]) - 1):
        if d["year"][t + 1] in TEST:
            ok = (d["obs"][t] & d["obs"][t + 1]).ravel()
            mu, sd = predict(features(last(d, t), d, t + 1))
            num, den = num + crps_gauss(d["a"][t].ravel() + mu, sd, d["a"][t + 1].ravel())[ok].sum(), den + ok.sum()
    return float(num / den)


def rollouts(predict, box):
    d, num, den = data.load(box), np.zeros(H), np.zeros(H)
    for t in range(len(d["a"]) - H):
        if d["year"][t + 1] in TEST:
            lags, g = [np.broadcast_to(a, (S, N, N)) for a in last(d, t)], np.random.default_rng(t)
            for h in range(H):
                mu, sd = predict(features(lags, d, t + 1 + h))
                new = lags[0] + (mu + sd * g.standard_normal(mu.shape)).reshape(S, N, N)
                lags = [new] + lags[:-1]
                ok = d["obs"][t] & d["obs"][t + 1 + h]
                num[h], den[h] = num[h] + crps_samples(new.astype(np.float32), d["a"][t + 1 + h])[ok].sum(), den[h] + ok.sum()
            print(f"Box {box}, start {d['dates'][t]}", flush=True)
    return (num / den).tolist()


if __name__ == "__main__":
    f = fit()
    res = {box: {"onestep_crps": onestep(f, box), "rollout_crps": rollouts(f, box)} for box in "AB"}
    json.dump(res, open(f"{data.ROOT}/baselines/results/gbt.json", "w"), indent=1)
