"""Chronos-2 (amazon/chronos-2, zero-shot), given the same history and weather as M4. Each pixel is its own series.
Writes results/chronos2_{skill,drought,sens}.npz. Needs a GPU for the full run (about 45 minutes on one H100).

  pip install chronos-forecasting==2.3.2
  python baselines/chronos2.py skill | drought | sens
"""
import os
import sys
from statistics import NormalDist

import numpy as np
import torch
from chronos import Chronos2Pipeline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data  # noqa: E402
from data import H, N, TEST  # noqa: E402

OUT = f"{data.ROOT}/baselines/results"
LEVELS = np.array([0.01, *np.arange(1, 20) / 20, 0.99])  # Chronos-2's 21 output quantiles
Z = np.array([NormalDist().inv_cdf(v) for v in LEVELS])
TAU = (np.arange(1000) + 0.5) / 1000
ZT = np.array([NormalDist().inv_cdf(v) for v in TAU])
K = np.clip(np.searchsorted(Z, ZT) - 1, 0, len(Z) - 2)
W = (ZT - Z[K]) / (Z[K + 1] - Z[K])
MEDIAN = 10


def crps(q, y):
    """CRPS of quantile forecasts q [B,21], read as a distribution by linear interpolation in the normal score."""
    e = y[:, None] - (q[:, K] + (q[:, K + 1] - q[:, K]) * W)
    return 2 * np.mean(np.maximum(TAU * e, (TAU - 1) * e), 1)


class Chronos2:
    def __init__(self, batch=256):
        self.device, self.batch = "cuda" if torch.cuda.is_available() else "cpu", batch
        pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=self.device)
        self.net = pipe.model.eval()
        assert np.allclose(pipe.quantiles, LEVELS)

    def forward(self, a, cov, future):
        """Quantiles [B,21,h] of series a [B,L] given covariates cov [B,2,L] and their future values [B,2,h]."""
        (B, L), h = a.shape, future.shape[-1]
        known = torch.full((B, 3, 16), float("nan"))
        known[:, 1:, :h] = future
        q = self.net(context=torch.cat([a[:, None], cov], 1).reshape(3 * B, L).to(self.device), num_output_patches=1,
                     group_ids=torch.arange(B).repeat_interleave(3).to(self.device),
                     future_covariates=known.reshape(3 * B, 16).to(self.device)).quantile_preds
        return q.reshape(B, 3, len(LEVELS), -1)[:, 0, :, :h]

    def batches(self, *xs):
        for i in range(0, len(xs[0]), self.batch):
            yield [torch.as_tensor(np.ascontiguousarray(x[i:i + self.batch]), dtype=torch.float32) for x in xs]

    def quantiles(self, a, cov, future):
        with torch.inference_mode():
            return np.sort(torch.cat([self.forward(*b).float().cpu() for b in self.batches(a, cov, future)]).numpy(), 1)

    def delta(self, a, cov):
        """d median(t+2) / d rain(t+1) along normal weather, by automatic differentiation."""
        out = []
        for a_, cov_ in self.batches(a, cov):
            future = torch.zeros(len(a_), 2, 2, requires_grad=True)
            self.forward(a_, cov_, future)[:, MEDIAN, 1].sum().backward()
            out.append(future.grad[:, 0, 0])
        return torch.cat(out).numpy()


def series(box, px=slice(None)):
    """(anomaly [P,T], rain and ED anomalies [P,2,T]), one row per pixel."""
    d = data.load(box)
    flat = lambda v: v.reshape(len(v), -1).T[px]
    return d, flat(d["a"]), np.stack([flat(d["r"] - d["rclim"]), flat(d["ed"])], 1)


def skill(net):
    res, px = {}, data.sample_pixels()
    for box in "AB":
        d, a, cov = series(box, px)
        obs = d["obs"].reshape(len(d["obs"]), -1)[:, px]
        num, den = [], []
        for t in range(len(d["a"]) - H):
            if d["year"][t + 1] in TEST:
                q = net.quantiles(a[:, :t + 1], cov[:, :, :t + 1], cov[:, :, t + 1:t + 1 + H])
                ok = [obs[t] & obs[t + 1 + h] for h in range(H)]
                num.append([crps(q[:, :, h], a[:, t + 1 + h])[ok[h]].sum() for h in range(H)])
                den.append([o.sum() for o in ok])
                print(f"skill, Box {box}, start {d['dates'][t]}", flush=True)
        res |= {f"{box}_num": np.array(num), f"{box}_den": np.array(den, float)}
    return res


def drought(net, px=slice(None)):
    """March-May 2022, rolled one step at a time along the median, under the four combinations of observed and normal weather."""
    d, a, cov = series("A", px)
    t0, res = data.season_starts(d, TEST)["MAM2022"], {}
    for name, keep in (("F", (1, 1)), ("normal_rain", (0, 1)), ("normal_ed", (1, 0)), ("normal", (0, 0))):
        y, c = a[:, :t0 + 1], cov[:, :, :t0 + 1 + H].copy()
        c[:, :, t0 + 1:] *= np.array(keep)[:, None]
        for t in range(t0 + 1, t0 + 1 + H):
            y = np.c_[y, net.quantiles(y, c[:, :, :t], c[:, :, t:t + 1])[:, MEDIAN, 0]]
        res[name] = y[:, -1]
        print(f"drought, {name}", flush=True)
    return res


def sens(net):
    d, a, cov = series("A", data.sample_pixels())
    st = [t for t in range(len(d["a"]) - H) if d["year"][t + 1] in TEST and data.season(d["doy"][t + 1]) != "dry"]
    return {"A_delta": np.stack([net.delta(a[:, :t + 1], cov[:, :, :t + 1]) for t in st])}


if __name__ == "__main__":
    for name in sys.argv[1:]:
        np.savez_compressed(f"{OUT}/chronos2_{name}.npz", **{"skill": skill, "drought": drought, "sens": sens}[name](Chronos2()))
