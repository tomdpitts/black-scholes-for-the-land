"""The transition-density world model (equation 1 of the paper), its fit and its scores.

    u_{t+1} = r_{t+1} - k(x) e_{t+1}              weather: rain net of evaporative demand
    w_{t+1} = lam(x) w_t + u_{t+1}                water memory
    a_{t+1} = a_t + mu(.) + sigma(.) eps          greenness anomaly

mu and log sigma read (a_t, its 5x5 neighbourhood mean, phase, x, w_t, u_{t+1}). They are linear in M0 and M1, and linear
plus a 64-unit MLP in M2 to M4. One set of weights serves every pixel.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import optax

import data
from data import H, ROOT

#              traits: how many, standardised?   rain   evaporative demand   MLP     fits   Adam steps
MODELS = {"M0":        dict(traits=3, std=False, rain=False, ed=False, mlp=False, fits=1, steps=800),
          "M1":        dict(traits=3, std=False, rain=True,  ed=False, mlp=False, fits=1, steps=800),
          "M2_norain": dict(traits=3, std=False, rain=False, ed=False, mlp=True,  fits=1, steps=2000),
          "M2":        dict(traits=3, std=True,  rain=True,  ed=False, mlp=True,  fits=5, steps=2000),
          "M3":        dict(traits=6, std=True,  rain=True,  ed=False, mlp=True,  fits=5, steps=2000),
          "M4":        dict(traits=6, std=True,  rain=True,  ed=True,  mlp=True,  fits=5, steps=2000)}
HIDDEN = 64


@functools.lru_cache(None)
def inputs(box, model):
    """The arrays a model reads, as JAX arrays. A driver the model does not use is zero."""
    m, d = MODELS[model], data.load(box)
    x = d["x"][..., :m["traits"]]
    if m["std"]:  # standardised on Box A
        ref = [data.load("A")["x"][..., k] for k in range(m["traits"])]
        x = np.stack([(x[..., k] - v.mean()) / v.std() for k, v in enumerate(ref)], -1)
    return dict(a=jnp.asarray(d["a"]), obs=jnp.asarray(d["obs"]), phase=jnp.asarray(d["phase"]), x=jnp.asarray(x),
                r=jnp.asarray(d["r"] * m["rain"]), rclim=jnp.asarray(d["rclim"] * m["rain"]), e=jnp.asarray(d["ed"] * m["ed"]))


@functools.lru_cache(None)
def weights(model):
    """The fitted parameters of a model: one dict per fit."""
    return [{k: jnp.asarray(v) for k, v in np.load(f"{ROOT}/weights/{model}_{s}.npz").items()} for s in range(MODELS[model]["fits"])]


# ----------------------------------------------------------------------------- the transition
def neighbourhood(a):
    """5x5 mean of a map (edges padded)."""
    k = jnp.ones((1, 1, 5, 5)) / 25.0
    return jax.lax.conv_general_dilated(jnp.pad(a, 2, mode="edge")[None, None], k, (1, 1), "VALID")[0, 0]


def lam(p, x):
    return jax.nn.sigmoid(p["lam"][0] + x @ p["lam"][1:])


def net_water(p, r, e, x):
    return r - (p["k"][0] + x @ p["k"][1:]) * e if "k" in p else r


def step(p, a, w, r, e, phase, x):
    """One 16-day step: (mean, sigma, next water memory)."""
    u = net_water(p, r, e, x)
    f = jnp.concatenate([a[..., None], neighbourhood(a)[..., None], jnp.broadcast_to(phase, a.shape + (2,)), x,
                         w[..., None], u[..., None]], -1)
    mu, ls = f @ p["lin_mu"] + p["b_mu"], f @ p["lin_ls"] + p["b_ls"]
    if "W1" in p:
        o = jax.nn.gelu(f @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]
        mu, ls = mu + o[..., 0], ls + o[..., 1]
    return a + mu, jnp.exp(jnp.clip(ls, -6, 1)), lam(p, x) * w + u


def water_memory(p, D):
    """w at every step [T,N,N], started at its steady state under normal rain."""
    l = lam(p, D["x"])
    w0 = D["rclim"][0] / (1 - l)
    ws = jax.lax.scan(lambda w, z: (l * w + net_water(p, z[0], z[1], D["x"]),) * 2, w0, (D["r"][1:], D["e"][1:]))[1]
    return jnp.concatenate([w0[None], ws])


def rollout(p, x, a0, w0, r, e, phase, eps=None):
    """Roll the model along weather (r, e) [h,N,N], with residuals eps (zero by default). [h,N,N]"""
    def body(c, z):
        m, sg, w = step(p, *c, *z[:3], x)
        a = m if eps is None else m + sg * z[3]
        return (a, w), a
    return jax.lax.scan(body, (a0, w0), (r, e, phase) if eps is None else (r, e, phase, eps))[1]


def implied_residual(p, x, a0, w0, y, r, e, phase):
    """Invert an observed season y [h,N,N]: the standardised residual of every step (equation 2)."""
    def body(c, z):
        m, sg, w = step(p, *c, *z[1:], x)
        return (z[0], w), (z[0] - m) / sg
    return jax.lax.scan(body, (a0, w0), (y, r, e, phase))[1]


# ----------------------------------------------------------------------------- fit
def init(model, seed):
    m = MODELS[model]
    F = 6 + m["traits"]
    p = {"lin_mu": jnp.zeros(F), "b_mu": jnp.zeros(()), "lin_ls": jnp.zeros(F), "b_ls": jnp.log(0.05), "lam": jnp.zeros(1 + m["traits"])}
    if m["mlp"]:
        p |= {"W1": jax.random.normal(jax.random.PRNGKey(seed), (F, HIDDEN)) / jnp.sqrt(F), "b1": jnp.zeros(HIDDEN),
              "W2": jnp.zeros((HIDDEN, 2)), "b2": jnp.zeros(2)}
    if m["ed"]:
        p["k"] = jnp.zeros(1 + m["traits"])
    return p


def fit(model, seed, steps=None, lr=3e-3, log=print):
    """Full-batch Adam on the one-step Gaussian likelihood: Box A 2003-2017, keeping the best 2018 likelihood."""
    d, D = data.load("A"), inputs("A", model)
    year = d["year"][1:]
    n = int(np.isin(year, data.VAL).nonzero()[0].max()) + 2  # nothing after 2018 is read
    D = {k: v if k == "x" else v[:n] for k, v in D.items()}
    obs = D["obs"][1:] & D["obs"][:-1]
    masks = [obs & jnp.asarray(np.isin(year[:n - 1], y))[:, None, None] for y in (data.TRAIN, data.VAL)]
    counts = [float(m.sum()) for m in masks]

    def nll(p, k):
        w = water_memory(p, D)

        def body(_, t):
            m, sg, _ = step(p, D["a"][t], w[t], D["r"][t + 1], D["e"][t + 1], D["phase"][t + 1], D["x"])
            return None, 0.5 * ((D["a"][t + 1] - m) / sg) ** 2 + jnp.log(sg) + 0.5 * jnp.log(2 * jnp.pi)
        return jnp.sum(jax.lax.scan(body, None, jnp.arange(n - 1))[1] * masks[k]) / counts[k]

    opt = optax.adam(lr)
    p = init(model, seed)
    state = opt.init(p)

    @jax.jit
    def update(p, state):
        loss, g = jax.value_and_grad(nll)(p, 0)
        u, state = opt.update(g, state, p)
        return optax.apply_updates(p, u), state, loss

    val = jax.jit(lambda p: nll(p, 1))
    best, best_p, steps = np.inf, p, steps or MODELS[model]["steps"]
    for i in range(steps):
        p, state, loss = update(p, state)
        if i % 50 == 0 or i == steps - 1:
            v = float(val(p))
            log(f"{model} fit {seed}  step {i:5d}  train nll {float(loss):.4f}  2018 nll {v:.4f}")
            if v < best:
                best, best_p = v, p
    return best_p


# ----------------------------------------------------------------------------- scores
def crps_gauss(mu, sig, y):
    z = (y - mu) / sig
    cdf, pdf = jax.scipy.stats.norm.cdf(z), jax.scipy.stats.norm.pdf(z)
    return sig * (z * (2 * cdf - 1) + 2 * pdf - 1 / jnp.sqrt(jnp.pi))


def crps_samples(s, y):
    """CRPS of samples s [S,...] against y [...]."""
    S = len(s)
    return jnp.mean(jnp.abs(s - y), 0) - 0.5 * jnp.mean(jnp.abs(s[:, None] - s[None]), (0, 1)) * S / (S - 1)


def score_onestep(model, box, years):
    """CRPS of the one-step Gaussian forecast (single fits), on observed pixel-steps."""
    D, p = inputs(box, model), weights(model)[0]
    w = water_memory(p, D)
    f = jax.jit(lambda t: crps_gauss(*step(p, D["a"][t], w[t], D["r"][t + 1], D["e"][t + 1], D["phase"][t + 1], D["x"])[:2], D["a"][t + 1]))
    d = data.load(box)
    ts = [t for t in range(len(d["a"]) - 1) if d["year"][t + 1] in years]
    ok = np.stack([d["obs"][t] & d["obs"][t + 1] for t in ts])
    return float(np.stack([np.asarray(f(t)) for t in ts])[ok].mean())


def score_rollout(model, box, years, pixels=None):
    """CRPS at 1..H steps of sampled rollouts along the weather that fell, pooled over the model's fits. [H]
    pixels: optional flat indices to score (the whole grid is still run)."""
    D, ps = inputs(box, model), weights(model)
    S = 16 if len(ps) == 1 else 4  # samples per fit
    keep = jnp.ones(data.N ** 2, bool) if pixels is None else jnp.zeros(data.N ** 2, bool).at[pixels].set(True)
    keep = keep.reshape(data.N, data.N)

    def sampler(p):
        w = water_memory(p, D)

        @jax.jit
        def run(t, key):
            def one(c, h):
                a, w_, k = c
                k, sub = jax.random.split(k)
                i = t + 1 + h
                m, sg, w_ = step(p, a, w_, D["r"][i], D["e"][i], D["phase"][i], D["x"])
                a = m + sg * jax.random.normal(sub, m.shape)
                return (a, w_, k), a
            return jax.vmap(lambda k: jax.lax.scan(one, (D["a"][t], w[t], k), jnp.arange(H))[1])(jax.random.split(key, S))
        return run

    @jax.jit
    def crps(s, t):
        y = jax.lax.dynamic_slice_in_dim(D["a"], t + 1, H)
        ok = jax.lax.dynamic_slice_in_dim(D["obs"], t + 1, H) & D["obs"][t] & keep
        return jnp.sum(jax.vmap(crps_samples, (1, 0))(s, y) * ok, (1, 2)), jnp.sum(ok, (1, 2))

    runs, key, year = [sampler(p) for p in ps], jax.random.PRNGKey(1), data.load(box)["year"]
    num, den = np.zeros(H), np.zeros(H)
    for t in range(len(year) - H):
        if year[t + 1] in years:
            key, *subs = jax.random.split(key, len(ps) + 1)
            a, b = crps(jnp.concatenate([f(t, k) for f, k in zip(runs, subs)]), t)
            num, den = num + np.asarray(a), den + np.asarray(b)
    return num / den
