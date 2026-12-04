"""The paper's result figures, drawn from the output of analysis.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis import EDGES
from data import H, blocks

BLUE, DARK_BLUE, MID_BLUE, ORANGE = "#61adf2", "#2e78c0", "#4892d9", "#ee814d"
INK, MUTED, GREY, LIGHT, GRID = "#2b2620", "#6b645a", "#9c958a", "#cfc8bc", "#ebe5da"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 220})


def save(fig, out, name):
    fig.savefig(f"{out}/{name}.png")
    plt.close(fig)


def signed(v, d=3):
    return f"{v:+.{d}f}".replace("-", "−")


def drought(R, out):
    """Figure 2: the March-May 2022 drought, box means, and its attribution."""
    days = np.arange(H + 1) * 16
    path = lambda v: np.r_[R["start"], v]
    fig, (ax, bar) = plt.subplots(1, 2, figsize=(7, 3), sharey=True, width_ratios=[5, 1.6], gridspec_kw={"wspace": 0.04})
    ax.axhline(0, color=LIGHT, lw=0.8)
    ax.fill_between(days, *map(path, R["range"]), color=MID_BLUE, alpha=0.14, lw=0, label="90% range: same weather, ordinary-year residuals")
    for key, lab, kw in (("history", "M0 (history alone)", dict(ls="--", color=GREY, lw=1.4)), ("expected", "expected from weather", dict(color=MID_BLUE, lw=2)),
                         ("observed", "observed", dict(marker="o", ms=4.5, color=INK, lw=2))):
        ax.plot(days, path(R[key]), label=f"{lab} {signed(R[key][-1])}", **kw)
    ax.set(xticks=days, xlabel="days from season start", ylabel="NDVI anomaly, box mean (0 = normal)", ylim=(-0.245, 0.012))
    ax.set_title(f"Box A, Mar–May 2022: rain {-R['rain_mm']:.0f} mm below normal, evaporative demand {R['ed_mm']:.0f} mm above", fontsize=8, loc="left")
    ax.legend(loc="lower left", fontsize=6, frameon=False, ncols=2, columnspacing=1)
    top = 0.0
    for m, c, lab in zip(R["maps"]["M4"][1:], (LIGHT, DARK_BLUE, BLUE, ORANGE), ("baseline", "rain", "evaporative demand", "residual")):
        v = float(m.mean())
        bar.bar(0, v, bottom=top, width=0.55, color=c, edgecolor="white")
        bar.text(0.36, top + v / 2, f"{lab} {signed(v)}", va="center", fontsize=7)
        top += v
    bar.set_xlim(-0.4, 2.6)
    bar.set_axis_off()
    save(fig, out, "figure_2_drought")


def skill(R, out):
    """Figure 3: skill against history alone, at 16 days and 3 months, both boxes."""
    rows = [("M1", "M1 (linear rain)"), ("M2", "M2 (neural net)"), ("M2_norain", "M2 (rain removed)"), ("M3", "M3 (topography)"),
            ("M4", "M4 (evap. demand)"), ("GBT", "Gradient-boosted trees"), ("Chronos-2", "Chronos-2"), ("RESTREND", "RESTREND")]
    y = -np.arange(len(rows)) - 0.5 * (np.arange(len(rows)) > 4)
    fig, axes = plt.subplots(1, 2, figsize=(6, 3.2), sharey=True, layout="constrained")
    for k, (ax, title) in enumerate(zip(axes, ("16 days", "3 months"))):
        for j, (lab, c) in enumerate((("Unseen years (Box A)", BLUE), ("Unseen landscape (Box B)", ORANGE))):
            v = np.array([R[m][2 * j + k] for m, _ in rows])
            ax.barh(y + 0.19 - 0.38 * j, v, 0.36, color=c, label=lab)
            for vi, yi in zip(v, y + 0.19 - 0.38 * j):
                if np.isfinite(vi):
                    ax.text(max(vi, 0) + 0.3, yi, f"{vi:.1f}", va="center", fontsize=5.5, color=MUTED)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(title, loc="left", fontsize=8, fontweight="bold")
        ax.set_xlabel("% less error (CRPS) than M0", fontsize=7)
    axes[0].set_yticks(y, [lab for _, lab in rows])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False, fontsize=7)
    save(fig, out, "figure_3_skill")


def surface(R, out):
    """Figure 4: implied residual surface. Flat along the water-balance axis means no weather is left in the residual."""
    x, y = np.meshgrid((EDGES[:-1] + EDGES[1:]) / 2, 16 * np.arange(1, H + 1))
    fig = plt.figure(figsize=(10, 3.4))
    for k, (m, z) in enumerate(R.items()):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d", computed_zorder=False)
        corners = np.stack([z[:-1, :-1], z[1:, :-1], z[:-1, 1:], z[1:, 1:]])
        face = np.where(np.isfinite(corners), corners, 0).sum(0) / np.maximum(np.isfinite(corners).sum(0), 1)
        ax.plot_surface(x, y, z, rstride=1, cstride=1, facecolors=plt.cm.BrBG(face / 0.4 + 0.5), edgecolor="#a39c90", lw=0.4, shade=False)
        ax.set(xlabel="water balance (sd)", ylabel="horizon (days)", zlim=(-0.21, 0.16), yticks=[16, 48, 96])
        ax.set_title(f"{m}: spread {np.nanstd(z):.3f} NDVI", fontsize=9)
        ax.view_init(22, -68)
        ax.tick_params(labelsize=6)
        ax.set_box_aspect((1.3, 1, 0.75), zoom=0.9)
    save(fig, out, "figure_4_surface")


def map_row(fig, axes, maps, titles, label, **kw):
    for ax, m, t in zip(axes, maps, titles):
        im = ax.imshow(m, interpolation="nearest", **kw)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(t, fontsize=8)
    fig.colorbar(im, ax=list(axes), orientation="horizontal", shrink=0.6, aspect=45, pad=0.04).set_label(label, fontsize=7)


def sensitivity(R, out):
    """Figure 5: Delta per 2.2 km block, observed and predicted."""
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.9), layout="constrained")
    titles = [f"{k}\naverage {m.mean():.2f}" + (f", error {R['error'][k]:.0f}%" if k in R["error"] else "") for k, m in R["maps"].items()]
    map_row(fig, axes, R["maps"].values(), titles, "extra NDVI per 100 mm of extra rain", cmap="YlGn", vmin=0, vmax=0.14)
    save(fig, out, "figure_5_sensitivity")


def split(R, out):
    """Figure A1: the 2022 season-end anomaly split into maps that add up."""
    maps = [blocks(m, R["ok"]) for m in R["maps"]["M4"]]
    fig, axes = plt.subplots(1, 5, figsize=(8.6, 2.5), layout="constrained")
    titles = [f"{t}\nmean {signed(np.nanmean(m), 2)}" for t, m in zip(("Observed", "= Baseline", "+ Rain", "+ Evap. demand", "+ Residual"), maps)]
    map_row(fig, axes, maps, titles, "NDVI anomaly at season end, Box A, March–May 2022", cmap="BrBG", vmin=-0.3, vmax=0.3)
    save(fig, out, "figure_A1_split")
