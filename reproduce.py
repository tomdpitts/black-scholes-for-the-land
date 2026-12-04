"""Reproduce every result in the paper: python reproduce.py  (about 3 minutes on a laptop, no GPU or downloads).

Writes the figures and results/comparison.md, which sets each number beside the one printed in the paper.
"""
import os
import time

import numpy as np

import analysis
import figures
from data import ROOT

OUT = f"{ROOT}/results"
rows = []


def check(where, what, paper, value, decimals):
    """Record a number; it agrees if it is within one unit of the paper's last printed digit."""
    if paper is not None and np.isfinite(value):
        rows.append((where, what, f"{paper:.{decimals}f}", f"{value:.{decimals + 1}f}", abs(value - paper) < 10.0 ** -decimals))


def checks(where, what, paper, values, decimals):
    for w, p, v in zip(what, paper, values):
        check(where, w, p, v, decimals)


def run(name, f):
    t = time.time()
    print(f"{name} ...", end=" ", flush=True)
    res = f()
    print(f"{time.time() - t:.0f} s", flush=True)
    return res


def main():
    os.makedirs(OUT, exist_ok=True)

    R = run("2022 drought (Table 1, Figures 2 and A1)", analysis.drought)
    figures.drought(R, OUT)
    figures.split(R, OUT)
    for m, paper in {"z-score": (None, None, None, -.168), "RESTREND": (None, -.075, None, -.092), "Chronos-2": (.003, -.014, -.088, -.069),
                     "M4": (-.007, -.064, -.041, -.055)}.items():
        checks("Table 1", [f"{m}: {k}" for k in ("baseline", "rain", "ED", "residual")], paper, [v.mean() for v in R["maps"][m][1:]], 3)
    for m, p in (("Chronos-2", -.102), ("M4", -.105)):
        check("Table 1", f"{m}: weather", p, R["maps"][m][2].mean() + R["maps"][m][3].mean(), 3)
    checks("Text", ["M4 weather, least of five fits", "M4 weather, most of five fits"], (-.091, -.114), (max(R["weather_by_fit"]), min(R["weather_by_fit"])), 3)

    R = run("Weather left in the residual (Table A2)", analysis.season_residuals)
    for m, p in {"z-score": (.040, .027, .062), "RESTREND": (-.008, -.021, .016), "M4": (.004, -.005, .022)}.items():
        checks("Table A2", [f"{m}: {k}" for k in ("slope", "interval low", "interval high")], p, R[m, "balance"], 3)
    for m, p in {"z-score": (.129, -.054), "RESTREND": (-.133, .049), "M4": (-.018, -.004)}.items():
        checks("Table A2", [f"{m}: wettest season", f"{m}: driest season"], p, [R["seasons"][s][m] for s in ("OND2019", "OND2021")], 3)
    check("Text", "rain-ED correlation across seasons", -.98, R["rain_ed_correlation"], 2)
    check("Text", "highest season-end mean in training", .175, R["wettest_training_season"], 3)
    checks("Text", ["rain-ED correlation, 16-day windows"], (-.5,), analysis.driver_spread(), 1)

    R = run("Implied residual surface (Figure 4)", analysis.surface)
    figures.surface(R, OUT)
    checks("Figure 4", [f"{m}: spread" for m in R], (.074, .058, .025), [np.nanstd(z) for z in R.values()], 3)

    R = run("Sensitivities (Figure 5, Tables A4 and A5)", analysis.sensitivities)
    figures.sensitivity(R, OUT)
    checks("Figure 5", [f"{k}: error, %" for k in R["error"]], (22, 80, 37, 19), R["error"].values(), 0)
    check("Text", "M4 mean Delta, Box A", .072, R["A", "mean"], 3)
    for m, p in (("Chronos-2", -.047), ("M4", .061)):
        check("Text", f"{m}: top minus bottom Delta third, 4,000 pixels", p, R[m, "G1, 4,000 px"]["gap"], 3)
    thirds = ("least", "medium", "most")
    for b, resp, mod in (("A", (.032, .073, .091), (.046, .077, .094)), ("B", (.092, .076, .111), (.062, .083, .098))):
        checks("Table A4", [f"Box {b}: response, {t} third" for t in thirds], resp, R[b, "G1"]["response"], 3)
        checks("Table A4", [f"Box {b}: model Delta, {t} third" for t in thirds], mod, R[b, "G1"]["model"], 3)
    for (b, g), p in {("A", "G1"): (.060, .027, .085), ("B", "G1"): (.018, -.046, .083), ("A", "G1 given ED"): (.046, .015, .065),
                      ("B", "G1 given ED"): (-.027, -.107, .028), ("A", "G2"): (.078, .054, .105), ("B", "G2"): (.021, -.037, .082)}.items():
        checks("Table A5", [f"Box {b}, {g}: {k}" for k in ("gap", "interval low", "interval high")], p, (R[b, g]["gap"], *R[b, g]["ci"]), 3)

    R = run("The Greeks' approximation (Table A3)", analysis.taylor)
    for order, paper in ((2, {"MAM2019": 1, "OND2020": 0, "MAM2022": 5, "OND2022": 8}), (3, {"OND2019": 0, "MAM2020": 3, "OND2023": 4, "MAM2024": 2})):
        for s, p in paper.items():
            check("Table A3", f"{s}: error, %", p, 100 * abs(1 - R[s][order] / R[s][1]), 0)

    R = run("Forecast skill (Table A1, Figure 3; the longest step)", analysis.skill)
    figures.skill(R, OUT)
    for m, p in {"RESTREND": (None, 17.0, None, 19.0), "GBT": (8.3, 24.6, 4.7, 20.9), "Chronos-2": (5.8, 27.1, 7.1, 28.4), "M1": (1.3, 10.7, 4.0, 9.9),
                 "M2_norain": (1.6, -.5, 1.2, -4.8), "M2": (9.4, 24.9, 8.8, 19.7), "M3": (10.3, 26.4, 9.6, 22.4), "M4": (11.1, 27.3, 13.1, 27.4),
                 "M4 (4,000 px)": (10.9, 26.8, 13.0, 27.4)}.items():
        checks("Table A1", [f"{m}: Box {b}, {h}" for b in "AB" for h in ("16 days", "3 months")], p, R[m], 1)

    rows.sort(key=lambda r: ("Table 1", "Figure 4", "Figure 5", "Table A1", "Table A2", "Table A3", "Table A4", "Table A5", "Text").index(r[0]))
    n = sum(r[-1] for r in rows)
    with open(f"{OUT}/comparison.md", "w") as f:
        f.write(f"{n} of {len(rows)} numbers agree with the paper, to within one unit of the last printed digit.\n\n"
                "| Where | Quantity | Paper | Reproduced | Agrees |\n|---|---|---|---|---|\n")
        f.writelines(f"| {a} | {b} | {p} | {v} | {'yes' if ok else '**no**'} |\n" for a, b, p, v, ok in rows)
    print(f"\n{n} of {len(rows)} numbers agree with the paper. Figures and the full comparison are in results/")


if __name__ == "__main__":
    main()
