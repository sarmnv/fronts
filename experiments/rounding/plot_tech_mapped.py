"""Fronts in TECHNOLOGY-MAPPED coordinates (area x delay).

Reads tech_map_results.json (mockturtle emap area + OpenSTA delay for
every optimal network of the rounding study, verified by iverilog;
netlists failing verification -- the known emap multioutput bug -- are
excluded).  Per profile, under its own PDK: the original profile's
mapped front vs the mapped points of each rounding variant, with the
per-variant Pareto step over (sta_delay, emap_area).

    MPLBACKEND=Agg .venv/bin/python experiments/rounding/plot_tech_mapped.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
OUT = HERE / "out_map"
PROFILES = ["wallace_nangate45", "wallace_asap7",
            "dadda_nangate45", "dadda_asap7"]
NICE = {"wallace_nangate45": "Wallace, Nangate45 (4x4 mult)",
        "wallace_asap7": "Wallace, ASAP7 (4x4 mult)",
        "dadda_nangate45": "Dadda, Nangate45 (4x4 mult)",
        "dadda_asap7": "Dadda, ASAP7 (4x4 mult)"}
STYLES = {"original": dict(color="black", label="exact $a$"),
          "ceil": dict(color="tab:red", label=r"$\lceil a\rceil$"),
          "floor": dict(color="tab:blue", label=r"$\lfloor a\rfloor$"),
          "nearest": dict(color="tab:green", label="round($a$)")}
AREA_UNIT = {"nangate45": r"area, $\mu m^2$", "asap7": r"area, $\mu m^2$"}


def pareto(points):
    pts = sorted(set(points))
    out, best = [], float("inf")
    for x, y in pts:                     # x = delay asc, keep min area
        if y < best:
            out.append((x, y))
            best = y
    return out


def main() -> None:
    res = json.load((OUT / "tech_map_results.json").open())
    valid = [r for r in res if r.get("iverilog_ok") and r.get("sta_delay")]
    print(f"{len(valid)}/{len(res)} mapped networks valid")
    for name in PROFILES:
        pdk = name.split("_", 1)[1]
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        # rounding-variant markers first (open rings); the original
        # profile's points go on top as filled dots -- shared mapped
        # coordinates read as a black dot inside a colored ring, points
        # no variant reaches stay bare
        # nested ring sizes: identical mapped coordinates stay visible
        # as concentric rings (ceil outer ... nearest inner)
        for tag, ms in (("ceil", 170), ("floor", 125), ("nearest", 85)):
            st = STYLES[tag]
            pts = [(r["sta_delay"], r["emap_area"]) for r in valid
                   if r["profile"] == name and r["variant"] == tag]
            if not pts:
                continue
            ax.scatter([x for x, _ in pts], [y for _, y in pts],
                       facecolors="none", edgecolors=st["color"],
                       s=ms, linewidths=1.6, zorder=3,
                       label=st["label"] + " mapped")
        pts = [(r["sta_delay"], r["emap_area"]) for r in valid
               if r["profile"] == name and r["variant"] == "original"]
        ax.scatter([x for x, _ in pts], [y for _, y in pts],
                   marker="o", s=30, c="black", zorder=4,
                   label="exact $a$ mapped")
        for tag in ("ceil", "floor", "nearest"):
            st = STYLES[tag]
            pts = [(r["sta_delay"], r["emap_area"]) for r in valid
                   if r["profile"] == name and r["variant"] == tag]
            if not pts:
                continue
            par = pareto(pts)
            xs, ys = [], []
            for i, (x, y) in enumerate(par):
                xs += [x, par[i + 1][0] if i + 1 < len(par) else x * 1.03]
                ys += [y, y]
            ax.plot(xs, ys, color=st["color"], linewidth=1.4,
                    linestyle=(0, (5, 3)), zorder=2)
        ax.set_xlabel("delay, ns (OpenSTA)")
        ax.set_ylabel(AREA_UNIT.get(pdk, "area"))
        ax.set_title(NICE[name], fontsize=11)
        ax.legend(frameon=False, loc="upper right")
        ax.grid(alpha=0.25, linewidth=0.5)
        fig.tight_layout()
        fig.savefig(OUT / f"mappedtech_{name}.png", dpi=200)
        plt.close(fig)
        print("wrote", OUT / f"mappedtech_{name}.png")


if __name__ == "__main__":
    main()
