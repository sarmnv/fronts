"""Mapped coverage via Pareto-dominance with tolerance (review fix).

A mapped point o of the original profile is "covered" by rounding
variant R if R has a mapped point p that is within relative tolerance
eps of o on BOTH axes or better (p.dom <= o.dom*(1+eps) and
p.area <= o.area*(1+eps)).  eps=0 recovers exact-coordinate coverage.
Reported per (profile, variant) for eps in {0, 0.5%, 1%, 2%}.

    .venv/bin/python experiments/rounding8/coverage_dominance.py
"""
import json
from pathlib import Path

RES = Path(__file__).parent / "out_map" / "tech_map_results.json"
EPSILONS = (0.0, 0.005, 0.01, 0.02)


def main():
    res = json.loads(RES.read_text())
    valid = [r for r in res if r.get("iverilog_ok") and r.get("sta_delay")]
    names = sorted({r["name"].split("__")[0] for r in valid})
    table = {}
    for name in names:
        orig = {(r["sta_delay"], r["emap_area"]) for r in valid
                if r["name"] == f"{name}__original"}
        for tag in ("ceil", "floor", "nearest"):
            pts = [(r["sta_delay"], r["emap_area"]) for r in valid
                   if r["name"] == f"{name}__{tag}"]
            for eps in EPSILONS:
                cov = sum(1 for o in orig
                          if any(p[0] <= o[0] * (1 + eps)
                                 and p[1] <= o[1] * (1 + eps)
                                 for p in pts))
                table[(name, tag, eps)] = (cov, len(orig), len(pts))
    hdr = f'{"profile":20s} {"variant":8s}' + "".join(
        f"  eps={e:<6.3g}" for e in EPSILONS)
    print("covered original points / n_original (n_variant):")
    print(hdr)
    for name in names:
        for tag in ("ceil", "floor", "nearest"):
            cells = []
            for eps in EPSILONS:
                c, no, nv = table[(name, tag, eps)]
                cells.append(f"  {c:>3d}/{no:<3d}({nv:2d})")
            print(f"{name:20s} {tag:8s}" + "".join(cells))
    out = []
    for (n, t, e), (c, no, nv) in table.items():
        out.append({"profile": n, "variant": t, "eps": e, "covered": c,
                    "n_original": no, "n_variant": nv})
    (Path(__file__).parent / "out_map" / "coverage_dominance.json"
     ).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
