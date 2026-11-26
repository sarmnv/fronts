"""Front plotting with optional save to file (TODO: "функция отображения").

Plots Front objects or stored database records directly (no recomputation):

    fronts.plot_front(front, path="front.png")
    fronts.plot_record("db/exact/n08/<hash>.json", "figures/front.png")
    python -m fronts.plot db/exact/n08/*.json -o figures/

matplotlib is an optional dependency (``pip install fronts[plot]``).
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

_SOURCE_COLORS = {
    "equality_lattice": "tab:green",
    "tail_dp": "tab:gray",
    "lp_certified": "tab:blue",
    "fallback": "tab:orange",
    "open": "tab:red",
}
_SOURCE_LABELS = {
    "equality_lattice": "equality lattice",
    "tail_dp": "strict tail (tree DP)",
    "lp_certified": "LP-certified",
    "fallback": "complete fallback",
    "open": "open",
}


def _floats(xs):
    return [float(x) for x in xs]


# soft background fills for the three spectral zones
_ZONE_SPAN_COLORS = {
    "deficiency": "#f3dada",   # [d_min, d_eq)
    "equality": "#ddefdd",     # [d_eq, d_ripple]
    "tail": "#ebe4f0",         # (d_ripple, d_max]
}


def _plot_zone_spans(ax, thresholds):
    try:
        d_min = Fraction(thresholds["d_min"])
        d_eq = Fraction(thresholds["d_eq"])
        d_ripple = Fraction(thresholds["d_ripple"])
        d_max = Fraction(thresholds["d_max"])
    except (KeyError, ValueError):
        return
    spans = [("deficiency", d_min, d_eq), ("equality", d_eq, d_ripple),
             ("tail", d_ripple, d_max)]
    for name, lo, hi in spans:
        if hi > lo:
            ax.axvspan(float(lo), float(hi), color=_ZONE_SPAN_COLORS[name],
                       zorder=0)


def _plot_simple(ax, points):
    """Two states only: proved points and unresolved bands.

    An unresolved point is drawn as a vertical band from its certified
    lower bound up to the best achievable (witnessed) size; without a
    witness only the lower bound tick is shown.
    """
    proved = [p for p in points if p.certified]
    open_ = [p for p in points if not p.certified]
    if proved:
        ax.plot(_floats([p.D for p in proved]), [p.size for p in proved],
                "o", color="tab:blue", markersize=9, zorder=3,
                label="proved")
    band_label = upper_label = lower_label = None
    for p in open_:
        x = float(p.D)
        if p.upper is not None:
            ax.plot([x, x], [p.lower, p.upper], color="tab:red", alpha=0.25,
                    linewidth=11, solid_capstyle="round", zorder=1,
                    label=band_label or "unresolved: [lower, achievable]")
            band_label = "_"
            ax.plot(x, p.upper, "o", mfc="none", mec="tab:red",
                    markersize=10, markeredgewidth=2, zorder=3,
                    label=upper_label or "achievable (witness, not optimal)")
            upper_label = "_"
        if p.lower is not None:
            ax.plot(x, p.lower, marker="_", color="tab:red", markersize=16,
                    markeredgewidth=3, zorder=3,
                    label=lower_label or "lower bound (LP certificate)")
            lower_label = "_"
        if p.upper is None and p.lower is None:
            ax.plot(x, 0, "x", color="tab:red", zorder=3)


def _plot_by_source(ax, points):
    """Debug view: color every point by its certification source."""
    by_source: dict[str, list] = {}
    for p in points:
        by_source.setdefault(p.source, []).append(p)
    for source, group in by_source.items():
        xs = _floats([p.D for p in group])
        if source == "open":
            ys = [p.lower if p.lower is not None else 0 for p in group]
            ax.plot(xs, ys, "x", color=_SOURCE_COLORS[source],
                    label=_SOURCE_LABELS[source])
            for p, y in zip(group, ys):
                if p.upper is not None:
                    ax.plot([float(p.D)] * 2, [y, p.upper],
                            color=_SOURCE_COLORS[source], linestyle="--",
                            alpha=0.6)
        else:
            ys = [p.size for p in group]
            ax.plot(xs, ys, "o", color=_SOURCE_COLORS.get(source, "tab:blue"),
                    label=_SOURCE_LABELS.get(source, source))


def plot_front(front, path=None, ax=None, title=None,
               show_thresholds: bool = True, show_pareto: bool = True,
               show_sources: bool = False, show_zones: bool = True,
               show_snir: bool = True):
    """Plot a Front (exact or budget).  Saves to ``path`` when given.

    By default only two states are shown: proved points, and unresolved
    points as a vertical band [LP lower bound, best witnessed size].
    The three spectral zones (deficiency / equality / strict tail) are
    shaded in the background, and the generalized Snir bound
    s = f(a) - D is drawn over the deficiency band and the equality
    zone (the equality lattice lies exactly on it).  show_sources=True
    colors points by certification source instead (debug view).
    Returns the matplotlib Axes.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "plot_front needs matplotlib: pip install 'fronts[plot]'"
        ) from exc

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6.5), dpi=150)

    points = sorted(front.points, key=lambda p: p.D)
    if show_zones:
        _plot_zone_spans(ax, front.thresholds)
    if show_snir:
        try:
            f = Fraction(front.thresholds["f"])
            lo = Fraction(front.thresholds["d_min"])
            hi = Fraction(front.thresholds["d_ripple"])
        except (KeyError, ValueError):
            pass
        else:
            if hi > lo:
                ax.plot([float(lo), float(hi)],
                        [float(f - lo), float(f - hi)],
                        linestyle="--", color="dimgray", linewidth=1.4,
                        alpha=0.85, zorder=2, label="Snir bound  f(a) − D")
    if show_sources:
        _plot_by_source(ax, points)
    else:
        _plot_simple(ax, points)

    if show_pareto and front.kind == "exact":
        proved = [p for p in front.pareto() if p.certified]
        if proved:
            ax.step(_floats([p.D for p in proved]), [p.size for p in proved],
                    where="post", color="black", linewidth=1.4, alpha=0.6,
                    label="budget (prefix minima)")

    if front.kind == "budget" and points:
        # the budget function is a step function: constant between
        # consecutive evaluated delays, and its last value holds for
        # every D >= that delay (in particular on the whole tail);
        # segments crossing unresolved points are left undrawn
        try:
            x_right = float(Fraction(front.thresholds["d_max"]))
        except (KeyError, ValueError):
            x_right = float(points[-1].D)
        x_right = max(x_right, float(points[-1].D))
        seg_x, seg_y = [], []
        prev = None
        for p in points:
            if prev is not None and prev.certified:
                seg_x += [float(prev.D), float(p.D)]
                seg_y += [prev.size, prev.size]
            prev = p
        if prev is not None and prev.certified:
            seg_x += [float(prev.D), x_right]
            seg_y += [prev.size, prev.size]
        if seg_x:
            ax.plot(seg_x, seg_y, color="black", linewidth=1.4, alpha=0.6,
                    label="budget step function")

    if show_thresholds:
        # merge thresholds that coincide into one line and one label
        groups: dict[Fraction, list[str]] = {}
        for name in ("d_min", "d_eq", "d_ripple", "d_max"):
            value = front.thresholds.get(name)
            if value is not None:
                groups.setdefault(Fraction(value), []).append(name)
        # stagger labels that would overlap horizontally
        xs = sorted(groups)
        span = (float(xs[-1]) - float(xs[0])) if xs else 1.0
        if not span:
            span = 1.0
        level = {}
        prev_x, prev_lvl = None, -1
        for value in xs:
            x = float(value)
            lvl = 0
            if prev_x is not None and (x - prev_x) / span < 0.07:
                lvl = prev_lvl + 1
            level[value] = lvl
            prev_x, prev_lvl = x, lvl
        for value, names in groups.items():
            x = float(value)
            ax.axvline(x, color="gray", linestyle=":", linewidth=1.4)
            # labels inside the axes (below the top edge), staggered
            # downward when neighbours would overlap horizontally
            ax.text(x, 0.99 - 0.05 * level[value], " = ".join(names),
                    rotation=90, va="top", ha="right", fontsize=10,
                    color="dimgray",
                    transform=ax.get_xaxis_transform())

    ax.set_xlabel("delay D", fontsize=14)
    ax.set_ylabel("size" if front.kind == "exact" else "budget size",
                  fontsize=14)
    ax.tick_params(labelsize=12)
    ax.set_title(title or f"{front.kind} front, N={len(front.profile)}"
                 + ("" if front.complete else " (INCOMPLETE)"),
                 fontsize=15, pad=26)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    if path is not None:
        ax.figure.savefig(path, bbox_inches="tight")
    return ax


def load_record(record_path):
    """Load a stored front record (db JSON file) as a Front object."""
    from .store import _front_from_json

    data = json.loads(Path(record_path).read_text())
    return _front_from_json(data)


def _profile_label(profile) -> str:
    """Compact profile string for figure titles: exact fractions when
    short, 4-decimal floats otherwise, truncated to a sane length."""
    exact = ",".join(str(x) for x in profile)
    if len(exact) <= 60:
        return exact
    floats = ",".join(f"{float(x):.4g}" for x in profile)
    if len(floats) <= 80:
        return floats
    return ",".join(f"{float(x):.4g}" for x in profile[:6]) + ",…"


def plot_record(record_path, out_path=None, **kwargs):
    """Plot a stored db record without recomputing anything."""
    front = load_record(record_path)
    title = kwargs.pop("title",
                       f"{front.kind} front  a=({_profile_label(front.profile)})"
                       + ("" if front.complete else "  (INCOMPLETE)"))
    return plot_front(front, path=out_path, title=title, **kwargs)


def main(argv=None):
    """CLI: render db record files to PNG images.

    python -m fronts.plot db/exact/n08/*.json -o figures/
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m fronts.plot",
        description="Render stored front records (db JSON) to images.")
    parser.add_argument("records", nargs="+",
                        help="record files, e.g. db/exact/n08/*.json")
    parser.add_argument("-o", "--outdir", default="figures",
                        help="output directory (default: figures/)")
    args = parser.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for record in args.records:
        record = Path(record)
        out = outdir / (record.parent.parent.name + "_" +
                        record.parent.name + "_" + record.stem + ".png")
        plot_record(record, out)
        print(out)


if __name__ == "__main__":
    main()
