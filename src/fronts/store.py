"""A local database of computed fronts (TODO: "база с посчитанными фронтами").

Layout: one JSON file per (profile, kind), sharded by kind and width:

    <root>/exact/n08/<sha256(profile)[:16]>.json
    <root>/budget/n08/<sha256(profile)[:16]>.json

One record per file keeps writes atomic (tmp + rename) and git diffs
readable; the kind/width shards make "all fronts of width 8" a single
``ls``.  ``put`` is a no-op when the record already exists; ``get``
returns the stored Front or None.  Profiles are keyed by their canonical
exact-rational form, so ``[0, 1/2]``, ``[0, 0.5]`` and
``[Fraction(0), Fraction(1, 2)]`` map to the same record.
"""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

from .build import Front, FrontPoint
from .cellmap.model import F

FORMAT_VERSION = 1


def canonical_profile(a) -> str:
    return ";".join(str(F(x)) for x in a)


def is_integer_profile(a) -> bool:
    """True when every arrival time is an integer.

    Integer profiles have extra structure (gap-free spectrum, explicit
    tail formula, O(log N) deficiency band), so the flag is stored in
    each record and exposed as a search filter.
    """
    return all(F(x).denominator == 1 for x in a)


def profile_key(a, kind: str) -> str:
    canon = canonical_profile(a)
    digest = hashlib.sha256(f"{kind}|{canon}".encode()).hexdigest()[:16]
    return digest


def _front_to_json(front: Front) -> dict:
    return {
        "format": FORMAT_VERSION,
        "kind": front.kind,
        "profile": [str(x) for x in front.profile],
        "integer_profile": is_integer_profile(front.profile),
        "thresholds": front.thresholds,
        "info": front.info,
        "complete": front.complete,
        "points": [
            {
                "D": str(p.D),
                "size": p.size,
                "certified": p.certified,
                "source": p.source,
                "status": p.status,
                "witness": list(p.witness) if p.witness is not None else None,
                "lower": p.lower,
                "upper": p.upper,
                "wall_s": p.wall_s,
            }
            for p in front.points
        ],
    }


def _front_from_json(data: dict) -> Front:
    points = [
        FrontPoint(D=Fraction(p["D"]), size=p["size"],
                   certified=p["certified"], source=p["source"],
                   status=p["status"],
                   witness=tuple(p["witness"]) if p["witness"] is not None
                   else None,
                   lower=p.get("lower"), upper=p.get("upper"),
                   wall_s=p.get("wall_s"))
        for p in data["points"]
    ]
    return Front(profile=tuple(Fraction(x) for x in data["profile"]),
                 kind=data["kind"], points=points,
                 thresholds=data.get("thresholds", {}),
                 info=data.get("info", {}))


class FrontStore:
    """Directory-backed store of computed fronts."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, a, kind: str) -> Path:
        n = len(canonical_profile(a).split(";"))
        return self.root / kind / f"n{n:02d}" / f"{profile_key(a, kind)}.json"

    def has(self, a, kind: str) -> bool:
        return self.path_for(a, kind).exists()

    def get(self, a, kind: str) -> Front | None:
        path = self.path_for(a, kind)
        if not path.exists():
            return None
        return _front_from_json(json.loads(path.read_text()))

    def put(self, front: Front, overwrite: bool = False) -> Path:
        """Store a front; existing records are kept unless overwrite."""
        path = self.path_for(front.profile, front.kind)
        if path.exists() and not overwrite:
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(_front_to_json(front), indent=1))
        tmp.replace(path)
        return path

    def get_or_build(self, a, kind: str = "exact", **build_kwargs) -> Front:
        """Return the stored front, computing and storing it if absent."""
        cached = self.get(a, kind)
        if cached is not None:
            return cached
        from .build import build_budget_front, build_exact_front

        builders = {"exact": build_exact_front, "budget": build_budget_front}
        if kind not in builders:
            raise ValueError(f"unknown front kind: {kind!r}")
        front = builders[kind](a, **build_kwargs)
        self.put(front)
        return front

    def refine(self, a, kind: str = "exact",
               timeout_s: float | None = None, **kwargs) -> tuple[Front, int]:
        """Re-attempt the unproved points of a stored front.

        Loads the record, re-queries every open point through the
        certified oracle with the given per-point time limit, and
        overwrites the record if anything changed.  Returns
        (front, n_newly_certified).  Missing record -> ValueError.
        """
        from .build import refine_front

        front = self.get(a, kind)
        if front is None:
            raise ValueError(f"no stored {kind} front for this profile")
        front, closed = refine_front(front, timeout_s=timeout_s, **kwargs)
        if closed:
            self.put(front, overwrite=True)
        return front, closed

    def list(self, kind: str | None = None, n: int | None = None,
             integer: bool | None = None,
             complete: bool | None = None) -> list[dict]:
        """Index of stored fronts, with optional filters.

        Filters: front kind, width, integer-profile flag, completeness.
        """
        out = []
        for path in sorted(self.root.rglob("*.json")):
            data = json.loads(path.read_text())
            entry = {"file": str(path.relative_to(self.root)),
                     "kind": data["kind"],
                     "n": len(data["profile"]),
                     "integer": data.get(
                         "integer_profile",
                         is_integer_profile(data["profile"])),
                     "complete": data["complete"],
                     "n_points": len(data["points"])}
            if kind is not None and entry["kind"] != kind:
                continue
            if n is not None and entry["n"] != n:
                continue
            if integer is not None and entry["integer"] != integer:
                continue
            if complete is not None and entry["complete"] != complete:
                continue
            out.append(entry)
        return out
