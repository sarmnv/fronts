"""Zonal package: equality-zone boundary and membership algorithms.

- ``equality_zone``   -- memoized spectral recursion (default method),
  with witness-chain recovery;
- ``pushdown_zone``   -- pushdown summaries, polynomial worst case for
  arbitrary profile spread (explicit opt-in);
- ``accelerations``   -- replay/evaluation helpers, Snir parameters,
  ripple, terminal and zonal queries, strict-tail tree DP.
"""
from . import accelerations  # noqa: F401
