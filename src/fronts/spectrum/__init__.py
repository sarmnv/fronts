"""Exact delay spectrum: critical-tree DP, witnesses, complexity O(N^5)."""
from .critical_dp import Spectrum, g_table, recover_min_tree

__all__ = ["Spectrum", "g_table", "recover_min_tree"]
