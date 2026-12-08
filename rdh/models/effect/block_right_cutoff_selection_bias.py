"""Right-cutoff rule for durations in the as-of setting (get_duckdb_delegate_graph_full(..., limit_lookahead=True)).

In the as-of setting only events up to the window end are read, so a delegation that starts close to the end has little time to be
reclaimed and long durations are under-observed (right censoring that depends on the start position). With a margin D:
  - delegations that start after end − D are not used for duration-based measures (tail), and
  - durations above D (or not reclaimed by the window end) are treated as "> D" and not used either,
so every delegation that remains is observed for at least D blocks and "duration ≤ d" is fully known for every d ≤ D. The pairing itself is
not changed (FIFO: later events do not change earlier pairs); only the durations given to φ_P / μ_P are masked. Counts that do not use
durations (χ_in, χ_out, α, n_P, n_∅,R) keep all delegations of the window.

Typical use: φ_P with D = 100 (the flash threshold) and μ_P with D = 30,600 (upper bound of the one-day menu class):
    g = get_duckdb_delegate_graph_full(start, end, limit_lookahead=True)
    menu = effect_menu_ratio_right_cutoff(g, end, d_phi=100, d_mu=30_600)
"""
import numpy as np

from rdh.graph.resource_graph_type import ResourceGraph
from rdh.models.effect.menu_ratio import MenuRatio, menu_ratio

DUR_VALUE, DUR_ABOVE_D, DUR_TAIL = 0, 1, 2


def right_cutoff_status(graph: ResourceGraph, end: int, D: int) -> np.ndarray:
    """Per delegation of the graph: 0 = duration observed and ≤ D, 1 = known to exceed D (or not reclaimed by the window end although it
    started at or before end − D), 2 = starts after end − D (not evaluable)."""
    assert D >= 1, "D must be a positive number of blocks"
    bn = np.asarray(graph["bn"], np.int64)
    dur = np.asarray(graph["dur"], np.float64)
    assert bn.shape == dur.shape
    assert bn.size == 0 or bn.max() <= end, "end must be the last block of the window (a delegation starts after it)"
    tail = bn > end - D
    above = ~tail & (np.isnan(dur) | (dur > D))
    return np.where(tail, DUR_TAIL, np.where(above, DUR_ABOVE_D, DUR_VALUE)).astype(np.int8)


def right_cutoff_dur(graph: ResourceGraph, end: int, D: int) -> np.ndarray:
    """graph["dur"] with NaN wherever the status is not 0 (same length and order as graph["dur"])."""
    st = right_cutoff_status(graph, end, D)
    return np.where(st == DUR_VALUE, np.asarray(graph["dur"], np.float64), np.nan)


def right_cutoff_graph(graph: ResourceGraph, end: int, D: int) -> ResourceGraph:
    """Shallow copy of the graph whose "dur" is right_cutoff_dur; every other array is shared with the input (not copied)."""
    g = dict(graph)
    g["dur"] = right_cutoff_dur(graph, end, D)
    return g


def effect_menu_ratio_right_cutoff(graph: ResourceGraph, end: int, d_phi: int = 100, d_mu: int = 30_600, **kwargs) -> MenuRatio:
    """φ_P from the durations kept with margin d_phi, μ_P and m from those kept with margin d_mu (both through menu_ratio, same kwargs:
    flash_max, rho, k, min_n). Returns the MenuRatio of all providers with at least one kept duration under either margin;
    n_paired / phi come from the d_phi run, m / mu from the d_mu run (NaN or 0 where a provider has no kept duration in that run)."""
    src = np.asarray(graph["src"])
    out = {}
    for name, D in (("phi", d_phi), ("mu", d_mu)):
        dur = right_cutoff_dur(graph, end, D)
        keep = ~np.isnan(dur)
        out[name] = menu_ratio(src[keep], dur[keep], **kwargs) if keep.any() else None
    a, b = out["phi"], out["mu"]
    ids = np.union1d(a["id"] if a is not None else np.empty(0, src.dtype), b["id"] if b is not None else np.empty(0, src.dtype))
    res = {"id": ids, "n_paired": np.zeros(ids.size, np.int64), "phi": np.full(ids.size, np.nan),
           "m": np.zeros(ids.size, np.int64), "mu": np.full(ids.size, np.nan)}
    if a is not None:
        i = np.searchsorted(ids, a["id"]); res["n_paired"][i] = a["n_paired"]; res["phi"][i] = a["phi"]
    if b is not None:
        i = np.searchsorted(ids, b["id"]); res["m"][i] = b["m"]; res["mu"][i] = b["mu"]
    return res
