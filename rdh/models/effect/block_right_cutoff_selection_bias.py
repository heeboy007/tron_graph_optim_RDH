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


def menu_ratio_with_above(p, dur, status, flash_max=100, rho=0.05, k=3, min_n=50) -> MenuRatio:
    """menu_ratio (rdh/models/effect/menu_ratio.py) with the delegations of status 1 (duration known to exceed D) counted:
    in φ they are in the denominator and not flash; in μ they are non-flash delegations (in m and in the denominator) that fall in no menu bin
    ("other"). Status-2 (tail) delegations are left out. The bins, the top-k ranking (ties to the shorter bin) and the ±1 neighbours are those
    of menu_ratio, computed from the status-0 non-flash durations. With no status-1 delegation the result equals menu_ratio on the status-0 ones."""
    p = np.asarray(p); dur = np.asarray(dur, np.float64); status = np.asarray(status)
    assert p.shape == dur.shape == status.shape and flash_max >= 1
    use = status != DUR_TAIL
    p, dur, status = p[use], dur[use], status[use]
    v = status == DUR_VALUE
    assert not np.isnan(dur[v]).any() and (dur[v] >= 0).all()
    ids, pi = np.unique(p, return_inverse=True)
    P = len(ids)
    n_paired = np.bincount(pi, minlength=P)                              # status 0 + status 1
    is_flash = v & (dur < flash_max)                                     # status 1 is never flash (D ≥ flash_max)
    phi = np.bincount(pi, weights=is_flash, minlength=P) / n_paired
    nf = ~is_flash                                                       # non-flash: status-0 non-flash and every status 1
    m = np.bincount(pi, weights=nf, minlength=P).astype(np.int64)
    nfv = v & ~is_flash                                                  # binned durations (status 0 only)
    covered = np.zeros(P)
    if nfv.any():
        b = np.floor(np.log(dur[nfv].astype(np.int64)) / np.log1p(rho)).astype(np.int64)
        b = b - b.min() + 1
        B = int(b.max()) + 2
        key = pi[nfv].astype(np.int64) * B + b
        uk, c = np.unique(key, return_counts=True)
        prov, bins = uk // B, uk % B
        order = np.lexsort((bins, -c, prov))
        prov_sorted = prov[order]
        first = np.searchsorted(prov_sorted, np.arange(P))
        rank = np.arange(len(order)) - first[prov_sorted]
        top_keys = uk[order][rank < k]
        menu_keys = np.unique(np.concatenate([top_keys - 1, top_keys, top_keys + 1]))
        in_menu = np.isin(uk, menu_keys, assume_unique=True)
        covered = np.bincount(prov, weights=c * in_menu, minlength=P)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = covered / m
    mu[m < min_n] = np.nan
    return {"id": ids, "n_paired": n_paired, "phi": phi, "m": m, "mu": mu}


def effect_menu_ratio_right_cutoff(graph: ResourceGraph, end: int, d_phi: int = 100, d_mu: int = 30_600, count_above_d: bool = True,
                                   **kwargs) -> MenuRatio:
    """φ_P with margin d_phi, μ_P and m with margin d_mu (kwargs: flash_max, rho, k, min_n as in menu_ratio).
    count_above_d=True (default): delegations whose duration is known to exceed D (status 1) stay in the denominators — non-flash in φ,
    "other" (no menu bin) in μ and m (menu_ratio_with_above). count_above_d=False: the first version, which dropped them (status 1 → NaN,
    menu_ratio on status 0 only); it removes long delegations and is kept only for comparison.
    Returns the MenuRatio of all providers with at least one usable delegation under either margin; n_paired / phi come from the d_phi run,
    m / mu from the d_mu run (NaN or 0 where a provider has nothing usable in that run)."""
    src = np.asarray(graph["src"])
    out = {}
    for name, D in (("phi", d_phi), ("mu", d_mu)):
        if count_above_d:
            st = right_cutoff_status(graph, end, D)
            out[name] = menu_ratio_with_above(src, np.asarray(graph["dur"], np.float64), st, **kwargs) if (st != DUR_TAIL).any() else None
        else:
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


# ---------------- lagged μ_P (as-of default for μ_P and m) ----------------
LAG_FAR, LAG_NEAR = 403_200, 203_200          # μ_P / m from non-flash delegations that start in [start − LAG_FAR, start − LAG_NEAR)


def lagged_graph(start: int, end: int, con=None, db_path=None, lag_far: int = LAG_FAR, lag_near: int = LAG_NEAR):
    """Paired ENERGY delegation graph of the delegations that start in [start − lag_far, start − lag_near), with every event up to the
    window end `end` (no event after it) and the usual 14-day warm-up before the interval. With lag_far − lag_near = 200,000 and
    lag_near = 203,200, the interval end + 403,200 = start + 199,999 = end for a standard window, so this is the ordinary 14-day-horizon
    pairing of a shifted 200,000-block interval whose horizon ends exactly at the window end. With the defaults this is checked numerically in tron_RDH reports/ieee_asof/step0b_lag.py.
    Every delegation of the interval is observed for at least lag_near + (end − start) blocks; a delegation not reclaimed by `end` stays
    unpaired (dur = NaN), as the unpaired delegations of the manuscript definition."""
    from rdh.graph.transform import paired_delegate_graph
    from rdh.pipeline.effect.pair_delegate_undelegate import pair_fifo_arrays
    from rdh_data_adapter.load.connection import get_duckdb_connection
    from rdh_data_adapter.load.resource_graph import PAIRING_MEMORY_LIMIT, _filtered_delegation
    from rdh_data_adapter.util.environment import get_db_path
    lo, hi = start - lag_far, start - lag_near - 1                       # delegation start range (inclusive)
    assert lo <= hi < start <= end
    h = (14 * 24 * 60 * 60) // 3
    own = con is None
    if own:
        con = get_duckdb_connection(db_path or get_db_path(), memory_limit=PAIRING_MEMORY_LIMIT)
    try:
        ev = _filtered_delegation(con, warmup_start=lo - h, warmup_end=end, group_start=lo, group_end=hi, cutoff=hi)
    finally:
        if own:
            con.close()
    d_idx, u_bn, concurrent = pair_fifo_arrays(**ev, start_bn=lo, end_bn=hi)
    bn = ev["bn"][d_idx]
    import pandas as pd
    paired = pd.DataFrame({"src": ev["src"][d_idx], "dst": ev["dst"][d_idx], "amt": ev["amt"][d_idx], "bn": bn,
                           "dur": np.where(u_bn < 0, np.nan, u_bn - bn), "concurrent": concurrent})
    g = paired_delegate_graph(paired)
    g["lag_interval"] = (int(lo), int(hi)); g["observed_until"] = int(end)
    return g


def lagged_graph_from_events(src, dst, amt, bn, is_d, start: int, end: int, lag_far: int = LAG_FAR, lag_near: int = LAG_NEAR):
    """lagged_graph from in-memory events instead of the database: the events must be sorted as for pair_fifo_arrays
    ((src, dst, amt, bn, time, tx_id)) and cover [start − lag_far − 403,200, end]. Events outside that range are dropped, so the pairing
    equals lagged_graph (FIFO: groups without a delegation in the interval and delegations after it do not change its pairs)."""
    from rdh.graph.transform import paired_delegate_graph
    from rdh.pipeline.effect.pair_delegate_undelegate import pair_fifo_arrays
    import pandas as pd
    lo, hi = start - lag_far, start - lag_near - 1
    assert lo <= hi < start <= end
    h = (14 * 24 * 60 * 60) // 3
    bn = np.asarray(bn, np.int64)
    keep = (bn >= lo - h) & (bn <= end)
    ev = {"src": np.asarray(src)[keep], "dst": np.asarray(dst)[keep], "amt": np.asarray(amt)[keep], "bn": bn[keep], "is_d": np.asarray(is_d)[keep]}
    d_idx, u_bn, concurrent = pair_fifo_arrays(**ev, start_bn=lo, end_bn=hi)
    b = ev["bn"][d_idx]
    paired = pd.DataFrame({"src": ev["src"][d_idx], "dst": ev["dst"][d_idx], "amt": ev["amt"][d_idx], "bn": b,
                           "dur": np.where(u_bn < 0, np.nan, u_bn - b), "concurrent": concurrent})
    g = paired_delegate_graph(paired)
    g["lag_interval"] = (int(lo), int(hi)); g["observed_until"] = int(end)
    return g


def lagged_menu_ratio(lag_graph: ResourceGraph, **kwargs) -> MenuRatio:
    """μ_P, m (and φ, n_paired of the same delegations) by the manuscript definition (menu_ratio on the paired delegations; unpaired left
    out) on a lagged_graph. ids are original address ids (decompressed), not compressed ids."""
    from rdh.models.effect.menu_ratio import effect_menu_ratio
    r = effect_menu_ratio(lag_graph, **kwargs)
    r = dict(r)
    r["id"] = np.asarray(lag_graph["decompress_map"], np.int64)[r["id"]]
    order = np.argsort(r["id"], kind="stable")
    return {k: np.asarray(v)[order] for k, v in r.items()}


def effect_menu_ratio_asof(graph: ResourceGraph, start: int, end: int, con=None, db_path=None, d_phi: int = 100, lagged_mu: bool = True,
                           d_mu: int = 30_600, lag_graph: ResourceGraph | None = None, **kwargs) -> MenuRatio:
    """As-of φ_P / μ_P / m for the window graph (compressed ids of `graph`).
    φ_P, n_paired: right cutoff with d_phi on the window delegations (effect_menu_ratio_right_cutoff, status 1 counted).
    μ_P, m: lagged_mu=True (default) → lagged_menu_ratio(lagged_graph(start, end)); lagged_mu=False → right cutoff with d_mu on the window
    delegations (the earlier version). lag_graph: a lagged_graph / lagged_graph_from_events of the same window, used instead of reading
    the database (con / db_path, default RDH_DUCKDB_DIR)."""
    rc = effect_menu_ratio_right_cutoff(graph, end, d_phi=d_phi, d_mu=d_mu, **kwargs)
    if not lagged_mu:
        return rc
    if lag_graph is None:
        lag_graph = lagged_graph(start, end, con=con, db_path=db_path)
    lag = lagged_menu_ratio(lag_graph, **kwargs)
    dec = np.asarray(graph["decompress_map"], np.int64)
    addr = dec[rc["id"]]
    j = np.searchsorted(lag["id"], addr)
    hit = ((j < lag["id"].size) & (lag["id"][np.minimum(j, lag["id"].size - 1)] == addr)) if lag["id"].size else np.zeros(addr.size, bool)
    m = np.zeros(rc["id"].size, np.int64); mu = np.full(rc["id"].size, np.nan)
    m[hit] = lag["m"][j[hit]]; mu[hit] = lag["mu"][j[hit]]
    return {"id": rc["id"], "n_paired": rc["n_paired"], "phi": rc["phi"], "m": m, "mu": mu}
