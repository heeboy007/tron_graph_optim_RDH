"""
effect size 문턱으로 RDH 컴포넌트 맵을 만드는 공개 API.

- component_map_from_graph: 이미 로드된 ResourceGraph(pairing 결과)에서 계산한다.
- component_map_from_events: 정렬된 원시 delegate/undelegate 이벤트에서 pairing(pair_fifo)부터 계산한다.
"""
import numpy as np
import pandas as pd

from .graph.component_map_type import ComponentMap, RDHParams
from .graph.resource_graph_type import ResourceGraph
from .graph.transform import paired_delegate_graph
from .models.effect.concentration import effect_concentration
from .models.effect.coverage import effect_coverage
from .models.effect.block_right_cutoff_selection_bias import effect_menu_ratio_asof, lagged_graph_from_events
from .models.effect.merge import merge_mask, components
from .pipeline.effect.pair_delegate_undelegate import pair_fifo

def component_map_from_graph(graph: ResourceGraph, start: int, end: int, params: RDHParams | None = None, con=None, db_path=None,
                             lag_graph: ResourceGraph | None = None) -> ComponentMap:
    """graph: get_duckdb_delegate_graph_full / paired_delegate_graph의 반환 형식.
    (창 [start, end] 안의 delegate, 압축된 src/dst, bn, dur(open은 NaN), uk_* 필드, decompress_map)
    φ_P, μ_P는 as-of 정의(effect_menu_ratio_asof: φ는 창 끝 오른쪽 절단 D = flash_max, μ_P와 m은 지연 구간
    [start − 403,200, start − 203,200)의 위임). 지연 구간은 lag_graph가 없으면 DB(con / db_path, 기본 RDH_DUCKDB_DIR)에서 읽는다."""
    params = params or RDHParams()
    n = graph["g_node_count"]

    conc = effect_concentration(graph)
    cov = effect_coverage(graph, start, end, bucket=params.bucket)
    menu = effect_menu_ratio_asof(graph, start, end, con=con, db_path=db_path, lag_graph=lag_graph, d_phi=params.flash_max,
                                  flash_max=params.flash_max, rho=params.rho, k=params.k, min_n=params.min_n)
    mu_node = np.full(n, np.nan)
    mu_node[menu["id"]] = menu["mu"]
    mu_pair = mu_node[graph["uk_src"]]

    mask = merge_mask(conc["s_in"], conc["s_out"], cov["active"], mu_pair, params.A, params.mu0, params.tau)
    addr, rep = components(graph["uk_src"], graph["uk_dst"], mask, graph["decompress_map"])

    reps, comp_id, comp_size = np.unique(rep, return_inverse=True, return_counts=True)
    decompress = np.asarray(graph["decompress_map"], dtype=np.int64)
    m_src, m_dst = graph["uk_src"][mask], graph["uk_dst"][mask]
    merged_pairs = pd.DataFrame({
        "src": decompress[m_src], "dst": decompress[m_dst],
        "s_in": conc["s_in"][mask], "s_out": conc["s_out"][mask],
        "active": np.asarray(cov["active"])[mask].astype(np.int64), "mu_P": mu_pair[mask],
    }).sort_values(["src", "dst"], ignore_index=True)

    summary = {
        "merged_pairs": int(mask.sum()),
        "merged_nodes": int(addr.size),
        "components": int(reps.size),
        "max_comp": int(comp_size.max()) if comp_size.size else 0,
        "max_out_deg": int(np.bincount(m_src).max()) if m_src.size else 0,
        "max_in_deg": int(np.bincount(m_dst).max()) if m_dst.size else 0,
    }
    return ComponentMap(
        addr=addr.astype(np.int64), rep=rep.astype(np.int64),
        comp_id=comp_id.astype(np.int64), comp_size=comp_size[comp_id].astype(np.int64),
        merged_pairs=merged_pairs, params=params, start=int(start), end=int(end), summary=summary,
    )

def component_map_from_events(src, dst, amt, bn, is_d, start: int, end: int, params: RDHParams | None = None) -> ComponentMap:
    """원시 ENERGY delegate(is_d = 1) / undelegate(is_d = -1) 이벤트에서 계산한다. src/dst는 원래 주소 id.

    - 입력은 (src, dst, amt, bn, time, tx_id) 순으로 정렬되어 있어야 한다. 이 함수는 (src, dst, amt, bn) 순서만 확인할 수 있고,
      같은 블록 안의 순서(time, tx_id)는 호출하는 쪽이 맞춰야 한다.
    - as-of: 이벤트는 [start − 806,400, end] 구간을 넣는다. 창의 짝짓기는 [start − 403,200, end](기본 로더의 limit_lookahead=True와 같은
      warm-up, 창 끝 이후 없음)만 쓰고, μ_P의 지연 구간 [start − 403,200, start − 203,200)은 그 앞 14일 warm-up부터 짝짓는다
      (lagged_graph_from_events). end 이후의 이벤트는 쓰지 않는다. [start, end] 안의 delegate만 컴포넌트 계산에 쓰인다.
    """
    df = pd.DataFrame({
        "src": np.asarray(src, np.int64), "dst": np.asarray(dst, np.int64),
        "amt": np.asarray(amt, np.int64), "bn": np.asarray(bn, np.int64), "is_d": np.asarray(is_d, np.int64),
    })
    assert np.isin(df["is_d"], (1, -1)).all(), "is_d는 1(delegate) 또는 -1(undelegate)이어야 한다"
    assert (df["src"] != df["dst"]).all(), "자기 자신에게의 위임은 없어야 한다"
    order = np.lexsort((df["bn"], df["amt"], df["dst"], df["src"]))
    assert (order == np.arange(len(df))).all(), "입력이 (src, dst, amt, bn) 순으로 정렬되어 있지 않다"

    lag = lagged_graph_from_events(df["src"], df["dst"], df["amt"], df["bn"], df["is_d"], start, end)
    w = df[(df["bn"] >= start - (14 * 24 * 60 * 60) // 3) & (df["bn"] <= end)].reset_index(drop=True)
    paired = pair_fifo(w, start, end)
    return component_map_from_graph(paired_delegate_graph(paired), start, end, params, lag_graph=lag)
