import time

import numpy as np
import pandas as pd

from rdh.graph.resource_graph_type import ResourceGraph
from rdh.graph.transform import compress_graph, pair_tx_unique, paired_delegate_graph
from rdh.pipeline.effect.pair_delegate_undelegate import pair_fifo_arrays
from rdh_data_adapter.util.environment import get_db_path
from rdh_data_adapter.load.connection import get_duckdb_connection

# pairing 쿼리의 DuckDB memory_limit. 정렬이 이 한도까지 메모리를 쓰고, 넘으면 디스크로 내보낸다.
# 창 80.0M~80.2M 측정: 1GB 19s / 최대 RSS 4.9GiB, 2GB 14s / 6.3GiB, 4GB 11s / 8.7GiB
PAIRING_MEMORY_LIMIT = "1GB"

def get_duckdb_delegate_graph(
        start, end, 
        con=None,
        db_path=None) -> ResourceGraph:
    if con == None:
        con = get_duckdb_connection(db_path or get_db_path())

    #fetch block_number, undelegate graph alongside delegate
    sql = """
    SELECT 
        from_addr AS src, 
        to_addr AS dst,
        block_number AS bn
    FROM resource_tx
    WHERE block_number BETWEEN $start AND $end
        AND success 
        AND type == 'delegate'
        AND res_type == 'ENERGY'
    ORDER BY from_addr, to_addr, block_number
    """
    try:
        print(f"[duckdb] fetching delegate resource graph(without amount or undelegate) of {start}~{end}")
        t0 = time.perf_counter()
        df = con.execute(sql, {"start": start, "end": end}).df()
        t1 = time.perf_counter()

        r_src = df["src"].to_numpy()
        r_dst = df["dst"].to_numpy()
        bn = df['bn'].to_numpy()
        c_src, c_dst, decompress_map, g_node_count = compress_graph(r_src, r_dst)

        d_graph = {
            "src": c_src,
            "dst": c_dst,
            "bn": bn,
            "g_node_count": g_node_count,
            "l_edge_count": c_src.shape[0],
            "decompress_map": decompress_map
        }
        pair_tx_unique(d_graph)

        t2 = time.perf_counter()
        print(f"[duckdb] query time : {t1 - t0}, conversion time: {t2 - t1}, " + \
              f"ec : D/{d_graph['l_edge_count']} gn: {g_node_count}")

        # check if data doens't contain any loops
        assert (c_src == c_dst).sum() == 0
        assert (c_dst.shape == c_dst.shape and c_dst.shape == bn.shape)
    finally:
        con.close()
    return d_graph

def _filtered_delegation(con, 
        warmup_start: int, warmup_end: int, 
        group_start: int, group_end: int,
        cutoff: int) -> dict[str, np.ndarray]:
    """
    [warmup_start ~ warmup_end] 시점 까지의 del / undel 전체를 가져와,
    [group_start ~ group_end] 안의 del 조합(src, dst, amount)가 한번이라도 있었던 경우의 del / undel만으로 필터링한다.
    다만 warmup구간이 group구간을 포함하게 쓰는 것이 맞고, del의 경우에는 한번더 cutoff로 잘린다.
    FIFO에 넣어서 페어링 할건데 굳이 이후의 delegation은 필요 없이 자르고 닫는 undelegation만을 남긴다고 생각하면 된다.
    """
    assert warmup_start <= group_start
    assert group_end <= warmup_end
    assert cutoff <= warmup_end

    sql = """
        WITH 
        ev AS (
            SELECT 
                from_addr AS src, 
                to_addr AS dst, 
                amount AS amt, 
                block_number AS bn, 
                time, 
                tx_id,
                CASE WHEN type == 'delegate' THEN 1 ELSE -1 END::TINYINT AS is_d
            FROM resource_tx
            WHERE block_number BETWEEN $warmup_start AND $warmup_end 
                AND success
                AND (type == 'delegate' OR type == 'undelegate') 
                AND res_type == 'ENERGY'
        ), 
        wu_groups AS (
            SELECT DISTINCT src, dst, amt FROM ev WHERE is_d = 1 AND bn BETWEEN $group_start AND $group_end
        ) -- ever was a delegation in [group_start, group_end] in the first place?
        SELECT src, dst, amt, bn, is_d
        FROM ev SEMI JOIN wu_groups USING (src, dst, amt)
        WHERE NOT (is_d = 1 AND bn > $cutoff)
        ORDER BY src, dst, amt, bn, time, tx_id
    """
    cols = con.execute(sql, {
        "group_start": group_start, 
        "group_end": group_end, 
        "warmup_start": warmup_start, 
        "warmup_end": warmup_end, 
        "cutoff": cutoff
    }).fetchnumpy()
    ev = {c: np.asarray(cols[c]) for c in ("src", "dst", "amt", "bn", "is_d")}
    return ev

def _warmup_open_intervals(con, start, c_start, c_end) -> pd.DataFrame:
    """
    Warm-up 용. group기준 범위가 앞쪽에 있음에 유의할 것. 
    [c_start, start - 1]이다.
    """
    ev = _filtered_delegation(con, 
        warmup_start=c_start,
        warmup_end=c_end,
        group_start=c_start,
        group_end=start - 1,
        cutoff=start - 1)

    d_idx, u_bn, concurrent = pair_fifo_arrays(**ev, start_bn=c_start, end_bn=start - 1)
    keep = u_bn >= start
    bn = ev["bn"][d_idx][keep]
    return pd.DataFrame({"src": ev["src"][d_idx][keep], "dst": ev["dst"][d_idx][keep], "amt": ev["amt"][d_idx][keep],
                         "bn": bn, "dur": (u_bn[keep] - bn).astype(np.float64), "concurrent": concurrent[keep]})


def get_duckdb_delegate_graph_full(
        start, end, 
        con                   = None,
        db_path               = None, 
        limit_lookahead: bool = True,
        warmup_open: bool     = False,
        memory_limit: str     = PAIRING_MEMORY_LIMIT
    ) -> ResourceGraph:
    """ENERGY delegation graph 가져오기(FIFO paring용)
    limit_lookahead: 이것을 활용하면 창 이후의 delegation, undelegation정보를 가져오지 않음. review받은 옵션중 하나이지 유의할 것.
    warmup_open: 이걸하면 
    """
    is_self_generated_con = False
    if con == None:
        is_self_generated_con = True
        con = get_duckdb_connection(db_path or get_db_path(), memory_limit=memory_limit)

    # with warm-up and horizon matching
    # 14 days, converted to seconds divided by 3 seconds per block, so 14 days amount of blocks.
    c_horizon = (14 * 24 * 60 * 60) // 3 
    c_start = start - c_horizon
    c_end = end if limit_lookahead else end + c_horizon

    #fetch block_number, undelegate graph alongside delegate
    # 결과를 바꾸지 않고 행을 줄이는 두 조건 (짝짓기는 (src, dst, amt) 묶음마다 독립):
    # 1. 창 안에 delegate가 하나도 없는 묶음은 뺀다.
    # 2. 창 이후의 delegate는 뺀다. FIFO이므로 창 안 delegate가 모두 회수되기 전에는 회수되지 않는다.
    try:
        print(f"[duckdb] fetching D/U graph of {start} ~ {end} (horizon {c_start} ~ {c_end})")
        t0 = time.perf_counter()
        
        # .df()는 DuckDB 결과와 pandas 사본이 동시에 생기므로 numpy로 바로 받
        ev = _filtered_delegation(con, 
            warmup_start=c_start,
            warmup_end=c_end,
            group_start=start,
            group_end=end,
            cutoff=end)
        t1 = time.perf_counter()

        d_idx, u_bn, concurrent = pair_fifo_arrays(**ev, start_bn=start, end_bn=end)
        bn = ev["bn"][d_idx]
        dur = np.where(u_bn < 0, np.nan, u_bn - bn)
        paired = pd.DataFrame({"src": ev["src"][d_idx], "dst": ev["dst"][d_idx], "amt": ev["amt"][d_idx],
                               "bn": bn, "dur": dur, "concurrent": concurrent})
        del ev, d_idx, u_bn
        t2 = time.perf_counter()

        graph = paired_delegate_graph(paired)
        src, dst, g_node_count = graph["src"], graph["dst"], graph["g_node_count"]

        t3 = time.perf_counter()
        print(f"[duckdb] query time : {t1 - t0}, paring time: {t2 - t1}, conversion time: {t3 - t2}" + \
              f"ec : D/{graph['l_edge_count']} gn: {g_node_count}")

        # check if data doens't contain any loops
        assert (src == dst).sum() == 0
        if warmup_open:
            graph["warmup"] = _warmup_open_intervals(con, start, c_start, c_end)
    finally:
        if is_self_generated_con:
            con.close()
    return graph