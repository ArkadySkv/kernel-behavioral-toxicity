import duckdb
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree
import gudhi as gd

def compute_tda_persistence_features(window_matrix: np.ndarray) -> tuple[float, float]:
    """
    Computes exact H0 and H1 persistence using GUDHI.
    For a window of k=6 points, this is extremely fast (<1ms).
    """
    n = len(window_matrix)
    if n < 3:
        return 0.0, 0.0

    # 1. H0 via Minimum Spanning Tree (exact)
    dist_mat = squareform(pdist(window_matrix, metric="euclidean"))
    mst = minimum_spanning_tree(dist_mat)
    h0_persistence = float(mst.sum())

    # 2. H1 via Vietoris-Rips filtration (exact)
    # max_edge_length=np.inf ensures the complex is fully connected at the end
    rips_complex = gd.RipsComplex(points=window_matrix, max_edge_length=np.inf)
    simplex_tree = rips_complex.create_simplex_tree(max_dimension=2) # 1D for H1
    simplex_tree.compute_persistence()
    
    # Extract H1 intervals (dimension=1)
    h1_intervals = simplex_tree.persistence_intervals_in_dimension(1)
    
    # Sum the lifetimes (death - birth) of all 1D cycles
    # This captures the "loop persistence" exactly.
    h1_persistence = sum([death - birth for birth, death in h1_intervals if death != np.inf])
    
    return h0_persistence, float(h1_persistence)

def build_features(game_df: pd.DataFrame, kernel_df: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect(database=":memory:")
    con.register("game_actions", game_df)
    con.register("kernel_events", kernel_df)

    # Decouple OS subsystems (Input IRQ vs. Cross-Process Memory vs. Scheduler Context Switches)
    kernel_agg = con.execute("""
        SELECT
            session_id,
            kernel_ts_ms,
            hw_irq,
            mem_read_bytes,
            sched_queue_depth,
            COALESCE(AVG(CASE WHEN sched_queue_depth IN (1, 7) THEN hw_irq END) OVER w, 1.0) AS hw_irq_ratio_500ms,
            SUM(CASE WHEN sched_queue_depth IN (1, 7) THEN 1 ELSE 0 END) OVER w AS input_events_500ms,
            SUM(mem_read_bytes) OVER w AS mem_read_vol_500ms,
            SUM(CASE WHEN mem_read_bytes > 0 THEN 1 ELSE 0 END) OVER w AS mem_syscall_cnt_500ms,
            COALESCE(STDDEV_SAMP(kernel_ts_ms) OVER w, 0.0) AS syscall_jitter_500ms,
            AVG(sched_queue_depth) OVER w AS sched_imbalance_500ms,
            COUNT(*) OVER w * 2.0 AS event_rate_hz
        FROM kernel_events
        WINDOW w AS (
            PARTITION BY session_id
            ORDER BY kernel_ts_ms
            RANGE BETWEEN 500 PRECEDING AND CURRENT ROW
        )
    """).df()

    con.register("kernel_agg", kernel_agg)

    synced_df = con.execute("""
        SELECT
            g.*,
            COALESCE(k.hw_irq, 1) AS last_hw_irq,
            COALESCE(k.hw_irq_ratio_500ms, 1.0) AS hw_irq_ratio_500ms,
            COALESCE(k.input_events_500ms, 0) AS input_events_500ms,
            COALESCE(k.mem_read_vol_500ms, 0.0) AS mem_read_vol_500ms,
            COALESCE(k.mem_syscall_cnt_500ms, 0) AS mem_syscall_cnt_500ms,
            COALESCE(k.syscall_jitter_500ms, 0.0) AS syscall_jitter_500ms,
            COALESCE(k.sched_imbalance_500ms, 1.0) AS sched_imbalance_500ms,
            COALESCE(k.event_rate_hz, 0.0) AS event_rate_hz,
            (g.action_ts_ms - COALESCE(k.kernel_ts_ms, g.action_ts_ms)) AS kernel_to_action_lag_ms
        FROM game_actions g
        ASOF LEFT JOIN kernel_agg k
            ON g.session_id = k.session_id
            AND g.action_ts_ms >= k.kernel_ts_ms
        ORDER BY g.session_id, g.action_ts_ms
    """).df()

    win = 6
    h0_scores = np.zeros(len(synced_df))
    h1_scores = np.zeros(len(synced_df))

    pts = synced_df[["syscall_jitter_500ms", "sched_imbalance_500ms", "kernel_to_action_lag_ms"]].to_numpy()
    pts_norm = (pts - pts.mean(axis=0)) / (pts.std(axis=0) + 1e-8)

    for i in range(win - 1, len(synced_df)):
        if synced_df["session_id"].iloc[i] == synced_df["session_id"].iloc[i - win + 1]:
            h0_scores[i], h1_scores[i] = compute_tda_persistence_features(pts_norm[i - win + 1 : i + 1])

    synced_df["tda_h0_persistence"] = h0_scores
    synced_df["tda_h1_loop_persistence"] = h1_scores
    return synced_df
