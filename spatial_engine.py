"""2D spatial query engine comparing Brute-Force, Uniform Grid, and KD-Tree indexes.

Supports exact k-Nearest Neighbors (kNN) and radius range queries on 2D
geographic point-of-interest (POI) datasets (OpenStreetMap coordinates),
along with correctness verification and scaling benchmarks.

Usage:
    python spatial_engine.py --data data/POI_clean.csv
    python spatial_engine.py --data data/POI_clean.csv --sizes 1000 10000
    python spatial_engine.py --help
"""

from __future__ import annotations

import argparse
import heapq
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_K_VALUES = (1, 5, 10, 50, 100, 500)
DEFAULT_R_VALUES = (0.01, 0.05, 0.1, 0.2, 0.5)
DEFAULT_CELL_SIZES = (0.01, 0.05, 0.1, 0.2)
DEFAULT_SIZES = (1000, 10000, 100000, "full")
SEED = 0


# ---------------------------------------------------------------------------
# Data loading and distance helpers
# ---------------------------------------------------------------------------

def load_pois(path: str | Path) -> pd.DataFrame:
    """Load and clean an OpenStreetMap POI CSV with columns @id, @lat, @lon, name."""
    df = pd.read_csv(path)
    required = ["@id", "@lat", "@lon", "name"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.dropna(subset=required).copy()
    df["@id"] = pd.to_numeric(df["@id"], errors="coerce")
    df["@lat"] = pd.to_numeric(df["@lat"], errors="coerce")
    df["@lon"] = pd.to_numeric(df["@lon"], errors="coerce")
    df = df.dropna(subset=["@id", "@lat", "@lon"]).copy()
    df["@id"] = df["@id"].astype("int64")
    df = df.drop_duplicates(subset=["@id"]).reset_index(drop=True)
    return df


def build_subset(df: pd.DataFrame, n: int | str, seed: int = SEED):
    """Sample ``n`` POIs (or ``'full'``) and return (id_to_idx, coords, ids, names)."""
    if n == "full" or int(n) >= len(df):
        sub = df
    else:
        sub = df.sample(n=int(n), replace=False, random_state=seed)

    ids = sub["@id"].to_numpy(dtype=np.int64)
    coords = sub[["@lat", "@lon"]].to_numpy(dtype=np.float64)
    names = sub["name"].astype(str).to_numpy()
    id_to_idx = {int(pid): idx for idx, pid in enumerate(ids)}
    return id_to_idx, coords, ids, names


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray | float:
    """Euclidean distance in 2D degree space (lat, lon)."""
    diff = a - b
    if diff.ndim == 1:
        return float(math.hypot(float(diff[0]), float(diff[1])))
    return np.sqrt(diff[:, 0] ** 2 + diff[:, 1] ** 2)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two (lat, lon) coordinates."""
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(h)))


def _resolve_target(id_to_idx: dict[int, int], target_id: int) -> int:
    tid = int(target_id)
    if tid not in id_to_idx:
        raise ValueError(f"target_id {tid} not found in dataset")
    return id_to_idx[tid]


# ---------------------------------------------------------------------------
# Brute-force baseline
# ---------------------------------------------------------------------------

def knn_linear_search(coords, ids, names, id_to_idx, target_id, k):
    """Exact kNN via full linear scan over all N points."""
    target_idx = _resolve_target(id_to_idx, target_id)
    k = min(int(k), len(coords) - 1)
    if k <= 0:
        return []

    target_coords = coords[target_idx]
    distances = euclidean_distance(coords, target_coords)
    distances[target_idx] = np.inf

    knn_idx = np.argpartition(distances, k - 1)[:k]
    knn_idx = knn_idx[np.argsort(distances[knn_idx])]
    return [(int(ids[i]), str(names[i]), float(distances[i])) for i in knn_idx]


def range_query_linear_search(coords, ids, names, id_to_idx, target_id, r):
    """Exact radius range query via full linear scan over all N points."""
    if r < 0:
        raise ValueError("r must be >= 0")
    target_idx = _resolve_target(id_to_idx, target_id)
    target_coords = coords[target_idx]

    distances = euclidean_distance(coords, target_coords)
    distances[target_idx] = np.inf

    matches = np.flatnonzero(distances <= r)
    if len(matches) == 0:
        return []
    order = matches[np.argsort(distances[matches])]
    return [(int(ids[i]), str(names[i]), float(distances[i])) for i in order]


# ---------------------------------------------------------------------------
# Uniform Grid Index
# ---------------------------------------------------------------------------

def point_to_cell(lat: float, lon: float, cell_size: float) -> tuple[int, int]:
    """Map a (lat, lon) coordinate to its integer (col, row) grid cell."""
    return int(math.floor(lon / cell_size)), int(math.floor(lat / cell_size))


def iter_ring_cells(center_cell: tuple[int, int], ring: int):
    """Yield unique grid cells on the Chebyshev perimeter at distance ``ring``."""
    cx, cy = center_cell
    if ring == 0:
        yield (cx, cy)
        return
    for dx in range(-ring, ring + 1):
        yield (cx + dx, cy + ring)
        yield (cx + dx, cy - ring)
    for dy in range(-ring + 1, ring):
        yield (cx + ring, cy + dy)
        yield (cx - ring, cy + dy)


def build_grid_index(coords: np.ndarray, cell_size: float) -> dict:
    """Partition 2D coordinates into uniform square cells of width ``cell_size``."""
    if cell_size <= 0:
        raise ValueError("cell_size must be > 0")
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    cx = np.floor(coords[:, 1] / cell_size).astype(np.int64)
    cy = np.floor(coords[:, 0] / cell_size).astype(np.int64)
    for i in range(coords.shape[0]):
        grid[(int(cx[i]), int(cy[i]))].append(i)
    return {"cell_size": float(cell_size), "grid": dict(grid)}


def _gather_candidates(grid: dict, cells, exclude_idx: int | None = None) -> list[int]:
    out = []
    for cell in cells:
        bucket = grid.get(cell)
        if bucket:
            if exclude_idx is None:
                out.extend(bucket)
            else:
                out.extend(idx for idx in bucket if idx != exclude_idx)
    return out


def grid_range_query(index, coords, ids, names, id_to_idx, target_id, r):
    """Exact radius range query using a uniform grid index."""
    if r < 0:
        raise ValueError("r must be >= 0")
    target_idx = _resolve_target(id_to_idx, target_id)
    t_lat, t_lon = float(coords[target_idx, 0]), float(coords[target_idx, 1])
    cell_size = index["cell_size"]
    grid = index["grid"]

    delta = int(math.ceil(r / cell_size))
    t_cx, t_cy = point_to_cell(t_lat, t_lon, cell_size)
    cells = (
        (cx, cy)
        for cx in range(t_cx - delta, t_cx + delta + 1)
        for cy in range(t_cy - delta, t_cy + delta + 1)
    )
    candidates = _gather_candidates(grid, cells, exclude_idx=target_idx)
    if not candidates:
        return []

    cand_arr = np.asarray(candidates, dtype=np.int64)
    dists = euclidean_distance(coords[cand_arr], coords[target_idx])
    mask = dists <= r
    if not np.any(mask):
        return []

    hit_idx = cand_arr[mask]
    hit_dists = dists[mask]
    order = np.argsort(hit_dists)
    return [
        (int(ids[hit_idx[p]]), str(names[hit_idx[p]]), float(hit_dists[p]))
        for p in order
    ]


def grid_knn_query(index, coords, ids, names, id_to_idx, target_id, k):
    """Exact kNN search via expanding grid rings with geometric early stopping."""
    target_idx = _resolve_target(id_to_idx, target_id)
    n = len(coords)
    k = min(int(k), n - 1)
    if k <= 0:
        return []

    cell_size = index["cell_size"]
    grid = index["grid"]
    t_lat, t_lon = float(coords[target_idx, 0]), float(coords[target_idx, 1])
    center_cell = point_to_cell(t_lat, t_lon, cell_size)

    candidates: list[int] = []
    ring = 0
    while True:
        candidates.extend(
            _gather_candidates(grid, iter_ring_cells(center_cell, ring), exclude_idx=target_idx)
        )
        if len(candidates) >= k:
            cand_arr = np.asarray(candidates, dtype=np.int64)
            dists = euclidean_distance(coords[cand_arr], coords[target_idx])
            topk = np.argpartition(dists, k - 1)[:k]
            topk = topk[np.argsort(dists[topk])]
            kth_best = float(dists[topk[-1]])

            # Every point in ring + 1 lies strictly farther than ring * cell_size
            # from any point inside the center cell.
            if kth_best <= ring * cell_size:
                return [
                    (int(ids[cand_arr[p]]), str(names[cand_arr[p]]), float(dists[p]))
                    for p in topk
                ]

        if len(candidates) >= n - 1:
            break
        ring += 1

    cand_arr = np.asarray(candidates, dtype=np.int64)
    dists = euclidean_distance(coords[cand_arr], coords[target_idx])
    topk = np.argpartition(dists, k - 1)[:k]
    topk = topk[np.argsort(dists[topk])]
    return [
        (int(ids[cand_arr[p]]), str(names[cand_arr[p]]), float(dists[p]))
        for p in topk
    ]


# ---------------------------------------------------------------------------
# Balanced 2D KD-Tree
# ---------------------------------------------------------------------------

class KDNode:
    __slots__ = ("idx", "axis", "left", "right")

    def __init__(self, idx: int, axis: int, left: KDNode | None, right: KDNode | None):
        self.idx = idx
        self.axis = axis
        self.left = left
        self.right = right


def _sq_dist(p1: np.ndarray, p2: np.ndarray) -> float:
    d0 = float(p1[0] - p2[0])
    d1 = float(p1[1] - p2[1])
    return d0 * d0 + d1 * d1


def build_kd_tree(coords: np.ndarray) -> KDNode | None:
    """Build a balanced 2D KD-Tree alternating split axes by depth."""
    n = coords.shape[0]
    if n == 0:
        return None
    indices = np.arange(n, dtype=np.int64)

    def _build(idxs: np.ndarray, depth: int) -> KDNode | None:
        if len(idxs) == 0:
            return None
        axis = depth % 2
        order = idxs[np.argsort(coords[idxs, axis], kind="mergesort")]
        mid = len(order) // 2
        return KDNode(
            int(order[mid]),
            axis,
            _build(order[:mid], depth + 1),
            _build(order[mid + 1 :], depth + 1),
        )

    return _build(indices, 0)


def kd_range_query(
    root: KDNode | None,
    coords,
    ids,
    names,
    id_to_idx,
    target_id,
    r,
    *,
    return_stats: bool = False,
):
    """Exact radius range query using KD-Tree branch-and-bound pruning."""
    if r < 0:
        raise ValueError("r must be >= 0")
    target_idx = _resolve_target(id_to_idx, target_id)
    target_point = coords[target_idx]
    r2 = float(r) * float(r)

    hits: list[tuple[int, float]] = []
    visited = 0

    def _search(node: KDNode | None):
        nonlocal visited
        if node is None:
            return
        visited += 1
        idx = node.idx
        if idx != target_idx:
            d2 = _sq_dist(coords[idx], target_point)
            if d2 <= r2:
                hits.append((idx, d2))

        axis = node.axis
        diff = float(target_point[axis] - coords[idx, axis])
        near, far = (node.left, node.right) if diff < 0 else (node.right, node.left)
        _search(near)
        if diff * diff <= r2:
            _search(far)

    _search(root)
    hits.sort(key=lambda item: item[1])
    results = [(int(ids[i]), str(names[i]), math.sqrt(d2)) for i, d2 in hits]
    if return_stats:
        return results, {"nodes_visited": visited}
    return results


def kd_knn_query(
    root: KDNode | None,
    coords,
    ids,
    names,
    id_to_idx,
    target_id,
    k,
    *,
    return_stats: bool = False,
):
    """Exact kNN search using a KD-Tree and bounded max-heap."""
    target_idx = _resolve_target(id_to_idx, target_id)
    k = min(int(k), len(coords) - 1)
    if k <= 0:
        return ([], {"nodes_visited": 0}) if return_stats else []

    target_point = coords[target_idx]
    heap: list[tuple[float, int]] = []  # (-dist2, idx)
    visited = 0

    def _search(node: KDNode | None):
        nonlocal visited
        if node is None:
            return
        visited += 1
        idx = node.idx
        if idx != target_idx:
            d2 = _sq_dist(coords[idx], target_point)
            if len(heap) < k:
                heapq.heappush(heap, (-d2, idx))
            elif d2 < -heap[0][0]:
                heapq.heapreplace(heap, (-d2, idx))

        axis = node.axis
        diff = float(target_point[axis] - coords[idx, axis])
        near, far = (node.left, node.right) if diff < 0 else (node.right, node.left)
        _search(near)

        worst_d2 = float("inf") if len(heap) < k else -heap[0][0]
        if diff * diff <= worst_d2:
            _search(far)

    _search(root)
    pairs = sorted(((idx, -neg_d2) for neg_d2, idx in heap), key=lambda item: item[1])
    results = [(int(ids[i]), str(names[i]), math.sqrt(d2)) for i, d2 in pairs]
    if return_stats:
        return results, {"nodes_visited": visited}
    return results


# ---------------------------------------------------------------------------
# Benchmark runner and CLI
# ---------------------------------------------------------------------------

def _avg_ms(fn, target_ids, param) -> float:
    elapsed = []
    for tid in target_ids:
        t0 = time.perf_counter()
        fn(int(tid), param)
        elapsed.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(elapsed))


def run_benchmark(
    path: str | Path,
    sizes=DEFAULT_SIZES,
    k_values=DEFAULT_K_VALUES,
    r_values=DEFAULT_R_VALUES,
    cell_sizes=DEFAULT_CELL_SIZES,
    trials: int = 5,
    out_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Benchmark Brute-Force, KD-Tree, and Grid Index across sizes and query params."""
    df = load_pois(path)
    rows = []

    for n_spec in sizes:
        id_to_idx, coords, ids, names = build_subset(df, n_spec, seed=SEED)
        n_actual = len(ids)
        rng = np.random.default_rng(SEED)
        target_ids = list(rng.choice(ids, size=min(trials, n_actual), replace=False))

        kd_root = build_kd_tree(coords)
        grids = {cs: build_grid_index(coords, cs) for cs in cell_sizes}

        for k in k_values:
            if k >= n_actual:
                continue
            rows.append({
                "method": "brute", "query": "knn", "N": n_actual,
                "param": "k", "value": float(k),
                "avg_ms": _avg_ms(lambda tid, kk: knn_linear_search(coords, ids, names, id_to_idx, tid, kk), target_ids, k),
                "cell_size": None,
            })
            rows.append({
                "method": "kd", "query": "knn", "N": n_actual,
                "param": "k", "value": float(k),
                "avg_ms": _avg_ms(lambda tid, kk: kd_knn_query(kd_root, coords, ids, names, id_to_idx, tid, kk), target_ids, k),
                "cell_size": None,
            })
            for cs, grid_idx in grids.items():
                rows.append({
                    "method": "grid", "query": "knn", "N": n_actual,
                    "param": "k", "value": float(k),
                    "avg_ms": _avg_ms(lambda tid, kk, g=grid_idx: grid_knn_query(g, coords, ids, names, id_to_idx, tid, kk), target_ids, k),
                    "cell_size": cs,
                })

        for r in r_values:
            rows.append({
                "method": "brute", "query": "range", "N": n_actual,
                "param": "r", "value": float(r),
                "avg_ms": _avg_ms(lambda tid, rr: range_query_linear_search(coords, ids, names, id_to_idx, tid, rr), target_ids, r),
                "cell_size": None,
            })
            rows.append({
                "method": "kd", "query": "range", "N": n_actual,
                "param": "r", "value": float(r),
                "avg_ms": _avg_ms(lambda tid, rr: kd_range_query(kd_root, coords, ids, names, id_to_idx, tid, rr), target_ids, r),
                "cell_size": None,
            })
            for cs, grid_idx in grids.items():
                rows.append({
                    "method": "grid", "query": "range", "N": n_actual,
                    "param": "r", "value": float(r),
                    "avg_ms": _avg_ms(lambda tid, rr, g=grid_idx: grid_range_query(g, coords, ids, names, id_to_idx, tid, rr), target_ids, r),
                    "cell_size": cs,
                })

    out = pd.DataFrame(rows)
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_csv, index=False)
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Brute-Force, Uniform Grid, and KD-Tree spatial queries."
    )
    parser.add_argument("--data", required=True, help="path to cleaned POI CSV")
    parser.add_argument(
        "--sizes", nargs="+", default=["1000", "10000", "100000", "full"],
        help="dataset sizes to benchmark (default: 1000 10000 100000 full)",
    )
    parser.add_argument("--trials", type=int, default=5, help="queries averaged per setting")
    parser.add_argument("--out", default="results/timings.csv", help="output CSV path")
    args = parser.parse_args(argv)

    sizes = [s if s == "full" else int(s) for s in args.sizes]
    df = run_benchmark(args.data, sizes=sizes, trials=args.trials, out_csv=args.out)
    print(f"Wrote {len(df)} benchmark rows to {args.out}")


if __name__ == "__main__":
    main()
