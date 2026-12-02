import math

import numpy as np
import pandas as pd
import pytest

import spatial_engine as se


@pytest.fixture
def synthetic_pois():
    rng = np.random.default_rng(42)
    n = 400
    lats = rng.uniform(33.7, 34.3, size=n)
    lons = rng.uniform(-118.6, -117.8, size=n)
    ids = np.arange(1000, 1000 + n, dtype=np.int64)
    names = np.array([f"POI_{i}" for i in range(n)])
    coords = np.column_stack([lats, lons])
    id_to_idx = {int(pid): i for i, pid in enumerate(ids)}
    return id_to_idx, coords, ids, names


def _as_id_dist_set(results):
    return {(rid, round(dist, 9)) for rid, _name, dist in results}


def test_load_pois_cleans_invalid_and_duplicates(tmp_path):
    csv_path = tmp_path / "pois.csv"
    csv_path.write_text(
        "@id,@lat,@lon,name\n"
        "1,34.05,-118.25,Downtown LA\n"
        "1,34.05,-118.25,Duplicate\n"
        "2,bad,-118.20,Bad Lat\n"
        "3,34.01,-118.49,\n"
        "4,34.02,-118.28,Exposition Park\n",
        encoding="utf-8",
    )
    df = se.load_pois(csv_path)
    assert list(df["@id"]) == [1, 4]


@pytest.mark.parametrize("k", [1, 5, 25, 100])
@pytest.mark.parametrize("cell_size", [0.02, 0.08, 0.25])
def test_knn_exact_match_across_all_methods(synthetic_pois, k, cell_size):
    id_to_idx, coords, ids, names = synthetic_pois
    kd_root = se.build_kd_tree(coords)
    grid = se.build_grid_index(coords, cell_size)

    for tid in [1000, 1050, 1200, 1399]:
        bf = se.knn_linear_search(coords, ids, names, id_to_idx, tid, k)
        kd = se.kd_knn_query(kd_root, coords, ids, names, id_to_idx, tid, k)
        gr = se.grid_knn_query(grid, coords, ids, names, id_to_idx, tid, k)

        assert len(bf) == len(kd) == len(gr) == k
        assert _as_id_dist_set(bf) == _as_id_dist_set(kd)
        assert _as_id_dist_set(bf) == _as_id_dist_set(gr)
        assert all(bf[i][2] <= bf[i + 1][2] + 1e-12 for i in range(k - 1))
        assert all(tid != r[0] for r in kd)


@pytest.mark.parametrize("r", [0.0, 0.03, 0.1, 0.3])
@pytest.mark.parametrize("cell_size", [0.02, 0.08, 0.25])
def test_range_exact_match_across_all_methods(synthetic_pois, r, cell_size):
    id_to_idx, coords, ids, names = synthetic_pois
    kd_root = se.build_kd_tree(coords)
    grid = se.build_grid_index(coords, cell_size)

    for tid in [1000, 1050, 1200]:
        bf = se.range_query_linear_search(coords, ids, names, id_to_idx, tid, r)
        kd = se.kd_range_query(kd_root, coords, ids, names, id_to_idx, tid, r)
        gr = se.grid_range_query(grid, coords, ids, names, id_to_idx, tid, r)

        assert _as_id_dist_set(bf) == _as_id_dist_set(kd)
        assert _as_id_dist_set(bf) == _as_id_dist_set(gr)
        assert all(dist <= r + 1e-12 for _, _, dist in kd)


def test_kd_tree_prunes_majority_of_nodes(synthetic_pois):
    id_to_idx, coords, ids, names = synthetic_pois
    kd_root = se.build_kd_tree(coords)

    res, stats = se.kd_knn_query(
        kd_root, coords, ids, names, id_to_idx, 1050, k=5, return_stats=True
    )
    assert len(res) == 5
    assert stats["nodes_visited"] < len(coords) // 2


def test_grid_knn_handles_sparse_distant_clusters():
    coords = np.array([
        [34.0, -118.2],
        [34.001, -118.201],
        [35.5, -116.5],
        [35.502, -116.501],
    ])
    ids = np.array([1, 2, 3, 4], dtype=np.int64)
    names = np.array(["A", "B", "C", "D"])
    id_to_idx = {1: 0, 2: 1, 3: 2, 4: 3}

    grid = se.build_grid_index(coords, cell_size=0.05)
    bf = se.knn_linear_search(coords, ids, names, id_to_idx, 1, k=3)
    gr = se.grid_knn_query(grid, coords, ids, names, id_to_idx, 1, k=3)
    assert [r[0] for r in gr] == [r[0] for r in bf]


def test_haversine_km_known_distance():
    # Downtown LA to Santa Monica (~23-25 km)
    d = se.haversine_km(34.0522, -118.2437, 34.0195, -118.4912)
    assert 20.0 < d < 26.0


def test_run_benchmark_end_to_end(tmp_path):
    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        "@id": np.arange(1, 81),
        "@lat": rng.uniform(33.9, 34.2, size=80),
        "@lon": rng.uniform(-118.5, -118.1, size=80),
        "name": [f"Place {i}" for i in range(1, 81)],
    })
    csv_path = tmp_path / "mini.csv"
    df.to_csv(csv_path, index=False)

    out_csv = tmp_path / "timings.csv"
    res = se.run_benchmark(
        csv_path,
        sizes=[50],
        k_values=(1, 5),
        r_values=(0.05,),
        cell_sizes=(0.05, 0.1),
        trials=2,
        out_csv=out_csv,
    )
    assert out_csv.exists()
    assert set(res["method"]) == {"brute", "kd", "grid"}
    assert set(res["query"]) == {"knn", "range"}
    assert (res["avg_ms"] >= 0).all()
