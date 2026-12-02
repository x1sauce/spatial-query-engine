# Spatial Query Engine & Interactive Map Explorer

2D spatial indexing engine and live browser visualizer comparing **Brute-Force
linear scan**, **Uniform Grid indexing**, and a **Balanced 2D KD-Tree** on
**201,623 real OpenStreetMap points of interest (POIs)** across Southern
California.

**[Launch Live Interactive Map X-Ray ↗](https://x1sauce.github.io/spatial-query-engine/)**

Click anywhere on Greater Los Angeles to run exact **k-Nearest Neighbors (kNN)**
and **Radius Range** queries across all three engines simultaneously, inspect
KD-Tree split planes and pruned subtrees in real time, tune Grid cell
granularity live, and explore full 201K-POI scaling curves.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/benchmark-dark.png">
  <img alt="Left: 10-NN query latency vs dataset size (1K to 201.6K POIs) showing Brute Force scaling to 943 ms while KD-Tree stays at 0.12 ms and Grid at 0.08 ms. Right: Range query r=0.05 deg scaling to 961 ms for Brute Force vs 1.67 ms for KD-Tree and 0.37 ms for Grid." src="results/benchmark.png">
</picture>

## Benchmark Summary (N = 201,623 POIs)

Average latency per query (ms) measured in Python on 201,623 cleaned OSM POIs
within 500 km of Los Angeles (exact agreement verified against brute force):

| Query | Brute Force | KD-Tree | Grid (`0.01°`) | Grid (`0.05°`) | Grid (`0.10°`) | Best Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **1-NN** | 946.37 ms | **0.048 ms** | 0.151 ms | 0.325 ms | 0.732 ms | **19,900×** |
| **10-NN** | 942.88 ms | 0.123 ms | **0.084 ms** | 0.255 ms | 0.670 ms | **11,100×** |
| **100-NN** | 946.24 ms | 0.605 ms | **0.255 ms** | 0.372 ms | 0.715 ms | **3,700×** |
| **Range `r = 0.01°`** | 959.10 ms | 0.191 ms | **0.075 ms** | 0.186 ms | 0.456 ms | **12,700×** |
| **Range `r = 0.05°`** | 961.06 ms | 1.672 ms | 0.380 ms | **0.366 ms** | 0.622 ms | **2,600×** |
| **Range `r = 0.50°`** | 969.53 ms | 38.748 ms | 10.245 ms | 9.052 ms | **8.700 ms** | **111×** |

Full benchmark table: [`results/timings.csv`](results/timings.csv).

### Key Takeaways

- **Brute-force scales strictly linearly (`O(N)`):** Latency climbs from ~5 ms
  at 1K POIs to ~950 ms at 201.6K POIs regardless of `k` or `r`.
- **KD-Tree shines on tight, adaptive queries:** For 1-NN, branch-and-bound
  pruning eliminates >99.9% of points without tuning any spatial parameter,
  staying near `0.05 ms` from 1K to 201.6K POIs.
- **Tuned Grid beats KD-Tree on dense / wider queries:** Direct O(1) cell
  hashing avoids pointer-chasing overhead once `k >= 10` or `r >= 0.01°`,
  cutting latency by 2–4× over KD-Tree — **if** `cell_size` matches query
  scale. Over-fine grids (`0.01°` at `k = 500`, `N = 1K`) waste time scanning
  empty rings, while overly coarse grids (`0.20°`) scan too many candidates per
  cell.

## Interactive Web App (`docs/`)

- **10,000 real Greater Los Angeles OSM POIs** bundled client-side (~418 KB
  JSON) and indexed on load in <25 ms.
- **KD-Tree X-Ray:** Draws visited split hyperplanes and pruned subtree bounding
  boxes for every query.
- **Grid Index X-Ray:** Highlights scanned expanding rings (kNN) or bounding
  squares (Range) shaded by candidate density, with live `cell_size` tuning.
- **Exactness Verification:** Runs all three engines on every click and verifies
  identical neighbor IDs and ordering.
- **201K-POI Benchmark Explorer:** Interactive log-scale latency curves and
  grid cell-size tradeoff charts built directly from `results/timings.csv`.

## Quick Start

```bash
# Run unit tests (no external dataset download needed)
pip install -r requirements.txt -r requirements-dev.txt
pytest

# Run the Python benchmark on your own OSM POI CSV (@id, @lat, @lon, name)
python spatial_engine.py --data data/POI_clean.csv --out results/timings.csv
python scripts/plot_results.py

# Preview the interactive web app locally
python -m http.server 8000 --directory docs
```

## Project Structure

```
.
├── spatial_engine.py          # Brute-Force, Uniform Grid, KD-Tree implementations & CLI benchmark
├── tests/
│   └── test_spatial_engine.py # 29 pytest cases verifying exactness, pruning & sparse edge cases
├── scripts/
│   └── plot_results.py        # light/dark benchmark chart generator
├── results/
│   ├── timings.csv            # 264 benchmark measurements (1K → 201,623 POIs)
│   ├── benchmark.png          # light-mode scaling chart
│   └── benchmark-dark.png     # dark-mode scaling chart
└── docs/                      # GitHub Pages interactive web app (Leaflet + vanilla ES modules)
    ├── index.html
    ├── style.css
    ├── engine.js              # instrumented JS KD-Tree, Grid & Brute-Force engines
    ├── app.js                 # map X-ray renderer, telemetry & interactive benchmark SVGs
    └── data/
        ├── la_pois.json       # 10,000 real Greater LA OSM POIs
        └── benchmarks.json    # structured 201K-POI timing data
```
