/**
 * Instrumented 2D Spatial Query Engines (KD-Tree, Uniform Grid, Brute Force)
 * for live interactive visualization in the browser.
 *
 * Points are arrays of [lat, lon, name].
 */

export function sqDist(lat1, lon1, lat2, lon2) {
  const dLat = lat1 - lat2;
  const dLon = lon1 - lon2;
  return dLat * dLat + dLon * dLon;
}

export function haversineKm(lat1, lon1, lat2, lon2) {
  const R = 6371.0088;
  const toRad = Math.PI / 180;
  const dLat = (lat2 - lat1) * toRad;
  const dLon = (lon2 - lon1) * toRad;
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(lat1 * toRad) * Math.cos(lat2 * toRad) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
}

// ---------------------------------------------------------------------------
// Brute-Force Linear Scan
// ---------------------------------------------------------------------------

export function bruteForceKnn(points, qLat, qLon, k) {
  const t0 = performance.now();
  const n = points.length;
  const kEff = Math.min(k, n);
  const scored = new Array(n);
  for (let i = 0; i < n; i++) {
    const p = points[i];
    scored[i] = { idx: i, d2: sqDist(p[0], p[1], qLat, qLon) };
  }
  scored.sort((a, b) => a.d2 - b.d2);
  const results = scored.slice(0, kEff).map(({ idx, d2 }) => ({
    idx,
    lat: points[idx][0],
    lon: points[idx][1],
    name: points[idx][2],
    distDeg: Math.sqrt(d2),
    distKm: haversineKm(qLat, qLon, points[idx][0], points[idx][1]),
  }));
  return {
    results,
    pointsChecked: n,
    unitsVisited: n,
    elapsedMs: performance.now() - t0,
  };
}

export function bruteForceRange(points, qLat, qLon, r) {
  const t0 = performance.now();
  const r2 = r * r;
  const hits = [];
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    const d2 = sqDist(p[0], p[1], qLat, qLon);
    if (d2 <= r2) hits.push({ idx: i, d2 });
  }
  hits.sort((a, b) => a.d2 - b.d2);
  const results = hits.map(({ idx, d2 }) => ({
    idx,
    lat: points[idx][0],
    lon: points[idx][1],
    name: points[idx][2],
    distDeg: Math.sqrt(d2),
    distKm: haversineKm(qLat, qLon, points[idx][0], points[idx][1]),
  }));
  return {
    results,
    pointsChecked: points.length,
    unitsVisited: points.length,
    elapsedMs: performance.now() - t0,
  };
}

// ---------------------------------------------------------------------------
// Balanced 2D KD-Tree with Partition & Pruning Instrumentation
// ---------------------------------------------------------------------------

export function buildKDTree(points) {
  const n = points.length;
  let minLat = Infinity, maxLat = -Infinity, minLon = Infinity, maxLon = -Infinity;
  const indices = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    indices[i] = i;
    const [lat, lon] = points[i];
    if (lat < minLat) minLat = lat;
    if (lat > maxLat) maxLat = lat;
    if (lon < minLon) minLon = lon;
    if (lon > maxLon) maxLon = lon;
  }

  const rootBounds = [minLat, maxLat, minLon, maxLon];

  function build(arr, depth, bounds) {
    if (arr.length === 0) return null;
    const axis = depth % 2; // 0 = lat, 1 = lon
    arr.sort((a, b) => points[a][axis] - points[b][axis]);
    const mid = arr.length >> 1;
    const idx = arr[mid];
    const splitVal = points[idx][axis];

    const leftBounds = bounds.slice();
    const rightBounds = bounds.slice();
    if (axis === 0) {
      leftBounds[1] = splitVal;
      rightBounds[0] = splitVal;
    } else {
      leftBounds[3] = splitVal;
      rightBounds[2] = splitVal;
    }

    return {
      idx,
      axis,
      splitVal,
      bounds,
      depth,
      left: build(arr.subarray(0, mid), depth + 1, leftBounds),
      right: build(arr.subarray(mid + 1), depth + 1, rightBounds),
    };
  }

  return {
    root: build(indices, 0, rootBounds),
    bounds: rootBounds,
  };
}

class MaxHeap {
  constructor() {
    this.data = [];
  }
  get size() {
    return this.data.length;
  }
  peek() {
    return this.data[0];
  }
  push(item) {
    this.data.push(item);
    let i = this.data.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this.data[p].d2 >= this.data[i].d2) break;
      [this.data[p], this.data[i]] = [this.data[i], this.data[p]];
      i = p;
    }
  }
  replaceTop(item) {
    this.data[0] = item;
    let i = 0;
    const n = this.data.length;
    while (true) {
      let largest = i;
      const l = 2 * i + 1;
      const r = 2 * i + 2;
      if (l < n && this.data[l].d2 > this.data[largest].d2) largest = l;
      if (r < n && this.data[r].d2 > this.data[largest].d2) largest = r;
      if (largest === i) break;
      [this.data[i], this.data[largest]] = [this.data[largest], this.data[i]];
      i = largest;
    }
  }
}

export function kdTreeKnn(tree, points, qLat, qLon, k) {
  const t0 = performance.now();
  const kEff = Math.min(k, points.length);
  const heap = new MaxHeap();
  let nodesVisited = 0;
  const splitLines = [];
  const prunedBoxes = [];
  const MAX_VIS_LINES = 160;
  const MAX_PRUNED = 90;

  function search(node) {
    if (!node) return;
    nodesVisited++;
    const p = points[node.idx];
    const d2 = sqDist(p[0], p[1], qLat, qLon);

    if (heap.size < kEff) {
      heap.push({ idx: node.idx, d2 });
    } else if (d2 < heap.peek().d2) {
      heap.replaceTop({ idx: node.idx, d2 });
    }

    if (splitLines.length < MAX_VIS_LINES) {
      const [minLat, maxLat, minLon, maxLon] = node.bounds;
      splitLines.push(
        node.axis === 0
          ? [[node.splitVal, minLon], [node.splitVal, maxLon]]
          : [[minLat, node.splitVal], [maxLat, node.splitVal]]
      );
    }

    const qCoord = node.axis === 0 ? qLat : qLon;
    const diff = qCoord - node.splitVal;
    const near = diff < 0 ? node.left : node.right;
    const far = diff < 0 ? node.right : node.left;

    search(near);

    const worstD2 = heap.size < kEff ? Infinity : heap.peek().d2;
    if (diff * diff <= worstD2) {
      search(far);
    } else if (far && prunedBoxes.length < MAX_PRUNED) {
      prunedBoxes.push(far.bounds);
    }
  }

  search(tree.root);

  const sorted = heap.data.slice().sort((a, b) => a.d2 - b.d2);
  const results = sorted.map(({ idx, d2 }) => ({
    idx,
    lat: points[idx][0],
    lon: points[idx][1],
    name: points[idx][2],
    distDeg: Math.sqrt(d2),
    distKm: haversineKm(qLat, qLon, points[idx][0], points[idx][1]),
  }));

  return {
    results,
    pointsChecked: nodesVisited,
    unitsVisited: nodesVisited,
    splitLines,
    prunedBoxes,
    elapsedMs: performance.now() - t0,
  };
}

export function kdTreeRange(tree, points, qLat, qLon, r) {
  const t0 = performance.now();
  const r2 = r * r;
  const hits = [];
  let nodesVisited = 0;
  const splitLines = [];
  const prunedBoxes = [];
  const MAX_VIS_LINES = 160;
  const MAX_PRUNED = 90;

  function search(node) {
    if (!node) return;
    nodesVisited++;
    const p = points[node.idx];
    const d2 = sqDist(p[0], p[1], qLat, qLon);
    if (d2 <= r2) hits.push({ idx: node.idx, d2 });

    if (splitLines.length < MAX_VIS_LINES) {
      const [minLat, maxLat, minLon, maxLon] = node.bounds;
      splitLines.push(
        node.axis === 0
          ? [[node.splitVal, minLon], [node.splitVal, maxLon]]
          : [[minLat, node.splitVal], [maxLat, node.splitVal]]
      );
    }

    const qCoord = node.axis === 0 ? qLat : qLon;
    const diff = qCoord - node.splitVal;
    const near = diff < 0 ? node.left : node.right;
    const far = diff < 0 ? node.right : node.left;

    search(near);

    if (diff * diff <= r2) {
      search(far);
    } else if (far && prunedBoxes.length < MAX_PRUNED) {
      prunedBoxes.push(far.bounds);
    }
  }

  search(tree.root);

  hits.sort((a, b) => a.d2 - b.d2);
  const results = hits.map(({ idx, d2 }) => ({
    idx,
    lat: points[idx][0],
    lon: points[idx][1],
    name: points[idx][2],
    distDeg: Math.sqrt(d2),
    distKm: haversineKm(qLat, qLon, points[idx][0], points[idx][1]),
  }));

  return {
    results,
    pointsChecked: nodesVisited,
    unitsVisited: nodesVisited,
    splitLines,
    prunedBoxes,
    elapsedMs: performance.now() - t0,
  };
}

// ---------------------------------------------------------------------------
// Uniform Grid Index with Cell-Level Instrumentation
// ---------------------------------------------------------------------------

export function buildGridIndex(points, cellSize) {
  const cells = new Map();
  for (let i = 0; i < points.length; i++) {
    const cx = Math.floor(points[i][1] / cellSize);
    const cy = Math.floor(points[i][0] / cellSize);
    const key = `${cx},${cy}`;
    let bucket = cells.get(key);
    if (!bucket) {
      bucket = [];
      cells.set(key, bucket);
    }
    bucket.push(i);
  }
  return { cellSize, cells };
}

function cellBounds(cx, cy, cellSize) {
  return [
    [cy * cellSize, cx * cellSize],
    [(cy + 1) * cellSize, (cx + 1) * cellSize],
  ];
}

function iterRing(cx, cy, ring) {
  if (ring === 0) return [[cx, cy]];
  const out = [];
  for (let dx = -ring; dx <= ring; dx++) {
    out.push([cx + dx, cy + ring], [cx + dx, cy - ring]);
  }
  for (let dy = -ring + 1; dy < ring; dy++) {
    out.push([cx + ring, cy + dy], [cx - ring, cy + dy]);
  }
  return out;
}

export function gridKnn(gridIndex, points, qLat, qLon, k) {
  const t0 = performance.now();
  const { cellSize, cells } = gridIndex;
  const kEff = Math.min(k, points.length);
  const centerCx = Math.floor(qLon / cellSize);
  const centerCy = Math.floor(qLat / cellSize);

  const candidates = [];
  const scannedCells = [];
  let cellsVisited = 0;
  let ring = 0;
  let sorted = [];

  while (true) {
    const ringCells = iterRing(centerCx, centerCy, ring);
    for (const [cx, cy] of ringCells) {
      cellsVisited++;
      const bucket = cells.get(`${cx},${cy}`);
      const count = bucket ? bucket.length : 0;
      if (scannedCells.length < 400) {
        scannedCells.push({ bounds: cellBounds(cx, cy, cellSize), count, ring });
      }
      if (bucket) {
        for (let j = 0; j < bucket.length; j++) candidates.push(bucket[j]);
      }
    }

    if (candidates.length >= kEff) {
      sorted = candidates
        .map((idx) => ({
          idx,
          d2: sqDist(points[idx][0], points[idx][1], qLat, qLon),
        }))
        .sort((a, b) => a.d2 - b.d2);

      const kthDist = Math.sqrt(sorted[kEff - 1].d2);
      if (kthDist <= ring * cellSize) break;
    }

    if (candidates.length >= points.length || ring > 80) {
      sorted = candidates
        .map((idx) => ({
          idx,
          d2: sqDist(points[idx][0], points[idx][1], qLat, qLon),
        }))
        .sort((a, b) => a.d2 - b.d2);
      break;
    }
    ring++;
  }

  const results = sorted.slice(0, kEff).map(({ idx, d2 }) => ({
    idx,
    lat: points[idx][0],
    lon: points[idx][1],
    name: points[idx][2],
    distDeg: Math.sqrt(d2),
    distKm: haversineKm(qLat, qLon, points[idx][0], points[idx][1]),
  }));

  return {
    results,
    pointsChecked: candidates.length,
    unitsVisited: cellsVisited,
    scannedCells,
    elapsedMs: performance.now() - t0,
  };
}

export function gridRange(gridIndex, points, qLat, qLon, r) {
  const t0 = performance.now();
  const { cellSize, cells } = gridIndex;
  const r2 = r * r;
  const delta = Math.ceil(r / cellSize);
  const centerCx = Math.floor(qLon / cellSize);
  const centerCy = Math.floor(qLat / cellSize);

  const hits = [];
  const scannedCells = [];
  let pointsChecked = 0;
  let cellsVisited = 0;

  for (let cx = centerCx - delta; cx <= centerCx + delta; cx++) {
    for (let cy = centerCy - delta; cy <= centerCy + delta; cy++) {
      cellsVisited++;
      const bucket = cells.get(`${cx},${cy}`);
      const count = bucket ? bucket.length : 0;
      if (scannedCells.length < 400) {
        scannedCells.push({ bounds: cellBounds(cx, cy, cellSize), count });
      }
      if (bucket) {
        for (let j = 0; j < bucket.length; j++) {
          const idx = bucket[j];
          pointsChecked++;
          const d2 = sqDist(points[idx][0], points[idx][1], qLat, qLon);
          if (d2 <= r2) hits.push({ idx, d2 });
        }
      }
    }
  }

  hits.sort((a, b) => a.d2 - b.d2);
  const results = hits.map(({ idx, d2 }) => ({
    idx,
    lat: points[idx][0],
    lon: points[idx][1],
    name: points[idx][2],
    distDeg: Math.sqrt(d2),
    distKm: haversineKm(qLat, qLon, points[idx][0], points[idx][1]),
  }));

  return {
    results,
    pointsChecked,
    unitsVisited: cellsVisited,
    scannedCells,
    elapsedMs: performance.now() - t0,
  };
}
