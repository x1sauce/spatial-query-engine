import {
  bruteForceKnn,
  bruteForceRange,
  buildGridIndex,
  buildKDTree,
  gridKnn,
  gridRange,
  kdTreeKnn,
  kdTreeRange,
} from './engine.js';

const PRESETS = [
  { name: 'Downtown LA', lat: 34.0522, lon: -118.2437 },
  { name: 'USC / Expo Park', lat: 34.0224, lon: -118.2851 },
  { name: 'Santa Monica', lat: 34.0195, lon: -118.4912 },
  { name: 'Hollywood', lat: 34.1016, lon: -118.3267 },
  { name: 'Pasadena', lat: 34.1478, lon: -118.1445 },
  { name: 'Long Beach', lat: 33.7701, lon: -118.1937 },
];

const state = {
  points: [],
  kdTree: null,
  grids: new Map(),
  benchmarks: [],
  queryType: 'knn',
  k: 15,
  r: 0.03,
  cellSize: 0.02,
  overlay: 'kd',
  showPois: true,
  showPruned: true,
  qLat: PRESETS[0].lat,
  qLon: PRESETS[0].lon,
  benchQuery: 'knn',
  benchParam: 10,
  theme: 'light',
};

let map;
let tileLayer;
let canvasRenderer;
let bgLayer;
let overlayLayer;
let resultsLayer;
let queryMarker;
let radiusCircle;

function tileUrlFor(theme) {
  return theme === 'dark'
    ? 'https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png'
    : 'https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png';
}

function getGrid(cellSize) {
  if (!state.grids.has(cellSize)) {
    state.grids.set(cellSize, buildGridIndex(state.points, cellSize));
  }
  return state.grids.get(cellSize);
}

function initMap() {
  canvasRenderer = L.canvas({ padding: 0.5 });
  map = L.map('map', {
    center: [state.qLat, state.qLon],
    zoom: 12,
    preferCanvas: true,
  });

  tileLayer = L.tileLayer(tileUrlFor(state.theme), {
    maxZoom: 19,
    attribution: '&copy; OpenStreetMap contributors &copy; CARTO',
  }).addTo(map);

  bgLayer = L.layerGroup().addTo(map);
  overlayLayer = L.layerGroup().addTo(map);
  resultsLayer = L.layerGroup().addTo(map);

  queryMarker = L.marker([state.qLat, state.qLon], { draggable: true })
    .addTo(map)
    .bindTooltip('Drag or click anywhere on map', { direction: 'top', offset: [0, -14] });

  queryMarker.on('dragend', () => {
    const pos = queryMarker.getLatLng();
    setQueryPoint(pos.lat, pos.lng, null);
  });

  map.on('click', (e) => {
    setQueryPoint(e.latlng.lat, e.latlng.lng, null);
  });
}

function drawBackgroundPois() {
  bgLayer.clearLayers();
  if (!state.showPois) return;
  const color = state.theme === 'dark' ? '#6b778d' : '#7b8494';
  for (let i = 0; i < state.points.length; i++) {
    const [lat, lon] = state.points[i];
    L.circleMarker([lat, lon], {
      renderer: canvasRenderer,
      radius: 2,
      stroke: false,
      fillColor: color,
      fillOpacity: 0.35,
      interactive: false,
    }).addTo(bgLayer);
  }
}

function setQueryPoint(lat, lon, presetName) {
  state.qLat = lat;
  state.qLon = lon;
  queryMarker.setLatLng([lat, lon]);
  document.getElementById('query-coords').textContent = `${lat.toFixed(4)}, ${lon.toFixed(4)}`;
  document.querySelectorAll('.preset-chip').forEach((btn) => {
    btn.classList.toggle('is-active', btn.dataset.preset === presetName);
  });
  runLiveQuery();
}

function runLiveQuery() {
  if (!state.kdTree) return;
  const { points, qLat, qLon, queryType, k, r, cellSize } = state;
  const grid = getGrid(cellSize);

  const kdRes =
    queryType === 'knn'
      ? kdTreeKnn(state.kdTree, points, qLat, qLon, k)
      : kdTreeRange(state.kdTree, points, qLat, qLon, r);
  const gridRes =
    queryType === 'knn'
      ? gridKnn(grid, points, qLat, qLon, k)
      : gridRange(grid, points, qLat, qLon, r);
  const bruteRes =
    queryType === 'knn'
      ? bruteForceKnn(points, qLat, qLon, k)
      : bruteForceRange(points, qLat, qLon, r);

  renderMapOverlay(kdRes, gridRes, bruteRes);
  renderTelemetry(kdRes, gridRes, bruteRes);
  renderResultsList(kdRes.results);
}

function renderMapOverlay(kdRes, gridRes, bruteRes) {
  overlayLayer.clearLayers();
  resultsLayer.clearLayers();

  const accent = state.theme === 'dark' ? '#6da7ec' : '#256abf';
  const green = state.theme === 'dark' ? '#3cc99e' : '#178a68';
  const red = state.theme === 'dark' ? '#ef6b67' : '#c94642';

  // Draw index-specific X-ray geometry
  if (state.overlay === 'kd') {
    if (state.showPruned) {
      for (const [minLat, maxLat, minLon, maxLon] of kdRes.prunedBoxes) {
        L.rectangle(
          [[minLat, minLon], [maxLat, maxLon]],
          {
            renderer: canvasRenderer,
            color: '#8891a0',
            weight: 1,
            dashArray: '4 4',
            fillColor: '#8891a0',
            fillOpacity: 0.06,
            interactive: false,
          }
        ).addTo(overlayLayer);
      }
    }
    for (const line of kdRes.splitLines) {
      L.polyline(line, {
        renderer: canvasRenderer,
        color: accent,
        weight: 1.2,
        opacity: 0.55,
        interactive: false,
      }).addTo(overlayLayer);
    }
  } else if (state.overlay === 'grid') {
    const maxCount = Math.max(1, ...gridRes.scannedCells.map((c) => c.count));
    for (const cell of gridRes.scannedCells) {
      const intensity = cell.count === 0 ? 0.03 : 0.08 + 0.28 * (cell.count / maxCount);
      L.rectangle(cell.bounds, {
        renderer: canvasRenderer,
        color: green,
        weight: 1,
        opacity: 0.55,
        fillColor: green,
        fillOpacity: intensity,
        interactive: false,
      }).addTo(overlayLayer);
    }
  } else {
    const [minLat, maxLat, minLon, maxLon] = state.kdTree.bounds;
    L.rectangle(
      [[minLat, minLon], [maxLat, maxLon]],
      {
        renderer: canvasRenderer,
        color: red,
        weight: 1.5,
        dashArray: '6 4',
        fillColor: red,
        fillOpacity: 0.07,
        interactive: false,
      }
    ).addTo(overlayLayer);
  }

  // Search circle (in meters using the farthest matched point for kNN or r for Range)
  let circleMeters = 0;
  if (state.queryType === 'range') {
    circleMeters = state.r * 111000;
  } else if (kdRes.results.length > 0) {
    circleMeters = kdRes.results[kdRes.results.length - 1].distKm * 1000;
  }
  if (circleMeters > 0) {
    radiusCircle = L.circle([state.qLat, state.qLon], {
      radius: circleMeters,
      color: '#d9822b',
      weight: 2,
      dashArray: '5 4',
      fillColor: '#d9822b',
      fillOpacity: 0.06,
      interactive: false,
    }).addTo(overlayLayer);
  }

  // Matched POI pins
  const markerColor = state.overlay === 'grid' ? green : state.overlay === 'brute' ? red : accent;
  kdRes.results.slice(0, 250).forEach((hit, idx) => {
    L.circleMarker([hit.lat, hit.lon], {
      renderer: canvasRenderer,
      radius: idx < 5 ? 6.5 : 5,
      color: '#ffffff',
      weight: 1.5,
      fillColor: markerColor,
      fillOpacity: 0.92,
    })
      .bindPopup(
        `<strong>#${idx + 1} ${escapeHtml(hit.name)}</strong><br>` +
          `<span style="font-family:monospace;font-size:12px">${hit.distKm.toFixed(2)} km (${hit.distDeg.toFixed(4)}°)</span>`
      )
      .addTo(resultsLayer);
  });

  updateLegend();
}

function updateLegend() {
  const overlayEl = document.getElementById('legend-overlay');
  const prunedEl = document.getElementById('legend-pruned');
  if (state.overlay === 'kd') {
    overlayEl.innerHTML =
      '<span class="swatch-box" style="background:rgba(37,106,191,0.22);border:1.5px solid #256abf"></span>KD-Tree split planes';
    prunedEl.style.display = 'inline-flex';
  } else if (state.overlay === 'grid') {
    overlayEl.innerHTML =
      '<span class="swatch-box" style="background:rgba(23,138,104,0.22);border:1.5px solid #178a68"></span>Scanned grid cells';
    prunedEl.style.display = 'none';
  } else {
    overlayEl.innerHTML =
      '<span class="swatch-box" style="background:rgba(201,70,66,0.16);border:1.5px dashed #c94642"></span>Full linear scan (0% pruned)';
    prunedEl.style.display = 'none';
  }
}

function renderTelemetry(kdRes, gridRes, bruteRes) {
  const n = state.points.length;
  const rows = [
    {
      id: 'kd',
      name: 'KD-Tree',
      res: kdRes,
      unitLabel: `${kdRes.unitsVisited.toLocaleString()} nodes`,
      color: 'var(--accent)',
      cls: '',
    },
    {
      id: 'grid',
      name: `Grid (${state.cellSize}°)`,
      res: gridRes,
      unitLabel: `${gridRes.unitsVisited.toLocaleString()} cells`,
      color: 'var(--green)',
      cls: 'is-grid',
    },
    {
      id: 'brute',
      name: 'Brute Force',
      res: bruteRes,
      unitLabel: `${n.toLocaleString()} scanned`,
      color: 'var(--red)',
      cls: 'is-brute',
    },
  ];

  const stack = document.getElementById('telemetry-stack');
  stack.innerHTML = rows
    .map(({ id, name, res, unitLabel, color, cls }) => {
      const pctChecked = Math.min(100, (res.pointsChecked / n) * 100);
      const pctPruned = Math.max(0, 100 - pctChecked);
      const active = state.overlay === id ? `is-highlighted ${cls}` : '';
      return `
        <div class="metric-card ${active}" data-card-overlay="${id}" style="cursor:pointer">
          <div class="metric-top">
            <span class="metric-name">${name}</span>
            <span class="metric-ms">${res.elapsedMs.toFixed(2)} ms</span>
          </div>
          <div class="metric-bar-track">
            <div class="metric-bar-fill" style="width:${Math.max(1.5, pctChecked).toFixed(1)}%;background:${color}"></div>
          </div>
          <div class="metric-sub">
            <span>${res.pointsChecked.toLocaleString()} / ${n.toLocaleString()} POIs checked</span>
            <span>${pctPruned.toFixed(1)}% pruned · ${unitLabel}</span>
          </div>
        </div>
      `;
    })
    .join('');

  stack.querySelectorAll('[data-card-overlay]').forEach((card) => {
    card.addEventListener('click', () => setOverlay(card.dataset.cardOverlay));
  });

  // Exact match verification across engines
  const idsOf = (r) => r.results.map((x) => x.idx).join(',');
  const exact = idsOf(kdRes) === idsOf(bruteRes) && idsOf(gridRes) === idsOf(bruteRes);
  const badge = document.getElementById('verified-badge');
  const bestPruned = Math.max(
    0,
    100 - (Math.min(kdRes.pointsChecked, gridRes.pointsChecked) / n) * 100
  );
  badge.innerHTML = exact
    ? `<span>✓ Exact match across all 3 engines</span><span>Up to ${bestPruned.toFixed(1)}% pruned</span>`
    : `<span>Matched ${kdRes.results.length} POIs</span><span>Up to ${bestPruned.toFixed(1)}% pruned</span>`;

  document.getElementById('match-count').textContent = `${kdRes.results.length} match${
    kdRes.results.length === 1 ? '' : 'es'
  }`;
}

function renderResultsList(results) {
  const list = document.getElementById('results-list');
  if (results.length === 0) {
    list.innerHTML =
      '<div style="font-size:12.5px;color:var(--ink-muted);padding:8px">No POIs within this radius. Try increasing r or clicking a denser neighborhood.</div>';
    return;
  }

  list.innerHTML = results
    .slice(0, 60)
    .map(
      (hit, idx) => `
      <button type="button" class="poi-row" data-lat="${hit.lat}" data-lon="${hit.lon}" data-name="${escapeHtml(hit.name)}">
        <span class="poi-rank">#${idx + 1}</span>
        <span class="poi-name">${escapeHtml(hit.name)}</span>
        <span class="poi-dist">${hit.distKm.toFixed(2)} km</span>
      </button>
    `
    )
    .join('');

  list.querySelectorAll('.poi-row').forEach((btn) => {
    btn.addEventListener('click', () => {
      const lat = Number(btn.dataset.lat);
      const lon = Number(btn.dataset.lon);
      map.flyTo([lat, lon], Math.max(map.getZoom(), 14), { duration: 0.45 });
      L.popup()
        .setLatLng([lat, lon])
        .setContent(`<strong>${btn.dataset.name}</strong>`)
        .openOn(map);
    });
  });
}

function setOverlay(mode) {
  state.overlay = mode;
  document.getElementById('overlay-label').textContent =
    mode === 'kd' ? 'KD-Tree' : mode === 'grid' ? `Grid (${state.cellSize}°)` : 'Brute Force';
  document.querySelectorAll('[data-overlay]').forEach((b) => {
    b.classList.toggle('is-active', b.dataset.overlay === mode);
  });
  runLiveQuery();
}

// ---------------------------------------------------------------------------
// 201K-POI Python Benchmark View (interactive SVG charts)
// ---------------------------------------------------------------------------

function renderBenchmarkControls() {
  const container = document.getElementById('bench-param-pills');
  const params =
    state.benchQuery === 'knn' ? [1, 5, 10, 50, 100, 500] : [0.01, 0.05, 0.1, 0.2, 0.5];
  if (!params.includes(state.benchParam)) {
    state.benchParam = state.benchQuery === 'knn' ? 10 : 0.05;
  }
  const prefix = state.benchQuery === 'knn' ? 'k = ' : 'r = ';
  const suffix = state.benchQuery === 'knn' ? '' : '°';

  container.innerHTML = params
    .map(
      (p) =>
        `<button type="button" class="cell-pill ${p === state.benchParam ? 'is-active' : ''}" data-bp="${p}" style="flex:0 0 auto;padding:5px 11px">${prefix}${p}${suffix}</button>`
    )
    .join('');

  container.querySelectorAll('[data-bp]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.benchParam = Number(btn.dataset.bp);
      renderBenchmarkControls();
      renderBenchmarkCharts();
    });
  });
}

function renderBenchmarkCharts() {
  if (!state.benchmarks.length) return;
  const rows = state.benchmarks.filter(
    (d) => d.query === state.benchQuery && Number(d.value) === state.benchParam
  );
  const ns = [...new Set(rows.map((d) => d.N))].sort((a, b) => a - b);

  const labelStr =
    state.benchQuery === 'knn'
      ? `k = ${state.benchParam} Nearest Neighbors`
      : `Radius r = ${state.benchParam}°`;
  document.getElementById('scaling-chart-title').textContent = `Latency vs. dataset size (${labelStr})`;
  document.getElementById('grid-chart-title').textContent = `Grid cell size tradeoff at N = 201,623 (${labelStr})`;

  // 1. Scaling SVG (log scale)
  const svg = document.getElementById('scaling-svg');
  const W = 560, H = 300;
  const pad = { l: 58, r: 26, t: 24, b: 42 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const brute = ns.map((n) => rows.find((d) => d.N === n && d.method === 'brute')?.avg_ms ?? 1);
  const kd = ns.map((n) => rows.find((d) => d.N === n && d.method === 'kd')?.avg_ms ?? 1);
  const gridBest = ns.map((n) =>
    Math.min(...rows.filter((d) => d.N === n && d.method === 'grid').map((d) => d.avg_ms))
  );

  const minLog = -2; // 0.01 ms
  const maxLog = 3.2; // ~1600 ms
  const xPos = (i) => pad.l + (i / (ns.length - 1)) * plotW;
  const yPos = (val) => {
    const lv = Math.max(minLog, Math.min(maxLog, Math.log10(Math.max(val, 1e-4))));
    return pad.t + plotH * (1 - (lv - minLog) / (maxLog - minLog));
  };

  let markup = '';
  for (const exp of [-2, -1, 0, 1, 2, 3]) {
    const y = yPos(10 ** exp);
    markup += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="var(--border)" stroke-width="1"/>`;
    const lbl = exp < 0 ? `${10 ** exp} ms` : `${10 ** exp} ms`;
    markup += `<text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" fill="var(--ink-muted)" font-size="10.5" font-family="var(--mono)">${lbl}</text>`;
  }

  ns.forEach((n, i) => {
    const lbl = n >= 200000 ? '201.6K' : `${n / 1000}K`;
    markup += `<text x="${xPos(i)}" y="${H - 14}" text-anchor="middle" fill="var(--ink-muted)" font-size="11" font-family="var(--mono)">${lbl}</text>`;
  });

  const series = [
    { name: 'Brute force', values: brute, color: 'var(--red)' },
    { name: 'KD-Tree', values: kd, color: 'var(--accent)' },
    { name: 'Grid (best)', values: gridBest, color: 'var(--green)' },
  ];

  series.forEach((s, si) => {
    const pts = s.values.map((v, i) => `${xPos(i)},${yPos(v)}`).join(' ');
    markup += `<polyline fill="none" stroke="${s.color}" stroke-width="2.5" points="${pts}"/>`;
    s.values.forEach((v, i) => {
      markup += `<circle cx="${xPos(i)}" cy="${yPos(v)}" r="4.5" fill="${s.color}" stroke="var(--panel)" stroke-width="1.5"><title>${s.name} @ N=${ns[i].toLocaleString()}: ${v.toFixed(3)} ms</title></circle>`;
    });
    const lastV = s.values[s.values.length - 1];
    const lx = pad.l + si * 125;
    markup += `<circle cx="${lx}" cy="10" r="4" fill="${s.color}"/>`;
    markup += `<text x="${lx + 8}" y="14" fill="var(--ink)" font-size="11" font-weight="600">${s.name}: ${lastV < 10 ? lastV.toFixed(2) : lastV.toFixed(0)} ms</text>`;
  });
  svg.innerHTML = markup;

  // 2. Grid cell size tradeoff bar chart at N = 201623
  const gSvg = document.getElementById('grid-svg');
  const fullN = ns[ns.length - 1];
  const cellSizes = [0.01, 0.05, 0.1, 0.2];
  const bars = [
    { label: 'KD-Tree', value: rows.find((d) => d.N === fullN && d.method === 'kd')?.avg_ms ?? 0, color: 'var(--accent)' },
    ...cellSizes.map((cs) => ({
      label: `Grid ${cs}°`,
      value: rows.find((d) => d.N === fullN && d.method === 'grid' && Number(d.cell_size) === cs)?.avg_ms ?? 0,
      color: 'var(--green)',
    })),
  ];

  const gW = 440, gH = 300;
  const gPad = { l: 84, r: 62, t: 18, b: 24 };
  const maxBar = Math.max(0.01, ...bars.map((b) => b.value));
  const rowH = (gH - gPad.t - gPad.b) / bars.length;

  let gMarkup = '';
  bars.forEach((b, i) => {
    const y = gPad.t + i * rowH + rowH * 0.22;
    const h = rowH * 0.52;
    const bw = Math.max(4, ((gW - gPad.l - gPad.r) * b.value) / maxBar);
    gMarkup += `<text x="${gPad.l - 10}" y="${y + h / 2 + 4}" text-anchor="end" fill="var(--ink)" font-size="11.5" font-family="var(--mono)">${b.label}</text>`;
    gMarkup += `<rect x="${gPad.l}" y="${y}" width="${bw}" height="${h}" rx="4" fill="${b.color}" opacity="0.88"/>`;
    gMarkup += `<text x="${gPad.l + bw + 8}" y="${y + h / 2 + 4}" fill="var(--ink-muted)" font-size="11" font-family="var(--mono)">${b.value.toFixed(2)} ms</text>`;
  });
  gSvg.innerHTML = gMarkup;
}

function escapeHtml(str) {
  return String(str)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function wireControls() {
  // Preset chips
  const bar = document.getElementById('preset-bar');
  bar.innerHTML = PRESETS.map(
    (p, idx) =>
      `<button type="button" class="preset-chip ${idx === 0 ? 'is-active' : ''}" data-preset="${p.name}">${p.name}</button>`
  ).join('');
  bar.querySelectorAll('.preset-chip').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = PRESETS.find((x) => x.name === btn.dataset.preset);
      map.flyTo([p.lat, p.lon], 12, { duration: 0.55 });
      setQueryPoint(p.lat, p.lon, p.name);
    });
  });

  // View tabs
  document.querySelectorAll('.view-tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      const v = btn.dataset.view;
      document.querySelectorAll('.view-tab').forEach((b) => b.classList.toggle('is-active', b === btn));
      document.getElementById('explorer-view').classList.toggle('is-hidden', v !== 'explorer');
      document.getElementById('benchmark-view').classList.toggle('is-hidden', v !== 'benchmark');
      if (v === 'explorer') setTimeout(() => map.invalidateSize(), 50);
      else renderBenchmarkCharts();
    });
  });

  // Query type toggle
  document.querySelectorAll('[data-query]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.queryType = btn.dataset.query;
      document.querySelectorAll('[data-query]').forEach((b) => b.classList.toggle('is-active', b === btn));
      document.getElementById('knn-control').hidden = state.queryType !== 'knn';
      document.getElementById('range-control').hidden = state.queryType !== 'range';
      runLiveQuery();
    });
  });

  // Sliders
  const kSlider = document.getElementById('k-slider');
  kSlider.addEventListener('input', () => {
    state.k = Number(kSlider.value);
    document.getElementById('k-value').textContent = String(state.k);
    runLiveQuery();
  });

  const rSlider = document.getElementById('r-slider');
  rSlider.addEventListener('input', () => {
    state.r = Number(rSlider.value);
    document.getElementById('r-value').textContent = `${state.r.toFixed(3)}° (~${(state.r * 111).toFixed(1)} km)`;
    runLiveQuery();
  });

  // Overlay selector
  document.querySelectorAll('[data-overlay]').forEach((btn) => {
    btn.addEventListener('click', () => setOverlay(btn.dataset.overlay));
  });

  // Grid cell size pills
  document.querySelectorAll('#cell-pills .cell-pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.cellSize = Number(btn.dataset.cell);
      document.querySelectorAll('#cell-pills .cell-pill').forEach((b) => b.classList.toggle('is-active', b === btn));
      document.getElementById('cell-size-label').textContent = `${state.cellSize}° (~${(state.cellSize * 111).toFixed(1)} km)`;
      if (state.overlay === 'grid') {
        document.getElementById('overlay-label').textContent = `Grid (${state.cellSize}°)`;
      }
      runLiveQuery();
    });
  });

  // Checkboxes
  document.getElementById('toggle-pois').addEventListener('change', (e) => {
    state.showPois = e.target.checked;
    drawBackgroundPois();
  });
  document.getElementById('toggle-pruned').addEventListener('change', (e) => {
    state.showPruned = e.target.checked;
    runLiveQuery();
  });

  // Benchmark query toggle
  document.querySelectorAll('[data-bench-query]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.benchQuery = btn.dataset.benchQuery;
      document.querySelectorAll('[data-bench-query]').forEach((b) => b.classList.toggle('is-active', b === btn));
      renderBenchmarkControls();
      renderBenchmarkCharts();
    });
  });

  // Theme toggle
  document.getElementById('theme-toggle').addEventListener('click', () => {
    state.theme = state.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = state.theme;
    tileLayer.setUrl(tileUrlFor(state.theme));
    drawBackgroundPois();
    runLiveQuery();
  });
}

async function boot() {
  initMap();
  wireControls();

  const [poisResp, benchResp] = await Promise.all([
    fetch('./data/la_pois.json'),
    fetch('./data/benchmarks.json'),
  ]);
  state.points = await poisResp.json();
  state.benchmarks = await benchResp.json();

  const t0 = performance.now();
  state.kdTree = buildKDTree(state.points);
  getGrid(state.cellSize);
  const buildMs = (performance.now() - t0).toFixed(1);

  document.getElementById('dataset-status').textContent =
    `${state.points.length.toLocaleString()} Greater LA OSM POIs · indexed in ${buildMs} ms`;

  drawBackgroundPois();
  renderBenchmarkControls();
  runLiveQuery();
}

boot();
