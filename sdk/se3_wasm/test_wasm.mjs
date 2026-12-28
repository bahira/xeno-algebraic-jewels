import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import { loadSe3Mitm } from './js/se3_mitm.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const OUT_JSON = path.resolve(__dirname, '../../results/se3_wasm_bench.json');

// Deterministic PRNG (Mulberry32)
function makeRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function jsCompose(a, b) {
  const aw = a[0], ax = a[1], ay = a[2], az = a[3];
  const bw = b[0], bx = b[1], by = b[2], bz = b[3];
  let qw = aw * bw - ax * bx - ay * by - az * bz;
  let qx = aw * bx + ax * bw + ay * bz - az * by;
  let qy = aw * by - ax * bz + ay * bw + az * bx;
  let qz = aw * bz + ax * by - ay * bx + az * bw;
  const inv = 1 / Math.hypot(qw, qx, qy, qz);
  qw *= inv; qx *= inv; qy *= inv; qz *= inv;
  const vx = b[4], vy = b[5], vz = b[6];
  const uvx = ay * vz - az * vy, uvy = az * vx - ax * vz, uvz = ax * vy - ay * vx;
  const uuvx = ay * uvz - az * uvy, uuvy = az * uvx - ax * uvz, uuvz = ax * uvy - ay * uvx;
  return [
    qw, qx, qy, qz,
    a[4] + vx + 2 * (aw * uvx + uuvx),
    a[5] + vy + 2 * (aw * uvy + uuvy),
    a[6] + vz + 2 * (aw * uvz + uuvz),
  ];
}

function jsDist(a, b, wR, wT) {
  let dot = Math.abs(a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3]);
  if (dot > 1) dot = 1;
  const dr = Math.sqrt(Math.max(0, 2 * (1 - dot)));
  const dt = Math.hypot(a[4]-b[4], a[5]-b[5], a[6]-b[6]);
  return wR * dr + wT * dt;
}

function genClusteredPoses(n, rng, nCenters = 16) {
  const centers = [];
  for (let c = 0; c < nCenters; c++) {
    centers.push([
      (rng() - 0.5) * 4.0, (rng() - 0.5) * 4.0, (rng() - 0.5) * 4.0,
      (rng() - 0.5) * 4.0, (rng() - 0.5) * 4.0, (rng() - 0.5) * 4.0,
    ]);
  }
  const out = [];
  for (let i = 0; i < n; i++) {
    const c = centers[i % nCenters];
    out.push([
      c[0] + (rng() - 0.5) * 0.18, c[1] + (rng() - 0.5) * 0.18, c[2] + (rng() - 0.5) * 0.18,
      c[3] + (rng() - 0.5) * 0.18, c[4] + (rng() - 0.5) * 0.18, c[5] + (rng() - 0.5) * 0.18,
    ]);
  }
  return out;
}

const wasm = await loadSe3Mitm();
assert.equal(wasm.imports.length, 0, `Expected 0 WASM imports, got ${wasm.imports.length}`);
console.log(`[WASM] loaded dist/se3_mitm.wasm (${wasm.byteSize} bytes, imports=${wasm.imports.length})`);

// Antipodal q ~ -q invariance test at theta = pi
const pPi = wasm.expTwist([Math.PI, 0, 0, 0.3, -0.2, 0.5]);
const pPiNeg = [-pPi[0], -pPi[1], -pPi[2], -pPi[3], pPi[4], pPi[5], pPi[6]];
const dAnti = wasm.dist(pPi, pPiNeg, 1.0, 1.0);
assert.ok(dAnti < 1e-14, `Antipodal distance failed: ${dAnti}`);
console.log(`[TEST] antipodal q ~ -q at theta=pi: dist=${dAnti.toExponential(2)} PASS`);

const rng = makeRng(0x5E312345);
const sizes = [256, 512, 1024];
const results = [];

for (const N of sizes) {
  const twA = genClusteredPoses(N, rng, Math.max(8, N / 16));
  const twB = genClusteredPoses(N, rng, Math.max(8, N / 16));
  const A = twA.map((x) => wasm.expTwist(x));
  const B = twB.map((x) => wasm.expTwist(x));

  const tb0 = performance.now();
  const idx = wasm.buildIndex(A, B, 16, 1.0, 1.0);
  const buildMs = performance.now() - tb0;

  const Q = 5;
  let wasmMs = 0, bfMs = 0, sumOpened = 0, totalBlk = 0, exactCnt = 0;
  for (let q = 0; q < Q; q++) {
    const ia = Math.floor(rng() * N);
    const ib = Math.floor(rng() * N);
    let tgt = jsCompose(A[ia], B[ib]);
    // Flip quaternion sign on odd queries to stress q ~ -q invariance
    if (q % 2 === 1) tgt = [-tgt[0], -tgt[1], -tgt[2], -tgt[3], tgt[4], tgt[5], tgt[6]];
    // Add tiny perturbation so search is non-trivial
    tgt[4] += 0.002; tgt[5] -= 0.001;

    const t0 = performance.now();
    const res = idx.query(tgt, 1.0, 1.0);
    wasmMs += performance.now() - t0;
    sumOpened += res.blocksOpened;
    totalBlk = res.blocksTotal;

    const tf0 = performance.now();
    let bfBest = Infinity, bfA = -1, bfB = -1;
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N; j++) {
        const d = jsDist(jsCompose(A[i], B[j]), tgt, 1.0, 1.0);
        if (d < bfBest) { bfBest = d; bfA = i; bfB = j; }
      }
    }
    bfMs += performance.now() - tf0;

    // Verify exact optimal pair (accounting for 1-ULP dot near 1.0 => sqrt(eps) ~ 1.5e-8 on chordal d_rot)
    const samePairDist = jsDist(jsCompose(A[res.bestA], B[res.bestB]), tgt, 1.0, 1.0);
    if (Math.abs(samePairDist - bfBest) < 1e-12 && Math.abs(res.bestDist - bfBest) < 1e-6) exactCnt++;
    else throw new Error(`Mismatch at N=${N} q=${q}: wasm=(${res.bestA},${res.bestB}) ${res.bestDist} vs bf=(${bfA},${bfB}) ${bfBest}`);
  }
  idx.dispose();

  const avgWasm = wasmMs / Q;
  const avgBf = bfMs / Q;
  const spd = avgBf / avgWasm;
  const avgOpen = sumOpened / Q;
  const openPct = (100 * avgOpen) / totalBlk;
  console.log(`[SE3-WASM ${N}^2=${(N*N).toLocaleString()}] ${spd.toFixed(1)}x vs JS-BF (${avgWasm.toFixed(3)} ms vs ${avgBf.toFixed(1)} ms) | ${avgOpen.toFixed(1)}/${totalBlk} blks (${openPct.toFixed(2)}%) | build=${buildMs.toFixed(1)} ms | exact=${exactCnt}/${Q}`);
  results.push({
    n_a: N, n_b: N, composed_poses: N * N, queries: Q,
    build_ms: Number(buildMs.toFixed(2)),
    wasm_avg_ms: Number(avgWasm.toFixed(4)),
    js_bf_avg_ms: Number(avgBf.toFixed(2)),
    speedup: Number(spd.toFixed(2)),
    avg_blocks_opened: Number(avgOpen.toFixed(2)),
    blocks_total: totalBlk,
    open_pct: Number(openPct.toFixed(3)),
    exact: exactCnt,
  });
}

fs.writeFileSync(OUT_JSON, JSON.stringify({
  wasm_path: 'sdk/se3_wasm/dist/se3_mitm.wasm',
  wasm_bytes: wasm.byteSize,
  wasm_imports: wasm.imports.length,
  antipodal_theta_pi_dist: dAnti,
  node_version: process.version,
  benchmarks: results,
}, null, 2) + '\n');
console.log(`[JSON] wrote ${OUT_JSON}`);
