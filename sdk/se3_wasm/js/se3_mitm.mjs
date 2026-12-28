import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_WASM = path.resolve(__dirname, '../dist/se3_mitm.wasm');

export async function loadSe3Mitm(wasmPathOrBytes = DEFAULT_WASM) {
  const bytes = (wasmPathOrBytes instanceof Uint8Array || wasmPathOrBytes instanceof ArrayBuffer)
    ? wasmPathOrBytes
    : fs.readFileSync(wasmPathOrBytes);
  const mod = await WebAssembly.compile(bytes);
  const imports = WebAssembly.Module.imports(mod);
  const inst = await WebAssembly.instantiate(mod, {});
  const ex = inst.exports;

  const f64 = () => new Float64Array(ex.memory.buffer);
  const i32 = () => new Int32Array(ex.memory.buffer);
  const u32 = () => new Uint32Array(ex.memory.buffer);

  function writePoses(poses) {
    const n = poses.length;
    const byteLen = n * 56; // 7 * f64
    const ptr = ex.se3_alloc(byteLen);
    const view = new Float64Array(ex.memory.buffer, ptr, n * 7);
    for (let i = 0; i < n; i++) {
      const p = poses[i];
      const o = i * 7;
      view[o] = p[0]; view[o + 1] = p[1]; view[o + 2] = p[2]; view[o + 3] = p[3];
      view[o + 4] = p[4]; view[o + 5] = p[5]; view[o + 6] = p[6];
    }
    return { ptr, byteLen, n };
  }

  return {
    imports,
    byteSize: bytes.byteLength ?? bytes.length,
    expTwist(xi) {
      const pXi = ex.se3_alloc(48);
      const pOut = ex.se3_alloc(56);
      new Float64Array(ex.memory.buffer, pXi, 6).set(xi);
      ex.se3_exp_twist(pXi, pOut);
      const out = Array.from(new Float64Array(ex.memory.buffer, pOut, 7));
      ex.se3_free(pXi, 48);
      ex.se3_free(pOut, 56);
      return out;
    },
    compose(a, b) {
      const pA = ex.se3_alloc(56);
      const pB = ex.se3_alloc(56);
      const pO = ex.se3_alloc(56);
      new Float64Array(ex.memory.buffer, pA, 7).set(a);
      new Float64Array(ex.memory.buffer, pB, 7).set(b);
      ex.se3_compose(pA, pB, pO);
      const out = Array.from(new Float64Array(ex.memory.buffer, pO, 7));
      ex.se3_free(pA, 56); ex.se3_free(pB, 56); ex.se3_free(pO, 56);
      return out;
    },
    dist(a, b, wRot = 1.0, wTrans = 1.0) {
      const pA = ex.se3_alloc(56);
      const pB = ex.se3_alloc(56);
      new Float64Array(ex.memory.buffer, pA, 7).set(a);
      new Float64Array(ex.memory.buffer, pB, 7).set(b);
      const d = ex.se3_dist(pA, pB, wRot, wTrans);
      ex.se3_free(pA, 56); ex.se3_free(pB, 56);
      return d;
    },
    buildIndex(posesA, posesB, blockSz = 16, wRot = 1.0, wTrans = 1.0) {
      const bufA = writePoses(posesA);
      const bufB = writePoses(posesB);
      const handle = ex.se3_index_build(bufA.ptr, bufA.n, bufB.ptr, bufB.n, blockSz, wRot, wTrans);
      ex.se3_free(bufA.ptr, bufA.byteLen);
      ex.se3_free(bufB.ptr, bufB.byteLen);
      const pTgt = ex.se3_alloc(56);
      const pRes = ex.se3_alloc(24); // i32, i32, u32, u32, f64
      return {
        query(tgt, wR = wRot, wT = wTrans) {
          new Float64Array(ex.memory.buffer, pTgt, 7).set(tgt);
          ex.se3_index_query(handle, pTgt, wR, wT, pRes);
          const offI = pRes >> 2;
          const offF = (pRes + 16) >> 3;
          return {
            bestA: i32()[offI],
            bestB: i32()[offI + 1],
            blocksOpened: u32()[offI + 2],
            blocksTotal: u32()[offI + 3],
            bestDist: f64()[offF],
          };
        },
        dispose() {
          ex.se3_free(pTgt, 56);
          ex.se3_free(pRes, 24);
          ex.se3_index_free(handle);
        },
      };
    },
  };
}
