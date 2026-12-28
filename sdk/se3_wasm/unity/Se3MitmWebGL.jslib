// Se3MitmWebGL.jslib — Unity WebGL bridge to freestanding 0-import se3_mitm.wasm
// Place alongside Assets/StreamingAssets/se3_mitm.wasm. Call window.initSe3MitmWasm(url) before queries.
mergeInto(LibraryManager.library, {
  se3_exp_twist: function (xiPtr, outPtr) {
    var w = window.__se3MitmWasm;
    var px = w.se3_alloc(48), po = w.se3_alloc(56);
    new Float64Array(w.memory.buffer, px, 6).set(HEAPF64.subarray(xiPtr >> 3, (xiPtr >> 3) + 6));
    w.se3_exp_twist(px, po);
    HEAPF64.set(new Float64Array(w.memory.buffer, po, 7), outPtr >> 3);
    w.se3_free(px, 48); w.se3_free(po, 56);
  },
  se3_compose: function (aPtr, bPtr, outPtr) {
    var w = window.__se3MitmWasm;
    var pa = w.se3_alloc(56), pb = w.se3_alloc(56), po = w.se3_alloc(56);
    new Float64Array(w.memory.buffer, pa, 7).set(HEAPF64.subarray(aPtr >> 3, (aPtr >> 3) + 7));
    new Float64Array(w.memory.buffer, pb, 7).set(HEAPF64.subarray(bPtr >> 3, (bPtr >> 3) + 7));
    w.se3_compose(pa, pb, po);
    HEAPF64.set(new Float64Array(w.memory.buffer, po, 7), outPtr >> 3);
    w.se3_free(pa, 56); w.se3_free(pb, 56); w.se3_free(po, 56);
  },
  se3_dist: function (aPtr, bPtr, wRot, wTrans) {
    var w = window.__se3MitmWasm;
    var pa = w.se3_alloc(56), pb = w.se3_alloc(56);
    new Float64Array(w.memory.buffer, pa, 7).set(HEAPF64.subarray(aPtr >> 3, (aPtr >> 3) + 7));
    new Float64Array(w.memory.buffer, pb, 7).set(HEAPF64.subarray(bPtr >> 3, (bPtr >> 3) + 7));
    var d = w.se3_dist(pa, pb, wRot, wTrans);
    w.se3_free(pa, 56); w.se3_free(pb, 56);
    return d;
  },
  se3_index_build: function (aPtr, nA, bPtr, nB, blockSz, wRot, wTrans) {
    var w = window.__se3MitmWasm;
    var la = nA * 56, lb = nB * 56;
    var pa = w.se3_alloc(la), pb = w.se3_alloc(lb);
    new Uint8Array(w.memory.buffer, pa, la).set(HEAPU8.subarray(aPtr, aPtr + la));
    new Uint8Array(w.memory.buffer, pb, lb).set(HEAPU8.subarray(bPtr, bPtr + lb));
    var h = w.se3_index_build(pa, nA, pb, nB, blockSz, wRot, wTrans);
    w.se3_free(pa, la); w.se3_free(pb, lb);
    return h;
  },
  se3_index_query: function (handle, tgtPtr, wRot, wTrans, outPtr) {
    var w = window.__se3MitmWasm;
    var pt = w.se3_alloc(56), pr = w.se3_alloc(24);
    new Uint8Array(w.memory.buffer, pt, 56).set(HEAPU8.subarray(tgtPtr, tgtPtr + 56));
    w.se3_index_query(handle, pt, wRot, wTrans, pr);
    HEAPU8.set(new Uint8Array(w.memory.buffer, pr, 24), outPtr);
    w.se3_free(pt, 56); w.se3_free(pr, 24);
  },
  se3_index_free: function (handle) {
    window.__se3MitmWasm.se3_index_free(handle);
  }
});
