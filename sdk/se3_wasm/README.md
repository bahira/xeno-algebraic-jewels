# `se3_mitm` — Freestanding 0-Import WASM + Unity C# & Godot 4 SDK

Certified non-commutative Meet-in-the-Middle inverse kinematics / pose-library search on **`SE(3)`**, operating natively on the double-cover quotient **`SO(3) = S^3 / Z_2`** (`q ~ -q`, zero discontinuity at `θ = π`).

- **WASM binary:** `dist/se3_mitm.wasm` (**30.8 KB**, **0 imports**, pure Rust `cdylib` with zero external crates)
- **Native desktop/mobile DLL/SO/dylib:** build with `cargo build --release` (same C-ABI exports!)
- **Exactness:** certified `d_rot_lb` + `d_trans_lb` (`||R_i - R_0||_op = 2 sin(θ/2)`) branch-and-bound — **0 false negatives** vs brute force.

## Build from source
```powershell
cargo build --target wasm32-unknown-unknown --release   # -> dist/se3_mitm.wasm (0 imports)
cargo build --release                                   # -> dist/se3_mitm.dll (native P/Invoke / FFI)
node test_wasm.mjs                                      # verifies 0 imports, q ~ -q, exact == JS BF
```

## Integration
- **Browser / Node.js:** `import { loadSe3Mitm } from './js/se3_mitm.mjs';`
- **Unity (Desktop/Mobile/WebGL):** copy `unity/Se3Mitm.cs` into `Assets/Scripts/`, copy `se3_mitm.dll`/`.so`/`.dylib` into `Assets/Plugins/`, and for WebGL copy `unity/Se3MitmWebGL.jslib` + `dist/se3_mitm.wasm` (initialize `window.__se3MitmWasm` via `WebAssembly.instantiateStreaming(fetch(...), {})`).
- **Godot 4 (Web & Native):** copy `godot/se3_mitm.gd` and `dist/se3_mitm.wasm` for HTML5/Web exports via `JavaScriptBridge`. For native desktop GDExtension, `godot/se3_mitm.gdextension` declares the expected `res://addons/se3_mitm/bin/` library paths (note: full GDExtension entry symbol `se3_mitm_godot_init` requires linking the Godot C API headers).

## License
MIT License.
