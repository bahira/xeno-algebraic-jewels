# se3_mitm.gd — Godot 4 GDScript wrapper for certified SE(3) MITM (modulo q ~ -q)
# Supports HTML5/Web exports directly via JavaScriptBridge + freestanding se3_mitm.wasm (0 imports).
# For native Desktop/Mobile exports, bind se3_mitm.dll / libse3_mitm.so via GDExtension (see se3_mitm.gdextension).
# MIT License.
class_name Se3Mitm
extends RefCounted

var _is_web: bool = OS.has_feature("web")
var _ready: bool = false

func load_wasm_web(wasm_url: String = "./se3_mitm.wasm") -> bool:
	if not _is_web:
		push_warning("load_wasm_web() is for Godot Web/HTML5 exports. On desktop, load the GDExtension library.")
		return false
	var js := """
	(async () => {
		const res = await fetch('%s');
		const bytes = await res.arrayBuffer();
		const { instance } = await WebAssembly.instantiate(bytes, {});
		window.__se3MitmWasm = instance.exports;
		return true;
	})()
	""" % wasm_url
	JavaScriptBridge.eval(js, true)
	_ready = true
	return true

func build_index_web(poses_a: PackedFloat64Array, poses_b: PackedFloat64Array, block_sz: int = 16, w_rot: float = 1.0, w_trans: float = 1.0) -> int:
	assert(_is_web and _ready, "Initialize WebAssembly module first with load_wasm_web().")
	var win := JavaScriptBridge.get_interface("window")
	var w := win.__se3MitmWasm
	var n_a: int = poses_a.size() / 7
	var n_b: int = poses_b.size() / 7
	var ptr_a: int = w.se3_alloc(n_a * 56)
	var ptr_b: int = w.se3_alloc(n_b * 56)
	JavaScriptBridge.eval("new Float64Array(window.__se3MitmWasm.memory.buffer, %d, %d).set(%s)" % [ptr_a, poses_a.size(), JSON.stringify(Array(poses_a))], true)
	JavaScriptBridge.eval("new Float64Array(window.__se3MitmWasm.memory.buffer, %d, %d).set(%s)" % [ptr_b, poses_b.size(), JSON.stringify(Array(poses_b))], true)
	var handle: int = w.se3_index_build(ptr_a, n_a, ptr_b, n_b, block_sz, w_rot, w_trans)
	w.se3_free(ptr_a, n_a * 56)
	w.se3_free(ptr_b, n_b * 56)
	return handle

func query_web(handle: int, target_pose7: PackedFloat64Array, w_rot: float = 1.0, w_trans: float = 1.0) -> Dictionary:
	assert(_is_web and _ready and target_pose7.size() == 7)
	var js := """
	(() => {
		const w = window.__se3MitmWasm;
		const pt = w.se3_alloc(56), pr = w.se3_alloc(24);
		new Float64Array(w.memory.buffer, pt, 7).set(%s);
		w.se3_index_query(%d, pt, %f, %f, pr);
		const i32 = new Int32Array(w.memory.buffer, pr, 2);
		const u32 = new Uint32Array(w.memory.buffer, pr + 8, 2);
		const f64 = new Float64Array(w.memory.buffer, pr + 16, 1);
		const out = { best_a: i32[0], best_b: i32[1], blocks_opened: u32[0], blocks_total: u32[1], best_dist: f64[0] };
		w.se3_free(pt, 56); w.se3_free(pr, 24);
		return JSON.stringify(out);
	})()
	""" % [JSON.stringify(Array(target_pose7)), handle, w_rot, w_trans]
	return JSON.parse_string(String(JavaScriptBridge.eval(js, true)))

func free_index_web(handle: int) -> void:
	if _is_web and _ready and handle != 0:
		JavaScriptBridge.get_interface("window").__se3MitmWasm.se3_index_free(handle)
