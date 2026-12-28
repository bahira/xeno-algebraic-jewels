//! se3_mitm — Freestanding 0-import WebAssembly & native C-ABI certified SE(3) MITM solver.
//!
//! Operates natively on the SO(3) double-cover quotient q ~ -q (zero discontinuity at theta = pi).
//! Zero external crate dependencies, zero WASM imports. MIT License.

use std::alloc::{alloc, dealloc, Layout};
use std::slice;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Se3 {
    pub q: [f64; 4], // [w, x, y, z] unit quaternion
    pub t: [f64; 3], // [tx, ty, tz]
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Se3QueryResult {
    pub best_a: i32,
    pub best_b: i32,
    pub blocks_opened: u32,
    pub blocks_total: u32,
    pub best_dist: f64,
}

pub struct Se3Index {
    n_a: usize,
    n_b: usize,
    block_sz: usize,
    nb_a: usize,
    nb_b: usize,
    // Reordered poses & original index maps
    a_poses: Vec<Se3>,
    b_poses: Vec<Se3>,
    a_orig: Vec<i32>,
    b_orig: Vec<i32>,
    // Block leaders and certified radii
    mu_a: Vec<Se3>,
    mu_b: Vec<Se3>,
    b_t_norm: Vec<f64>,
    ra_rot: Vec<f64>,
    ra_rotop: Vec<f64>,
    ra_trans: Vec<f64>,
    rb_rot: Vec<f64>,
    rb_trans: Vec<f64>,
}

#[inline]
fn q_norm(q: [f64; 4]) -> [f64; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if n2 <= 0.0 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let inv = 1.0 / n2.sqrt();
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

#[inline]
fn q_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#[inline]
fn q_rot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    // v + 2*w*(u x v) + 2*(u x (u x v))
    let uv = [
        q[2] * v[2] - q[3] * v[1],
        q[3] * v[0] - q[1] * v[2],
        q[1] * v[1] - q[2] * v[0],
    ];
    let uuv = [
        q[2] * uv[2] - q[3] * uv[1],
        q[3] * uv[0] - q[1] * uv[2],
        q[1] * uv[1] - q[2] * uv[0],
    ];
    [
        v[0] + 2.0 * (q[0] * uv[0] + uuv[0]),
        v[1] + 2.0 * (q[0] * uv[1] + uuv[1]),
        v[2] + 2.0 * (q[0] * uv[2] + uuv[2]),
    ]
}

#[inline]
fn q_dot_abs(a: [f64; 4], b: [f64; 4]) -> f64 {
    let d = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]).abs();
    if d > 1.0 { 1.0 } else { d }
}

#[inline]
fn d_rot_z2(a: [f64; 4], b: [f64; 4]) -> f64 {
    let d2 = 2.0 * (1.0 - q_dot_abs(a, b));
    if d2 > 0.0 { d2.sqrt() } else { 0.0 }
}

#[inline]
fn rot_op_diff(a: [f64; 4], b: [f64; 4]) -> f64 {
    let c = q_dot_abs(a, b);
    let s2 = 1.0 - c * c;
    if s2 > 0.0 { 2.0 * s2.sqrt() } else { 0.0 }
}

#[inline]
fn vec3_norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[inline]
fn d_trans(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn compose_impl(a: Se3, b: Se3) -> Se3 {
    let rt = q_rot(a.q, b.t);
    Se3 {
        q: q_norm(q_mul(a.q, b.q)),
        t: [a.t[0] + rt[0], a.t[1] + rt[1], a.t[2] + rt[2]],
    }
}

#[inline]
fn dist_impl(a: Se3, b: Se3, w_rot: f64, w_trans: f64) -> f64 {
    w_rot * d_rot_z2(a.q, b.q) + w_trans * d_trans(a.t, b.t)
}

#[inline]
fn exp_twist_impl(xi: [f64; 6]) -> Se3 {
    let w = [xi[0], xi[1], xi[2]];
    let v = [xi[3], xi[4], xi[5]];
    let th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    let th = th2.sqrt();
    let (q, c1, c2) = if th < 1e-8 {
        let q = q_norm([1.0 - 0.125 * th2, 0.5 * w[0], 0.5 * w[1], 0.5 * w[2]]);
        (q, 0.5 - th2 / 24.0, (1.0 / 6.0) - th2 / 120.0)
    } else {
        let half = 0.5 * th;
        let s = half.sin() / th;
        let q = q_norm([half.cos(), s * w[0], s * w[1], s * w[2]]);
        let c1 = (1.0 - th.cos()) / th2;
        let c2 = (th - th.sin()) / (th2 * th);
        (q, c1, c2)
    };
    let wv = [
        w[1] * v[2] - w[2] * v[1],
        w[2] * v[0] - w[0] * v[2],
        w[0] * v[1] - w[1] * v[0],
    ];
    let wwv = [
        w[1] * wv[2] - w[2] * wv[1],
        w[2] * wv[0] - w[0] * wv[2],
        w[0] * wv[1] - w[1] * wv[0],
    ];
    Se3 {
        q,
        t: [
            v[0] + c1 * wv[0] + c2 * wwv[0],
            v[1] + c1 * wv[1] + c2 * wwv[1],
            v[2] + c1 * wv[2] + c2 * wwv[2],
        ],
    }
}

fn greedy_cluster(poses: &[Se3], block_sz: usize, w_rot: f64, w_trans: f64) -> (Vec<Se3>, Vec<i32>) {
    let n = poses.len();
    let mut used = vec![false; n];
    let mut out_p = Vec::with_capacity(n);
    let mut out_idx = Vec::with_capacity(n);
    let mut cursor = 0usize;
    while out_p.len() < n {
        while cursor < n && used[cursor] {
            cursor += 1;
        }
        if cursor >= n {
            break;
        }
        let seed = cursor;
        used[seed] = true;
        let sp = poses[seed];
        out_p.push(sp);
        out_idx.push(seed as i32);
        let mut taken = 1usize;
        while taken < block_sz && out_p.len() < n {
            let mut best_i: Option<usize> = None;
            let mut best_d = f64::INFINITY;
            for i in 0..n {
                if !used[i] {
                    let d = dist_impl(sp, poses[i], w_rot, w_trans);
                    if d < best_d {
                        best_d = d;
                        best_i = Some(i);
                    }
                }
            }
            match best_i {
                Some(bi) => {
                    used[bi] = true;
                    out_p.push(poses[bi]);
                    out_idx.push(bi as i32);
                    taken += 1;
                }
                None => break,
            }
        }
    }
    (out_p, out_idx)
}

#[no_mangle]
pub unsafe extern "C" fn se3_alloc(bytes: usize) -> *mut u8 {
    if bytes == 0 {
        return std::ptr::null_mut();
    }
    let layout = match Layout::from_size_align(bytes, 8) {
        Ok(l) => l,
        Err(_) => return std::ptr::null_mut(),
    };
    alloc(layout)
}

#[no_mangle]
pub unsafe extern "C" fn se3_free(ptr: *mut u8, bytes: usize) {
    if ptr.is_null() || bytes == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(bytes, 8) {
        dealloc(ptr, layout);
    }
}

#[no_mangle]
pub unsafe extern "C" fn se3_exp_twist(xi_ptr: *const f64, out_ptr: *mut Se3) {
    let xi = slice::from_raw_parts(xi_ptr, 6);
    *out_ptr = exp_twist_impl([xi[0], xi[1], xi[2], xi[3], xi[4], xi[5]]);
}

#[no_mangle]
pub unsafe extern "C" fn se3_compose(a: *const Se3, b: *const Se3, out: *mut Se3) {
    *out = compose_impl(*a, *b);
}

#[no_mangle]
pub unsafe extern "C" fn se3_dist(a: *const Se3, b: *const Se3, w_rot: f64, w_trans: f64) -> f64 {
    dist_impl(*a, *b, w_rot, w_trans)
}

#[no_mangle]
pub unsafe extern "C" fn se3_index_build(
    a_ptr: *const Se3,
    n_a: usize,
    b_ptr: *const Se3,
    n_b: usize,
    block_sz: usize,
    w_rot: f64,
    w_trans: f64,
) -> *mut Se3Index {
    if a_ptr.is_null() || b_ptr.is_null() || n_a == 0 || n_b == 0 || block_sz == 0 {
        return std::ptr::null_mut();
    }
    let a_in = slice::from_raw_parts(a_ptr, n_a);
    let b_in = slice::from_raw_parts(b_ptr, n_b);

    let (a_poses, a_orig) = greedy_cluster(a_in, block_sz, w_rot, w_trans);
    let (b_poses, b_orig) = greedy_cluster(b_in, block_sz, w_rot, w_trans);

    let nb_a = (n_a + block_sz - 1) / block_sz;
    let nb_b = (n_b + block_sz - 1) / block_sz;

    let mut mu_a = Vec::with_capacity(nb_a);
    let mut ra_rot = Vec::with_capacity(nb_a);
    let mut ra_rotop = Vec::with_capacity(nb_a);
    let mut ra_trans = Vec::with_capacity(nb_a);

    let eps_scale = 1.0 + 1e-12;
    let eps_abs = 1e-12;

    for ba in 0..nb_a {
        let i0 = ba * block_sz;
        let i1 = (i0 + block_sz).min(n_a);
        let m = a_poses[i0];
        let mut mr = 0.0f64;
        let mut mo = 0.0f64;
        let mut mt = 0.0f64;
        for i in i0..i1 {
            let dr = d_rot_z2(a_poses[i].q, m.q);
            let ro = rot_op_diff(a_poses[i].q, m.q);
            let dt = d_trans(a_poses[i].t, m.t);
            if dr > mr { mr = dr; }
            if ro > mo { mo = ro; }
            if dt > mt { mt = dt; }
        }
        mu_a.push(m);
        ra_rot.push(mr * eps_scale + eps_abs);
        ra_rotop.push(mo * eps_scale + eps_abs);
        ra_trans.push(mt * eps_scale + eps_abs);
    }

    let mut mu_b = Vec::with_capacity(nb_b);
    let mut b_t_norm = Vec::with_capacity(nb_b);
    let mut rb_rot = Vec::with_capacity(nb_b);
    let mut rb_trans = Vec::with_capacity(nb_b);

    for bb in 0..nb_b {
        let j0 = bb * block_sz;
        let j1 = (j0 + block_sz).min(n_b);
        let m = b_poses[j0];
        let mut mr = 0.0f64;
        let mut mt = 0.0f64;
        for j in j0..j1 {
            let dr = d_rot_z2(b_poses[j].q, m.q);
            let dt = d_trans(b_poses[j].t, m.t);
            if dr > mr { mr = dr; }
            if dt > mt { mt = dt; }
        }
        mu_b.push(m);
        b_t_norm.push(vec3_norm(m.t));
        rb_rot.push(mr * eps_scale + eps_abs);
        rb_trans.push(mt * eps_scale + eps_abs);
    }

    Box::into_raw(Box::new(Se3Index {
        n_a,
        n_b,
        block_sz,
        nb_a,
        nb_b,
        a_poses,
        b_poses,
        a_orig,
        b_orig,
        mu_a,
        mu_b,
        b_t_norm,
        ra_rot,
        ra_rotop,
        ra_trans,
        rb_rot,
        rb_trans,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn se3_index_query(
    idx_ptr: *const Se3Index,
    tgt_ptr: *const Se3,
    w_rot: f64,
    w_trans: f64,
    out_ptr: *mut Se3QueryResult,
) {
    if idx_ptr.is_null() || tgt_ptr.is_null() || out_ptr.is_null() {
        return;
    }
    let idx = &*idx_ptr;
    let tgt = *tgt_ptr;
    let total_blk = idx.nb_a * idx.nb_b;
    let mut pairs: Vec<(f64, u32, u32)> = Vec::with_capacity(total_blk);

    for ba in 0..idx.nb_a {
        let ma = idx.mu_a[ba];
        let rar = idx.ra_rot[ba];
        let rao = idx.ra_rotop[ba];
        let rat = idx.ra_trans[ba];
        for bb in 0..idx.nb_b {
            let mb = idx.mu_b[bb];
            let mc = compose_impl(ma, mb);
            let mut dr = d_rot_z2(mc.q, tgt.q) - rar - idx.rb_rot[bb];
            if dr < 0.0 { dr = 0.0; }
            let mut dt = d_trans(mc.t, tgt.t) - rat - idx.rb_trans[bb] - rao * idx.b_t_norm[bb];
            if dt < 0.0 { dt = 0.0; }
            let lb = w_rot * dr + w_trans * dt;
            pairs.push((lb, ba as u32, bb as u32));
        }
    }

    pairs.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));

    let mut best_d = f64::INFINITY;
    let mut best_a = -1i32;
    let mut best_b = -1i32;
    let mut opened = 0u32;
    let bs = idx.block_sz;

    for &(lb, ba, bb) in &pairs {
        if lb > best_d + 1e-12 {
            break;
        }
        opened += 1;
        let i0 = (ba as usize) * bs;
        let i1 = (i0 + bs).min(idx.n_a);
        let j0 = (bb as usize) * bs;
        let j1 = (j0 + bs).min(idx.n_b);
        for i in i0..i1 {
            let pa = idx.a_poses[i];
            for j in j0..j1 {
                let c = compose_impl(pa, idx.b_poses[j]);
                let d = dist_impl(c, tgt, w_rot, w_trans);
                if d < best_d {
                    best_d = d;
                    best_a = idx.a_orig[i];
                    best_b = idx.b_orig[j];
                }
            }
        }
    }

    *out_ptr = Se3QueryResult {
        best_a,
        best_b,
        blocks_opened: opened,
        blocks_total: total_blk as u32,
        best_dist: best_d,
    };
}

#[no_mangle]
pub unsafe extern "C" fn se3_index_free(idx_ptr: *mut Se3Index) {
    if !idx_ptr.is_null() {
        drop(Box::from_raw(idx_ptr));
    }
}
