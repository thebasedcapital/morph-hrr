//! Zero-dependency pure-`std` Rust SIMD acceleration kernels for `morph-hrr`.
//!
//! All exported functions use `#[no_mangle] pub extern "C" fn` and are designed
//! to match the NumPy reference implementations to `< 1e-5` max abs diff.

#![allow(clippy::missing_safety_doc)]

use std::slice;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const EOS_TOKEN: usize = 256;
const ALPHABET_SIZE: usize = 257;
const Q4_MIN: f32 = -2.8;
const Q4_MAX: f32 = 2.8;
const Q4_STEP: f32 = (Q4_MAX - Q4_MIN) / 15.0;

// ---------------------------------------------------------------------------
// Internal SIMD & scalar primitives
// ---------------------------------------------------------------------------

#[inline(always)]
fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let res = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(res)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        let va0 = _mm256_loadu_ps(a.add(i));
        let vb0 = _mm256_loadu_ps(b.add(i));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

        let va1 = _mm256_loadu_ps(a.add(i + 8));
        let vb1 = _mm256_loadu_ps(b.add(i + 8));
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);

        let va2 = _mm256_loadu_ps(a.add(i + 16));
        let vb2 = _mm256_loadu_ps(b.add(i + 16));
        acc2 = _mm256_fmadd_ps(va2, vb2, acc2);

        let va3 = _mm256_loadu_ps(a.add(i + 24));
        let vb3 = _mm256_loadu_ps(b.add(i + 24));
        acc3 = _mm256_fmadd_ps(va3, vb3, acc3);

        i += 32;
    }
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.add(i));
        let vb = _mm256_loadu_ps(b.add(i));
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }
    let acc01 = _mm256_add_ps(acc0, acc1);
    let acc23 = _mm256_add_ps(acc2, acc3);
    let mut sum = hsum256_ps(_mm256_add_ps(acc01, acc23));
    while i < n {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    debug_assert_eq!(n, b.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        return unsafe { dot_f32_avx2(a.as_ptr(), b.as_ptr(), n) };
    }
    let mut sum = 0.0f32;
    for i in 0..n {
        sum += a[i] * b[i];
    }
    sum
}

#[inline]
fn norm_sq_f32(a: &[f32]) -> f32 {
    dot_f32(a, a)
}

#[inline]
fn norm_f32(a: &[f32]) -> f32 {
    norm_sq_f32(a).sqrt()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(alpha: f32, x: *const f32, y: *mut f32, n: usize) {
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 16 <= n {
        let vx0 = _mm256_loadu_ps(x.add(i));
        let vy0 = _mm256_loadu_ps(y.add(i));
        _mm256_storeu_ps(y.add(i), _mm256_fmadd_ps(va, vx0, vy0));

        let vx1 = _mm256_loadu_ps(x.add(i + 8));
        let vy1 = _mm256_loadu_ps(y.add(i + 8));
        _mm256_storeu_ps(y.add(i + 8), _mm256_fmadd_ps(va, vx1, vy1));

        i += 16;
    }
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(x.add(i));
        let vy = _mm256_loadu_ps(y.add(i));
        _mm256_storeu_ps(y.add(i), _mm256_fmadd_ps(va, vx, vy));
        i += 8;
    }
    while i < n {
        *y.add(i) += alpha * *x.add(i);
        i += 1;
    }
}

/// `y[i] += alpha * x[i]`
#[inline]
fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(n, y.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { axpy_f32_avx2(alpha, x.as_ptr(), y.as_mut_ptr(), n) };
        return;
    }
    for i in 0..n {
        y[i] += alpha * x[i];
    }
}

#[inline]
fn scale_f32(x: &mut [f32], scale: f32) {
    for v in x.iter_mut() {
        *v *= scale;
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: FWHT (power-of-2 + recursive power-of-2 block decomposition)
// ---------------------------------------------------------------------------

#[inline]
fn fwht_pow2_inplace(slice: &mut [f32], normalize: bool) {
    let n = slice.len();
    if n <= 1 {
        return;
    }
    if n == 2 {
        let a = slice[0];
        let b = slice[1];
        slice[0] = a + b;
        slice[1] = a - b;
        if normalize {
            let s = (0.5f32).sqrt();
            slice[0] *= s;
            slice[1] *= s;
        }
        return;
    }
    if n == 4 {
        let x0 = slice[0];
        let x1 = slice[1];
        let x2 = slice[2];
        let x3 = slice[3];
        let a0 = x0 + x1;
        let a1 = x0 - x1;
        let a2 = x2 + x3;
        let a3 = x2 - x3;
        slice[0] = a0 + a2;
        slice[1] = a1 + a3;
        slice[2] = a0 - a2;
        slice[3] = a1 - a3;
        if normalize {
            scale_f32(slice, 0.5);
        }
        return;
    }

    // Fused stride 1, 2, 4 pass in registers (n >= 8 and power of 2).
    for c in slice.chunks_exact_mut(8) {
        let x0 = c[0];
        let x1 = c[1];
        let x2 = c[2];
        let x3 = c[3];
        let x4 = c[4];
        let x5 = c[5];
        let x6 = c[6];
        let x7 = c[7];

        // stride 1
        let a0 = x0 + x1;
        let a1 = x0 - x1;
        let a2 = x2 + x3;
        let a3 = x2 - x3;
        let a4 = x4 + x5;
        let a5 = x4 - x5;
        let a6 = x6 + x7;
        let a7 = x6 - x7;

        // stride 2
        let b0 = a0 + a2;
        let b1 = a1 + a3;
        let b2 = a0 - a2;
        let b3 = a1 - a3;
        let b4 = a4 + a6;
        let b5 = a5 + a7;
        let b6 = a4 - a6;
        let b7 = a5 - a7;

        // stride 4
        c[0] = b0 + b4;
        c[1] = b1 + b5;
        c[2] = b2 + b6;
        c[3] = b3 + b7;
        c[4] = b0 - b4;
        c[5] = b1 - b5;
        c[6] = b2 - b6;
        c[7] = b3 - b7;
    }

    let mut stride = 8usize;
    while stride < n {
        for chunk in slice.chunks_exact_mut(2 * stride) {
            let (a, b) = chunk.split_at_mut(stride);
            for i in 0..stride {
                let va = a[i];
                let vb = b[i];
                a[i] = va + vb;
                b[i] = va - vb;
            }
        }
        stride <<= 1;
    }

    if normalize {
        let scale = 1.0f32 / (n as f32).sqrt();
        scale_f32(slice, scale);
    }
}

#[inline]
fn fwht_row_inplace(row: &mut [f32], normalize: bool) {
    let dim = row.len();
    if dim <= 1 {
        return;
    }
    if dim.is_power_of_two() {
        fwht_pow2_inplace(row, normalize);
        return;
    }
    let mut offset = 0usize;
    let mut rem = dim;
    while rem > 0 {
        let p = 1usize << (usize::BITS - 1 - rem.leading_zeros());
        fwht_pow2_inplace(&mut row[offset..offset + p], normalize);
        offset += p;
        rem -= p;
    }
}

#[no_mangle]
pub unsafe extern "C" fn mhrr_fwht_f32(data: *mut f32, rows: usize, dim: usize) {
    if data.is_null() || rows == 0 || dim <= 1 {
        return;
    }
    let total = rows * dim;
    let buf = slice::from_raw_parts_mut(data, total);
    for row in buf.chunks_exact_mut(dim) {
        fwht_row_inplace(row, true);
    }
}

#[no_mangle]
pub unsafe extern "C" fn mhrr_fwht_raw_f32(data: *mut f32, rows: usize, dim: usize) {
    if data.is_null() || rows == 0 || dim <= 1 {
        return;
    }
    let total = rows * dim;
    let buf = slice::from_raw_parts_mut(data, total);
    for row in buf.chunks_exact_mut(dim) {
        fwht_row_inplace(row, false);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Klartag-Hadamard mix / unmix (zero intermediate allocations)
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn mhrr_mix_f32(
    data: *mut f32,
    s1: *const f32,
    s2: *const f32,
    rows: usize,
    dim: usize,
) {
    if data.is_null() || s1.is_null() || s2.is_null() || rows == 0 || dim == 0 {
        return;
    }
    let buf = slice::from_raw_parts_mut(data, rows * dim);
    let s1_sl = slice::from_raw_parts(s1, dim);
    let s2_sl = slice::from_raw_parts(s2, dim);
    let is_pow2 = dim.is_power_of_two();
    let shift = dim / 3;

    for row in buf.chunks_exact_mut(dim) {
        for i in 0..dim {
            row[i] *= s1_sl[i];
        }
        fwht_row_inplace(row, true);
        if !is_pow2 && shift > 0 {
            row.rotate_right(shift);
        }
        for i in 0..dim {
            row[i] *= s2_sl[i];
        }
        fwht_row_inplace(row, true);
    }
}

#[no_mangle]
pub unsafe extern "C" fn mhrr_unmix_f32(
    data: *mut f32,
    s1: *const f32,
    s2: *const f32,
    rows: usize,
    dim: usize,
) {
    if data.is_null() || s1.is_null() || s2.is_null() || rows == 0 || dim == 0 {
        return;
    }
    let buf = slice::from_raw_parts_mut(data, rows * dim);
    let s1_sl = slice::from_raw_parts(s1, dim);
    let s2_sl = slice::from_raw_parts(s2, dim);
    let is_pow2 = dim.is_power_of_two();
    let shift = dim / 3;

    for row in buf.chunks_exact_mut(dim) {
        fwht_row_inplace(row, true);
        for i in 0..dim {
            row[i] *= s2_sl[i];
        }
        if !is_pow2 && shift > 0 {
            row.rotate_left(shift);
        }
        fwht_row_inplace(row, true);
        for i in 0..dim {
            row[i] *= s1_sl[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: 2x2 block-orthogonal rotation
// ---------------------------------------------------------------------------

#[inline]
unsafe fn block2_rotate_row_ptr(
    x: *const f32,
    c: *const f32,
    s: *const f32,
    out: *mut f32,
    dim: usize,
    neg_sin: bool,
) {
    let pairs = dim / 2;
    let sin_sign = if neg_sin { -1.0f32 } else { 1.0f32 };

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && pairs >= 8 {
        block2_rotate_row_avx2(x, c, s, out, dim, neg_sin);
        return;
    }

    for k in 0..pairs {
        let e = *x.add(2 * k);
        let o = *x.add(2 * k + 1);
        let cv = *c.add(k);
        let sv = *s.add(k) * sin_sign;
        *out.add(2 * k) = cv * e - sv * o;
        *out.add(2 * k + 1) = sv * e + cv * o;
    }
    if dim % 2 == 1 {
        *out.add(dim - 1) = *x.add(dim - 1);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn block2_rotate_row_avx2(
    x: *const f32,
    c: *const f32,
    s: *const f32,
    out: *mut f32,
    dim: usize,
    neg_sin: bool,
) {
    let pairs = dim / 2;
    // Deinterleave permute indices: [0, 2, 4, 6, 1, 3, 5, 7]
    let deint_idx = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    let sign_mask = if neg_sin {
        _mm256_set1_ps(-1.0)
    } else {
        _mm256_set1_ps(1.0)
    };

    let mut k = 0usize;
    while k + 8 <= pairs {
        // Load 16 floats: 8 pairs (e0, o0, e1, o1, ...)
        let v0 = _mm256_loadu_ps(x.add(2 * k)); // e0 o0 e1 o1 e2 o2 e3 o3
        let v1 = _mm256_loadu_ps(x.add(2 * k + 8)); // e4 o4 e5 o5 e6 o6 e7 o7
        // Within 128-bit lanes: shuffleps(v0, v1, 0x88) -> [e0, e1, e4, e5 | e2, e3, e6, e7]
        let evens_p = _mm256_shuffle_ps(v0, v1, 0x88);
        let odds_p = _mm256_shuffle_ps(v0, v1, 0xDD);
        // Fix lane ordering with permutevar8x32 -> [e0, e1, e2, e3, e4, e5, e6, e7]
        let perm_fix = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
        let evens = _mm256_permutevar8x32_ps(evens_p, perm_fix);
        let odds = _mm256_permutevar8x32_ps(odds_p, perm_fix);

        let cv = _mm256_loadu_ps(c.add(k));
        let mut sv = _mm256_loadu_ps(s.add(k));
        if neg_sin {
            sv = _mm256_mul_ps(sv, sign_mask);
        }

        // out_e = cv * evens - sv * odds
        // out_o = sv * evens + cv * odds
        let out_e = _mm256_fmsub_ps(cv, evens, _mm256_mul_ps(sv, odds));
        let out_o = _mm256_fmadd_ps(sv, evens, _mm256_mul_ps(cv, odds));

        // Re-interleave (out_e, out_o):
        let lo = _mm256_unpacklo_ps(out_e, out_o); // e0 o0 e1 o1 | e4 o4 e5 o5
        let hi = _mm256_unpackhi_ps(out_e, out_o); // e2 o2 e3 o3 | e6 o6 e7 o7
        let r0 = _mm256_permute2f128_ps(lo, hi, 0x20); // e0 o0 e1 o1 e2 o2 e3 o3
        let r1 = _mm256_permute2f128_ps(lo, hi, 0x31); // e4 o4 e5 o5 e6 o6 e7 o7

        _mm256_storeu_ps(out.add(2 * k), r0);
        _mm256_storeu_ps(out.add(2 * k + 8), r1);

        k += 8;
    }
    let _ = deint_idx;
    let sin_sign = if neg_sin { -1.0f32 } else { 1.0f32 };
    while k < pairs {
        let e = *x.add(2 * k);
        let o = *x.add(2 * k + 1);
        let cv = *c.add(k);
        let sv = *s.add(k) * sin_sign;
        *out.add(2 * k) = cv * e - sv * o;
        *out.add(2 * k + 1) = sv * e + cv * o;
        k += 1;
    }
    if dim % 2 == 1 {
        *out.add(dim - 1) = *x.add(dim - 1);
    }
}

#[no_mangle]
pub unsafe extern "C" fn mhrr_block2_rotate_f32(
    x: *const f32,
    cos_t: *const f32,
    sin_t: *const f32,
    out: *mut f32,
    rows: usize,
    dim: usize,
) {
    if x.is_null() || cos_t.is_null() || sin_t.is_null() || out.is_null() || rows == 0 || dim == 0
    {
        return;
    }
    let pairs = dim / 2;
    if pairs == 0 {
        std::ptr::copy(x, out, rows * dim);
        return;
    }
    for r in 0..rows {
        block2_rotate_row_ptr(
            x.add(r * dim),
            cos_t.add(r * pairs),
            sin_t.add(r * pairs),
            out.add(r * dim),
            dim,
            false,
        );
    }
}

#[no_mangle]
pub unsafe extern "C" fn mhrr_block2_rotate_broadcast_f32(
    x: *const f32,
    cos_t: *const f32,
    sin_t: *const f32,
    out: *mut f32,
    rows: usize,
    dim: usize,
) {
    if x.is_null() || cos_t.is_null() || sin_t.is_null() || out.is_null() || rows == 0 || dim == 0
    {
        return;
    }
    let pairs = dim / 2;
    if pairs == 0 {
        std::ptr::copy(x, out, rows * dim);
        return;
    }
    for r in 0..rows {
        block2_rotate_row_ptr(x.add(r * dim), cos_t, sin_t, out.add(r * dim), dim, false);
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: Shift-equivariant byte sequence encoder
// ---------------------------------------------------------------------------

#[inline]
unsafe fn accumulate_rotated_scaled(
    src: *const f32,
    c: *const f32,
    s: *const f32,
    weight: f32,
    dst: *mut f32,
    dim: usize,
) {
    let pairs = dim / 2;
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && pairs >= 8 {
        accumulate_rotated_scaled_avx2(src, c, s, weight, dst, dim);
        return;
    }
    for k in 0..pairs {
        let e = *src.add(2 * k);
        let o = *src.add(2 * k + 1);
        let cv = *c.add(k);
        let sv = *s.add(k);
        *dst.add(2 * k) += weight * (cv * e - sv * o);
        *dst.add(2 * k + 1) += weight * (sv * e + cv * o);
    }
    if dim % 2 == 1 {
        *dst.add(dim - 1) += weight * *src.add(dim - 1);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn accumulate_rotated_scaled_avx2(
    src: *const f32,
    c: *const f32,
    s: *const f32,
    weight: f32,
    dst: *mut f32,
    dim: usize,
) {
    let pairs = dim / 2;
    let perm_fix = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    let vw = _mm256_set1_ps(weight);
    let mut k = 0usize;
    while k + 8 <= pairs {
        let v0 = _mm256_loadu_ps(src.add(2 * k));
        let v1 = _mm256_loadu_ps(src.add(2 * k + 8));
        let evens = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(v0, v1, 0x88), perm_fix);
        let odds = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(v0, v1, 0xDD), perm_fix);

        let cv = _mm256_loadu_ps(c.add(k));
        let sv = _mm256_loadu_ps(s.add(k));

        let out_e = _mm256_mul_ps(vw, _mm256_fmsub_ps(cv, evens, _mm256_mul_ps(sv, odds)));
        let out_o = _mm256_mul_ps(vw, _mm256_fmadd_ps(sv, evens, _mm256_mul_ps(cv, odds)));

        let lo = _mm256_unpacklo_ps(out_e, out_o);
        let hi = _mm256_unpackhi_ps(out_e, out_o);
        let r0 = _mm256_permute2f128_ps(lo, hi, 0x20);
        let r1 = _mm256_permute2f128_ps(lo, hi, 0x31);

        let d0 = _mm256_loadu_ps(dst.add(2 * k));
        let d1 = _mm256_loadu_ps(dst.add(2 * k + 8));
        _mm256_storeu_ps(dst.add(2 * k), _mm256_add_ps(d0, r0));
        _mm256_storeu_ps(dst.add(2 * k + 8), _mm256_add_ps(d1, r1));

        k += 8;
    }
    while k < pairs {
        let e = *src.add(2 * k);
        let o = *src.add(2 * k + 1);
        let cv = *c.add(k);
        let sv = *s.add(k);
        *dst.add(2 * k) += weight * (cv * e - sv * o);
        *dst.add(2 * k + 1) += weight * (sv * e + cv * o);
        k += 1;
    }
    if dim % 2 == 1 {
        *dst.add(dim - 1) += weight * *src.add(dim - 1);
    }
}

#[no_mangle]
pub unsafe extern "C" fn mhrr_encode_bytes_f32(
    data_ptr: *const u8,
    data_len: usize,
    codebook: *const f32,
    cos_table: *const f32,
    sin_table: *const f32,
    eos_weight: f32,
    slot_dim: usize,
    out: *mut f32,
) {
    if codebook.is_null() || cos_table.is_null() || sin_table.is_null() || out.is_null() || slot_dim == 0
    {
        return;
    }
    if data_len > 0 && data_ptr.is_null() {
        return;
    }

    let out_sl = slice::from_raw_parts_mut(out, slot_dim);
    out_sl.fill(0.0);

    let pairs = slot_dim / 2;
    if data_len > 0 {
        let bytes = slice::from_raw_parts(data_ptr, data_len);
        for (pos, &b) in bytes.iter().enumerate() {
            let sym = b as usize;
            let src = codebook.add(sym * slot_dim);
            let c = cos_table.add(pos * pairs);
            let s = sin_table.add(pos * pairs);
            accumulate_rotated_scaled(src, c, s, 1.0, out, slot_dim);
        }
    }

    // EOS token at position data_len with eos_weight.
    let eos_src = codebook.add(EOS_TOKEN * slot_dim);
    let eos_c = cos_table.add(data_len * pairs);
    let eos_s = sin_table.add(data_len * pairs);
    accumulate_rotated_scaled(eos_src, eos_c, eos_s, eos_weight, out, slot_dim);

    // l2_normalize with eps = 1e-6 matching backends.l2_normalize
    let sum_sq = norm_sq_f32(out_sl);
    let inv_denom = 1.0f32 / (sum_sq + 1e-6f32).sqrt();
    scale_f32(out_sl, inv_denom);
}

// ---------------------------------------------------------------------------
// Kernel 5: Lossless Peel-Off OMP + MGS + 1-opt LS Decoder
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_rot_codebook_avx2(
    rot: *const f32,
    n_pos: usize,
    codebook: *const f32,
    n_syms: usize,
    dim: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // Compute out[r * out_stride + s] = dot(rot[r, 0..dim], codebook[s, 0..dim])
    // Tiled 3 rows of rot x 4 rows of codebook (12 YMM accumulators).
    let mut r = 0usize;
    while r + 3 <= n_pos {
        let r0 = rot.add(r * dim);
        let r1 = rot.add((r + 1) * dim);
        let r2 = rot.add((r + 2) * dim);
        let mut s = 0usize;
        while s + 4 <= n_syms {
            let c0 = codebook.add(s * dim);
            let c1 = codebook.add((s + 1) * dim);
            let c2 = codebook.add((s + 2) * dim);
            let c3 = codebook.add((s + 3) * dim);

            let mut a00 = _mm256_setzero_ps();
            let mut a01 = _mm256_setzero_ps();
            let mut a02 = _mm256_setzero_ps();
            let mut a03 = _mm256_setzero_ps();
            let mut a10 = _mm256_setzero_ps();
            let mut a11 = _mm256_setzero_ps();
            let mut a12 = _mm256_setzero_ps();
            let mut a13 = _mm256_setzero_ps();
            let mut a20 = _mm256_setzero_ps();
            let mut a21 = _mm256_setzero_ps();
            let mut a22 = _mm256_setzero_ps();
            let mut a23 = _mm256_setzero_ps();

            let mut k = 0usize;
            while k + 8 <= dim {
                let vr0 = _mm256_loadu_ps(r0.add(k));
                let vr1 = _mm256_loadu_ps(r1.add(k));
                let vr2 = _mm256_loadu_ps(r2.add(k));

                let vc0 = _mm256_loadu_ps(c0.add(k));
                a00 = _mm256_fmadd_ps(vr0, vc0, a00);
                a10 = _mm256_fmadd_ps(vr1, vc0, a10);
                a20 = _mm256_fmadd_ps(vr2, vc0, a20);

                let vc1 = _mm256_loadu_ps(c1.add(k));
                a01 = _mm256_fmadd_ps(vr0, vc1, a01);
                a11 = _mm256_fmadd_ps(vr1, vc1, a11);
                a21 = _mm256_fmadd_ps(vr2, vc1, a21);

                let vc2 = _mm256_loadu_ps(c2.add(k));
                a02 = _mm256_fmadd_ps(vr0, vc2, a02);
                a12 = _mm256_fmadd_ps(vr1, vc2, a12);
                a22 = _mm256_fmadd_ps(vr2, vc2, a22);

                let vc3 = _mm256_loadu_ps(c3.add(k));
                a03 = _mm256_fmadd_ps(vr0, vc3, a03);
                a13 = _mm256_fmadd_ps(vr1, vc3, a13);
                a23 = _mm256_fmadd_ps(vr2, vc3, a23);

                k += 8;
            }

            let mut t00 = hsum256_ps(a00);
            let mut t01 = hsum256_ps(a01);
            let mut t02 = hsum256_ps(a02);
            let mut t03 = hsum256_ps(a03);
            let mut t10 = hsum256_ps(a10);
            let mut t11 = hsum256_ps(a11);
            let mut t12 = hsum256_ps(a12);
            let mut t13 = hsum256_ps(a13);
            let mut t20 = hsum256_ps(a20);
            let mut t21 = hsum256_ps(a21);
            let mut t22 = hsum256_ps(a22);
            let mut t23 = hsum256_ps(a23);

            while k < dim {
                let vr0 = *r0.add(k);
                let vr1 = *r1.add(k);
                let vr2 = *r2.add(k);
                let vc0 = *c0.add(k);
                let vc1 = *c1.add(k);
                let vc2 = *c2.add(k);
                let vc3 = *c3.add(k);
                t00 += vr0 * vc0;
                t01 += vr0 * vc1;
                t02 += vr0 * vc2;
                t03 += vr0 * vc3;
                t10 += vr1 * vc0;
                t11 += vr1 * vc1;
                t12 += vr1 * vc2;
                t13 += vr1 * vc3;
                t20 += vr2 * vc0;
                t21 += vr2 * vc1;
                t22 += vr2 * vc2;
                t23 += vr2 * vc3;
                k += 1;
            }

            *out.add(r * out_stride + s) = t00;
            *out.add(r * out_stride + s + 1) = t01;
            *out.add(r * out_stride + s + 2) = t02;
            *out.add(r * out_stride + s + 3) = t03;

            *out.add((r + 1) * out_stride + s) = t10;
            *out.add((r + 1) * out_stride + s + 1) = t11;
            *out.add((r + 1) * out_stride + s + 2) = t12;
            *out.add((r + 1) * out_stride + s + 3) = t13;

            *out.add((r + 2) * out_stride + s) = t20;
            *out.add((r + 2) * out_stride + s + 1) = t21;
            *out.add((r + 2) * out_stride + s + 2) = t22;
            *out.add((r + 2) * out_stride + s + 3) = t23;

            s += 4;
        }
        while s < n_syms {
            let cs = codebook.add(s * dim);
            *out.add(r * out_stride + s) = dot_f32_avx2(r0, cs, dim);
            *out.add((r + 1) * out_stride + s) = dot_f32_avx2(r1, cs, dim);
            *out.add((r + 2) * out_stride + s) = dot_f32_avx2(r2, cs, dim);
            s += 1;
        }
        r += 3;
    }
    while r < n_pos {
        let rr = rot.add(r * dim);
        let mut s = 0usize;
        while s + 4 <= n_syms {
            let c0 = codebook.add(s * dim);
            let c1 = codebook.add((s + 1) * dim);
            let c2 = codebook.add((s + 2) * dim);
            let c3 = codebook.add((s + 3) * dim);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut k = 0usize;
            while k + 8 <= dim {
                let vr = _mm256_loadu_ps(rr.add(k));
                a0 = _mm256_fmadd_ps(vr, _mm256_loadu_ps(c0.add(k)), a0);
                a1 = _mm256_fmadd_ps(vr, _mm256_loadu_ps(c1.add(k)), a1);
                a2 = _mm256_fmadd_ps(vr, _mm256_loadu_ps(c2.add(k)), a2);
                a3 = _mm256_fmadd_ps(vr, _mm256_loadu_ps(c3.add(k)), a3);
                k += 8;
            }
            let mut t0 = hsum256_ps(a0);
            let mut t1 = hsum256_ps(a1);
            let mut t2 = hsum256_ps(a2);
            let mut t3 = hsum256_ps(a3);
            while k < dim {
                let vr = *rr.add(k);
                t0 += vr * *c0.add(k);
                t1 += vr * *c1.add(k);
                t2 += vr * *c2.add(k);
                t3 += vr * *c3.add(k);
                k += 1;
            }
            *out.add(r * out_stride + s) = t0;
            *out.add(r * out_stride + s + 1) = t1;
            *out.add(r * out_stride + s + 2) = t2;
            *out.add(r * out_stride + s + 3) = t3;
            s += 4;
        }
        while s < n_syms {
            *out.add(r * out_stride + s) = dot_f32_avx2(rr, codebook.add(s * dim), dim);
            s += 1;
        }
        r += 1;
    }
}

/// Compute `rot[i] = P(-positions[i]) @ vec` and `scores[i, 0..n_syms] = rot[i] @ codebook[:n_syms].T`.
unsafe fn batch_scores_positions(
    vec: &[f32],
    positions: &[usize],
    n_syms: usize,
    codebook: *const f32,
    cos_table: *const f32,
    sin_table: *const f32,
    dim: usize,
    rot_scratch: &mut Vec<f32>,
    scores_out: &mut Vec<f32>,
) {
    let n_pos = positions.len();
    if n_pos == 0 {
        return;
    }
    let pairs = dim / 2;
    rot_scratch.resize(n_pos * dim, 0.0);
    scores_out.resize(n_pos * n_syms, 0.0);

    for (idx, &p) in positions.iter().enumerate() {
        block2_rotate_row_ptr(
            vec.as_ptr(),
            cos_table.add(p * pairs),
            sin_table.add(p * pairs),
            rot_scratch.as_mut_ptr().add(idx * dim),
            dim,
            true,
        );
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        matmul_rot_codebook_avx2(
            rot_scratch.as_ptr(),
            n_pos,
            codebook,
            n_syms,
            dim,
            scores_out.as_mut_ptr(),
            n_syms,
        );
        return;
    }

    for r in 0..n_pos {
        let rr = &rot_scratch[r * dim..(r + 1) * dim];
        for s in 0..n_syms {
            let cs = slice::from_raw_parts(codebook.add(s * dim), dim);
            scores_out[r * n_syms + s] = dot_f32(rr, cs);
        }
    }
}

/// Argmax of `dot(rot(vec, -pos), codebook[0..256])` (single position, byte symbols 0..255).
unsafe fn best_byte_for_pos(
    vec: &[f32],
    pos: usize,
    codebook: *const f32,
    cos_table: *const f32,
    sin_table: *const f32,
    dim: usize,
    rot_buf: &mut [f32],
    scores_buf: &mut [f32],
) -> usize {
    let pairs = dim / 2;
    block2_rotate_row_ptr(
        vec.as_ptr(),
        cos_table.add(pos * pairs),
        sin_table.add(pos * pairs),
        rot_buf.as_mut_ptr(),
        dim,
        true,
    );

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        matmul_rot_codebook_avx2(
            rot_buf.as_ptr(),
            1,
            codebook,
            EOS_TOKEN,
            dim,
            scores_buf.as_mut_ptr(),
            EOS_TOKEN,
        );
    } else {
        for s in 0..EOS_TOKEN {
            let cs = slice::from_raw_parts(codebook.add(s * dim), dim);
            scores_buf[s] = dot_f32(rot_buf, cs);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        for s in 0..EOS_TOKEN {
            let cs = slice::from_raw_parts(codebook.add(s * dim), dim);
            scores_buf[s] = dot_f32(rot_buf, cs);
        }
    }

    let mut best_s = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (s, &v) in scores_buf[..EOS_TOKEN].iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_s = s;
        }
    }
    best_s
}

/// Jacobi eigendecomposition fallback for rank-deficient `lstsq(A^T, b)` (`m x m` Gram matrix).
fn solve_lstsq_jacobi_gram(
    a_rows: &[f32],
    m: usize,
    d: usize,
    b: &[f32],
    coeffs_out: &mut [f32],
) {
    let mut g = vec![0.0f64; m * m];
    let mut v = vec![0.0f64; m * m];
    let mut rhs = vec![0.0f64; m];

    for i in 0..m {
        v[i * m + i] = 1.0;
        let ri = &a_rows[i * d..(i + 1) * d];
        rhs[i] = dot_f32(ri, b) as f64;
        for j in i..m {
            let rj = &a_rows[j * d..(j + 1) * d];
            let val = dot_f32(ri, rj) as f64;
            g[i * m + j] = val;
            g[j * m + i] = val;
        }
    }

    // Symmetric Jacobi rotations
    for _sweep in 0..50 {
        let mut max_off = 0.0f64;
        for p in 0..m {
            for q in (p + 1)..m {
                let gpq = g[p * m + q];
                let apq = gpq.abs();
                if apq > max_off {
                    max_off = apq;
                }
                if apq <= 1e-12 {
                    continue;
                }
                let gpp = g[p * m + p];
                let gqq = g[q * m + q];
                let tau = (gqq - gpp) / (2.0 * gpq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                g[p * m + p] = gpp - t * gpq;
                g[q * m + q] = gqq + t * gpq;
                g[p * m + q] = 0.0;
                g[q * m + p] = 0.0;

                for r in 0..m {
                    if r != p && r != q {
                        let grp = g[r * m + p];
                        let grq = g[r * m + q];
                        g[r * m + p] = c * grp - s * grq;
                        g[p * m + r] = g[r * m + p];
                        g[r * m + q] = s * grp + c * grq;
                        g[q * m + r] = g[r * m + q];
                    }
                    let vrp = v[r * m + p];
                    let vrq = v[r * m + q];
                    v[r * m + p] = c * vrp - s * vrq;
                    v[r * m + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= 1e-11 {
            break;
        }
    }

    let mut max_eig = 0.0f64;
    for i in 0..m {
        if g[i * m + i] > max_eig {
            max_eig = g[i * m + i];
        }
    }
    let thresh = 1e-6 * max_eig.max(1e-12);
    let mut z = vec![0.0f64; m];
    for k in 0..m {
        let lam = g[k * m + k];
        if lam > thresh {
            let mut vt_rhs = 0.0f64;
            for r in 0..m {
                vt_rhs += v[r * m + k] * rhs[r];
            }
            z[k] = vt_rhs / lam;
        }
    }
    for r in 0..m {
        let mut val = 0.0f64;
        for k in 0..m {
            val += v[r * m + k] * z[k];
        }
        coeffs_out[r] = val as f32;
    }
}

/// Solve `min_c || A^T c - b ||_2`, where `a_rows` is row-major `(m, d)`.
fn solve_lstsq(
    a_rows: &[f32],
    m: usize,
    d: usize,
    b: &[f32],
    coeffs_out: &mut [f32],
    q_scratch: &mut Vec<f32>,
    r_scratch: &mut Vec<f32>,
) {
    if m == 0 {
        return;
    }
    if m > d {
        solve_lstsq_jacobi_gram(a_rows, m, d, b, coeffs_out);
        return;
    }

    q_scratch.resize(m * d, 0.0);
    q_scratch[..m * d].copy_from_slice(&a_rows[..m * d]);
    r_scratch.resize(m * m, 0.0);
    r_scratch[..m * m].fill(0.0);

    for i in 0..m {
        for _pass in 0..2 {
            for j in 0..i {
                let (qj, qi) = q_scratch.split_at_mut(i * d);
                let qj_row = &qj[j * d..(j + 1) * d];
                let qi_row = &mut qi[..d];
                let proj = dot_f32(qj_row, qi_row);
                r_scratch[j * m + i] += proj;
                axpy_f32(-proj, qj_row, qi_row);
            }
        }
        let qi_row = &mut q_scratch[i * d..(i + 1) * d];
        let nrm = norm_f32(qi_row);
        if nrm <= 1e-5 {
            solve_lstsq_jacobi_gram(a_rows, m, d, b, coeffs_out);
            return;
        }
        r_scratch[i * m + i] = nrm;
        scale_f32(qi_row, 1.0 / nrm);
    }

    // y[i] = dot(Q[i], b), then back-substitute R * c = y
    for i in (0..m).rev() {
        let qi_row = &q_scratch[i * d..(i + 1) * d];
        let mut rhs = dot_f32(qi_row, b);
        for j in (i + 1)..m {
            rhs -= r_scratch[i * m + j] * coeffs_out[j];
        }
        coeffs_out[i] = rhs / r_scratch[i * m + i];
    }
}

struct OmpWorkspace {
    rot: Vec<f32>,
    scores: Vec<f32>,
    q_scratch: Vec<f32>,
    r_scratch: Vec<f32>,
    a_known: Vec<f32>,
    c_known: Vec<f32>,
    a_seq: Vec<f32>,
    coeffs: Vec<f32>,
    res: Vec<f32>,
    target_p: Vec<f32>,
    rot_single: Vec<f32>,
    scores_single: Vec<f32>,
}

impl OmpWorkspace {
    fn new(dim: usize) -> Self {
        Self {
            rot: Vec::new(),
            scores: Vec::new(),
            q_scratch: Vec::new(),
            r_scratch: Vec::new(),
            a_known: Vec::new(),
            c_known: Vec::new(),
            a_seq: Vec::new(),
            coeffs: Vec::new(),
            res: Vec::new(),
            target_p: Vec::new(),
            rot_single: vec![0.0; dim],
            scores_single: vec![0.0; EOS_TOKEN],
        }
    }
}

unsafe fn fit_and_polish_for_length(
    r0: &[f32],
    length: usize,
    initial_map: Option<&[Option<usize>]>,
    codebook: *const f32,
    cos_table: *const f32,
    sin_table: *const f32,
    dim: usize,
    ws: &mut OmpWorkspace,
) -> (Vec<u8>, f32) {
    let pairs = dim / 2;
    let m = length + 1;
    let mut seq = vec![0usize; m];
    seq[length] = EOS_TOKEN;

    // Known atoms: EOS at `length`, plus any non-EOS symbols from initial_map
    ws.a_known.clear();
    ws.a_known.resize(dim, 0.0);
    block2_rotate_row_ptr(
        codebook.add(EOS_TOKEN * dim),
        cos_table.add(length * pairs),
        sin_table.add(length * pairs),
        ws.a_known.as_mut_ptr(),
        dim,
        false,
    );
    let mut n_known = 1usize;
    let mut missing: Vec<usize> = Vec::with_capacity(length);

    for p in 0..length {
        if let Some(map) = initial_map {
            if let Some(sym) = map[p] {
                if sym < EOS_TOKEN {
                    seq[p] = sym;
                    let off = ws.a_known.len();
                    ws.a_known.resize(off + dim, 0.0);
                    block2_rotate_row_ptr(
                        codebook.add(sym * dim),
                        cos_table.add(p * pairs),
                        sin_table.add(p * pairs),
                        ws.a_known.as_mut_ptr().add(off),
                        dim,
                        false,
                    );
                    n_known += 1;
                    continue;
                }
            }
        }
        missing.push(p);
    }

    ws.c_known.resize(n_known, 0.0);
    solve_lstsq(
        &ws.a_known,
        n_known,
        dim,
        r0,
        &mut ws.c_known,
        &mut ws.q_scratch,
        &mut ws.r_scratch,
    );

    ws.res.resize(dim, 0.0);
    ws.res.copy_from_slice(r0);
    for i in 0..n_known {
        axpy_f32(
            -ws.c_known[i],
            &ws.a_known[i * dim..(i + 1) * dim],
            &mut ws.res,
        );
    }

    for &p in &missing {
        seq[p] = best_byte_for_pos(
            &ws.res,
            p,
            codebook,
            cos_table,
            sin_table,
            dim,
            &mut ws.rot_single,
            &mut ws.scores_single,
        );
    }

    ws.a_seq.resize(m * dim, 0.0);
    for p in 0..m {
        let sym = seq[p];
        block2_rotate_row_ptr(
            codebook.add(sym * dim),
            cos_table.add(p * pairs),
            sin_table.add(p * pairs),
            ws.a_seq.as_mut_ptr().add(p * dim),
            dim,
            false,
        );
    }

    ws.coeffs.resize(m, 0.0);
    solve_lstsq(
        &ws.a_seq,
        m,
        dim,
        r0,
        &mut ws.coeffs,
        &mut ws.q_scratch,
        &mut ws.r_scratch,
    );

    ws.res.copy_from_slice(r0);
    for i in 0..m {
        axpy_f32(
            -ws.coeffs[i],
            &ws.a_seq[i * dim..(i + 1) * dim],
            &mut ws.res,
        );
    }
    let mut res_norm = norm_f32(&ws.res);

    ws.target_p.resize(dim, 0.0);
    for _sweep in 0..2 {
        if res_norm < 0.02 {
            break;
        }
        let mut changed = false;
        for p in 0..length {
            ws.target_p.copy_from_slice(&ws.res);
            axpy_f32(
                ws.coeffs[p],
                &ws.a_seq[p * dim..(p + 1) * dim],
                &mut ws.target_p,
            );
            let best_sym = best_byte_for_pos(
                &ws.target_p,
                p,
                codebook,
                cos_table,
                sin_table,
                dim,
                &mut ws.rot_single,
                &mut ws.scores_single,
            );
            if best_sym != seq[p] {
                seq[p] = best_sym;
                block2_rotate_row_ptr(
                    codebook.add(best_sym * dim),
                    cos_table.add(p * pairs),
                    sin_table.add(p * pairs),
                    ws.a_seq.as_mut_ptr().add(p * dim),
                    dim,
                    false,
                );
                changed = true;
            }
        }
        if !changed {
            break;
        }
        solve_lstsq(
            &ws.a_seq,
            m,
            dim,
            r0,
            &mut ws.coeffs,
            &mut ws.q_scratch,
            &mut ws.r_scratch,
        );
        ws.res.copy_from_slice(r0);
        for i in 0..m {
            axpy_f32(
                -ws.coeffs[i],
                &ws.a_seq[i * dim..(i + 1) * dim],
                &mut ws.res,
            );
        }
        res_norm = norm_f32(&ws.res);
    }

    let out_bytes: Vec<u8> = seq[..length].iter().map(|&s| s as u8).collect();
    (out_bytes, res_norm)
}

#[no_mangle]
pub unsafe extern "C" fn mhrr_omp_decode_bytes(
    vec: *const f32,
    codebook: *const f32,
    cos_table: *const f32,
    sin_table: *const f32,
    slot_dim: usize,
    max_len: usize,
    eos_weight: f32,
    out_bytes: *mut u8,
    out_len: *mut usize,
) -> i32 {
    let _ = eos_weight;
    if vec.is_null()
        || codebook.is_null()
        || cos_table.is_null()
        || sin_table.is_null()
        || out_len.is_null()
        || slot_dim == 0
    {
        return -1;
    }
    if max_len > 0 && out_bytes.is_null() {
        return -1;
    }

    let vec_sl = slice::from_raw_parts(vec, slot_dim);
    let norm0 = norm_f32(vec_sl);
    if norm0 < 1e-6 {
        *out_len = 0;
        return 0;
    }

    let mut r0 = vec_sl.to_vec();
    scale_f32(&mut r0, 1.0 / norm0);

    let eff_max_pos = max_len + 1;
    let pairs = slot_dim / 2;
    let mut ws = OmpWorkspace::new(slot_dim);

    // Stage 1: Iterative Peel-Off OMP with Modified Gram-Schmidt orthogonalization.
    let all_positions: Vec<usize> = (0..eff_max_pos).collect();
    let mut initial_scores = Vec::new();
    batch_scores_positions(
        &r0,
        &all_positions,
        ALPHABET_SIZE,
        codebook,
        cos_table,
        sin_table,
        slot_dim,
        &mut ws.rot,
        &mut initial_scores,
    );

    let mut used_pos = vec![false; eff_max_pos];
    let mut selected_map: Vec<Option<usize>> = vec![None; eff_max_pos];
    let mut ortho_basis: Vec<f32> = Vec::new();
    let mut n_ortho = 0usize;
    let mut residual = r0.clone();
    let mut eos_pos: Option<usize> = None;
    let mut active_pos: Vec<usize> = Vec::with_capacity(eff_max_pos);

    for step in 0..(eff_max_pos + 4) {
        let mut best_pos = 0usize;
        let mut best_sym = 0usize;
        let mut best_score = f32::NEG_INFINITY;

        if step == 0 {
            for p in 0..eff_max_pos {
                let row = &initial_scores[p * ALPHABET_SIZE..(p + 1) * ALPHABET_SIZE];
                for (s, &v) in row.iter().enumerate() {
                    if v > best_score {
                        best_score = v;
                        best_pos = p;
                        best_sym = s;
                    }
                }
            }
        } else {
            active_pos.clear();
            let limit = eos_pos.unwrap_or(eff_max_pos);
            for p in 0..limit {
                if !used_pos[p] {
                    active_pos.push(p);
                }
            }
            if active_pos.is_empty() {
                break;
            }
            let n_syms = if eos_pos.is_some() {
                EOS_TOKEN
            } else {
                ALPHABET_SIZE
            };
            batch_scores_positions(
                &residual,
                &active_pos,
                n_syms,
                codebook,
                cos_table,
                sin_table,
                slot_dim,
                &mut ws.rot,
                &mut ws.scores,
            );
            for (idx, &p) in active_pos.iter().enumerate() {
                let row = &ws.scores[idx * n_syms..(idx + 1) * n_syms];
                for (s, &v) in row.iter().enumerate() {
                    if v > best_score {
                        best_score = v;
                        best_pos = p;
                        best_sym = s;
                    }
                }
            }
        }

        if !best_score.is_finite() || best_score < 0.04 {
            break;
        }

        used_pos[best_pos] = true;
        selected_map[best_pos] = Some(best_sym);
        if best_sym == EOS_TOKEN {
            eos_pos = Some(best_pos);
        }

        let q_off = ortho_basis.len();
        ortho_basis.resize(q_off + slot_dim, 0.0);
        block2_rotate_row_ptr(
            codebook.add(best_sym * slot_dim),
            cos_table.add(best_pos * pairs),
            sin_table.add(best_pos * pairs),
            ortho_basis.as_mut_ptr().add(q_off),
            slot_dim,
            false,
        );

        // 2 passes of Modified Gram-Schmidt
        let (prev_basis, q_cur) = ortho_basis.split_at_mut(q_off);
        for _pass in 0..2 {
            for i in 0..n_ortho {
                let qi = &prev_basis[i * slot_dim..(i + 1) * slot_dim];
                let d = dot_f32(qi, q_cur);
                axpy_f32(-d, qi, q_cur);
            }
        }
        let qn = norm_f32(q_cur);
        if qn > 1e-6 {
            scale_f32(q_cur, 1.0 / qn);
            let proj = dot_f32(q_cur, &residual);
            axpy_f32(-proj, q_cur, &mut residual);
            n_ortho += 1;
        } else {
            ortho_basis.truncate(q_off);
        }

        let res_norm = norm_f32(&residual);
        if let Some(ep) = eos_pos {
            if (0..ep).all(|p| used_pos[p]) && res_norm < 0.04 {
                break;
            }
        }
    }

    // Stage 2: Candidate lengths + 1-opt LS refinement.
    let mut candidates: Vec<usize> = Vec::with_capacity(8);
    if let Some(ep) = eos_pos {
        candidates.push(ep);
    }

    // Top 4 EOS positions from initial_scores
    let mut eos_pairs: Vec<(usize, f32)> = (0..eff_max_pos)
        .map(|p| (p, initial_scores[p * ALPHABET_SIZE + EOS_TOKEN]))
        .collect();
    eos_pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    for &(p, _) in eos_pairs.iter().take(4) {
        if !candidates.contains(&p) {
            candidates.push(p);
        }
    }
    if let Some(ep) = eos_pos {
        if ep > 0 && !candidates.contains(&(ep - 1)) {
            candidates.push(ep - 1);
        }
        if ep + 1 <= max_len && !candidates.contains(&(ep + 1)) {
            candidates.push(ep + 1);
        }
    }

    let has_clean_map = selected_map.iter().any(|x| matches!(x, Some(s) if *s < EOS_TOKEN));
    let mut best_seq: Vec<u8> = Vec::new();
    let mut best_res = f32::INFINITY;

    for &cand_l in &candidates {
        let (mut seq_c, mut res_c) = fit_and_polish_for_length(
            &r0,
            cand_l,
            Some(&selected_map),
            codebook,
            cos_table,
            sin_table,
            slot_dim,
            &mut ws,
        );
        if res_c > 0.05 && has_clean_map {
            let (seq_g, res_g) = fit_and_polish_for_length(
                &r0,
                cand_l,
                None,
                codebook,
                cos_table,
                sin_table,
                slot_dim,
                &mut ws,
            );
            if res_g < res_c {
                seq_c = seq_g;
                res_c = res_g;
            }
        }
        if res_c < best_res {
            best_res = res_c;
            best_seq = seq_c;
        }
        if best_res < 0.03 {
            break;
        }
    }

    let out_count = best_seq.len().min(max_len);
    if out_count > 0 {
        std::ptr::copy_nonoverlapping(best_seq.as_ptr(), out_bytes, out_count);
    }
    *out_len = out_count;
    0
}

// ---------------------------------------------------------------------------
// Kernel 6: Fused 4-bit nibble-packed qFHRR LUT similarity
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn qfhr4_row_avx2(
    q_even: *const u8,
    q_odd: *const u8,
    db_row: *const u8,
    half: usize,
    lut_lo: __m256,
    lut_hi: __m256,
) -> f32 {
    let mask_0f = _mm256_set1_epi32(0x0F);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut j = 0usize;

    while j + 8 <= half {
        let qb_lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(q_even.add(j) as *const __m128i));
        let qb_hi = _mm256_cvtepu8_epi32(_mm_loadl_epi64(q_odd.add(j) as *const __m128i));
        let db_v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(db_row.add(j) as *const __m128i));

        let db_lo = _mm256_and_si256(db_v, mask_0f);
        let db_hi = _mm256_srli_epi32(db_v, 4);

        let idx_lo = _mm256_and_si256(_mm256_sub_epi32(qb_lo, db_lo), mask_0f);
        let idx_hi = _mm256_and_si256(_mm256_sub_epi32(qb_hi, db_hi), mask_0f);

        let a_lo = _mm256_permutevar8x32_ps(lut_lo, idx_lo);
        let b_lo = _mm256_permutevar8x32_ps(lut_hi, idx_lo);
        let m_lo = _mm256_castsi256_ps(_mm256_slli_epi32(idx_lo, 28));
        acc0 = _mm256_add_ps(acc0, _mm256_blendv_ps(a_lo, b_lo, m_lo));

        let a_hi = _mm256_permutevar8x32_ps(lut_lo, idx_hi);
        let b_hi = _mm256_permutevar8x32_ps(lut_hi, idx_hi);
        let m_hi = _mm256_castsi256_ps(_mm256_slli_epi32(idx_hi, 28));
        acc1 = _mm256_add_ps(acc1, _mm256_blendv_ps(a_hi, b_hi, m_hi));

        j += 8;
    }

    hsum256_ps(_mm256_add_ps(acc0, acc1))
}

#[no_mangle]
pub unsafe extern "C" fn mhrr_qfhr4_batch_sim(
    query_phases: *const u8,
    packed_db: *const u8,
    cos_lut: *const f32,
    n_items: usize,
    dim: usize,
    out_scores: *mut f32,
) {
    if query_phases.is_null()
        || packed_db.is_null()
        || cos_lut.is_null()
        || out_scores.is_null()
        || n_items == 0
        || dim == 0
    {
        return;
    }

    let q_sl = slice::from_raw_parts(query_phases, dim);
    let lut = slice::from_raw_parts(cos_lut, 16);
    let bytes_per_vec = (dim + 1) / 2;
    let full_pairs = dim / 2;
    let has_odd = (dim & 1) == 1;
    let inv_dim = 1.0f32 / (dim as f32);
    let out_sl = slice::from_raw_parts_mut(out_scores, n_items);

    // Pre-split query phases into even/odd arrays for contiguous SIMD loads.
    let mut stack_even = [0u8; 4096];
    let mut stack_odd = [0u8; 4096];
    let mut heap_even;
    let mut heap_odd;
    let (q_even, q_odd): (&mut [u8], &mut [u8]) = if full_pairs <= 4096 {
        (&mut stack_even[..full_pairs], &mut stack_odd[..full_pairs])
    } else {
        heap_even = vec![0u8; full_pairs];
        heap_odd = vec![0u8; full_pairs];
        (&mut heap_even, &mut heap_odd)
    };
    for j in 0..full_pairs {
        q_even[j] = q_sl[2 * j] & 0x0F;
        q_odd[j] = q_sl[2 * j + 1] & 0x0F;
    }
    let q_last = if has_odd { q_sl[dim - 1] & 0x0F } else { 0 };

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        let lut_lo = _mm256_loadu_ps(lut.as_ptr());
        let lut_hi = _mm256_loadu_ps(lut.as_ptr().add(8));
        let simd_end = full_pairs & !7usize;

        for i in 0..n_items {
            let db_row = packed_db.add(i * bytes_per_vec);
            let mut sum = qfhr4_row_avx2(
                q_even.as_ptr(),
                q_odd.as_ptr(),
                db_row,
                simd_end,
                lut_lo,
                lut_hi,
            );
            for j in simd_end..full_pairs {
                let b = *db_row.add(j);
                let lo = b & 0x0F;
                let hi = (b >> 4) & 0x0F;
                let d0 = ((q_even[j] as i8 - lo as i8) & 15) as usize;
                let d1 = ((q_odd[j] as i8 - hi as i8) & 15) as usize;
                sum += lut[d0] + lut[d1];
            }
            if has_odd {
                let b = *db_row.add(full_pairs);
                let lo = b & 0x0F;
                let d = ((q_last as i8 - lo as i8) & 15) as usize;
                sum += lut[d];
            }
            out_sl[i] = sum * inv_dim;
        }
        return;
    }

    for i in 0..n_items {
        let db_row = slice::from_raw_parts(packed_db.add(i * bytes_per_vec), bytes_per_vec);
        let mut sum = 0.0f32;
        for j in 0..full_pairs {
            let b = db_row[j];
            let lo = b & 0x0F;
            let hi = (b >> 4) & 0x0F;
            let d0 = ((q_even[j] as i8 - lo as i8) & 15) as usize;
            let d1 = ((q_odd[j] as i8 - hi as i8) & 15) as usize;
            sum += lut[d0] + lut[d1];
        }
        if has_odd {
            let lo = db_row[full_pairs] & 0x0F;
            let d = ((q_last as i8 - lo as i8) & 15) as usize;
            sum += lut[d];
        }
        out_sl[i] = sum * inv_dim;
    }
}

// ---------------------------------------------------------------------------
// Kernel 7: Fused 4-bit affine packed batch dot-product similarity
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn int4_4rows_avx2(
    q_even: *const f32,
    q_odd: *const f32,
    r0: *const u8,
    r1: *const u8,
    r2: *const u8,
    r3: *const u8,
    simd_pairs: usize,
) -> (f32, f32, f32, f32) {
    let mask_0f = _mm256_set1_epi32(0x0F);
    let mut a0_lo = _mm256_setzero_ps();
    let mut a0_hi = _mm256_setzero_ps();
    let mut a1_lo = _mm256_setzero_ps();
    let mut a1_hi = _mm256_setzero_ps();
    let mut a2_lo = _mm256_setzero_ps();
    let mut a2_hi = _mm256_setzero_ps();
    let mut a3_lo = _mm256_setzero_ps();
    let mut a3_hi = _mm256_setzero_ps();

    let mut j = 0usize;
    while j < simd_pairs {
        let qe = _mm256_loadu_ps(q_even.add(j));
        let qo = _mm256_loadu_ps(q_odd.add(j));

        let v0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(r0.add(j) as *const __m128i));
        let f0_lo = _mm256_cvtepi32_ps(_mm256_and_si256(v0, mask_0f));
        let f0_hi = _mm256_cvtepi32_ps(_mm256_srli_epi32(v0, 4));
        a0_lo = _mm256_fmadd_ps(f0_lo, qe, a0_lo);
        a0_hi = _mm256_fmadd_ps(f0_hi, qo, a0_hi);

        let v1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(r1.add(j) as *const __m128i));
        let f1_lo = _mm256_cvtepi32_ps(_mm256_and_si256(v1, mask_0f));
        let f1_hi = _mm256_cvtepi32_ps(_mm256_srli_epi32(v1, 4));
        a1_lo = _mm256_fmadd_ps(f1_lo, qe, a1_lo);
        a1_hi = _mm256_fmadd_ps(f1_hi, qo, a1_hi);

        let v2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(r2.add(j) as *const __m128i));
        let f2_lo = _mm256_cvtepi32_ps(_mm256_and_si256(v2, mask_0f));
        let f2_hi = _mm256_cvtepi32_ps(_mm256_srli_epi32(v2, 4));
        a2_lo = _mm256_fmadd_ps(f2_lo, qe, a2_lo);
        a2_hi = _mm256_fmadd_ps(f2_hi, qo, a2_hi);

        let v3 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(r3.add(j) as *const __m128i));
        let f3_lo = _mm256_cvtepi32_ps(_mm256_and_si256(v3, mask_0f));
        let f3_hi = _mm256_cvtepi32_ps(_mm256_srli_epi32(v3, 4));
        a3_lo = _mm256_fmadd_ps(f3_lo, qe, a3_lo);
        a3_hi = _mm256_fmadd_ps(f3_hi, qo, a3_hi);

        j += 8;
    }

    (
        hsum256_ps(_mm256_add_ps(a0_lo, a0_hi)),
        hsum256_ps(_mm256_add_ps(a1_lo, a1_hi)),
        hsum256_ps(_mm256_add_ps(a2_lo, a2_hi)),
        hsum256_ps(_mm256_add_ps(a3_lo, a3_hi)),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn int4_1row_avx2(
    q_even: *const f32,
    q_odd: *const f32,
    r0: *const u8,
    simd_pairs: usize,
) -> f32 {
    let mask_0f = _mm256_set1_epi32(0x0F);
    let mut a0_lo = _mm256_setzero_ps();
    let mut a0_hi = _mm256_setzero_ps();
    let mut a1_lo = _mm256_setzero_ps();
    let mut a1_hi = _mm256_setzero_ps();

    let mut j = 0usize;
    while j + 16 <= simd_pairs {
        let qe0 = _mm256_loadu_ps(q_even.add(j));
        let qo0 = _mm256_loadu_ps(q_odd.add(j));
        let v0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(r0.add(j) as *const __m128i));
        let f0_lo = _mm256_cvtepi32_ps(_mm256_and_si256(v0, mask_0f));
        let f0_hi = _mm256_cvtepi32_ps(_mm256_srli_epi32(v0, 4));
        a0_lo = _mm256_fmadd_ps(f0_lo, qe0, a0_lo);
        a0_hi = _mm256_fmadd_ps(f0_hi, qo0, a0_hi);

        let qe1 = _mm256_loadu_ps(q_even.add(j + 8));
        let qo1 = _mm256_loadu_ps(q_odd.add(j + 8));
        let v1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(r0.add(j + 8) as *const __m128i));
        let f1_lo = _mm256_cvtepi32_ps(_mm256_and_si256(v1, mask_0f));
        let f1_hi = _mm256_cvtepi32_ps(_mm256_srli_epi32(v1, 4));
        a1_lo = _mm256_fmadd_ps(f1_lo, qe1, a1_lo);
        a1_hi = _mm256_fmadd_ps(f1_hi, qo1, a1_hi);

        j += 16;
    }
    while j < simd_pairs {
        let qe = _mm256_loadu_ps(q_even.add(j));
        let qo = _mm256_loadu_ps(q_odd.add(j));
        let v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(r0.add(j) as *const __m128i));
        let f_lo = _mm256_cvtepi32_ps(_mm256_and_si256(v, mask_0f));
        let f_hi = _mm256_cvtepi32_ps(_mm256_srli_epi32(v, 4));
        a0_lo = _mm256_fmadd_ps(f_lo, qe, a0_lo);
        a0_hi = _mm256_fmadd_ps(f_hi, qo, a0_hi);
        j += 8;
    }

    hsum256_ps(_mm256_add_ps(
        _mm256_add_ps(a0_lo, a0_hi),
        _mm256_add_ps(a1_lo, a1_hi),
    ))
}

#[no_mangle]
pub unsafe extern "C" fn mhrr_int4_affine_batch_sim(
    query_f32: *const f32,
    packed_db: *const u8,
    scales: *const f32,
    zeros: *const f32,
    n_items: usize,
    dim: usize,
    out_scores: *mut f32,
) {
    if query_f32.is_null() || packed_db.is_null() || out_scores.is_null() || n_items == 0 || dim == 0
    {
        return;
    }

    let q_sl = slice::from_raw_parts(query_f32, dim);
    let bytes_per_vec = (dim + 1) / 2;
    let full_pairs = dim / 2;
    let has_odd = (dim & 1) == 1;
    let out_sl = slice::from_raw_parts_mut(out_scores, n_items);

    let inv_sqrt_dim = 1.0f32 / (dim as f32).sqrt();
    let default_scale = Q4_STEP * inv_sqrt_dim;
    let default_zero = Q4_MIN * inv_sqrt_dim;

    // Pre-split query into contiguous even/odd arrays and compute sum(query).
    let mut stack_even = [0.0f32; 4096];
    let mut stack_odd = [0.0f32; 4096];
    let mut heap_even;
    let mut heap_odd;
    let (q_even, q_odd): (&mut [f32], &mut [f32]) = if full_pairs <= 4096 {
        (&mut stack_even[..full_pairs], &mut stack_odd[..full_pairs])
    } else {
        heap_even = vec![0.0f32; full_pairs];
        heap_odd = vec![0.0f32; full_pairs];
        (&mut heap_even, &mut heap_odd)
    };

    let mut q_sum = 0.0f32;
    for j in 0..full_pairs {
        let qe = q_sl[2 * j];
        let qo = q_sl[2 * j + 1];
        q_even[j] = qe;
        q_odd[j] = qo;
        q_sum += qe + qo;
    }
    let q_last = if has_odd {
        let ql = q_sl[dim - 1];
        q_sum += ql;
        ql
    } else {
        0.0f32
    };

    #[inline(always)]
    unsafe fn row_scale_zero(
        scales: *const f32,
        zeros: *const f32,
        i: usize,
        default_scale: f32,
        default_zero: f32,
    ) -> (f32, f32) {
        let sc = if scales.is_null() {
            default_scale
        } else {
            *scales.add(i)
        };
        let zp = if zeros.is_null() {
            default_zero
        } else {
            *zeros.add(i)
        };
        (sc, zp)
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        let simd_pairs = full_pairs & !7usize;
        let mut i = 0usize;
        while i + 4 <= n_items {
            let r0 = packed_db.add(i * bytes_per_vec);
            let r1 = packed_db.add((i + 1) * bytes_per_vec);
            let r2 = packed_db.add((i + 2) * bytes_per_vec);
            let r3 = packed_db.add((i + 3) * bytes_per_vec);

            let (mut s0, mut s1, mut s2, mut s3) =
                int4_4rows_avx2(q_even.as_ptr(), q_odd.as_ptr(), r0, r1, r2, r3, simd_pairs);

            for j in simd_pairs..full_pairs {
                let qe = q_even[j];
                let qo = q_odd[j];
                let b0 = *r0.add(j);
                let b1 = *r1.add(j);
                let b2 = *r2.add(j);
                let b3 = *r3.add(j);
                s0 += (b0 & 0x0F) as f32 * qe + ((b0 >> 4) & 0x0F) as f32 * qo;
                s1 += (b1 & 0x0F) as f32 * qe + ((b1 >> 4) & 0x0F) as f32 * qo;
                s2 += (b2 & 0x0F) as f32 * qe + ((b2 >> 4) & 0x0F) as f32 * qo;
                s3 += (b3 & 0x0F) as f32 * qe + ((b3 >> 4) & 0x0F) as f32 * qo;
            }
            if has_odd {
                s0 += (*r0.add(full_pairs) & 0x0F) as f32 * q_last;
                s1 += (*r1.add(full_pairs) & 0x0F) as f32 * q_last;
                s2 += (*r2.add(full_pairs) & 0x0F) as f32 * q_last;
                s3 += (*r3.add(full_pairs) & 0x0F) as f32 * q_last;
            }

            let (sc0, zp0) = row_scale_zero(scales, zeros, i, default_scale, default_zero);
            let (sc1, zp1) = row_scale_zero(scales, zeros, i + 1, default_scale, default_zero);
            let (sc2, zp2) = row_scale_zero(scales, zeros, i + 2, default_scale, default_zero);
            let (sc3, zp3) = row_scale_zero(scales, zeros, i + 3, default_scale, default_zero);

            out_sl[i] = sc0 * s0 + zp0 * q_sum;
            out_sl[i + 1] = sc1 * s1 + zp1 * q_sum;
            out_sl[i + 2] = sc2 * s2 + zp2 * q_sum;
            out_sl[i + 3] = sc3 * s3 + zp3 * q_sum;

            i += 4;
        }
        while i < n_items {
            let r0 = packed_db.add(i * bytes_per_vec);
            let mut s0 = int4_1row_avx2(q_even.as_ptr(), q_odd.as_ptr(), r0, simd_pairs);
            for j in simd_pairs..full_pairs {
                let b0 = *r0.add(j);
                s0 += (b0 & 0x0F) as f32 * q_even[j] + ((b0 >> 4) & 0x0F) as f32 * q_odd[j];
            }
            if has_odd {
                s0 += (*r0.add(full_pairs) & 0x0F) as f32 * q_last;
            }
            let (sc, zp) = row_scale_zero(scales, zeros, i, default_scale, default_zero);
            out_sl[i] = sc * s0 + zp * q_sum;
            i += 1;
        }
        return;
    }

    for i in 0..n_items {
        let db_row = slice::from_raw_parts(packed_db.add(i * bytes_per_vec), bytes_per_vec);
        let mut s = 0.0f32;
        for j in 0..full_pairs {
            let b = db_row[j];
            s += (b & 0x0F) as f32 * q_even[j] + ((b >> 4) & 0x0F) as f32 * q_odd[j];
        }
        if has_odd {
            s += (db_row[full_pairs] & 0x0F) as f32 * q_last;
        }
        let (sc, zp) = row_scale_zero(scales, zeros, i, default_scale, default_zero);
        out_sl[i] = sc * s + zp * q_sum;
    }
}
