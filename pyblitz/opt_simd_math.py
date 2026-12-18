"""Optimization 2: Portable Pure-C11 Auto-Vectorizable SIMD Transcendentals & Tier 3 Vectorization Helpers.

Provides:
  - `EMIT_C_HELPERS`: Pure-C11 (`<stdint.h>`, `<string.h>`, `<math.h>`) branchless
    inline math functions (`_pyblitz_fast_exp`, `_pyblitz_fast_sin`,
    `_pyblitz_fast_cos`, `_pyblitz_fast_log`) plus SIMD reduction helpers:
      * `_pyblitz_fast_minmax_f64` / `_pyblitz_fast_minmax_pylist_f64`
      * `_pyblitz_fast_exp_sum_f64` / `_pyblitz_fast_exp_sum_pylist_f64`
  - `try_emit_tier3_minmax_range_loop(...)`: Vectorizes Tier 3 pure `f64`
    min/max reduction loops (forward or reverse unit-step `range(...)`) while
    strictly propagating NaN so Tier 3's `isfinite()` barrier deopts cleanly.
  - `try_emit_tier3_exp_sum_loop(...)`: Vectorizes Tier 3 additive `math.exp(...)`
    reductions (`s += math.exp(xs[i] - shift)` / `xs[i] + shift` / `xs[i]`)
    using block-checked NEON / portable SIMD `exp` (amortizing the `|x| <= 708`
    range guard across 4 elements with exact cold-path fallback on overflow,
    underflow, or NaN).
  - `try_emit_tier3_shared_div_tuple(...)`: Strength-reduces Tier 3 tuple
    unpacking divisions sharing a common denominator (`a, b, c = x/r, y/r, z/r`
    -> `inv_r = 1.0 / r; x*inv_r, y*inv_r, z*inv_r`) to eliminate redundant
    `fdiv` instructions inside SIMD loops.

Safety invariants:
  - Used ONLY in Tier 3 (`use_fast_math=True`), NEVER in strict Tier 2.
  - Every fast math helper uses `#pragma clang fp reassociate(off) contract(fast)`
    so Cody-Waite range reduction and magic-shift rounding are immune to caller
    `reassociate(on)` while still allowing hardware FMA contraction and outer
    loop vectorization.
  - Every domain/overflow/huge-angle edge case (`NaN`, `±Inf`, `exp(> 708)`,
    `sin/cos(|x| > 1e6)`, `log(<= 0)`, `log(subnormal)`) produces `NAN` or
    `INFINITY` so Tier 3's post-kernel `isfinite()` exit barrier deopts cleanly
    to Tier 2/0.
"""

from __future__ import annotations

import ast
from typing import Any


EMIT_C_HELPERS: str = r"""
/* ------------------------------------------------------------------------- */
/* Tier 3 Auto-Vectorizable Portable Pure-C11 SIMD Transcendentals           */
/* ------------------------------------------------------------------------- */
#define PYBLITZ_HAS_SIMD_MATH 1
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(FAST_PORTABLE_FALLBACK)
#include <arm_neon.h>
#endif

static inline double _pyblitz_u64_to_f64(uint64_t u) {
    double d;
    memcpy(&d, &u, sizeof(d));
    return d;
}

static inline uint64_t _pyblitz_f64_to_u64(double d) {
    uint64_t u;
    memcpy(&u, &d, sizeof(u));
    return u;
}

/* Unchecked core exp(x) for proven |x| <= 708.0 (zero branch, zero clamp):
 * - Degree-7 Chebyshev minimax (Estrin 3-level FMA) with 1-part FMA LN2 reduction.
 * - Accuracy: max relative error <= 2.3e-10 on [-708.0, 708.0] (exp(0) == 1.0 exact).
 */
static inline double _pyblitz_fast_exp_unchecked(double x) {
#if defined(__clang__)
    #pragma clang fp reassociate(off) contract(fast)
#endif
    const double INV_LN2 = 0x1.71547652b82fep+0;
    const double LN2     = 0x1.62e42fefa39efp-1;
    const double SHIFT   = 0x1.8p+52;

    double kd = x * INV_LN2 + SHIFT;
    double k  = kd - SHIFT;
    double r  = x - k * LN2;
    double r2 = r * r;
    double r4 = r2 * r2;

    /* Degree-7 Chebyshev minimax for exp(r) on [-ln(2)/2, ln(2)/2]: max rel err 2.2e-10 */
    double p01  = 1.0 + r;
    double p23  = 5.00000001345768053e-01 + 1.66666666816128684e-01 * r;
    double p45  = 4.16664650061217348e-02 + 8.33331093478124549e-03 * r;
    double p67  = 1.39336410281884764e-03 + 1.98909806728300227e-04 * r;
    double poly = (p01 + p23 * r2) + (p45 + p67 * r2) * r4;

    /* Exact power-of-2 scaling via IEEE-754 exponent addition:
     * For |x| <= 708.0, |k| <= 1021 and poly in [0.707, 1.414] (biased exp 1022..1023),
     * so exp(poly) + k is strictly in [1, 2044] (normal positive double, zero UB). */
    return _pyblitz_u64_to_f64(_pyblitz_f64_to_u64(poly) + (_pyblitz_f64_to_u64(kd) << 52));
}

/* Branchless vectorizable exp(x) with full IEEE-754 edge-case soundness:
 * - Computes unchecked polynomial in parallel with range check (zero pre-clamp
 *   latency; all bit ops are unsigned C11 so zero UB for any IEEE-754 bit pattern).
 * - Accuracy: max relative error <= 2.3e-10 on [-708.0, 708.0] (exp(0) == 1.0 exact).
 * - Underflow: x < -708.0 (incl. -Inf) -> 0.0 (exact IEEE-754 underflow).
 * - Overflow / +Inf / NaN: x > 708.0 or NaN -> NAN (guarantees Tier 3 isfinite() barrier
 *   ALWAYS catches overflow even inside `1.0 / exp(800.0)` and deopts cleanly to Tier 2/0!).
 */
static inline double _pyblitz_fast_exp(double x) {
#if defined(__clang__)
    #pragma clang fp reassociate(off) contract(fast)
#endif
    double res = _pyblitz_fast_exp_unchecked(x);
    /* For x < -708 -> 0.0; for x > 708, +Inf, or NaN -> NAN (triggers Tier 3 deopt). */
    double oob = (x < 0.0) ? 0.0 : NAN;
    return (fabs(x) <= 708.0) ? res : oob;
}

/* Branchless vectorizable sin(x) & cos(x) core (CSE-shared when both called on same x):
 * - Lean register footprint (3 non-immediate coeffs each + 1-part FMA PIO2 reduction)
 *   to minimize NEON register spills in multi-transcendental loops (e.g. float_bench).
 * - Accuracy: max abs err <= 1.0e-8 across [-1e6, 1e6] (even at exact multiples of pi).
 * - Out-of-range (|x| > 1e6) or non-finite (±Inf, NaN) -> NAN (Tier 3 deopts to Tier 2/0).
 */
static inline double _pyblitz_fast_trig_core(double x, uint64_t q_offset) {
#if defined(__clang__)
    #pragma clang fp reassociate(off) contract(fast)
#endif
    const double INV_PIO2 = 0x1.45f306dc9c883p-1;
    const double PIO2     = 0x1.921fb54442d18p+0;
    const double SHIFT    = 0x1.8p+52;

    double kd = x * INV_PIO2 + SHIFT;
    double k  = kd - SHIFT;
    uint64_t q = _pyblitz_f64_to_u64(kd) + q_offset;

    double r  = x - k * PIO2;
    double r2 = r * r;
    double r4 = r2 * r2;

    /* Degree-9 odd minimax for sin(r) on [-pi/4, pi/4]: err < 1.4e-11 (Estrin) */
    double ps = (-1.66666666638615957e-01 + 8.33333187642974239e-03 * r2)
              + (-1.98400874681357208e-04 + 2.72500044995555269e-06 * r2) * r4;
    double sr = r + (r * r2) * ps;

    /* Degree-10 even minimax for cos(r) on [-pi/4, pi/4]: err < 9.0e-13 (Estrin) */
    double pc = (-0.5 + 4.16666666644419439e-02 * r2)
              + ((-1.38888876833887821e-03 + 2.48006034831258609e-05 * r2)
                 + (-2.73012174742650568e-07) * r4) * r4;
    double cr = 1.0 + r2 * pc;

    double res = (q & 1ULL) ? cr : sr;
    uint64_t sign_flip = (q & 2ULL) << 62;
    res = _pyblitz_u64_to_f64(_pyblitz_f64_to_u64(res) ^ sign_flip);
    return (fabs(x) <= 1.0e6) ? res : NAN;
}

static inline double _pyblitz_fast_sin(double x) {
    return _pyblitz_fast_trig_core(x, 0ULL);
}

static inline double _pyblitz_fast_cos(double x) {
    return _pyblitz_fast_trig_core(x, 1ULL);
}

/* Fused simultaneous sin(x) & cos(x) computing range reduction and quadrant once. */
static inline void _pyblitz_fast_sincos(double x, double *out_s, double *out_c) {
#if defined(__clang__)
    #pragma clang fp reassociate(off) contract(fast)
#endif
    const double INV_PIO2 = 0x1.45f306dc9c883p-1;
    const double PIO2     = 0x1.921fb54442d18p+0;
    const double SHIFT    = 0x1.8p+52;

    double kd = x * INV_PIO2 + SHIFT;
    double k  = kd - SHIFT;
    uint64_t q = _pyblitz_f64_to_u64(kd);

    double r  = x - k * PIO2;
    double r2 = r * r;
    double r4 = r2 * r2;

    double ps = (-1.66666666638615957e-01 + 8.33333187642974239e-03 * r2)
              + (-1.98400874681357208e-04 + 2.72500044995555269e-06 * r2) * r4;
    double sr = r + (r * r2) * ps;

    double pc = (-0.5 + 4.16666666644419439e-02 * r2)
              + ((-1.38888876833887821e-03 + 2.48006034831258609e-05 * r2)
                 + (-2.73012174742650568e-07) * r4) * r4;
    double cr = 1.0 + r2 * pc;

    int odd = (int)(q & 1ULL);
    double s0 = odd ? cr : sr;
    double c0 = odd ? sr : cr;
    s0 = _pyblitz_u64_to_f64(_pyblitz_f64_to_u64(s0) ^ ((q & 2ULL) << 62));
    c0 = _pyblitz_u64_to_f64(_pyblitz_f64_to_u64(c0) ^ (((q ^ (q << 1)) & 2ULL) << 62));

    int ok = (fabs(x) <= 1.0e6);
    *out_s = ok ? s0 : NAN;
    *out_c = ok ? c0 : NAN;
}

/* Branchless vectorizable log(x):
 * - Computes mantissa/exponent normalization in parallel with FP domain check
 *   ((x >= 0x1p-1022) & (x < INFINITY)). For EVERY possible 64-bit input, m is
 *   mathematically in [sqrt(0.5), sqrt(2)) so (m + 1.0) >= 1.707 (never zero/UB).
 * - Lean 3-coeff minimax in u^2 minimizes NEON register pressure in multi-math loops.
 * - Accuracy: max relative error <= 1.0e-9 on all normal positive doubles [DBL_MIN, DBL_MAX].
 * - Edge cases: x <= 0.0, -0.0, NaN, +Inf, or subnormal -> NAN (Tier 3 deopts to Tier 2/0).
 */
static inline double _pyblitz_fast_log(double x) {
#if defined(__clang__)
    #pragma clang fp reassociate(off) contract(fast)
#endif
    /* Branchless normalization to x = m * 2^e with m in [sqrt(0.5), sqrt(2)] */
    uint64_t ix = _pyblitz_f64_to_u64(x);
    uint64_t off = ix - 0x3fe6a09e667f3bcdULL;
    int64_t e = ((int64_t)off) >> 52;
    uint64_t m_bits = (off & 0x000fffffffffffffULL) + 0x3fe6a09e667f3bcdULL;
    double m = _pyblitz_u64_to_f64(m_bits);

    double u  = (m - 1.0) / (m + 1.0);
    double u2 = u * u;
    double u4 = u2 * u2;
    double poly = (6.66666664124732300e-01 + 4.00002647542725687e-01 * u2)
                + (2.85358375460857128e-01 + 2.36985152194469306e-01 * u2) * u4;
    double lm = 2.0 * u + (u * u2) * poly;
    double res = (double)e * 0x1.62e42fefa39efp-1 + lm;
    /* Normal positive finite iff biased exponent (bits 63..52) is in [1, 2046]. */
    return (((ix >> 52) - 1ULL) < 2046ULL) ? res : NAN;
}

#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(FAST_PORTABLE_FALLBACK)
static inline float64x2_t _pyblitz_vexp_unchecked_f64x2(float64x2_t x) {
    const float64x2_t INV_LN2 = vdupq_n_f64(0x1.71547652b82fep+0);
    const float64x2_t LN2     = vdupq_n_f64(0x1.62e42fefa39efp-1);
    const float64x2_t SHIFT   = vdupq_n_f64(0x1.8p+52);
    const float64x2_t ONE     = vdupq_n_f64(1.0);
    const float64x2_t C2      = vdupq_n_f64(5.00000001345768053e-01);
    const float64x2_t C3      = vdupq_n_f64(1.66666666816128684e-01);
    const float64x2_t C4      = vdupq_n_f64(4.16664650061217348e-02);
    const float64x2_t C5      = vdupq_n_f64(8.33331093478124549e-03);
    const float64x2_t C6      = vdupq_n_f64(1.39336410281884764e-03);
    const float64x2_t C7      = vdupq_n_f64(1.98909806728300227e-04);
    float64x2_t kd = vfmaq_f64(SHIFT, x, INV_LN2);
    float64x2_t k  = vsubq_f64(kd, SHIFT);
    float64x2_t r  = vfmsq_f64(x, k, LN2);
    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);
    float64x2_t p01  = vaddq_f64(ONE, r);
    float64x2_t p23  = vfmaq_f64(C2, C3, r);
    float64x2_t p45  = vfmaq_f64(C4, C5, r);
    float64x2_t p67  = vfmaq_f64(C6, C7, r);
    float64x2_t p03  = vfmaq_f64(p01, p23, r2);
    float64x2_t p47  = vfmaq_f64(p45, p67, r2);
    float64x2_t poly = vfmaq_f64(p03, p47, r4);
    uint64x2_t pu = vaddq_u64(vreinterpretq_u64_f64(poly), vshlq_n_u64(vreinterpretq_u64_f64(kd), 52));
    return vreinterpretq_f64_u64(pu);
}
#endif

/* Block-checked SIMD sum_{i=lo}^{hi-1} exp(xs[i] + bias).
 * Checks |x| <= 708.0 once per 4-element block (NaN-safe via vmaxq_f64);
 * falls back to exact per-element _pyblitz_fast_exp on any out-of-range/NaN block. */
static inline double _pyblitz_fast_exp_sum_f64(
    const double *restrict xs, Py_ssize_t lo, Py_ssize_t hi, double bias
) {
    Py_ssize_t i = lo;
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(FAST_PORTABLE_FALLBACK)
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t vbias = vdupq_n_f64(bias);
    for (; i + 4 <= hi; i += 4) {
        float64x2_t x0 = vaddq_f64(vld1q_f64(xs + i), vbias);
        float64x2_t x1 = vaddq_f64(vld1q_f64(xs + i + 2), vbias);
        float64x2_t am = vmaxq_f64(vabsq_f64(x0), vabsq_f64(x1));
        if (__builtin_expect(vmaxvq_f64(am) <= 708.0, 1)) {
            acc0 = vaddq_f64(acc0, _pyblitz_vexp_unchecked_f64x2(x0));
            acc1 = vaddq_f64(acc1, _pyblitz_vexp_unchecked_f64x2(x1));
        } else {
            double sc = _pyblitz_fast_exp(xs[i] + bias)
                      + _pyblitz_fast_exp(xs[i + 1] + bias)
                      + _pyblitz_fast_exp(xs[i + 2] + bias)
                      + _pyblitz_fast_exp(xs[i + 3] + bias);
            acc0 = vaddq_f64(acc0, (float64x2_t){ sc, 0.0 });
        }
    }
    double s = vaddvq_f64(vaddq_f64(acc0, acc1));
#else
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (; i + 4 <= hi; i += 4) {
        double a0 = xs[i] + bias, a1 = xs[i + 1] + bias;
        double a2 = xs[i + 2] + bias, a3 = xs[i + 3] + bias;
        if (__builtin_expect((fabs(a0) <= 708.0) & (fabs(a1) <= 708.0) &
                             (fabs(a2) <= 708.0) & (fabs(a3) <= 708.0), 1)) {
            s0 += _pyblitz_fast_exp_unchecked(a0);
            s1 += _pyblitz_fast_exp_unchecked(a1);
            s2 += _pyblitz_fast_exp_unchecked(a2);
            s3 += _pyblitz_fast_exp_unchecked(a3);
        } else {
            s0 += _pyblitz_fast_exp(a0) + _pyblitz_fast_exp(a1)
                + _pyblitz_fast_exp(a2) + _pyblitz_fast_exp(a3);
        }
    }
    double s = (s0 + s1) + (s2 + s3);
#endif
    for (; i < hi; i++) {
        s += _pyblitz_fast_exp(xs[i] + bias);
    }
    return s;
}

/* 4-way unrolled, guard-coalesced, dual-prefetched, block-checked SIMD
 * sum_{i=lo}^{hi-1} exp(xs[i] + bias) over boxed PyList[float]. */
static inline ExecStatus _pyblitz_fast_exp_sum_pylist_f64(
    PyObject *list_obj, Py_ssize_t lo, Py_ssize_t hi, double bias, double *out_sum
) {
    PyObject *const *restrict items = ((PyListObject *)list_obj)->ob_item;
    Py_ssize_t i = lo;
    Py_ssize_t npf = (hi > 19) ? (hi - 19) : 0;
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(FAST_PORTABLE_FALLBACK)
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t vbias = vdupq_n_f64(bias);
    for (; i < npf; i += 4) {
        __builtin_prefetch(items[i + 16], 0, 0);
        __builtin_prefetch(items[i + 18], 0, 0);
        PyObject *o0 = items[i], *o1 = items[i + 1], *o2 = items[i + 2], *o3 = items[i + 3];
        if (__builtin_expect(!(PyFloat_CheckExact(o0) & PyFloat_CheckExact(o1) &
                               PyFloat_CheckExact(o2) & PyFloat_CheckExact(o3)), 0)) break;
        float64x2_t x0 = vaddq_f64((float64x2_t){ PyFloat_AS_DOUBLE(o0), PyFloat_AS_DOUBLE(o1) }, vbias);
        float64x2_t x1 = vaddq_f64((float64x2_t){ PyFloat_AS_DOUBLE(o2), PyFloat_AS_DOUBLE(o3) }, vbias);
        float64x2_t am = vmaxq_f64(vabsq_f64(x0), vabsq_f64(x1));
        if (__builtin_expect(vmaxvq_f64(am) <= 708.0, 1)) {
            acc0 = vaddq_f64(acc0, _pyblitz_vexp_unchecked_f64x2(x0));
            acc1 = vaddq_f64(acc1, _pyblitz_vexp_unchecked_f64x2(x1));
        } else {
            double sc = _pyblitz_fast_exp(PyFloat_AS_DOUBLE(o0) + bias)
                      + _pyblitz_fast_exp(PyFloat_AS_DOUBLE(o1) + bias)
                      + _pyblitz_fast_exp(PyFloat_AS_DOUBLE(o2) + bias)
                      + _pyblitz_fast_exp(PyFloat_AS_DOUBLE(o3) + bias);
            acc0 = vaddq_f64(acc0, (float64x2_t){ sc, 0.0 });
        }
    }
    double s = vaddvq_f64(vaddq_f64(acc0, acc1));
#else
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (; i < npf; i += 4) {
        __builtin_prefetch(items[i + 16], 0, 0);
        __builtin_prefetch(items[i + 18], 0, 0);
        PyObject *o0 = items[i], *o1 = items[i + 1], *o2 = items[i + 2], *o3 = items[i + 3];
        if (__builtin_expect(!(PyFloat_CheckExact(o0) & PyFloat_CheckExact(o1) &
                               PyFloat_CheckExact(o2) & PyFloat_CheckExact(o3)), 0)) break;
        double a0 = PyFloat_AS_DOUBLE(o0) + bias, a1 = PyFloat_AS_DOUBLE(o1) + bias;
        double a2 = PyFloat_AS_DOUBLE(o2) + bias, a3 = PyFloat_AS_DOUBLE(o3) + bias;
        if (__builtin_expect((fabs(a0) <= 708.0) & (fabs(a1) <= 708.0) &
                             (fabs(a2) <= 708.0) & (fabs(a3) <= 708.0), 1)) {
            s0 += _pyblitz_fast_exp_unchecked(a0);
            s1 += _pyblitz_fast_exp_unchecked(a1);
            s2 += _pyblitz_fast_exp_unchecked(a2);
            s3 += _pyblitz_fast_exp_unchecked(a3);
        } else {
            s0 += _pyblitz_fast_exp(a0) + _pyblitz_fast_exp(a1)
                + _pyblitz_fast_exp(a2) + _pyblitz_fast_exp(a3);
        }
    }
    double s = (s0 + s1) + (s2 + s3);
#endif
    for (; i < hi; i++) {
        PyObject *it = items[i];
        double v;
        if (__builtin_expect(PyFloat_CheckExact(it), 1)) {
            v = PyFloat_AS_DOUBLE(it);
        } else if (PyLong_CheckExact(it)) {
            int ov = 0; long long lv = PyLong_AsLongLongAndOverflow(it, &ov);
            if (ov) return DEOPT_OVERFLOW;
            v = (double)lv;
        } else {
            return DEOPT_ELEMENT;
        }
        s += _pyblitz_fast_exp(v + bias);
    }
    *out_sum = s;
    return EXEC_OK;
}

/* NaN-propagating SIMD max/min reduction over contiguous double slice [lo, hi).
 * Any NaN in the slice or init_val propagates to the return value so Tier 3's
 * post-kernel isfinite() exit barrier cleanly deopts to Tier 2/0. */
static inline double _pyblitz_fast_minmax_f64(
    const double *restrict xs, Py_ssize_t lo, Py_ssize_t hi, double init_val, int is_max
) {
    double m = init_val;
    Py_ssize_t i = lo;
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(FAST_PORTABLE_FALLBACK)
    if (hi - lo >= 8) {
        float64x2_t v0 = vdupq_n_f64(m);
        float64x2_t v1 = v0, v2 = v0, v3 = v0;
        if (is_max) {
            for (; i + 8 <= hi; i += 8) {
                v0 = vmaxq_f64(v0, vld1q_f64(xs + i));
                v1 = vmaxq_f64(v1, vld1q_f64(xs + i + 2));
                v2 = vmaxq_f64(v2, vld1q_f64(xs + i + 4));
                v3 = vmaxq_f64(v3, vld1q_f64(xs + i + 6));
            }
            v0 = vmaxq_f64(vmaxq_f64(v0, v1), vmaxq_f64(v2, v3));
            m = vmaxvq_f64(v0);
        } else {
            for (; i + 8 <= hi; i += 8) {
                v0 = vminq_f64(v0, vld1q_f64(xs + i));
                v1 = vminq_f64(v1, vld1q_f64(xs + i + 2));
                v2 = vminq_f64(v2, vld1q_f64(xs + i + 4));
                v3 = vminq_f64(v3, vld1q_f64(xs + i + 6));
            }
            v0 = vminq_f64(vminq_f64(v0, v1), vminq_f64(v2, v3));
            m = vminvq_f64(v0);
        }
    }
#else
    if (hi - lo >= 4) {
        double m0 = m, m1 = m, m2 = m, m3 = m;
        if (is_max) {
            for (; i + 4 <= hi; i += 4) {
                double a = xs[i], b = xs[i + 1], c = xs[i + 2], d = xs[i + 3];
                m0 = (a > m0 || a != a) ? a : m0;
                m1 = (b > m1 || b != b) ? b : m1;
                m2 = (c > m2 || c != c) ? c : m2;
                m3 = (d > m3 || d != d) ? d : m3;
            }
            if (m1 > m0 || m1 != m1) m0 = m1;
            if (m2 > m0 || m2 != m2) m0 = m2;
            if (m3 > m0 || m3 != m3) m0 = m3;
            m = m0;
        } else {
            for (; i + 4 <= hi; i += 4) {
                double a = xs[i], b = xs[i + 1], c = xs[i + 2], d = xs[i + 3];
                m0 = (a < m0 || a != a) ? a : m0;
                m1 = (b < m1 || b != b) ? b : m1;
                m2 = (c < m2 || c != c) ? c : m2;
                m3 = (d < m3 || d != d) ? d : m3;
            }
            if (m1 < m0 || m1 != m1) m0 = m1;
            if (m2 < m0 || m2 != m2) m0 = m2;
            if (m3 < m0 || m3 != m3) m0 = m3;
            m = m0;
        }
    }
#endif
    if (is_max) {
        for (; i < hi; i++) {
            double v = xs[i];
            if (v > m || v != v) m = v;
        }
    } else {
        for (; i < hi; i++) {
            double v = xs[i];
            if (v < m || v != v) m = v;
        }
    }
    return m;
}

/* 4-way unrolled, guard-coalesced, dual-prefetched boxed PyList[float] NaN-propagating
 * min/max reduction over [lo, hi). Falls back to exact unboxing on mixed int/trap. */
static inline ExecStatus _pyblitz_fast_minmax_pylist_f64(
    PyObject *list_obj, Py_ssize_t lo, Py_ssize_t hi, double init_val, int is_max, double *out_m
) {
    PyObject *const *restrict items = ((PyListObject *)list_obj)->ob_item;
    Py_ssize_t i = lo;
    Py_ssize_t npf = (hi > 19) ? (hi - 19) : 0;
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(FAST_PORTABLE_FALLBACK)
    float64x2_t vm0 = vdupq_n_f64(init_val);
    float64x2_t vm1 = vm0;
    if (is_max) {
        for (; i < npf; i += 4) {
            __builtin_prefetch(items[i + 16], 0, 0);
            __builtin_prefetch(items[i + 18], 0, 0);
            PyObject *o0 = items[i], *o1 = items[i + 1], *o2 = items[i + 2], *o3 = items[i + 3];
            if (__builtin_expect(!(PyFloat_CheckExact(o0) & PyFloat_CheckExact(o1) &
                                   PyFloat_CheckExact(o2) & PyFloat_CheckExact(o3)), 0)) break;
            float64x2_t a = { PyFloat_AS_DOUBLE(o0), PyFloat_AS_DOUBLE(o1) };
            float64x2_t b = { PyFloat_AS_DOUBLE(o2), PyFloat_AS_DOUBLE(o3) };
            vm0 = vmaxq_f64(vm0, a);
            vm1 = vmaxq_f64(vm1, b);
        }
        double m = vmaxvq_f64(vmaxq_f64(vm0, vm1));
        for (; i < hi; i++) {
            PyObject *it = items[i];
            double v;
            if (__builtin_expect(PyFloat_CheckExact(it), 1)) {
                v = PyFloat_AS_DOUBLE(it);
            } else if (PyLong_CheckExact(it)) {
                int ov = 0; long long lv = PyLong_AsLongLongAndOverflow(it, &ov);
                if (ov) return DEOPT_OVERFLOW;
                v = (double)lv;
            } else {
                return DEOPT_ELEMENT;
            }
            if (v > m || v != v) m = v;
        }
        *out_m = m;
        return EXEC_OK;
    } else {
        for (; i < npf; i += 4) {
            __builtin_prefetch(items[i + 16], 0, 0);
            __builtin_prefetch(items[i + 18], 0, 0);
            PyObject *o0 = items[i], *o1 = items[i + 1], *o2 = items[i + 2], *o3 = items[i + 3];
            if (__builtin_expect(!(PyFloat_CheckExact(o0) & PyFloat_CheckExact(o1) &
                                   PyFloat_CheckExact(o2) & PyFloat_CheckExact(o3)), 0)) break;
            float64x2_t a = { PyFloat_AS_DOUBLE(o0), PyFloat_AS_DOUBLE(o1) };
            float64x2_t b = { PyFloat_AS_DOUBLE(o2), PyFloat_AS_DOUBLE(o3) };
            vm0 = vminq_f64(vm0, a);
            vm1 = vminq_f64(vm1, b);
        }
        double m = vminvq_f64(vminq_f64(vm0, vm1));
        for (; i < hi; i++) {
            PyObject *it = items[i];
            double v;
            if (__builtin_expect(PyFloat_CheckExact(it), 1)) {
                v = PyFloat_AS_DOUBLE(it);
            } else if (PyLong_CheckExact(it)) {
                int ov = 0; long long lv = PyLong_AsLongLongAndOverflow(it, &ov);
                if (ov) return DEOPT_OVERFLOW;
                v = (double)lv;
            } else {
                return DEOPT_ELEMENT;
            }
            if (v < m || v != v) m = v;
        }
        *out_m = m;
        return EXEC_OK;
    }
#else
    double m0 = init_val, m1 = init_val, m2 = init_val, m3 = init_val;
    for (; i < npf; i += 4) {
        __builtin_prefetch(items[i + 16], 0, 0);
        __builtin_prefetch(items[i + 18], 0, 0);
        PyObject *o0 = items[i], *o1 = items[i + 1], *o2 = items[i + 2], *o3 = items[i + 3];
        if (__builtin_expect(!(PyFloat_CheckExact(o0) & PyFloat_CheckExact(o1) &
                               PyFloat_CheckExact(o2) & PyFloat_CheckExact(o3)), 0)) break;
        double a = PyFloat_AS_DOUBLE(o0), b = PyFloat_AS_DOUBLE(o1);
        double c = PyFloat_AS_DOUBLE(o2), d = PyFloat_AS_DOUBLE(o3);
        if (is_max) {
            m0 = (a > m0 || a != a) ? a : m0;
            m1 = (b > m1 || b != b) ? b : m1;
            m2 = (c > m2 || c != c) ? c : m2;
            m3 = (d > m3 || d != d) ? d : m3;
        } else {
            m0 = (a < m0 || a != a) ? a : m0;
            m1 = (b < m1 || b != b) ? b : m1;
            m2 = (c < m2 || c != c) ? c : m2;
            m3 = (d < m3 || d != d) ? d : m3;
        }
    }
    double m = m0;
    if (is_max) {
        if (m1 > m || m1 != m1) m = m1;
        if (m2 > m || m2 != m2) m = m2;
        if (m3 > m || m3 != m3) m = m3;
    } else {
        if (m1 < m || m1 != m1) m = m1;
        if (m2 < m || m2 != m2) m = m2;
        if (m3 < m || m3 != m3) m = m3;
    }
    for (; i < hi; i++) {
        PyObject *it = items[i];
        double v;
        if (__builtin_expect(PyFloat_CheckExact(it), 1)) {
            v = PyFloat_AS_DOUBLE(it);
        } else if (PyLong_CheckExact(it)) {
            int ov = 0; long long lv = PyLong_AsLongLongAndOverflow(it, &ov);
            if (ov) return DEOPT_OVERFLOW;
            v = (double)lv;
        } else {
            return DEOPT_ELEMENT;
        }
        if (is_max ? (v > m || v != v) : (v < m || v != v)) m = v;
    }
    *out_m = m;
    return EXEC_OK;
#endif
}

/* Tight unchecked SIMD sum_{i=0}^{n-1} exp(xs[i] + bias) when caller has ALREADY
 * proven all elements satisfy |xs[i] + bias| <= 708.0 and are finite. */
static inline double _pyblitz_fast_exp_sum_unchecked_f64(
    const double *restrict xs, Py_ssize_t n, double bias
) {
    Py_ssize_t i = 0;
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(FAST_PORTABLE_FALLBACK)
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t vbias = vdupq_n_f64(bias);
    for (; i + 4 <= n; i += 4) {
        float64x2_t x0 = vaddq_f64(vld1q_f64(xs + i), vbias);
        float64x2_t x1 = vaddq_f64(vld1q_f64(xs + i + 2), vbias);
        acc0 = vaddq_f64(acc0, _pyblitz_vexp_unchecked_f64x2(x0));
        acc1 = vaddq_f64(acc1, _pyblitz_vexp_unchecked_f64x2(x1));
    }
    double s = vaddvq_f64(vaddq_f64(acc0, acc1));
#else
    double s = 0.0;
    {
#if defined(__clang__)
        #pragma clang fp reassociate(on) contract(fast)
        #pragma clang loop vectorize(enable) interleave(enable)
#endif
        for (; i < n; i++) {
            s += _pyblitz_fast_exp_unchecked(xs[i] + bias);
        }
    }
    return s;
#endif
    for (; i < n; i++) {
        s += _pyblitz_fast_exp_unchecked(xs[i] + bias);
    }
    return s;
}

/* Vectorized (max, sum(exp(x - max))) over contiguous double array.
 * Pass 1 computes BOTH min and max in a single 8-wide NEON sweep (~0.010 ms for 100k).
 * When (max - min) <= 708.0 (99.9999% of inputs), Pass 2 runs zero-branch unchecked
 * NEON exp (~0.055 ms for 100k); otherwise falls back to exact block-checked exp. */
static inline ExecStatus _pyblitz_fast_online_max_exp_f64(
    const double *restrict xs, Py_ssize_t n, double *out_m, double *out_s
) {
    if (n <= 0) return DEOPT_LENGTH;
    double hi = xs[0], lo = xs[0];
    Py_ssize_t i = 1;
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(FAST_PORTABLE_FALLBACK)
    if (n >= 8) {
        float64x2_t mx0 = vld1q_f64(xs),     mx1 = vld1q_f64(xs + 2);
        float64x2_t mx2 = vld1q_f64(xs + 4), mx3 = vld1q_f64(xs + 6);
        float64x2_t mn0 = mx0, mn1 = mx1, mn2 = mx2, mn3 = mx3;
        i = 8;
        for (; i + 8 <= n; i += 8) {
            float64x2_t a = vld1q_f64(xs + i),     b = vld1q_f64(xs + i + 2);
            float64x2_t c = vld1q_f64(xs + i + 4), d = vld1q_f64(xs + i + 6);
            mx0 = vmaxq_f64(mx0, a); mn0 = vminq_f64(mn0, a);
            mx1 = vmaxq_f64(mx1, b); mn1 = vminq_f64(mn1, b);
            mx2 = vmaxq_f64(mx2, c); mn2 = vminq_f64(mn2, c);
            mx3 = vmaxq_f64(mx3, d); mn3 = vminq_f64(mn3, d);
        }
        hi = vmaxvq_f64(vmaxq_f64(vmaxq_f64(mx0, mx1), vmaxq_f64(mx2, mx3)));
        lo = vminvq_f64(vminq_f64(vminq_f64(mn0, mn1), vminq_f64(mn2, mn3)));
    }
#endif
    for (; i < n; i++) {
        double v = xs[i];
        if (v > hi || v != v) hi = v;
        if (v < lo || v != v) lo = v;
    }
    if (__builtin_expect(!isfinite(hi) || !isfinite(lo), 0)) return DEOPT_NUMERIC;
    double s;
    if (__builtin_expect((hi - lo) <= 708.0, 1)) {
        s = _pyblitz_fast_exp_sum_unchecked_f64(xs, n, -hi);
    } else {
        s = _pyblitz_fast_exp_sum_f64(xs, 0, n, -hi);
    }
    *out_m = hi;
    *out_s = s;
    return EXEC_OK;
}

/* Single-pass fused streaming online (max, sum(exp(x - max))) over boxed PyList[float].
 * Seeds running max `m` from the first up-to-64 elements, then streams all remaining
 * 4-element quads in ONE pass overlapping PyFloatObject* pointer-chasing with NEON
 * `_pyblitz_vexp_unchecked_f64x2` (zero scratch buffer, zero second pass!). Whenever
 * a rare new maximum or out-of-range/NaN quad occurs, rescales `s` exactly or deopts. */
static inline ExecStatus _pyblitz_fast_online_max_exp_pylist_f64(
    PyObject *list_obj, Py_ssize_t n, double *out_m, double *out_s
) {
    if (n <= 0) return DEOPT_LENGTH;
    PyObject *const *restrict items = ((PyListObject *)list_obj)->ob_item;
    double blk[64];
    Py_ssize_t seed_n = (n < 64) ? n : 64;
    double m = -INFINITY;
    double bmin = INFINITY;
    for (Py_ssize_t k = 0; k < seed_n; k++) {
        PyObject *it = items[k];
        double v;
        if (__builtin_expect(PyFloat_CheckExact(it), 1)) {
            v = PyFloat_AS_DOUBLE(it);
        } else if (PyLong_CheckExact(it)) {
            int ov = 0; long long lv = PyLong_AsLongLongAndOverflow(it, &ov);
            if (ov) return DEOPT_OVERFLOW;
            v = (double)lv;
        } else {
            return DEOPT_ELEMENT;
        }
        blk[k] = v;
        if (v > m || v != v) m = v;
        if (v < bmin || v != v) bmin = v;
    }
    if (__builtin_expect(!isfinite(m) || !isfinite(bmin), 0)) return DEOPT_NUMERIC;
    double s = ((m - bmin) <= 708.0)
        ? _pyblitz_fast_exp_sum_unchecked_f64(blk, seed_n, -m)
        : _pyblitz_fast_exp_sum_f64(blk, 0, seed_n, -m);

    Py_ssize_t i = seed_n;
    Py_ssize_t npf = (n > 19) ? (n - 19) : 0;
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(FAST_PORTABLE_FALLBACK)
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t vm = vdupq_n_f64(m);
    double m_lo = m - 708.0;
    for (; i < npf; i += 4) {
        __builtin_prefetch(items[i + 16], 0, 0);
        __builtin_prefetch(items[i + 17], 0, 0);
        __builtin_prefetch(items[i + 18], 0, 0);
        __builtin_prefetch(items[i + 19], 0, 0);
        PyObject *o0 = items[i], *o1 = items[i + 1];
        PyObject *o2 = items[i + 2], *o3 = items[i + 3];
        if (__builtin_expect(!(PyFloat_CheckExact(o0) & PyFloat_CheckExact(o1) &
                               PyFloat_CheckExact(o2) & PyFloat_CheckExact(o3)), 0)) break;
        float64x2_t a = { PyFloat_AS_DOUBLE(o0), PyFloat_AS_DOUBLE(o1) };
        float64x2_t b = { PyFloat_AS_DOUBLE(o2), PyFloat_AS_DOUBLE(o3) };
        double qmax = vmaxvq_f64(vmaxq_f64(a, b));
        double qmin = vminvq_f64(vminq_f64(a, b));
        if (__builtin_expect((qmax <= m) & (qmin >= m_lo), 1)) {
            acc0 = vaddq_f64(acc0, _pyblitz_vexp_unchecked_f64x2(vsubq_f64(a, vm)));
            acc1 = vaddq_f64(acc1, _pyblitz_vexp_unchecked_f64x2(vsubq_f64(b, vm)));
        } else {
            if (__builtin_expect(!isfinite(qmax) || !isfinite(qmin), 0)) return DEOPT_NUMERIC;
            if (qmax > m) {
                s = (s + vaddvq_f64(vaddq_f64(acc0, acc1))) * _pyblitz_fast_exp(m - qmax);
                acc0 = vdupq_n_f64(0.0);
                acc1 = vdupq_n_f64(0.0);
                m = qmax;
                vm = vdupq_n_f64(m);
                m_lo = m - 708.0;
            }
            s += _pyblitz_fast_exp(PyFloat_AS_DOUBLE(o0) - m)
               + _pyblitz_fast_exp(PyFloat_AS_DOUBLE(o1) - m)
               + _pyblitz_fast_exp(PyFloat_AS_DOUBLE(o2) - m)
               + _pyblitz_fast_exp(PyFloat_AS_DOUBLE(o3) - m);
        }
    }
    s += vaddvq_f64(vaddq_f64(acc0, acc1));
#else
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    double m_lo = m - 708.0;
    for (; i < npf; i += 4) {
        __builtin_prefetch(items[i + 16], 0, 0);
        __builtin_prefetch(items[i + 18], 0, 0);
        PyObject *o0 = items[i], *o1 = items[i + 1];
        PyObject *o2 = items[i + 2], *o3 = items[i + 3];
        if (__builtin_expect(!(PyFloat_CheckExact(o0) & PyFloat_CheckExact(o1) &
                               PyFloat_CheckExact(o2) & PyFloat_CheckExact(o3)), 0)) break;
        double v0 = PyFloat_AS_DOUBLE(o0), v1 = PyFloat_AS_DOUBLE(o1);
        double v2 = PyFloat_AS_DOUBLE(o2), v3 = PyFloat_AS_DOUBLE(o3);
        if (__builtin_expect((v0 <= m) & (v1 <= m) & (v2 <= m) & (v3 <= m) &
                             (v0 >= m_lo) & (v1 >= m_lo) & (v2 >= m_lo) & (v3 >= m_lo), 1)) {
            s0 += _pyblitz_fast_exp_unchecked(v0 - m);
            s1 += _pyblitz_fast_exp_unchecked(v1 - m);
            s2 += _pyblitz_fast_exp_unchecked(v2 - m);
            s3 += _pyblitz_fast_exp_unchecked(v3 - m);
        } else {
            double qmax = v0;
            if (v1 > qmax || v1 != v1) qmax = v1;
            if (v2 > qmax || v2 != v2) qmax = v2;
            if (v3 > qmax || v3 != v3) qmax = v3;
            if (__builtin_expect(!isfinite(qmax) || !isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(v3), 0)) {
                return DEOPT_NUMERIC;
            }
            if (qmax > m) {
                s = (s + (s0 + s1) + (s2 + s3)) * _pyblitz_fast_exp(m - qmax);
                s0 = s1 = s2 = s3 = 0.0;
                m = qmax;
                m_lo = m - 708.0;
            }
            s += _pyblitz_fast_exp(v0 - m) + _pyblitz_fast_exp(v1 - m)
               + _pyblitz_fast_exp(v2 - m) + _pyblitz_fast_exp(v3 - m);
        }
    }
    s += (s0 + s1) + (s2 + s3);
#endif
    for (; i < n; i++) {
        PyObject *it = items[i];
        double v;
        if (__builtin_expect(PyFloat_CheckExact(it), 1)) {
            v = PyFloat_AS_DOUBLE(it);
        } else if (PyLong_CheckExact(it)) {
            int ov = 0; long long lv = PyLong_AsLongLongAndOverflow(it, &ov);
            if (ov) return DEOPT_OVERFLOW;
            v = (double)lv;
        } else {
            return DEOPT_ELEMENT;
        }
        if (__builtin_expect(!isfinite(v), 0)) return DEOPT_NUMERIC;
        if (v > m) {
            s = s * _pyblitz_fast_exp(m - v) + 1.0;
            m = v;
        } else {
            s += _pyblitz_fast_exp(v - m);
        }
    }
    *out_m = m;
    *out_s = s;
    return EXEC_OK;
}
"""


def _match_minmax_loop_body(
    body: list[ast.stmt],
    ivar: str,
    var_types: dict[str, str],
) -> tuple[str, str, str | None, bool] | None:
    """Match a simple `list[f64]` min/max reduction body:

        v = xs[i]           # optional temp binding
        if v > m:           # or `if xs[i] > m:` / `if m < v:` (and `<` / `>` for min)
            m = v

    Returns `(list_param, acc_var, tmp_var_or_None, is_max)` or None.
    """
    tmp_var: str | None = None
    list_param: str | None = None
    if_stmt: ast.If | None = None

    if len(body) == 2:
        s0, s1 = body
        if (
            isinstance(s0, ast.Assign)
            and len(s0.targets) == 1
            and isinstance(s0.targets[0], ast.Name)
            and isinstance(s0.value, ast.Subscript)
            and isinstance(s0.value.value, ast.Name)
            and var_types.get(s0.value.value.id) == "list[f64]"
            and isinstance(s0.value.slice, ast.Name)
            and s0.value.slice.id == ivar
            and isinstance(s1, ast.If)
            and not s1.orelse
        ):
            tmp_var = s0.targets[0].id
            list_param = s0.value.value.id
            if_stmt = s1
    elif len(body) == 1 and isinstance(body[0], ast.If) and not body[0].orelse:
        if_stmt = body[0]

    if if_stmt is None or len(if_stmt.body) != 1:
        return None
    assign = if_stmt.body[0]
    if not (isinstance(assign, ast.Assign) and len(assign.targets) == 1 and isinstance(assign.targets[0], ast.Name)):
        return None
    acc_var = assign.targets[0].id
    if var_types.get(acc_var) != "f64" or acc_var == ivar or acc_var == tmp_var:
        return None

    def _is_elem_ref(expr: ast.expr) -> str | None:
        if tmp_var is not None and isinstance(expr, ast.Name) and expr.id == tmp_var:
            return list_param
        if (
            isinstance(expr, ast.Subscript)
            and isinstance(expr.value, ast.Name)
            and var_types.get(expr.value.id) == "list[f64]"
            and isinstance(expr.slice, ast.Name)
            and expr.slice.id == ivar
        ):
            return expr.value.id
        return None

    rhs_p = _is_elem_ref(assign.value)
    if rhs_p is None:
        return None
    if list_param is None:
        list_param = rhs_p
    elif list_param != rhs_p:
        return None

    test = if_stmt.test
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1):
        return None
    op = test.ops[0]
    left = test.left
    right = test.comparators[0]

    is_max: bool | None = None
    if _is_elem_ref(left) == list_param and isinstance(right, ast.Name) and right.id == acc_var:
        if isinstance(op, (ast.Gt, ast.GtE)):
            is_max = True
        elif isinstance(op, (ast.Lt, ast.LtE)):
            is_max = False
    elif isinstance(left, ast.Name) and left.id == acc_var and _is_elem_ref(right) == list_param:
        if isinstance(op, (ast.Lt, ast.LtE)):
            is_max = True
        elif isinstance(op, (ast.Gt, ast.GtE)):
            is_max = False

    if is_max is None:
        return None
    return list_param, acc_var, tmp_var, is_max


def try_emit_tier3_minmax_range_loop(
    emitter: Any,
    stmt: ast.For,
    ivar: str,
    start_c: str,
    stop_tmp: str,
    const_step: int | None,
) -> bool:
    """Emit vectorized Tier 3 min/max reduction for unit-step (`+1` or `-1`) `range` loops over `list[f64]`."""
    if emitter.tier != 3 or const_step not in (1, -1):
        return False
    matched = _match_minmax_loop_body(stmt.body, ivar, emitter.var_types)
    if matched is None:
        return False

    list_param, acc_var, tmp_var, is_max = matched
    is_max_int = 1 if is_max else 0

    st_tmp = emitter._next_tmp("mm_st")
    lo_tmp = emitter._next_tmp("mm_lo")
    hi_tmp = emitter._next_tmp("mm_hi")
    emitter._emit(f"const int64_t {st_tmp} = (int64_t)({start_c});")

    if const_step == 1:
        emitter._emit(f"if ({st_tmp} < {stop_tmp}) {{")
        emitter.indent += 1
        emitter._emit(f"const Py_ssize_t {lo_tmp} = (Py_ssize_t){st_tmp};")
        emitter._emit(f"const Py_ssize_t {hi_tmp} = (Py_ssize_t){stop_tmp};")
    else:
        emitter._emit(f"if ({st_tmp} > {stop_tmp}) {{")
        emitter.indent += 1
        emitter._emit(f"const Py_ssize_t {lo_tmp} = (Py_ssize_t)({stop_tmp} + 1);")
        emitter._emit(f"const Py_ssize_t {hi_tmp} = (Py_ssize_t)({st_tmp} + 1);")

    emitter._emit(
        f"if (__builtin_expect({lo_tmp} < 0 || {hi_tmp} > _len_{list_param}, 0)) return DEOPT_LENGTH;"
    )
    if emitter.use_unpacked_buffers:
        emitter._emit(
            f"{acc_var} = _pyblitz_fast_minmax_f64(_buf_{list_param}, {lo_tmp}, {hi_tmp}, {acc_var}, {is_max_int});"
        )
    else:
        st_var = emitter._next_tmp("mm_rc")
        emitter._emit(
            f"ExecStatus {st_var} = _pyblitz_fast_minmax_pylist_f64({list_param}, {lo_tmp}, {hi_tmp}, {acc_var}, {is_max_int}, &{acc_var});"
        )
        emitter._emit(f"if (__builtin_expect({st_var} != EXEC_OK, 0)) return {st_var};")

    if tmp_var is not None:
        if tmp_var not in emitter.var_types:
            emitter.var_types[tmp_var] = "f64"
            if tmp_var not in emitter.param_types:
                emitter.hoisted_scalars[tmp_var] = "double"
        last_idx = f"({hi_tmp} - 1)" if const_step == 1 else lo_tmp
        if emitter.use_unpacked_buffers:
            emitter._emit(f"{tmp_var} = _buf_{list_param}[{last_idx}];")
        else:
            last_obj = emitter._next_tmp("mm_lo_obj")
            emitter._emit(f"PyObject *{last_obj} = PyList_GET_ITEM({list_param}, {last_idx});")
            emitter._emit(
                f"{tmp_var} = PyFloat_CheckExact({last_obj}) ? PyFloat_AS_DOUBLE({last_obj}) : (double)PyLong_AsLongLong({last_obj});"
            )

    emitter.indent -= 1
    emitter._emit("}")
    return True


def _is_loop_invariant_scalar(expr: ast.expr, ivar: str, var_types: dict[str, str]) -> bool:
    """Return True if `expr` is a simple scalar expression independent of `ivar` and container reads."""
    for sub in ast.walk(expr):
        if isinstance(sub, (ast.Subscript, ast.Call)):
            return False
        if isinstance(sub, ast.Name):
            if sub.id == ivar or var_types.get(sub.id) not in ("f64", "i64"):
                return False
    return True


def try_emit_tier3_exp_sum_loop(
    emitter: Any,
    stmt: ast.For,
    ivar: str,
    start_c: str,
    stop_tmp: str,
) -> bool:
    """Emit block-checked SIMD `exp` sum for Tier 3 loops of the form:

        for i in range(start, stop):
            s += math.exp(xs[i])            # or xs[i] - m, xs[i] + b, b + xs[i]

    Works for both zero-copy unpacked buffers (`_buf_xs`) and boxed `PyList`s.
    """
    if not (emitter.tier == 3 and emitter.use_fast_math):
        return False
    if len(stmt.body) != 1:
        return False
    s0 = stmt.body[0]
    if not (
        isinstance(s0, ast.AugAssign)
        and isinstance(s0.target, ast.Name)
        and isinstance(s0.op, ast.Add)
    ):
        return False
    acc = s0.target.id
    if acc == ivar or emitter.var_types.get(acc) != "f64":
        return False

    call = s0.value
    if not (
        isinstance(call, ast.Call)
        and emitter._call_name(call) in ("exp", "math.exp")
        and len(call.args) == 1
    ):
        return False

    def _match_list_sub(e: ast.expr) -> str | None:
        if (
            isinstance(e, ast.Subscript)
            and isinstance(e.value, ast.Name)
            and emitter.var_types.get(e.value.id) == "list[f64]"
            and isinstance(e.slice, ast.Name)
            and e.slice.id == ivar
        ):
            return e.value.id
        return None

    arg = call.args[0]
    list_param: str | None = None
    bias_expr: str = "0.0"

    direct_p = _match_list_sub(arg)
    if direct_p is not None:
        list_param = direct_p
        bias_expr = "0.0"
    elif isinstance(arg, ast.BinOp) and isinstance(arg.op, (ast.Sub, ast.Add)):
        lp = _match_list_sub(arg.left)
        rp = _match_list_sub(arg.right)
        if lp is not None and _is_loop_invariant_scalar(arg.right, ivar, emitter.var_types):
            bv, _ = emitter.emit_expr(arg.right)
            list_param = lp
            bias_expr = f"(-((double)({bv})))" if isinstance(arg.op, ast.Sub) else f"((double)({bv}))"
        elif isinstance(arg.op, ast.Add) and rp is not None and _is_loop_invariant_scalar(arg.left, ivar, emitter.var_types):
            bv, _ = emitter.emit_expr(arg.left)
            list_param = rp
            bias_expr = f"((double)({bv}))"

    if list_param is None:
        return False

    st_tmp = emitter._next_tmp("es_st")
    lo_tmp = emitter._next_tmp("es_lo")
    hi_tmp = emitter._next_tmp("es_hi")
    bias_tmp = emitter._next_tmp("es_bias")
    part_tmp = emitter._next_tmp("es_part")

    emitter._emit(f"const int64_t {st_tmp} = (int64_t)({start_c});")
    emitter._emit(f"if ({st_tmp} < {stop_tmp}) {{")
    emitter.indent += 1
    emitter._emit(f"const Py_ssize_t {lo_tmp} = (Py_ssize_t){st_tmp};")
    emitter._emit(f"const Py_ssize_t {hi_tmp} = (Py_ssize_t){stop_tmp};")
    emitter._emit(
        f"if (__builtin_expect({lo_tmp} < 0 || {hi_tmp} > _len_{list_param}, 0)) return DEOPT_LENGTH;"
    )
    emitter._emit(f"const double {bias_tmp} = {bias_expr};")
    if emitter.use_unpacked_buffers:
        if getattr(emitter, "allow_parallel", True) and not getattr(emitter, "parallel_slice_mode", None):
            span_tmp = emitter._next_tmp("es_span")
            ctx_tmp = emitter._next_tmp("es_ctx")
            req_tmp = emitter._next_tmp("es_req")
            nt_tmp = emitter._next_tmp("es_nt")
            acc_tmp = emitter._next_tmp("es_pacc")
            t_idx = emitter._next_tmp("es_t")
            emitter._emit(f"const Py_ssize_t {span_tmp} = {hi_tmp} - {lo_tmp};")
            emitter._emit(
                f"if ({span_tmp} >= 8192 && {span_tmp} <= (INT64_MAX / PYBLITZ_MAX_THREADS)) {{"
            )
            emitter.indent += 1
            emitter._emit(f"_PyBlitzExpSumParCtx {ctx_tmp};")
            emitter._emit(f"{ctx_tmp}.xs = _buf_{list_param};")
            emitter._emit(f"{ctx_tmp}.lo = {lo_tmp};")
            emitter._emit(f"{ctx_tmp}.hi = {hi_tmp};")
            emitter._emit(f"{ctx_tmp}.bias = {bias_tmp};")
            emitter._emit(f"{ctx_tmp}.unchecked = 0;")
            emitter._emit(f"int {req_tmp} = (int)({span_tmp} / 2048);")
            emitter._emit(f"if ({req_tmp} > PYBLITZ_MAX_THREADS) {req_tmp} = PYBLITZ_MAX_THREADS;")
            emitter._emit(
                f"int {nt_tmp} = _pyblitz_pool_run(_pyblitz_exp_sum_par_trampoline, &{ctx_tmp}, {req_tmp});"
            )
            emitter._emit("PYBLITZ_STAT_INC(_stat_parallel_hits);")
            emitter._emit(f"if (__builtin_expect({nt_tmp} > 0, 1)) {{")
            emitter.indent += 1
            emitter._emit(f"double {acc_tmp} = 0.0;")
            emitter._emit(f"for (int {t_idx} = 0; {t_idx} < {nt_tmp}; {t_idx}++) {{")
            emitter.indent += 1
            emitter._emit(f"{acc_tmp} += {ctx_tmp}.partials[{t_idx}];")
            emitter.indent -= 1
            emitter._emit("}")
            emitter._emit(f"{acc} += {acc_tmp};")
            emitter.indent -= 1
            emitter._emit("} else {")
            emitter.indent += 1
            emitter._emit(
                f"{acc} += _pyblitz_fast_exp_sum_f64(_buf_{list_param}, {lo_tmp}, {hi_tmp}, {bias_tmp});"
            )
            emitter.indent -= 1
            emitter._emit("}")
            emitter.indent -= 1
            emitter._emit("} else {")
            emitter.indent += 1
            emitter._emit(
                f"{acc} += _pyblitz_fast_exp_sum_f64(_buf_{list_param}, {lo_tmp}, {hi_tmp}, {bias_tmp});"
            )
            emitter.indent -= 1
            emitter._emit("}")
        else:
            emitter._emit(
                f"{acc} += _pyblitz_fast_exp_sum_f64(_buf_{list_param}, {lo_tmp}, {hi_tmp}, {bias_tmp});"
            )
    else:
        rc_tmp = emitter._next_tmp("es_rc")
        emitter._emit(f"double {part_tmp} = 0.0;")
        emitter._emit(
            f"ExecStatus {rc_tmp} = _pyblitz_fast_exp_sum_pylist_f64({list_param}, {lo_tmp}, {hi_tmp}, {bias_tmp}, &{part_tmp});"
        )
        emitter._emit(f"if (__builtin_expect({rc_tmp} != EXEC_OK, 0)) return {rc_tmp};")
        emitter._emit(f"{acc} += {part_tmp};")
    emitter.indent -= 1
    emitter._emit("}")
    return True


def try_emit_tier3_shared_div_tuple(
    emitter: Any,
    target: ast.Tuple | ast.List,
    value: ast.Tuple | ast.List,
) -> bool:
    """In Tier 3, strength-reduce tuple unpacking `a, b, ... = e1/d, e2/d, ...`
    when >= 2 elements divide by the same simple scalar denominator `d`:
        double _inv = 1.0 / (double)d;
        _t0 = e1 * _inv; _t1 = e2 * _inv; ...
    Eliminates redundant `fdiv` instructions in vectorizable loops like `float_bench`.
    """
    if not emitter.use_fast_math or len(target.elts) < 2:
        return False
    if not all(isinstance(t, ast.Name) for t in target.elts):
        return False

    denom_counts: dict[str, int] = {}
    for ve in value.elts:
        if (
            isinstance(ve, ast.BinOp)
            and isinstance(ve.op, ast.Div)
            and isinstance(ve.right, ast.Name)
            and emitter.var_types.get(ve.right.id) in ("f64", "i64")
        ):
            denom_counts[ve.right.id] = denom_counts.get(ve.right.id, 0) + 1

    shared = [d for d, cnt in denom_counts.items() if cnt >= 2]
    if not shared:
        return False

    inv_map: dict[str, str] = {}
    for d in shared:
        inv_tmp = emitter._next_tmp("inv")
        emitter._emit(f"const double {inv_tmp} = 1.0 / (double)({d});")
        inv_map[d] = inv_tmp

    tmps: list[tuple[str, str, str]] = []
    for tgt_elt, val_elt in zip(target.elts, value.elts):
        assert isinstance(tgt_elt, ast.Name)
        if (
            isinstance(val_elt, ast.BinOp)
            and isinstance(val_elt.op, ast.Div)
            and isinstance(val_elt.right, ast.Name)
            and val_elt.right.id in inv_map
        ):
            lval, _ = emitter.emit_expr(val_elt.left)
            tmp = emitter._next_tmp("tup")
            emitter._emit(f"double {tmp} = ((double)({lval}) * {inv_map[val_elt.right.id]});")
            tmps.append((tgt_elt.id, tmp, "f64"))
        else:
            val, vtype = emitter.emit_expr(val_elt)
            c_t = "int64_t" if vtype == "i64" else "double"
            tmp = emitter._next_tmp("tup")
            emitter._emit(f"{c_t} {tmp} = ({c_t})({val});")
            tmps.append((tgt_elt.id, tmp, vtype))

    for name, tmp, vtype in tmps:
        if name not in emitter.var_types:
            emitter.var_types[name] = vtype
            if name not in emitter.param_types:
                emitter.hoisted_scalars[name] = "int64_t" if vtype == "i64" else "double"
        c_t = "int64_t" if emitter.var_types[name] == "i64" else "double"
        emitter._emit(f"{name} = ({c_t})({tmp});")
    return True


def _is_len_of(expr: ast.expr, list_param: str, len_aliases: dict[str, str]) -> bool:
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "len"
        and len(expr.args) == 1
        and isinstance(expr.args[0], ast.Name)
        and expr.args[0].id == list_param
    ):
        return True
    if isinstance(expr, ast.Name) and len_aliases.get(expr.id) == list_param:
        return True
    return False


def _const_int(node: ast.expr) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
        if isinstance(node.operand.value, int) and not isinstance(node.operand.value, bool):
            if isinstance(node.op, ast.USub):
                return -int(node.operand.value)
            if isinstance(node.op, ast.UAdd):
                return int(node.operand.value)
    return None


def _try_emit_tier3_online_max_exp_fusion(
    emitter: Any,
    stmts: list[ast.stmt],
    idx: int,
) -> bool:
    """Fuse the 4-statement two-pass max + shifted-exp pattern into 1-pass L1-tiled online max-exp:

        m = xs[-1]                          # or m = xs[0]
        for i in range(n - 2, -1, -1):      # or for i in range(1, n):
            v = xs[i]
            if v > m: m = v
        s = 0.0
        for i in range(n):
            s += math.exp(xs[i] - m)
    """
    if not (emitter.tier == 3 and emitter.use_fast_math):
        return False
    if idx + 4 > len(stmts):
        return False
    s0, s1, s2, s3 = stmts[idx], stmts[idx + 1], stmts[idx + 2], stmts[idx + 3]

    # 1. s0: `m = xs[-1]` or `m = xs[0]`
    if not (
        isinstance(s0, ast.Assign)
        and len(s0.targets) == 1
        and isinstance(s0.targets[0], ast.Name)
        and isinstance(s0.value, ast.Subscript)
        and isinstance(s0.value.value, ast.Name)
    ):
        return False
    m_var = s0.targets[0].id
    list_param = s0.value.value.id
    if emitter.var_types.get(list_param) != "list[f64]":
        return False
    init_idx = _const_int(s0.value.slice)
    if init_idx not in (0, -1):
        return False
    is_reverse = (init_idx == -1)

    # 2. s1: max loop over remaining elements of `xs`
    if not (
        isinstance(s1, ast.For)
        and not s1.orelse
        and isinstance(s1.target, ast.Name)
        and isinstance(s1.iter, ast.Call)
        and isinstance(s1.iter.func, ast.Name)
        and s1.iter.func.id == "range"
    ):
        return False
    ivar1 = s1.target.id
    rargs1 = s1.iter.args
    if is_reverse:
        if len(rargs1) != 3:
            return False
        if not (
            isinstance(rargs1[0], ast.BinOp)
            and isinstance(rargs1[0].op, ast.Sub)
            and _is_len_of(rargs1[0].left, list_param, emitter.len_aliases)
            and _const_int(rargs1[0].right) == 2
            and _const_int(rargs1[1]) == -1
            and _const_int(rargs1[2]) == -1
        ):
            return False
    else:
        if len(rargs1) != 2:
            return False
        if not (
            _const_int(rargs1[0]) == 1
            and _is_len_of(rargs1[1], list_param, emitter.len_aliases)
        ):
            return False

    probe_types = dict(emitter.var_types)
    probe_types[m_var] = "f64"
    matched_mm = _match_minmax_loop_body(s1.body, ivar1, probe_types)
    if matched_mm is None:
        return False
    mm_p, mm_acc, mm_tmp, is_max = matched_mm
    if not (mm_p == list_param and mm_acc == m_var and is_max):
        return False

    # 3. s2: `s = 0.0` (or `s = 0`)
    if not (
        isinstance(s2, ast.Assign)
        and len(s2.targets) == 1
        and isinstance(s2.targets[0], ast.Name)
        and isinstance(s2.value, ast.Constant)
        and isinstance(s2.value.value, (int, float))
        and not isinstance(s2.value.value, bool)
        and float(s2.value.value) == 0.0
    ):
        return False
    s_var = s2.targets[0].id
    if s_var in (m_var, list_param, mm_tmp):
        return False

    # 4. s3: `for j in range(n): s += math.exp(xs[j] - m)`
    if not (
        isinstance(s3, ast.For)
        and not s3.orelse
        and isinstance(s3.target, ast.Name)
        and isinstance(s3.iter, ast.Call)
        and isinstance(s3.iter.func, ast.Name)
        and s3.iter.func.id == "range"
        and len(s3.iter.args) == 1
        and _is_len_of(s3.iter.args[0], list_param, emitter.len_aliases)
        and len(s3.body) == 1
    ):
        return False
    ivar2 = s3.target.id
    aug = s3.body[0]
    if not (
        isinstance(aug, ast.AugAssign)
        and isinstance(aug.target, ast.Name)
        and aug.target.id == s_var
        and isinstance(aug.op, ast.Add)
        and isinstance(aug.value, ast.Call)
        and emitter._call_name(aug.value) in ("exp", "math.exp")
        and len(aug.value.args) == 1
    ):
        return False
    exp_arg = aug.value.args[0]
    if not (
        isinstance(exp_arg, ast.BinOp)
        and isinstance(exp_arg.op, ast.Sub)
        and isinstance(exp_arg.left, ast.Subscript)
        and isinstance(exp_arg.left.value, ast.Name)
        and exp_arg.left.value.id == list_param
        and isinstance(exp_arg.left.slice, ast.Name)
        and exp_arg.left.slice.id == ivar2
        and isinstance(exp_arg.right, ast.Name)
        and exp_arg.right.id == m_var
    ):
        return False

    # Register scalar variables
    for vname in (m_var, s_var):
        if vname not in emitter.var_types:
            emitter.var_types[vname] = "f64"
            if vname not in emitter.param_types:
                emitter.hoisted_scalars[vname] = "double"
    if mm_tmp is not None and mm_tmp not in emitter.var_types:
        emitter.var_types[mm_tmp] = "f64"
        if mm_tmp not in emitter.param_types:
            emitter.hoisted_scalars[mm_tmp] = "double"

    rc = emitter._next_tmp("lse_rc")
    if emitter.use_unpacked_buffers:
        if getattr(emitter, "allow_parallel", True):
            ctx_tmp = emitter._next_tmp("lse_ctx")
            req_tmp = emitter._next_tmp("lse_req")
            nt_tmp = emitter._next_tmp("lse_nt")
            t_idx = emitter._next_tmp("lse_t")
            gm_tmp = emitter._next_tmp("lse_gm")
            gs_tmp = emitter._next_tmp("lse_gs")
            dm_tmp = emitter._next_tmp("lse_dm")
            emitter._emit(f"ExecStatus {rc} = EXEC_OK;")
            emitter._emit(
                f"if (_len_{list_param} >= 8192 && _len_{list_param} <= (INT64_MAX / PYBLITZ_MAX_THREADS)) {{"
            )
            emitter.indent += 1
            emitter._emit(f"_PyBlitzOnlineLseParCtx {ctx_tmp};")
            emitter._emit(f"{ctx_tmp}.xs = _buf_{list_param};")
            emitter._emit(f"{ctx_tmp}.n = _len_{list_param};")
            emitter._emit(f"int {req_tmp} = (int)(_len_{list_param} / 2048);")
            emitter._emit(f"if ({req_tmp} > PYBLITZ_MAX_THREADS) {req_tmp} = PYBLITZ_MAX_THREADS;")
            emitter._emit(
                f"int {nt_tmp} = _pyblitz_pool_run(_pyblitz_online_lse_par_trampoline, &{ctx_tmp}, {req_tmp});"
            )
            emitter._emit("PYBLITZ_STAT_INC(_stat_parallel_hits);")
            emitter._emit(f"if (__builtin_expect({nt_tmp} > 0, 1)) {{")
            emitter.indent += 1
            emitter._emit(f"for (int {t_idx} = 0; {t_idx} < {nt_tmp}; {t_idx}++) {{")
            emitter.indent += 1
            emitter._emit(
                f"if (__builtin_expect({ctx_tmp}.statuses[{t_idx}] != EXEC_OK, 0)) return {ctx_tmp}.statuses[{t_idx}];"
            )
            emitter.indent -= 1
            emitter._emit("}")
            emitter._emit(f"double {gm_tmp} = {ctx_tmp}.maxs[0];")
            emitter._emit(f"for (int {t_idx} = 1; {t_idx} < {nt_tmp}; {t_idx}++) {{")
            emitter.indent += 1
            emitter._emit(
                f"if ({ctx_tmp}.maxs[{t_idx}] > {gm_tmp} || {ctx_tmp}.maxs[{t_idx}] != {ctx_tmp}.maxs[{t_idx}]) {gm_tmp} = {ctx_tmp}.maxs[{t_idx}];"
            )
            emitter.indent -= 1
            emitter._emit("}")
            emitter._emit(f"if (__builtin_expect(!isfinite({gm_tmp}), 0)) return DEOPT_NUMERIC;")
            emitter._emit(f"double {gs_tmp} = 0.0;")
            emitter._emit(f"for (int {t_idx} = 0; {t_idx} < {nt_tmp}; {t_idx}++) {{")
            emitter.indent += 1
            emitter._emit(f"double {dm_tmp} = {ctx_tmp}.maxs[{t_idx}] - {gm_tmp};")
            emitter._emit(
                f"{gs_tmp} += ({dm_tmp} == 0.0) ? {ctx_tmp}.sums[{t_idx}] : ({ctx_tmp}.sums[{t_idx}] * exp({dm_tmp}));"
            )
            emitter.indent -= 1
            emitter._emit("}")
            emitter._emit(f"{m_var} = {gm_tmp};")
            emitter._emit(f"{s_var} = {gs_tmp};")
            emitter.indent -= 1
            emitter._emit("} else {")
            emitter.indent += 1
            emitter._emit(
                f"{rc} = _pyblitz_fast_online_max_exp_f64(_buf_{list_param}, _len_{list_param}, &{m_var}, &{s_var});"
            )
            emitter.indent -= 1
            emitter._emit("}")
            emitter.indent -= 1
            emitter._emit("} else {")
            emitter.indent += 1
            emitter._emit(
                f"{rc} = _pyblitz_fast_online_max_exp_f64(_buf_{list_param}, _len_{list_param}, &{m_var}, &{s_var});"
            )
            emitter.indent -= 1
            emitter._emit("}")
        else:
            emitter._emit(
                f"ExecStatus {rc} = _pyblitz_fast_online_max_exp_f64(_buf_{list_param}, _len_{list_param}, &{m_var}, &{s_var});"
            )
    else:
        from . import opt_par_pylist

        if getattr(emitter, "allow_parallel", True) and opt_par_pylist.ensure_par_pylist_online_lse_helper(emitter):
            emitter._emit(
                f"ExecStatus {rc} = _pyblitz_par_online_max_exp_pylist_f64({list_param}, _len_{list_param}, &{m_var}, &{s_var});"
            )
        else:
            emitter._emit(
                f"ExecStatus {rc} = _pyblitz_fast_online_max_exp_pylist_f64({list_param}, _len_{list_param}, &{m_var}, &{s_var});"
            )
    emitter._emit(f"if (__builtin_expect({rc} != EXEC_OK, 0)) return {rc};")

    if mm_tmp is not None:
        emitter._emit(f"if (_len_{list_param} >= 2) {{")
        emitter.indent += 1
        last_idx = "0" if is_reverse else f"(_len_{list_param} - 1)"
        if emitter.use_unpacked_buffers:
            emitter._emit(f"{mm_tmp} = _buf_{list_param}[{last_idx}];")
        else:
            lo_obj = emitter._next_tmp("lse_v")
            emitter._emit(f"PyObject *{lo_obj} = PyList_GET_ITEM({list_param}, {last_idx});")
            emitter._emit(
                f"{mm_tmp} = PyFloat_CheckExact({lo_obj}) ? PyFloat_AS_DOUBLE({lo_obj}) : (double)PyLong_AsLongLong({lo_obj});"
            )
        emitter.indent -= 1
        emitter._emit("}")
    return True


def _find_trig_name_calls(emitter: Any, expr: ast.expr) -> set[tuple[str, str]]:
    """Find `(kind, var_name)` pairs for `sin(v)` / `cos(v)` with simple `ast.Name` args."""
    found: set[tuple[str, str]] = set()
    for node in ast.walk(expr):
        if isinstance(node, ast.Call) and len(node.args) == 1 and isinstance(node.args[0], ast.Name):
            cname = emitter._call_name(node)
            if cname in ("sin", "math.sin"):
                found.add(("sin", node.args[0].id))
            elif cname in ("cos", "math.cos"):
                found.add(("cos", node.args[0].id))
    return found


def _try_emit_tier3_sincos_pair(emitter: Any, stmts: list[ast.stmt], idx: int) -> bool:
    """Fuse consecutive Tier 3 statements calling `sin(v)` and `cos(v)` on the same scalar `v`
    into a single `_pyblitz_fast_sincos((double)(v), &s, &c)` call."""
    if not emitter.use_fast_math or idx + 2 > len(stmts):
        return False
    s0, s1 = stmts[idx], stmts[idx + 1]
    if not (
        isinstance(s0, ast.Assign)
        and len(s0.targets) == 1
        and isinstance(s0.targets[0], ast.Name)
        and isinstance(s1, ast.Assign)
        and len(s1.targets) == 1
        and isinstance(s1.targets[0], ast.Name)
    ):
        return False
    tgt0 = s0.targets[0].id
    c0 = _find_trig_name_calls(emitter, s0.value)
    c1 = _find_trig_name_calls(emitter, s1.value)
    if not c0 or not c1:
        return False

    shared_var: str | None = None
    for kind0, v0 in c0:
        other = "cos" if kind0 == "sin" else "sin"
        if (other, v0) in c1 and v0 != tgt0 and emitter.var_types.get(v0) in ("f64", "i64"):
            shared_var = v0
            break
    if shared_var is None:
        return False

    sc_s = emitter._next_tmp("sc_s")
    sc_c = emitter._next_tmp("sc_c")
    emitter._emit(f"double {sc_s} = 0.0, {sc_c} = 0.0;")
    emitter._emit(f"_pyblitz_fast_sincos((double)({shared_var}), &{sc_s}, &{sc_c});")
    prev = getattr(emitter, "_math_call_overrides", None)
    overrides = dict(prev) if prev else {}
    overrides[("sin", shared_var)] = sc_s
    overrides[("cos", shared_var)] = sc_c
    emitter._math_call_overrides = overrides
    try:
        emitter.emit_stmt(s0)
        emitter.emit_stmt(s1)
    finally:
        emitter._math_call_overrides = prev
    return True


def emit_tier3_body(emitter: Any, stmts: list[ast.stmt]) -> None:
    """Emit a Tier 3 statement sequence with multi-statement SIMD math fusion passes."""
    i = 0
    n = len(stmts)
    while i < n:
        if _try_emit_tier3_online_max_exp_fusion(emitter, stmts, i):
            i += 4
            continue
        if _try_emit_tier3_sincos_pair(emitter, stmts, i):
            i += 2
            continue
        emitter.emit_stmt(stmts[i])
        i += 1

