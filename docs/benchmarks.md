# Benchmarks

All numbers below are tracked automatically from [`benchmarks/baseline_gate.json`](https://github.com/barisser/pyblitz/blob/master/benchmarks/baseline_gate.json) on **Darwin-arm64** (Apple Silicon, 12 CPU cores, Python 3.14.6) with **100% soundness** (`0` silent bugs).

---

## Topline Scorecard

| Metric | Current Best | Notes |
| :--- | ---: | :--- |
| **Boxed Compute Geomean** | **374.1×** | 12 plain Python (`list`/`dict`/`str`/int) workloads vs CPython |
| **Zero-Copy SIMD Geomean** | **399.3×** | 9 zero-copy (`array('d')` / `PackedRecords`) workloads vs CPython |
| **Peak Multi-Core SIMD** | **2,748×** | `particle_ke_zc_soa_50k` (`0.00844 ms` vs `23.182 ms` CPython) |
| **Peak Boxed Speedup** | **86,234×** | `sum_squares_range_boxed` (`0.00013 ms` vs `11.516 ms` CPython) |
| **Zero-Copy Atomic In-Place** | **112.9×** | `impure_scale_zc_10k` (Two-Phase Atomic Tier 1) |
| **Direct Scalar `METH_O` Latency** | **38.0 ns** | `int_cubic_direct_ns` (vs `116 ns` CPython) |
| **Adversarial Trap Soundness** | **100% (0 silent bugs)** | `14/14` PyPerf kernels · `134/134` PyPerf traps · `45/45` baseline traps |

---

## Cross-Compiler Comparison

Measured on unmodified Python kernels (Python 3.12 baseline harness):

| Property | CPython | PyPy | Numba (`@njit`) | Cython / mypyc (`.py`) | **`pyblitz` (AOT)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Unmodified Python compatibility | 100% | 100% | Partial (`TypingError`) | 100% | **100%** |
| Full CPython C-API ecosystem | Yes | Slow `cpyext` | Yes | Yes | **Yes** |
| Cold startup / warmup | Low | Low | High (~370 ms JIT) | Low | **~8 ms (AOT)** |
| Adversarial traps (45 traps) | 45/45 | 45/45 | 19/45 (**10 silent bugs**) | 45/45 (unmod) | **45/45 (0 silent bugs)** |
| Boxed compute geomean | 1.0× | 13.8× | 8.9×* | 0.8–1.2× | **52.1×** |
| Zero-copy (`array('d')` / NumPy / SoA) | 1.0× | — | 38–84× | 37–153× (typed) | **260× (up to 1,000×+)** |

*\*Numba fails to compile `list[dict]` kernels and undecorated helpers, and silently wraps `int64` overflows.*

---

## Per-Kernel Gate Breakdown

| Benchmark | Layout | pyblitz (ms) | CPython (ms) | Speedup vs CPython |
| :--- | :--- | ---: | ---: | ---: |
| `sum_squares_range_boxed` | Boxed (Int Range / Closed-Form) | 0.00013 | 11.516 | **86,234×** |
| `monte_carlo_pi_lcg_boxed` | Boxed (Multi-Core Jump-Ahead LCG) | 0.0114 | 42.722 | **3,736×** |
| `particle_ke_zc_soa_50k` | Zero-Copy (`PackedRecords` SoA) | 0.00844 | 23.182 | **2,748×** |
| `nbody_energy_zc_1000_8core` | Zero-Copy (8-Core SIMD `array('d')`) | 0.0599 | 143.22 | **2,392×** |
| `dot_product_zc_100k` | Zero-Copy (PEP 3118 `array('d')`) | 0.00554 | 7.926 | **1,431×** |
| `ascii_wordcount_188kb` | Boxed (SIMD ASCII Text Scan) | 0.00676 | 7.864 | **1,163×** |
| `nbody_energy_boxed_350` | Boxed (O(N²) `list[float]`) | 0.0174 | 14.279 | **822.7×** |
| `spectral_norm_AtAv_zc` | Zero-Copy (Helper Inlining) | 0.0188 | 13.688 | **729.2×** |
| `spectral_norm_AtAv_boxed` | Boxed (Helper Inlining) | 0.0186 | 13.029 | **700.3×** |
| `particle_pairwise_boxed_300` | Boxed (`list[dict]` Records) | 0.0210 | 14.111 | **672.2×** |
| `conv1d_unequal_zc` | Zero-Copy (Unequal-Len `array('d')`) | 0.0126 | 7.899 | **628.2×** |
| `log_sum_exp_zc` | Zero-Copy (Parallel Online LSE) | 0.0256 | 15.256 | **596.5×** |
| `mandelbrot_count_boxed` | Boxed (Bit-Exact SIMD Escape-Time) | 0.0180 | 9.715 | **539.8×** |
| `float_bench_boxed` | Boxed (Multi-Core SIMD Transcendental) | 0.0643 | 23.877 | **371.5×** |
| `log_sum_exp_boxed` | Boxed (Multi-Core Online LSE) | 0.0402 | 10.553 | **262.6×** |
| `mt_4threads_16x_dot_zc` | Zero-Copy (4-Thread `array('d')`) | 0.7413 | 126.82 | **171.1×** |
| `dot_product_boxed_100k` | Boxed (Multi-Core `list[float]`) | 0.0377 | 4.884 | **129.4×** |
| `impure_scale_zc_10k` | Zero-Copy (Atomic In-Place T1) | 0.00659 | 0.7443 | **112.9×** |
| `saxpy_list_zc` | Zero-Copy (List-Producing `array('d')`) | 1.703 | 8.855 | **5.20×** |
| `saxpy_list_boxed` | Boxed (List-Producing `list[float]`) | 1.972 | 6.279 | **3.18×** |
| `int_cubic_direct_ns` | Direct Scalar (`METH_O`) | 0.00004 | 0.00012 | **3.06×** |
| `impure_scale_boxed_10k` | Boxed (Atomic In-Place T1) | 0.1311 | 0.3129 | **2.39×** |

---

## Run Benchmarks on Your Own Machine

From a clone of the repository:

```bash
# Quick 8-kernel live speedup + soundness demo (~3s)
python3 examples/demo_speedup.py

# Built-in compiler verification + Hand-C parity suite
pyblitz bench

# Full 196-test + 134-trap soundness + 22-benchmark regression gate
python3 -m pyblitz check
```
