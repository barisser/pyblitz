# Getting Started

This guide takes you from zero to native multi-core Python in under two minutes.

## Prerequisites

- **Python 3.11+** (tested on Python 3.11, 3.12, 3.13, and 3.14)
- **`clang`** + Python C headers:
  - **macOS:** `xcode-select --install`
  - **Ubuntu / Debian:** `sudo apt update && sudo apt install -y clang python3-dev`
  - **Fedora / RHEL:** `sudo dnf install -y clang python3-devel`
- **Zero Python runtime dependencies** — `pyblitz` uses only the Python standard library.

## Installation

=== "PyPI (Recommended)"

    ```bash
    pip install pyblitz
    ```

=== "Latest from GitHub"

    ```bash
    pip install git+https://github.com/barisser/pyblitz.git
    ```

=== "Local Development"

    ```bash
    git clone https://github.com/barisser/pyblitz.git
    cd pyblitz
    pip install -e .
    ```

Verify the installation:

```bash
pyblitz --version
```

---

## 3 Ways to Accelerate Your Code

### 1. Zero-Config Auto Mode (`pyblitz.auto()`)

Add **one line** at the top of your script. `pyblitz` inspects your script (`__main__`) and any user modules you import afterward, automatically compiling eligible pure-Python compute loops while safely leaving stdlib, `site-packages`, and dynamic code untouched:

```python
import pyblitz
pyblitz.auto()  # Or simply: `import pyblitz.auto`

def dot_product(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total

xs = [float(i % 97) * 0.01 for i in range(100_000)]
ys = [float((i * 3) % 89) * 0.01 for i in range(100_000)]
print(dot_product(xs, ys))
```

!!! tip "Scope control"
    Want to accelerate only specific packages, or print what gets compiled?
    ```python
    import pyblitz
    pyblitz.auto(include=["my_app", "my_math"], exclude=["my_app.legacy"], verbose=True)
    ```
    Call `pyblitz.disable()` anytime to cleanly restore all original Python functions and remove the import hook.

### 2. Explicit Decorator (`@pyblitz.jit`)

Use `@pyblitz.jit` when you want explicit control over specific functions:

```python
import pyblitz

@pyblitz.jit
def count_words(text: str) -> int:
    words = 0
    in_word = False
    for ch in text:
        is_ws = ch == " " or ch == "\n" or ch == "\t" or ch == "\r"
        if is_ws:
            in_word = False
        elif not in_word:
            words += 1
            in_word = True
    return words

print(count_words("hello fast python world"))
print(count_words.stats())  # Inspect native tier hits and deopts
```

### 3. On-Demand Acceleration (`pyblitz.accelerate()`)

Accelerate an existing function or an already-imported module without editing its source:

```python
import pyblitz
import my_physics_module

fast_fn = pyblitz.accelerate(my_physics_module.nbody_energy)
pyblitz.accelerate(my_physics_module)  # Accelerates all eligible functions in-place
```

---

## Getting Maximum Speed with Zero-Copy Buffers

Plain Python `list[float]` already gets huge speedups (100×–800×), because `pyblitz` streams boxed lists across multiple cores in C. When you want **1,000×–4,000×** speed (matching or beating hand-written C), pass a contiguous numeric buffer instead of a boxed list — **without changing your function code at all**:

```python
from array import array
import pyblitz

@pyblitz.jit
def dot_product(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total

# Works on plain lists...
dot_product([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])

# ...and automatically unlocks zero-copy SIMD + multi-core on array('d') or 1D float64 NumPy arrays!
a = array("d", [1.0, 2.0, 3.0] * 30_000)
b = array("d", [4.0, 5.0, 6.0] * 30_000)
dot_product(a, b)
```

For records (`list[dict]`), you can optionally pack them into a Structure-of-Arrays layout using `PackedRecords`:

```python
from pyblitz import PackedRecords

particles = [{"vx": 1.0, "vy": -2.0, "vz": 0.5, "mass": 2.0} for _ in range(50_000)]
soa = PackedRecords.from_dicts(particles)  # Still behaves like a list[dict] in Python, zero-copy in C!
```

---

## Caching & Inspection

- Compiled native `.so` extensions are cached automatically in `.pyblitz_cache/` (override with the `PYBLITZ_CACHE_DIR` environment variable; falls back to the system temp directory if the working directory is read-only).
- First compilation takes ~120–250 ms; repeat runs load the cached native binary in milliseconds.
- Inspect live runtime telemetry at any time:

```python
import pyblitz

print(pyblitz.status())  # Active mode, compiled count, tracked functions
print(pyblitz.stats())   # Per-function tier3/tier2/tier1/tier0 hits, zerocopy_hits, parallel_hits, deopts
```
