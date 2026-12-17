---
name: Soundness / Correctness Bug
about: Report any divergence between blitzpy native tiers and CPython (highest priority!)
labels: bug, soundness
---

## Summary
Describe the input or function where `blitzpy` disagreed with CPython (wrong value, silent overflow, subclass bypass, partial mutation, or unexpected crash).

## Minimal Reproducer
```python
from blitzpy import spec_compile

@spec_compile
def repro(...):
    ...

# Expected (CPython):
# Actual (blitzpy):
```

## Telemetry & Tier Info
Paste output of `repro.stats()` and `repro.compiled.plan.to_dict()` if available:
```text

```

## Environment
- OS & CPU arch:
- Python version:
- `clang --version`:
