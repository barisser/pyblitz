---
name: Optimization or Language Coverage Proposal
about: Propose a new optimization, AST feature, zero-copy layout, or AI backend
labels: enhancement
---

## Motivation & Workload
What Python pattern or workload should be faster or supported?

## Proposed Design
Which tier(s) should handle it (Tier 1 conservative, Tier 2 strict guarded, Tier 3 elided/SIMD)?

## Safety & Deoptimization Plan
- What entry gates or inner guards guarantee exact Python semantics?
- What adversarial traps must be tested (overflow, subclasses, `NaN`/domain errors, partial mutation, concurrency)?
