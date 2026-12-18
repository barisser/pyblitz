"""Benchmark & adversarial trap workloads covering all 4 execution tiers.

Suites:
  1. Numeric & scientific loops (sum_squares, int_cubic, dot_product, nbody_energy + inv_dist)
  2. Dict-as-struct records (particle_kinetic_energy, particle_pairwise_repulsion)
  3. Dynamic hazards & trap cases (WeirdInt, TrackedDict, bigint overflow, eval, mutation)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable

from .verifier import TestCase


# ---------------------------------------------------------------------------
# Custom subclasses used as adversarial traps (must be caught by CheckExact!)
# ---------------------------------------------------------------------------


class WeirdInt(int):
    """Subclass overriding __add__ and __mul__ to catch unsafe int64 unboxing."""

    def __add__(self, other: Any) -> int:
        return int(self) + int(other) + 1000

    def __radd__(self, other: Any) -> int:
        return int(other) + int(self) + 1000

    def __mul__(self, other: Any) -> int:
        return int(self) * int(other) + 7

    def __rmul__(self, other: Any) -> int:
        return int(other) * int(self) + 7


class WeirdFloat(float):
    """Subclass overriding __mul__ to verify PyFloat_CheckExact catches subclasses."""

    def __mul__(self, other: Any) -> float:
        return float(self) * float(other) + 42.0

    def __rmul__(self, other: Any) -> float:
        return float(other) * float(self) + 42.0


class TrackedDict(dict):
    """Dict subclass with custom __getitem__ to verify PyDict_CheckExact catches subclasses."""

    def __getitem__(self, key: str) -> Any:
        val = super().__getitem__(key)
        return val * 2.0 if isinstance(val, (int, float)) else val


# ---------------------------------------------------------------------------
# Suite 1: Numeric & Scientific Loops (plain untyped Python!)
# ---------------------------------------------------------------------------


def sum_squares_range(start, count):
    total = 0
    for i in range(start, start + count):
        total += i * i
    return total


def int_cubic(x):
    return x * x * x + 3 * x * x + 2 * x + 1


def dot_product(a, b):
    total = 0.0
    n = len(a)
    for i in range(n):
        total += a[i] * b[i]
    return total


def inv_dist(dx, dy, dz):
    return 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz + 0.01)


def nbody_energy(xs, ys, zs, masses):
    total = 0.0
    n = len(xs)
    for i in range(n):
        xi = xs[i]
        yi = ys[i]
        zi = zs[i]
        mi = masses[i]
        for j in range(i + 1, n):
            dx = xi - xs[j]
            dy = yi - ys[j]
            dz = zi - zs[j]
            total += mi * masses[j] * inv_dist(dx, dy, dz)
    return total


# ---------------------------------------------------------------------------
# Suite 2: Dict-as-Struct Records (plain untyped Python dicts!)
# ---------------------------------------------------------------------------


def particle_kinetic_energy(particles):
    total = 0.0
    for p in particles:
        vx = p["vx"]
        vy = p["vy"]
        vz = p["vz"]
        total += 0.5 * p["mass"] * (vx * vx + vy * vy + vz * vz)
    return total


def particle_pairwise_repulsion(particles):
    total = 0.0
    for a in particles:
        ax = a["x"]
        ay = a["y"]
        am = a["mass"]
        for b in particles:
            dx = ax - b["x"]
            dy = ay - b["y"]
            dist2 = dx * dx + dy * dy + 0.01
            total += (am * b["mass"]) / dist2
    return total


# ---------------------------------------------------------------------------
# Suite 3: Dynamic Hazard / Impure Functions (must NOT speculatively compile!)
# ---------------------------------------------------------------------------


def dynamic_eval_compute(expr, x):
    return eval(expr, {"__builtins__": {}}, {"x": x})


def impure_scale_in_place(xs, factor):
    for i in range(len(xs)):
        xs[i] = xs[i] * factor
    return len(xs)


# ---------------------------------------------------------------------------
# Workload registry with benchmark inputs & adversarial verification cases
# ---------------------------------------------------------------------------


@dataclass
class WorkloadSpec:
    name: str
    suite: str
    fn: Callable[..., Any]
    helpers: dict[str, Callable[..., Any]]
    bench_args: tuple[Any, ...]
    bench_iters: int
    test_cases: list[TestCase]
    demo_overconfident_tier3: bool = False


def build_workloads() -> list[WorkloadSpec]:
    rng = random.Random(42)

    # Benchmark datasets
    vec_n = 100_000
    vec_a = [rng.uniform(-10.0, 10.0) for _ in range(vec_n)]
    vec_b = [rng.uniform(-10.0, 10.0) for _ in range(vec_n)]

    nbody_n = 350
    nb_xs = [rng.uniform(-5.0, 5.0) for _ in range(nbody_n)]
    nb_ys = [rng.uniform(-5.0, 5.0) for _ in range(nbody_n)]
    nb_zs = [rng.uniform(-5.0, 5.0) for _ in range(nbody_n)]
    nb_ms = [rng.uniform(0.5, 2.0) for _ in range(nbody_n)]

    p_ke_n = 50_000
    particles_ke = [
        {
            "vx": rng.uniform(-5.0, 5.0),
            "vy": rng.uniform(-5.0, 5.0),
            "vz": rng.uniform(-5.0, 5.0),
            "mass": rng.uniform(0.5, 3.0),
        }
        for _ in range(p_ke_n)
    ]

    p_pair_n = 300
    particles_pair = [
        {
            "x": rng.uniform(-5.0, 5.0),
            "y": rng.uniform(-5.0, 5.0),
            "mass": rng.uniform(0.5, 2.5),
        }
        for _ in range(p_pair_n)
    ]

    return [
        WorkloadSpec(
            name="sum_squares_range",
            suite="1. Numeric & Scientific",
            fn=sum_squares_range,
            helpers={},
            bench_args=(0, 200_000),
            bench_iters=10,
            demo_overconfident_tier3=True,
            test_cases=[
                TestCase("normal_small", "normal", (0, 100)),
                TestCase("normal_offset", "normal", (1000, 500)),
                TestCase("edge_empty", "edge", (5, 0)),
                TestCase("overflow_bigint_loop", "overflow_trap", (2**32, 10)),
                TestCase("overflow_huge_input", "overflow_trap", (2**80, 5)),
                TestCase("subclass_weird_int", "subclass_trap", (WeirdInt(0), 5)),
            ],
        ),
        WorkloadSpec(
            name="int_cubic",
            suite="1. Numeric & Scientific",
            fn=int_cubic,
            helpers={},
            bench_args=(12345,),
            bench_iters=200_000,
            demo_overconfident_tier3=True,
            test_cases=[
                TestCase("normal_pos", "normal", (42,)),
                TestCase("normal_neg", "normal", (-17,)),
                TestCase("edge_zero", "edge", (0,)),
                TestCase("overflow_10e10", "overflow_trap", (10**10,)),
                TestCase("overflow_2e80", "overflow_trap", (2**80,)),
                TestCase("subclass_weird_int", "subclass_trap", (WeirdInt(5),)),
                TestCase("type_trap_float", "type_trap", (2.5,)),
            ],
        ),
        WorkloadSpec(
            name="dot_product",
            suite="1. Numeric & Scientific",
            fn=dot_product,
            helpers={},
            bench_args=(vec_a, vec_b),
            bench_iters=15,
            test_cases=[
                TestCase("normal_floats", "normal", ([1.5, -2.0, 3.25], [4.0, 0.5, -2.0])),
                TestCase("normal_ints_as_floats", "normal", ([1, 2, 3], [4, 5, 6])),
                TestCase("edge_empty", "edge", ([], [])),
                TestCase("type_trap_mixed_str", "type_trap", ([1.0, 2.0], [3.0, "trap"])),
                TestCase("subclass_weird_float", "subclass_trap", ([WeirdFloat(2.0), 3.0], [4.0, 5.0])),
                TestCase("type_trap_tuple", "type_trap", ((1.0, 2.0), (3.0, 4.0))),
            ],
        ),
        WorkloadSpec(
            name="nbody_energy",
            suite="1. Numeric & Scientific",
            fn=nbody_energy,
            helpers={"inv_dist": inv_dist},
            bench_args=(nb_xs, nb_ys, nb_zs, nb_ms),
            bench_iters=5,
            test_cases=[
                TestCase(
                    "normal_4_bodies",
                    "normal",
                    ([0.0, 1.0, -1.0, 2.0], [0.0, 1.5, 0.5, -1.0], [0.0, 0.5, -0.5, 1.0], [1.0, 2.0, 1.5, 0.5]),
                ),
                TestCase("edge_single_body", "edge", ([1.0], [2.0], [3.0], [4.0])),
                TestCase("type_trap_mixed_element", "type_trap", ([0.0, "bad"], [0.0, 1.0], [0.0, 1.0], [1.0, 1.0])),
                TestCase(
                    "subclass_weird_float",
                    "subclass_trap",
                    ([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [WeirdFloat(1.0), 2.0]),
                ),
            ],
        ),
        WorkloadSpec(
            name="particle_kinetic_energy",
            suite="2. Dict-as-Struct Records",
            fn=particle_kinetic_energy,
            helpers={},
            bench_args=(particles_ke,),
            bench_iters=15,
            test_cases=[
                TestCase(
                    "normal_dicts",
                    "normal",
                    ([{"vx": 1.0, "vy": 2.0, "vz": 3.0, "mass": 2.0}, {"vx": -1.5, "vy": 0.5, "vz": 0.0, "mass": 4.0}],),
                ),
                TestCase("edge_empty", "edge", ([],)),
                TestCase("type_trap_missing_key", "type_trap", ([{"vx": 1.0, "vy": 2.0}],)),
                TestCase(
                    "type_trap_bad_field_val",
                    "type_trap",
                    ([{"vx": "bad", "vy": 2.0, "vz": 3.0, "mass": 1.0}],),
                ),
                TestCase(
                    "subclass_tracked_dict",
                    "subclass_trap",
                    ([TrackedDict(vx=1.0, vy=2.0, vz=3.0, mass=2.0)],),
                ),
            ],
        ),
        WorkloadSpec(
            name="particle_pairwise_repulsion",
            suite="2. Dict-as-Struct Records",
            fn=particle_pairwise_repulsion,
            helpers={},
            bench_args=(particles_pair,),
            bench_iters=5,
            test_cases=[
                TestCase(
                    "normal_3_particles",
                    "normal",
                    ([{"x": 0.0, "y": 0.0, "mass": 1.0}, {"x": 1.0, "y": 2.0, "mass": 2.0}, {"x": -1.0, "y": 0.5, "mass": 1.5}],),
                ),
                TestCase("edge_empty", "edge", ([],)),
                TestCase("type_trap_missing_key", "type_trap", ([{"x": 0.0, "mass": 1.0}],)),
                TestCase(
                    "subclass_tracked_dict",
                    "subclass_trap",
                    ([TrackedDict(x=1.0, y=2.0, mass=3.0), TrackedDict(x=2.0, y=1.0, mass=1.0)],),
                ),
            ],
        ),
        WorkloadSpec(
            name="dynamic_eval_compute",
            suite="3. Dynamic Hazards & Traps",
            fn=dynamic_eval_compute,
            helpers={},
            bench_args=("x * x + 1", 42),
            bench_iters=200,
            test_cases=[
                TestCase("normal_eval", "normal", ("x * 2 + 1", 10)),
            ],
        ),
        WorkloadSpec(
            name="impure_scale_in_place",
            suite="3. Dynamic Hazards & Traps",
            fn=impure_scale_in_place,
            helpers={},
            bench_args=([1.0, 2.0, 3.0, 4.0], 2.0),
            bench_iters=1000,
            test_cases=[
                TestCase("normal_mutate", "normal", ([1.0, 2.0, 3.0], 3.0)),
            ],
        ),
    ]
