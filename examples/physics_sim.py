"""Standalone physics simulation script runnable via:
    blitzpy run examples/physics_sim.py
"""

from array import array
import math
import random

from blitzpy.packed import PackedRecords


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


def dot_product(a, b):
    total = 0.0
    n = len(a)
    for i in range(n):
        total += a[i] * b[i]
    return total


def particle_kinetic_energy(particles):
    total = 0.0
    for p in particles:
        vx = p["vx"]
        vy = p["vy"]
        vz = p["vz"]
        total += 0.5 * p["mass"] * (vx * vx + vy * vy + vz * vz)
    return total


def main():
    rng = random.Random(123)
    n_bodies = 320
    xs = array("d", (rng.uniform(-5.0, 5.0) for _ in range(n_bodies)))
    ys = array("d", (rng.uniform(-5.0, 5.0) for _ in range(n_bodies)))
    zs = array("d", (rng.uniform(-5.0, 5.0) for _ in range(n_bodies)))
    ms = array("d", (rng.uniform(0.5, 2.0) for _ in range(n_bodies)))

    vec_n = 100_000
    a = array("d", (rng.uniform(-2.0, 2.0) for _ in range(vec_n)))
    b = array("d", (rng.uniform(-2.0, 2.0) for _ in range(vec_n)))

    p_n = 60_000
    raw_particles = [
        {
            "vx": rng.uniform(-3.0, 3.0),
            "vy": rng.uniform(-3.0, 3.0),
            "vz": rng.uniform(-3.0, 3.0),
            "mass": rng.uniform(0.5, 2.5),
        }
        for _ in range(p_n)
    ]
    packed = PackedRecords.from_dicts(raw_particles)

    e_pot = nbody_energy(xs, ys, zs, ms)
    dp = dot_product(a, b)
    e_kin = particle_kinetic_energy(packed)
    return round(e_pot + dp + e_kin, 6)


if __name__ == "__main__":
    print("Total invariant:", main())
