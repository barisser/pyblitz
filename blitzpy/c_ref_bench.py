"""Hand-written C (-O3 -mcpu=native -ffast-math) reference kernels for parity benchmarking."""

from __future__ import annotations

import importlib.util
import platform
import subprocess
import sysconfig
from pathlib import Path
from typing import Any

HANDWRITTEN_C_SRC = r"""
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>

static PyObject *c_dot_product(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    Py_buffer va, vb;
    if (PyObject_GetBuffer(args[0], &va, PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) return NULL;
    if (PyObject_GetBuffer(args[1], &vb, PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) {
        PyBuffer_Release(&va);
        return NULL;
    }
    Py_ssize_t n = va.shape[0];
    const double *restrict a = (const double *)va.buf;
    const double *restrict b = (const double *)vb.buf;
    double acc = 0.0;
    #pragma clang loop vectorize(enable) interleave(enable)
    for (Py_ssize_t i = 0; i < n; i++) {
        acc += a[i] * b[i];
    }
    PyBuffer_Release(&va);
    PyBuffer_Release(&vb);
    return PyFloat_FromDouble(acc);
}

static PyObject *c_nbody_energy(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    Py_buffer vx, vy, vz, vm;
    if (PyObject_GetBuffer(args[0], &vx, PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) return NULL;
    if (PyObject_GetBuffer(args[1], &vy, PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) { PyBuffer_Release(&vx); return NULL; }
    if (PyObject_GetBuffer(args[2], &vz, PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) { PyBuffer_Release(&vx); PyBuffer_Release(&vy); return NULL; }
    if (PyObject_GetBuffer(args[3], &vm, PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) { PyBuffer_Release(&vx); PyBuffer_Release(&vy); PyBuffer_Release(&vz); return NULL; }
    Py_ssize_t n = vx.shape[0];
    const double *restrict xs = (const double *)vx.buf;
    const double *restrict ys = (const double *)vy.buf;
    const double *restrict zs = (const double *)vz.buf;
    const double *restrict ms = (const double *)vm.buf;
    double total = 0.0;
    for (Py_ssize_t i = 0; i < n; i++) {
        double xi = xs[i], yi = ys[i], zi = zs[i], mi = ms[i];
        #pragma clang loop vectorize(enable) interleave(enable)
        for (Py_ssize_t j = i + 1; j < n; j++) {
            double dx = xi - xs[j];
            double dy = yi - ys[j];
            double dz = zi - zs[j];
            total += (mi * ms[j]) / sqrt(dx * dx + dy * dy + dz * dz + 0.01);
        }
    }
    PyBuffer_Release(&vx); PyBuffer_Release(&vy); PyBuffer_Release(&vz); PyBuffer_Release(&vm);
    return PyFloat_FromDouble(total);
}

static PyObject *c_particle_ke(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    Py_buffer vvx, vvy, vvz, vm;
    PyObject *cols = PyObject_GetAttrString(args[0], "_blitzpy_soa_columns");
    if (!cols) return NULL;
    PyObject *ovx = PyDict_GetItemString(cols, "vx");
    PyObject *ovy = PyDict_GetItemString(cols, "vy");
    PyObject *ovz = PyDict_GetItemString(cols, "vz");
    PyObject *om  = PyDict_GetItemString(cols, "mass");
    PyObject_GetBuffer(ovx, &vvx, PyBUF_ND | PyBUF_C_CONTIGUOUS);
    PyObject_GetBuffer(ovy, &vvy, PyBUF_ND | PyBUF_C_CONTIGUOUS);
    PyObject_GetBuffer(ovz, &vvz, PyBUF_ND | PyBUF_C_CONTIGUOUS);
    PyObject_GetBuffer(om,  &vm,  PyBUF_ND | PyBUF_C_CONTIGUOUS);
    Py_ssize_t n = vvx.shape[0];
    const double *restrict vx = (const double *)vvx.buf;
    const double *restrict vy = (const double *)vvy.buf;
    const double *restrict vz = (const double *)vvz.buf;
    const double *restrict ms = (const double *)vm.buf;
    double total = 0.0;
    #pragma clang loop vectorize(enable) interleave(enable)
    for (Py_ssize_t i = 0; i < n; i++) {
        total += 0.5 * ms[i] * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
    }
    PyBuffer_Release(&vvx); PyBuffer_Release(&vvy); PyBuffer_Release(&vvz); PyBuffer_Release(&vm);
    Py_DECREF(cols);
    return PyFloat_FromDouble(total);
}

static PyObject *c_particle_pairwise(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    Py_buffer vx, vy, vm;
    PyObject *cols = PyObject_GetAttrString(args[0], "_blitzpy_soa_columns");
    if (!cols) return NULL;
    PyObject_GetBuffer(PyDict_GetItemString(cols, "x"), &vx, PyBUF_ND | PyBUF_C_CONTIGUOUS);
    PyObject_GetBuffer(PyDict_GetItemString(cols, "y"), &vy, PyBUF_ND | PyBUF_C_CONTIGUOUS);
    PyObject_GetBuffer(PyDict_GetItemString(cols, "mass"), &vm, PyBUF_ND | PyBUF_C_CONTIGUOUS);
    Py_ssize_t n = vx.shape[0];
    const double *restrict xs = (const double *)vx.buf;
    const double *restrict ys = (const double *)vy.buf;
    const double *restrict ms = (const double *)vm.buf;
    double total = 0.0;
    for (Py_ssize_t i = 0; i < n; i++) {
        double ax = xs[i], ay = ys[i], am = ms[i];
        #pragma clang loop vectorize(enable) interleave(enable)
        for (Py_ssize_t j = 0; j < n; j++) {
            double dx = ax - xs[j];
            double dy = ay - ys[j];
            total += (am * ms[j]) / (dx * dx + dy * dy + 0.01);
        }
    }
    PyBuffer_Release(&vx); PyBuffer_Release(&vy); PyBuffer_Release(&vm);
    Py_DECREF(cols);
    return PyFloat_FromDouble(total);
}

static PyMethodDef ref_methods[] = {
    {"dot_product", (PyCFunction)c_dot_product, METH_FASTCALL, ""},
    {"nbody_energy", (PyCFunction)c_nbody_energy, METH_FASTCALL, ""},
    {"particle_kinetic_energy", (PyCFunction)c_particle_ke, METH_FASTCALL, ""},
    {"particle_pairwise_repulsion", (PyCFunction)c_particle_pairwise, METH_FASTCALL, ""},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef ref_mod = {
    PyModuleDef_HEAD_INIT, "_blitzpy_handwritten_c_ref", "", -1, ref_methods
};

PyMODINIT_FUNC PyInit__blitzpy_handwritten_c_ref(void) {
    return PyModule_Create(&ref_mod);
}
"""


def load_handwritten_c_ref(cache_dir: Path, rebuild: bool = False) -> Any:
    cache_dir.mkdir(parents=True, exist_ok=True)
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    c_path = cache_dir / "_blitzpy_handwritten_c_ref.c"
    so_path = cache_dir / f"_blitzpy_handwritten_c_ref{ext_suffix}"

    if rebuild or not so_path.exists() or not c_path.exists() or c_path.read_text() != HANDWRITTEN_C_SRC:
        c_path.write_text(HANDWRITTEN_C_SRC, encoding="utf-8")
        include_dir = sysconfig.get_paths()["include"]
        cmd = [
            "clang",
            "-O3",
            "-ffast-math",
            "-shared",
            "-fPIC",
            f"-I{include_dir}",
            str(c_path),
            "-o",
            str(so_path),
            "-lm",
        ]
        if platform.system() == "Darwin":
            cmd.extend(["-undefined", "dynamic_lookup"])
            if platform.machine() == "arm64":
                cmd.append("-mcpu=native")
        else:
            cmd.append("-march=native")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to compile hand-written C ref:\n{proc.stderr}")

    spec = importlib.util.spec_from_file_location("_blitzpy_handwritten_c_ref", str(so_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
