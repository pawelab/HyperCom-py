"""The shared C++ core (hypercom._core) on R HyperCom 0.3.2's kernel fixtures, bit for bit, and its vendored headers against CORE_REF

The fixtures are hypercom-core's (tests/make_fixtures.R): synth is copied into tests/data/core; bundled and big are made locally in a
hypercom-core clone. HYPERCOM_CORE points at such a clone to read its fixtures instead; a case that is missing is skipped.
"""
import hashlib
import os
import pathlib

import numpy as np
import pytest

from hypercom import _core
from hypercom import screen_cpu

ROOT = pathlib.Path(__file__).resolve().parent.parent
CORE = os.environ.get("HYPERCOM_CORE")
FIXTURES = pathlib.Path(CORE) / "tests" / "fixtures" if CORE else ROOT / "tests" / "data" / "core"
NAMES = screen_cpu.NAMES


def read_meta(case):
    meta = {}
    for line in (case / "meta.txt").read_text().splitlines():
        key, value = line.split()
        meta[key] = int(float(value))
    return meta


def load(name):
    case = FIXTURES / name
    if not (case / "meta.txt").exists():
        pytest.skip("no fixture " + name)
    meta = read_meta(case)
    n, G = meta["n"], meta["G"]
    f64 = lambda f: np.fromfile(case / (f + ".f64"), dtype="<f8")
    x = {"meta": meta, "case": case,
         "A": np.asfortranarray(f64("A").reshape(meta["A_cols"], n).T), "B": np.asfortranarray(f64("B").reshape(n, meta["B_rows"]).T),
         "blocks": f64("blocks"), "sample": np.fromfile(case / "sample.i32", dtype="<i4"),
         "lig": np.fromfile(case / "lig.i32", dtype="<i4"), "rec": np.fromfile(case / "rec.i32", dtype="<i4"),
         "want": lambda f: f64(f).reshape(G if "screen" not in f else meta["G_screen"], n).T}
    if "bytes" in meta:
        x["bytes"] = np.fromfile(case / "lambda.bytes.u8", dtype=np.uint8)
        x["base"] = f64("lambda.base")
        x["toff"] = f64("lambda.toff")
        x["D"] = f64("lambda.D")
        x["p"] = meta["p"]
    return x


def same(a, b):
    return a.shape == b.shape and np.array_equal(a.view(np.uint64), np.ascontiguousarray(b).view(np.uint64))


@pytest.mark.parametrize("name", ["synth", "bundled", "big"])
@pytest.mark.parametrize("threads", [1, 3])
def test_score(name, threads):
    x = load(name)
    n, G = x["meta"]["n"], x["meta"]["G"]
    for passes in [1, 2]:
        s = np.zeros((n, G), order="F")
        r = np.zeros((n, G), order="F")
        _core.score_blocks(x["blocks"], x["A"], x["B"], x["sample"], x["lig"], x["rec"], threads, passes, s, r)
        assert same(s, x["want"]("exact.sender")) and same(r, x["want"]("exact.receiver"))
        if "bytes" in x:
            s[:] = 0
            r[:] = 0
            _core.score_lambda(x["bytes"], x["base"], x["toff"], x["D"], x["A"], x["B"], x["sample"], x["lig"], x["rec"], threads, x["p"],
                               passes, s, r)
            assert same(s, x["want"]("lambda.sender")) and same(r, x["want"]("lambda.receiver"))


@pytest.mark.parametrize("name", ["synth", "bundled", "big"])
@pytest.mark.parametrize("threads", [1, 3])
def test_screen(name, threads):
    x = load(name)
    n = x["meta"]["n"]
    keep = x["lig"] >= 0
    lig, rec = np.ascontiguousarray(x["lig"][keep]), np.ascontiguousarray(x["rec"][keep])
    for kept in [False, True, True]:
        out = [np.empty((n, len(lig)), order="F") for _ in range(4)]
        _core.screen_blocks(x["blocks"], x["A"], x["B"], x["sample"], lig, rec, threads, 0.0, kept, *out)
        for k, o in zip(NAMES, out, strict=True):
            assert same(o, x["want"]("screen." + k)), k
        if "bytes" in x:
            out = [np.empty((n, len(lig)), order="F") for _ in range(4)]
            _core.screen_lambda(x["bytes"], x["base"], x["toff"], x["D"], x["A"], x["B"], x["sample"], lig, rec, threads, 0.0, kept, x["p"],
                                *out)
            for k, o in zip(NAMES, out, strict=True):
                assert same(o, x["want"]("screen_lambda." + k)), k
    _core.screen_release()


def test_errors():
    x = load("synth")
    n, G = x["meta"]["n"], x["meta"]["G"]
    bad = x["sample"].copy()
    bad[0] = 0
    s = np.zeros((n, G), order="F")
    with pytest.raises(ValueError, match="grid scoring: sample ids must be whole numbers from 1 to the number of cells"):
        _core.score_blocks(x["blocks"], x["A"], x["B"], bad, x["lig"], x["rec"], 1, 1, s, s.copy(order="F"))
    with pytest.raises(TypeError):
        _core.score_blocks(x["blocks"], np.ascontiguousarray(x["A"]), x["B"], x["sample"], x["lig"], x["rec"], 1, 1, s, s.copy(order="F"))


def test_vendored_core():
    """csrc/core matches its CORE_REF: a header changes in hypercom-core first, then tools/vendor.py copies it here"""
    core = ROOT / "csrc" / "core"
    files = {}
    for line in (core / "CORE_REF").read_text().splitlines():
        key, value = line.split(" ", 1)
        if key != "commit":
            files[key] = value
    present = {p.name for p in core.glob("*.h")}
    assert present == set(files)
    for name, md5 in files.items():
        assert hashlib.md5((core / name).read_bytes()).hexdigest() == md5, name + " differs from CORE_REF: re-run hypercom-core's tools/vendor.py"


def test_vendored_gpu():
    """src/hypercom/cuda (the GPU kernels and keys.h, package data) matches its CORE_REF and keys.h is csrc/core's: the CPU and GPU
    kernels share one copy of the key code. The files are ASCII: CuPy writes the kernel source in the locale's code page (cp1252 on
    Windows), so a Greek letter in a comment stops every GPU run"""
    cuda = ROOT / "src" / "hypercom" / "cuda"
    files = {}
    for line in (cuda / "CORE_REF").read_text().splitlines():
        key, value = line.split(" ", 1)
        if key != "commit":
            files[key] = value
    present = {p.relative_to(cuda).as_posix() for p in list(cuda.glob("hypercom/*.h")) + list(cuda.glob("hypercom/gpu/*.cuh"))}
    assert present == set(files)
    for name, md5 in files.items():
        assert hashlib.md5((cuda / name).read_bytes()).hexdigest() == md5, name + " differs from CORE_REF: re-run tools/vendor.py --gpu"
        assert (cuda / name).read_bytes().isascii(), name + " has a non-ASCII character"
    assert (cuda / "hypercom" / "keys.h").read_bytes() == (ROOT / "csrc" / "core" / "keys.h").read_bytes()
