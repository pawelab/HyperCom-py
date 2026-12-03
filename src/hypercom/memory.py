"""The grid kernels' memory: the run's budget, the estimate of exact scoring and memory mode, and the choice between them

As the R package's R/kernel.R: exact scoring needs about EXACT_BYTES (18) bytes per within-sample cell pair (the block of F 8, the
bucket id 2, the key slot 6, plus buffers), memory mode (log-domain keys in tiles, 3 passes) about 5.25 bytes; each estimate is raised
by 10% and 1 GiB for the rest of the run. The constants shared with R come from the core (CORE, _core.kernel_constants()).
"""
import math
import os

import numpy as np
import psutil

from hypercom import _core

MEMORY_PASSES = 3
CORE = _core.kernel_constants()
PASS_SLACK_DIV = CORE["pass_slack_div"]
PASS_SLACK_MAX = CORE["pass_slack_max"]
KEY_BITS = CORE["key_bits"]
EXACT_BYTES = 18
BASE_BYTES = 2.0 ** 30


class Kernel:
    """The grid kernels of a run: type ("exact" or "memory"), the bytes they need, memory mode's passes and its tiles once made"""

    def __init__(self, kind, need):
        self.type = kind
        self.need = need
        self.passes = MEMORY_PASSES
        self.lam = None
        self.verbose = False


def check_memory(memory_gb):
    if memory_gb is not None and not (isinstance(memory_gb, (int, float, np.integer, np.floating)) and not isinstance(memory_gb, bool)
                                      and not np.isnan(memory_gb) and memory_gb > 0):
        raise ValueError(f"memory_gb must be None or one positive number of gigabytes (e.g. memory_gb=32); got {memory_gb!r}")

    return None


def memory_budget(memory_gb=None):
    """Find the memory a run may use

    `memory_budget` returns the bytes a run may use: memory_gb, or 90% of the computer's physical memory or of the memory limit of the
    process's control group on Linux (a container or a cluster job), whichever is smaller

    Args:
        memory_gb: A number of gigabytes (10^9 bytes), inf for no limit, or None
    Returns:
        A number of bytes
    """
    if memory_gb is not None:
        return float(memory_gb) * 1e9
    total = [float(psutil.virtual_memory().total), cgroup_memory()]
    total = [t for t in total if np.isfinite(t) and t > 0]
    if len(total) == 0:
        return np.inf

    return 0.9 * min(total)


def cgroup_memory(proc="/proc/self/cgroup", root="/sys/fs/cgroup"):
    """Read the memory limit of the process's control groups (cgroup v2 and v1's memory controller), inf when there is none"""
    lines = []
    if os.path.exists(proc):
        try:
            with open(proc, encoding="utf-8") as fh:
                lines = fh.read().splitlines()
        except OSError:
            lines = []
    v2 = [line[3:] for line in lines if line.startswith("0::")]
    v1 = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) == 3 and "memory" in parts[1].split(","):
            v1.append(parts[2])
    files = ([os.path.join(root, p, "memory.max") for p in cgroup_paths(v2)]
             + [os.path.join(root, "memory", p, "memory.limit_in_bytes") for p in cgroup_paths(v1)]
             + [os.path.join(root, "memory.max"), os.path.join(root, "memory", "memory.limit_in_bytes")])

    return min([read_limit(f) for f in dict.fromkeys(files)] + [np.inf])


def cgroup_paths(paths):
    out = []
    for p in paths:
        parts = [x for x in p.split("/") if x != ""]
        out.extend("/".join(parts[:k + 1]) for k in range(len(parts)))

    return out


def read_limit(f):
    if not os.path.exists(f):
        return np.inf
    try:
        with open(f, encoding="utf-8") as fh:
            value = float(fh.readline().strip())
    except (OSError, ValueError):
        return np.inf
    if not np.isfinite(value) or value <= 0 or value >= 2.0 ** 60:
        return np.inf

    return value


def cell_pairs(sizes):
    return float(np.sum(np.asarray(sizes, dtype=np.float64) ** 2))


def check_cell_pairs(sizes):
    if cell_pairs(sizes) >= 2.0 ** 52:
        raise ValueError("too many cells per sample: the sum over samples of the squared number of cells must stay below 2^52 (about 67 "
                         "million cells in one sample); split the cells into more samples with the sample argument")

    return None


def kernel_memory(K):
    """Estimate the memory of a run's grid kernels

    `kernel_memory` returns the bytes the grid kernels need, exact and in memory mode

    This function takes the number of within-sample cell pairs and returns the peak of each kernel: exact, EXACT_BYTES per pair;
    memory mode, the tiles' 3 bytes per pair plus scoring's keys for a third of the pairs (3 passes) plus an eighth as slack, at most
    2^26 keys more, 6 bytes each. Each is raised by 10% and 1 GiB for the run's other objects.

    Args:
        K: A number of within-sample cell pairs (the sum of squared sample sizes)
    Returns:
        A dict of bytes: exact and memory
    """
    K = float(K)
    memory = 3 * K + 6 * (K / MEMORY_PASSES + min(K / (PASS_SLACK_DIV * MEMORY_PASSES), PASS_SLACK_MAX))

    return {"exact": 1.1 * EXACT_BYTES * K + BASE_BYTES, "memory": 1.1 * memory + BASE_BYTES}


def format_gb(nbytes, digits=3):
    """Bytes as gigabytes, printed as R's format_gb prints them: rounded to digits significant digits, shown with at most 7"""
    v = float(f"{nbytes / 1e9:.{digits}g}")
    v = float(f"{v:.7g}")
    text = f"{int(v):,}" if v == int(v) and abs(v) >= 1 else f"{v:,}"

    return text + " GB"


def exact_hint(nbytes):
    """The end of a message that asks for the memory of the exact kernels, with the memory_gb value to give (as R's exact_hint)"""
    gb = math.ceil(nbytes / 1e8) / 10

    return f"give the exact kernels the {format_gb(nbytes)} they need, e.g. memory_gb={int(gb) if gb == int(gb) else gb}"


def kernel_type(K, memory_gb=None, factored=True, method_arg=None):
    """Choose the kind of grid kernel that fits in memory

    `kernel_type` returns "exact" when the exact kernels fit in memory, else "memory" (memory mode, a factored influence matrix only)
    when it fits, else stops with the estimates and what to do, as R's kernel_type: the numbers get more digits (up to 8) while the
    smallest estimate and the budget would print alike; an unfactored matrix's message names how to get one (method_arg of the caller,
    else generate_inf_mat's method)

    Args:
        K: A number of within-sample cell pairs
        memory_gb: A number of gigabytes, inf for no limit, or None for the computer's memory
        factored: A boolean of whether the influence matrix is factored (method "woodbury")
        method_arg: A string naming the influence method argument of the caller ("inf_mat_method" in run), or None
    Returns:
        A string, "exact" or "memory"
    """
    need = kernel_memory(K)
    budget = memory_budget(memory_gb)
    if need["exact"] <= budget:
        return "exact"
    if factored and need["memory"] <= budget:
        return "memory"

    least = need["memory"] if factored else need["exact"]
    digits = 3
    while digits < 8 and format_gb(least, digits) == format_gb(budget, digits):
        digits += 1
    method = "generate_inf_mat(method=\"woodbury\")" if method_arg is None else f"{method_arg}=\"woodbury\""
    raise MemoryError(f"scoring needs about {format_gb(need['exact'], digits)} of memory"
                      + (f" ({format_gb(need['memory'], digits)} in memory mode)" if factored else "")
                      + f" but {format_gb(budget, digits)} is available"
                      + (f": memory mode needs an influence matrix kept as its factors, made by {method} (data with no more cells than "
                         "interactions of two or more genes get a full matrix)" if not factored else "")
                      + ("; give more with the memory_gb argument (most of the estimate is a fixed base of about "
                         f"{format_gb(BASE_BYTES)} for the rest of the run, which does not depend on the cells)" if least < 2 * BASE_BYTES
                         else "; give more with the memory_gb argument, or split the cells into more samples (this changes the results: "
                         "cells are compared only within their sample)"))


def choose_kernel(inf_mat, metadata, memory_gb=None, verbose=False, backend="cpu"):
    """Choose the grid kernels of a run

    `choose_kernel` returns how prioritize_lr and score_hypercom score grids: exact, or memory mode. On the GPU memory mode is also
    chosen when exact mode's F blocks do not fit on the card (kernel_gpu.memory_mode_on_gpu): Λ on the card, or streamed, beats F streamed

    Args:
        inf_mat: An Influence or DenseInfluence
        metadata: A dataframe from generate_metadata
        memory_gb: A number of gigabytes, inf for no limit, or None for the computer's memory
        verbose: A boolean of whether to print the estimate
        backend: A string from score.choose_backend: "cpu", "gpu" or "auto"
    Returns:
        A Kernel
    """
    from hypercom import influence
    from hypercom import memory_mode
    samples = metadata["sample"].astype(object)
    sizes = samples[samples != "gene"].value_counts().to_numpy()
    K = cell_pairs(sizes)
    need = kernel_memory(K)
    factored = isinstance(inf_mat, influence.Influence)
    kern = Kernel(kernel_type(K, memory_gb, factored), 0.0)
    card = False
    if kern.type == "exact" and factored and backend != "cpu":
        from hypercom import kernel_gpu
        card = kernel_gpu.memory_mode_on_gpu(sizes, kernel_gpu.factor_bytes(inf_mat)) and memory_mode.is_connected(inf_mat)
        if card:
            kern.type = "memory"
    kern.need = need[kern.type]
    kern.verbose = verbose
    if kern.type == "memory":
        memory_mode.check_connected(inf_mat, need["exact"])
    if verbose:
        print(f"Scoring needs at most about {format_gb(kern.need)} of memory"
              + (f" (memory mode; exact scoring would need {format_gb(need['exact'])})" if kern.type == "memory" else "")
              + (": exact scoring's F does not fit on the GPU, memory mode is faster there (exact_priority=True scores every pair "
                 "fully)" if card else ""))

    return kern
