"""Time the grid kernels on a big_synth.R data set and compare their integer rank sums with a reference kernel

    python scripts/bench_kernel.py <data_dir> <threads> <grids> <kernel> [<ref kernel>] [reps]

Builds the steps up to the GridLayout (as bench_synth.py) and ranks the network grid plus the first grids - 1 ligand / receptor
subunit pairs of every 10th LR pair. kernel and ref kernel: "cpu" (kernel_cpu.rank_grids: kernel_big for big grids), "gpu"
(kernel_gpu.rank_sums_gpu). Prints seconds per grid of each repetition and, with a reference, whether the row and column sums,
counts and K are identical.
"""
import os
import sys
import time

import anndata
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse

import hypercom
from hypercom import kernel_cpu, score


def read_names(path):
    with open(path, encoding="utf-8") as fh:
        return np.array(fh.read().splitlines(), dtype=str)


def build_inputs(data_dir, threads, grids):
    """The GridLayout of a synthetic data set and the inputs of its first grids"""
    X = scipy.io.mmread(os.path.join(data_dir, "counts.mtx"))
    genes = read_names(os.path.join(data_dir, "counts.rows.txt"))
    cells = read_names(os.path.join(data_dir, "counts.cols.txt"))
    metadata = pd.read_csv(os.path.join(data_dir, "metadata.csv"), dtype={"cell": str}).set_index("cell")
    adata = anndata.AnnData(X=scipy.sparse.csr_matrix(X.T, dtype=np.float64), obs=metadata.loc[cells], var=pd.DataFrame(index=genes))
    lrdb = hypercom.load_lrdb("mouse")
    counts = hypercom.filter_counts(adata, lrdb, outfile=None)
    lrs = hypercom.generate_lrs_table(counts, lrdb, outfile=None)
    hyperedges = hypercom.generate_hyperedges(counts, lrs, outfile=None)
    adj = hypercom.generate_adjacency_matrix(hyperedges, outfile=None)
    inf_mat = hypercom.generate_inf_mat(adj, threads=threads, outfile=None)
    meta = hypercom.generate_metadata(inf_mat, adata.obs, sample="sample", group="condition", outfile=None)
    layout = score.make_layout(inf_mat, meta, threads)
    lrs10 = lrs.iloc[::10].reset_index(drop=True)
    ligands = [None]
    receptors = [None]
    for _, row in lrs10.iterrows():
        for col in ("r1", "r2", "r3"):
            if isinstance(row.get(col), str) and len(ligands) < grids:
                ligands.append(row["ligand"])
                receptors.append(row[col])
    A, B, lig, rec = score.grid_inputs(inf_mat, layout, ligands, receptors)

    return layout, A, B, np.asarray(lig, dtype=np.int64), np.asarray(rec, dtype=np.int64)


def rank_with(kernel, layout, A, B, lig, rec, threads):
    if kernel == "gpu":
        from hypercom import kernel_gpu
        return kernel_gpu.rank_sums_gpu(layout, A, B, lig, rec)
    return kernel_cpu.rank_grids(layout, A, B, lig, rec, threads)


def bench_kernel(data_dir, threads, grids, kernel, ref=None, reps=2):
    """Time a kernel and compare it with a reference

    `bench_kernel` returns the seconds per grid of each repetition

    Args:
        data_dir: A string naming the folder written by export_py_synth.R
        threads: An integer number of threads
        grids: An integer number of grids
        kernel: A string naming the kernel
        ref: A string naming the reference kernel, or None
        reps: An integer number of repetitions
    Returns:
        A list of floats
    """
    layout, A, B, lig, rec = build_inputs(data_dir, threads, grids)
    print(f"cells {layout.n}, entries {layout.total}, grids {len(lig)}", flush=True)
    times = []
    for r in range(reps):
        t0 = time.perf_counter()
        sums, K = rank_with(kernel, layout, A, B, lig, rec, threads)
        times.append((time.perf_counter() - t0) / len(lig))
        print(f"{kernel} rep {r}: {times[-1]:.3f} s per grid", flush=True)
    if ref is not None:
        t0 = time.perf_counter()
        ref_sums, ref_K = rank_with(ref, layout, A, B, lig, rec, threads)
        print(f"{ref}: {(time.perf_counter() - t0) / len(lig):.3f} s per grid", flush=True)
        same = [np.array_equal(x, y) for x, y in zip(sums, ref_sums)] + [np.array_equal(K, ref_K)]
        print("identical (row sum, row cnt, col sum, col cnt, K):", same, flush=True)

    return times


if __name__ == "__main__":
    bench_kernel(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else None,
                 int(sys.argv[6]) if len(sys.argv) > 6 else 2)
