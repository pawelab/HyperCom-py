"""Time and memory of every step of the Python port on a big_synth.R data set, as code/big_synth.R run does for R

    python scripts/bench_synth.py <data_dir> <threads> <backend> <label> <logs_dir> [memory_gb] [significance]

The data set comes from code/export_py_synth.R (gene x cell counts, metadata with sample and condition). As big_synth.R:
CellChat mouse, every step with outfile=None, prioritize_lr on every 10th pair, weights 1 + 0.5, no significance (or with it, seed
1). memory_gb (0 or absent: the default) forces memory mode when set between the two kernel estimates. Per step: seconds,
resident memory after and the process peak so far (psutil). Writes <logs_dir>/py_bench_<label>.csv and the priorities of weight 1
as <logs_dir>/py_bench_<label>_priority.csv.
"""
import os
import sys
import time

import anndata
import numpy as np
import pandas as pd
import psutil
import scipy.io
import scipy.sparse

import hypercom


def read_names(path):
    with open(path, encoding="utf-8") as fh:
        return np.array(fh.read().splitlines(), dtype=str)


def bench_synth(data_dir, threads, backend, label, logs_dir, memory_gb=None, significance=False):
    """Time every step of the Python port on a synthetic data set

    `bench_synth` returns one row per step with its seconds and memory

    Args:
        data_dir: A string naming the folder written by export_py_synth.R
        threads: An integer number of threads
        backend: A string, "cpu" or "gpu"
        label: A string naming the run in the output files
        logs_dir: A string naming the folder for the output files
        memory_gb: Gigabytes for prioritize_lr, or None
        significance: Whether to add p-values (seed 1)
    Returns:
        A dataframe with columns step, seconds, rss_gb, peak_gb and label
    """
    proc = psutil.Process()
    steps = []
    peak = [proc.memory_info().rss]

    def step(name, fn, *args, **kwargs):
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        seconds = time.perf_counter() - t0
        info = proc.memory_info()
        peak[0] = max(peak[0], getattr(info, "peak_wset", info.rss))
        steps.append({"step": name, "seconds": seconds, "rss_gb": info.rss / 2**30, "peak_gb": peak[0] / 2**30, "label": label})
        print(f"{name}: {seconds:.2f} s, rss {info.rss / 2**30:.2f} GB, peak {peak[0] / 2**30:.2f} GB", flush=True)
        return out

    X = scipy.io.mmread(os.path.join(data_dir, "counts.mtx"))
    genes = read_names(os.path.join(data_dir, "counts.rows.txt"))
    cells = read_names(os.path.join(data_dir, "counts.cols.txt"))
    metadata = pd.read_csv(os.path.join(data_dir, "metadata.csv"), dtype={"cell": str}).set_index("cell")
    adata = anndata.AnnData(X=scipy.sparse.csr_matrix(X.T, dtype=np.float64), obs=metadata.loc[cells], var=pd.DataFrame(index=genes))
    lrdb = hypercom.load_lrdb("mouse")
    step("start", lambda: None)

    counts = step("filter_counts", hypercom.filter_counts, adata, lrdb, outfile=None)
    lrs = step("generate_lrs_table", hypercom.generate_lrs_table, counts, lrdb, outfile=None)
    hyperedges = step("generate_hyperedges", hypercom.generate_hyperedges, counts, lrs, outfile=None)
    adj = step("generate_adjacency_matrix", hypercom.generate_adjacency_matrix, hyperedges, outfile=None)
    inf_mat = step("generate_inf_mat", hypercom.generate_inf_mat, adj, threads=threads, outfile=None)
    meta = step("generate_metadata", hypercom.generate_metadata, inf_mat, adata.obs, sample="sample", group="condition", outfile=None)
    lrs10 = lrs.iloc[::10].reset_index(drop=True)
    priority = step("prioritize_lr", hypercom.prioritize_lr, lrs10, adj, inf_mat, meta, weights=[1, 0.5], outdir=None, threads=threads,
                    backend=backend, memory_gb=memory_gb, significance=significance, seed=1, verbose=True)

    report = pd.DataFrame(steps)
    report.to_csv(os.path.join(logs_dir, f"py_bench_{label}.csv"), index=False)
    priority[1].to_csv(os.path.join(logs_dir, f"py_bench_{label}_priority.csv"), index=False)
    print(f"nodes {len(inf_mat.nodes)}, cells {int((meta['sample'].astype(str) != 'gene').sum())}, pairs {len(lrs10)}")

    return report


if __name__ == "__main__":
    mem = float(sys.argv[6]) if len(sys.argv) > 6 and float(sys.argv[6]) > 0 else None
    sig = len(sys.argv) > 7 and sys.argv[7].lower() in ("1", "true", "sig")
    bench_synth(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], mem, sig)
