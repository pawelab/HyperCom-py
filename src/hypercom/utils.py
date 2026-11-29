"""Shared helpers: counts input, thread counts, node lookup"""
import os
import warnings

import numpy as np
import pandas as pd
import psutil
import scipy.sparse


def read_counts(counts, layer=None):
    """Read a counts table into a sparse matrix with cell and gene names

    `read_counts` returns the counts as a cell x gene CSR matrix and the cell and gene names

    This function takes counts as an AnnData (cells x genes, X or a layer) or a dataframe with row names being cells and column
    names being genes, and returns a CSR matrix with sorted indices and no stored zeros.

    Args:
        counts: An AnnData or a dataframe with row names being cells and column names being genes
        layer: A string naming the AnnData layer to read, None for X
    Returns:
        A tuple of the CSR matrix (float64), an array of cell names and an array of gene names
    """
    if isinstance(counts, pd.DataFrame):
        X = scipy.sparse.csr_matrix(counts.to_numpy(dtype=np.float64))
        cells = np.asarray(counts.index.astype(str))
        genes = np.asarray(counts.columns.astype(str))
    elif hasattr(counts, "obs_names") and hasattr(counts, "var_names"):
        M = counts.X if layer is None else counts.layers[layer]
        X = scipy.sparse.csr_matrix(M, dtype=np.float64)
        cells = np.asarray(counts.obs_names.astype(str))
        genes = np.asarray(counts.var_names.astype(str))
    else:
        raise TypeError("counts must be an AnnData or a dataframe with cells as rows and genes as columns")
    X.eliminate_zeros()
    X.sort_indices()

    return X, cells, genes


def available_cores():
    """The logical cores this process may run on (its CPU affinity where the system tells, else all)"""
    try:
        return max(1, len(psutil.Process().cpu_affinity()))
    except (AttributeError, NotImplementedError, psutil.Error):
        return max(1, os.cpu_count() or 1)


def get_threads(threads=None):
    """Choose the number of threads

    `get_threads` returns the number of threads to use

    This function takes the threads argument and returns it, or one thread per physical core when it is None, never more than the
    cores this process may use (its CPU affinity, which a cluster job or container sets to its allocation); a number above them warns
    and uses them all. Results do not depend on it.

    Args:
        threads: A number of threads of at least 1, or None for one per physical core
    Returns:
        An integer number of threads
    """
    available = available_cores()
    if threads is not None:
        if isinstance(threads, bool) or not isinstance(threads, (int, float, np.integer, np.floating)) or np.isnan(threads):
            raise ValueError("threads must be one number")
        if threads < 1:
            raise ValueError("threads must be at least 1")
        if int(threads) > available:
            warnings.warn(f"threads={threads} is more than the {available} available cores: using {available}")
        return int(min(int(threads), available))
    physical = psutil.cpu_count(logical=False)

    return int(min(available, physical)) if physical else int(available)


def check_flag(x, name):
    if not isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be True or False")

    return None


def check_outdir(outdir):
    if outdir is None:
        return None
    if not isinstance(outdir, (str, os.PathLike)):
        raise ValueError("outdir must be one string naming the output directory, or None to write no files")
    if os.path.exists(outdir) and not os.path.isdir(outdir):
        raise ValueError(f"outdir names a file, not a directory: {outdir}")

    return None


def node_positions(names, nodes):
    """Find names among the nodes

    `node_positions` returns the positions of names among node names

    This function takes names and the node names of an adjacency or influence matrix and returns the 0-based position of each,
    stopping and naming those that are not nodes.

    Args:
        names: A list of strings
        nodes: An array of strings of node names
    Returns:
        An integer array of positions
    """
    index = pd.Index(nodes)
    pos = index.get_indexer(pd.Index(names))
    if (pos < 0).any():
        missing = [n for n, p in zip(names, pos) if p < 0]
        raise ValueError("not nodes of the graph: " + ", ".join(map(str, missing[:20])))

    return pos


def check_outfile(outfile):
    if outfile is not None:
        folder = os.path.dirname(outfile)
        if folder:
            os.makedirs(folder, exist_ok=True)

    return None
