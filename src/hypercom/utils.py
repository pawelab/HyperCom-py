"""Shared helpers: counts input, thread counts, node lookup"""
import os

import numba
import numpy as np
import pandas as pd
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


def get_threads(threads=None):
    """Choose the number of threads

    `get_threads` returns the number of threads to use

    This function takes the threads argument and returns it, or every core numba may use when it is None.

    Args:
        threads: An integer number of threads of at least 1, or None for all cores
    Returns:
        An integer number of threads
    """
    available = numba.config.NUMBA_NUM_THREADS
    if threads is None:
        return available
    if not isinstance(threads, (int, np.integer)) or threads < 1:
        raise ValueError("threads must be one integer of at least 1")

    return int(min(threads, available))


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
