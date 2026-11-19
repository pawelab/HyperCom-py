"""The whole pipeline: HyperCom() on counts and cell metadata, HyperCom_anndata() on an AnnData"""
import glob
import os
import warnings

import anndata
import numpy as np
import pandas as pd

from hypercom import hypergraph
from hypercom import influence
from hypercom import metadata as metadata_step
from hypercom import preprocess
from hypercom import prioritize
from hypercom import score
from hypercom import utils


def HyperCom(lrdb, counts, metadata, sample, group=None, keep=None, weights=(1,), significance=False, outdir="HyperCom",
             threads=None, seed=None, verbose=True, infmat_method="woodbury", backend="auto", layer=None):
    """Run the HyperCom pipeline

    `HyperCom` runs the HyperCom pipeline

    This function runs filter_counts, generate_lrs_table, generate_hyperedges, generate_adjacency_matrix, generate_infMat,
    generate_metadata and prioritize_lr, writing every step to outdir (outdir=None writes nothing). Cells of counts that are not
    row names of metadata are left out, with a warning. The run stops when no interaction of lrdb has all its genes expressed
    (e.g. lrdb of another species).

    Args:
        lrdb: A dataframe of ligand-receptor interactions, e.g. hypercom.load_lrdb("mouse")
        counts: An AnnData or a dataframe with row names being cells and column names being genes
        metadata: A dataframe of cell metadata with row names being cells
        sample: A string that is the column name for sample in the metadata
        group: A string that is the column name for group in the metadata, or None
        keep: A list of strings that are additional metadata columns to keep, or None
        weights: A list of weights for prioritize_lr, one result each
        significance: A boolean of whether to add p-values from 1000 background pairs
        outdir: A string naming the output directory, or None to write no files
        threads: An integer number of threads, None for all cores
        seed: An integer seed for the background pairs, or None
        verbose: A boolean of whether to print progress
        infmat_method: A string naming the method of generate_infMat: "woodbury", "chol" or "lu"
        backend: A string, "auto" (GPU when CuPy finds one), "cpu" or "gpu"
        layer: A string naming the AnnData layer of counts to read, None for X
    Returns:
        A dict of the results also written to outdir: priority (from prioritize_lr), metadata, infMat, adj and lrs
    """
    preprocess.check_lrdb(lrdb)
    metadata_step.check_columns(metadata, sample, group, keep)
    weights = prioritize.check_weights(weights)
    threads = utils.get_threads(threads)
    backend = score.choose_backend(backend)
    X, cells, genes = utils.read_counts(counts, layer)
    meta_cells = set(metadata.index.astype(str))
    in_metadata = np.array([c in meta_cells for c in cells], dtype=bool)
    if not in_metadata.any():
        raise ValueError("no cell of counts is a row name of metadata: the row names of metadata must be the cell names of the counts")
    if not in_metadata.all():
        warnings.warn(f"{int((~in_metadata).sum())} cells of counts are not in metadata and are left out")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        counts_ad = anndata.AnnData(X=X[np.flatnonzero(in_metadata)], obs=pd.DataFrame(index=cells[in_metadata]),
                                    var=pd.DataFrame(index=genes))
    files = None
    if outdir is not None:
        os.makedirs(outdir, exist_ok=True)
        stale = set(os.path.basename(f) for f in glob.glob(os.path.join(outdir, "6.priority", "priority.*.csv")))
        stale -= {f"priority.{prioritize.weight_name(w)}.csv" for w in weights}
        if stale:
            warnings.warn("outdir already holds priorities of other weights, which are kept: " + ", ".join(sorted(stale)))
        files = {k: os.path.join(outdir, v) for k, v in [("counts", "0.counts.h5ad"), ("lrs", "1.lrs.csv"),
                 ("hyperedges", "2.hyperedges.csv"), ("adj", "3.adj.npz"), ("infMat", "4.infMat.npz"),
                 ("metadata", "5.metadata.csv"), ("priority", "6.priority")]}
    out = (lambda k: None) if files is None else files.get

    cc_counts = preprocess.filter_counts(counts_ad, lrdb, outfile=out("counts"))
    lrs = preprocess.generate_lrs_table(cc_counts, lrdb, outfile=out("lrs"))
    if len(lrs) == 0:
        raise ValueError(f"no interaction of lrdb has all its genes expressed in counts ({cc_counts.shape[1]} of its genes are): "
                         "check that lrdb is of the species of counts and that counts is cell x gene")
    if verbose:
        print(f"{cc_counts.shape[1]} ligand and receptor genes expressed in {cc_counts.shape[0]} cells; {len(lrs)} interactions of "
              "lrdb have all their genes expressed")
    hyperedges = hypergraph.generate_hyperedges(cc_counts, lrs, outfile=out("hyperedges"))
    adj = hypergraph.generate_adjacency_matrix(hyperedges, outfile=out("adj"))
    del cc_counts, hyperedges
    infMat = influence.generate_infMat(adj, method=infmat_method, outfile=out("infMat"))
    if verbose:
        print(f"Hypergraph of {len(adj.nodes)} cells and genes; influence matrix made (method \"{infmat_method}\")")
    meta = metadata_step.generate_metadata(infMat, metadata, sample, group, keep, outfile=out("metadata"))
    priority = prioritize.prioritize_lr(lrs, adj, infMat, meta, weights=weights, significance=significance, outdir=out("priority"),
                                        threads=threads, seed=seed, backend=backend, verbose=verbose)
    if verbose and outdir is not None:
        print(f"Done: results in {outdir}")

    return {"priority": priority, "metadata": meta, "infMat": infMat, "adj": adj, "lrs": lrs}


def HyperCom_anndata(adata, lrdb, sample, layer=None, group=None, keep=None, weights=(1,), significance=False, outdir="HyperCom",
                     threads=None, seed=None, verbose=True, infmat_method="woodbury", backend="auto"):
    """Run the HyperCom pipeline on an AnnData

    `HyperCom_anndata` runs the HyperCom pipeline on the counts and cell metadata of an AnnData

    This function runs HyperCom on X (or a layer) of an AnnData with its obs as the cell metadata. Raw or normalised counts both
    work (HyperCom uses whether each gene is above 0 in each cell); scaled data with negative values stops.

    Args:
        adata: An AnnData with cells as observations and genes as variables
        lrdb: A dataframe of ligand-receptor interactions, e.g. hypercom.load_lrdb("mouse")
        sample: A string that is the column name for sample in adata.obs
        layer: A string naming the layer to read counts from, None for X
        group, keep, weights, significance, outdir, threads, seed, verbose, infmat_method, backend: as for HyperCom
    Returns:
        A dict of the results also written to outdir: priority, metadata, infMat, adj and lrs
    """
    return HyperCom(lrdb, adata, adata.obs, sample, group=group, keep=keep, weights=weights, significance=significance,
                    outdir=outdir, threads=threads, seed=seed, verbose=verbose, infmat_method=infmat_method, backend=backend,
                    layer=layer)
