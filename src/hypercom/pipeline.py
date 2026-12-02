"""The whole pipeline: run() on counts and cell metadata, run_anndata() on an AnnData (as scanpy keeps it)"""
from __future__ import annotations

import dataclasses
import glob
import os
from collections.abc import Sequence

import anndata
import numpy as np
import pandas as pd

from hypercom import hypergraph
from hypercom import influence
from hypercom import memory
from hypercom import metadata as metadata_step
from hypercom import preprocess
from hypercom import prioritize as prioritize_step
from hypercom import score
from hypercom import utils

STEP_FILES = {"counts": "0.counts.h5ad", "lrs": "1.lrs.csv", "hyperedges": "2.hyperedges.csv", "adj": "3.adj.npz",
              "inf_mat": "4.inf_mat.npz", "metadata": "5.metadata.csv", "priority": "6.priority"}


@dataclasses.dataclass
class HyperComResult:
    """The results of a HyperCom run

    Attributes:
        priority: The ranked pairs, one dataframe per weight keyed by weight (e.g. `res.priority[1]`); None with prioritize=False
        metadata: Cell (and gene) metadata from generate_metadata
        inf_mat: The influence matrix from generate_inf_mat
        adj: The adjacency from generate_adjacency_matrix
        lrs: The interactions whose genes are all in the hypergraph
    """
    priority: dict | None
    metadata: pd.DataFrame
    inf_mat: object
    adj: hypergraph.Adjacency
    lrs: pd.DataFrame

    def score(self, ligand: str | None = None, receptors: str | Sequence[str] | None = None, **kwargs) -> pd.DataFrame:
        """score_hypercom on this run's influence matrix and metadata (kwargs: threads, memory_gb, verbose, backend)"""
        return score.score_hypercom(self.inf_mat, self.metadata, ligand, receptors, **kwargs)


def check_run_cells(X, cells, metadata, sample, group, memory_gb, inf_mat_method, interactions, prioritize=True):
    """Stop before any file is written when expressing cells have a missing or "gene" sample or group, or when scoring cannot fit (only
    when the pairs are ranked, as R)"""
    expressing = cells[np.asarray((X > 0).sum(axis=1)).ravel() > 0]
    rows = metadata.loc[expressing]
    sample_vals = metadata_step.label_values(rows, sample, "all")
    group_vals = metadata_step.label_values(rows, group, "none")
    metadata_step.check_labels(sample_vals, group_vals)
    if prioritize:
        factored = inf_mat_method == "woodbury" and interactions < len(expressing)
        memory.kernel_type(memory.cell_pairs(pd.Series(sample_vals).value_counts().to_numpy()), memory_gb, factored, "inf_mat_method")


def check_graph_samples(graph_cells, metadata, sample):
    """Stop before any file is written when a sample has fewer than 2 cells in the hypergraph (graph_cells: cells that express a gene
    and are connected to the rest), the check of generate_metadata made early on the same cells"""
    metadata_step.check_sample_sizes(metadata_step.label_values(metadata.loc[graph_cells], sample, "all"))


def without_gene_names(metadata, nodes, graph_cells):
    """Leave out of metadata the rows of cells that are not in the hypergraph but are named like one of its genes (e.g. plate wells
    named C3 that express no ligand or receptor gene): generate_metadata would take that gene for a cell"""
    named_like_genes = metadata.index.isin(nodes) & ~metadata.index.isin(graph_cells)
    if not named_like_genes.any():
        return metadata

    return metadata.loc[~named_like_genes]


def warn_stale(outdir, weights):
    """Warn when outdir/6.priority holds priority files this run will not replace (of other weights, or any when it ranks no pairs)"""
    wanted = {prioritize_step.priority_filename(w) for w in weights}
    stale = sorted(os.path.basename(f) for f in glob.glob(os.path.join(outdir, STEP_FILES["priority"], "priority.*.csv"))
                   if os.path.basename(f) not in wanted)
    if stale and weights:
        utils.warn("outdir already holds priorities of other weights, which are kept: " + utils.name_list(stale))
    elif stale:
        utils.warn("outdir already holds priorities of an earlier run, which are kept although this run ranks no pairs "
                   "(prioritize=False): " + utils.name_list(stale) + "; delete them, or give another outdir")

    return None


def run(lrdb: pd.DataFrame, counts, metadata: pd.DataFrame | None = None, *, sample: str | None = None, group: str | None = None,
        keep: Sequence[str] | None = None, weights: float | Sequence[float] = 1, significance: bool = False, seed: int | None = None,
        r: float = 0.5, inf_mat_method: str = "woodbury", exact_priority: bool = False, threads: int | None = None,
        memory_gb: float | None = None, resume: bool = True, prioritize: bool = True, verbose: bool = True,
        outdir: str | None = "HyperCom", backend: str = "auto", layer: str | None = None) -> HyperComResult:
    """Run the HyperCom pipeline

    `run` returns the ligand-receptor pairs ranked by priority and the objects to score cells with

    This function takes counts (cell x gene), their cell metadata (optional) and a ligand-receptor database and runs every step:
    filter_counts, generate_lrs_table, generate_hyperedges, generate_adjacency_matrix, generate_inf_mat, generate_metadata and
    prioritize_lr. The results are returned and written to outdir: `res = hypercom.run(...)`, then `res.priority[1]` or
    `res.score("Thbs1", "Sdc4")`. Ranking the pairs (prioritize_lr) takes most of the time; prioritize=False skips it.

    The input is checked first. Before the first file is written, the run stops when a cell that expresses a ligand or receptor gene
    has a missing sample or group (or one named "gene"), when the scoring cannot fit in memory (see memory_gb; not with
    prioritize=False), and when a sample has fewer than 2 cells in the hypergraph (cells that express a ligand or receptor gene and are
    connected to the rest); it also stops when no interaction of lrdb has all its genes expressed (e.g. lrdb of another species, or gene
    names that are not symbols).
    Missing (NaN) counts are treated as 0, with a warning. Cells of counts that are not row names of metadata are left out, with a
    warning, and so are cells and genes not connected to the rest of the hypergraph. Time and memory grow with the square of the
    number of cells per sample. A run stopped while pairs are scored continues from the cache in `<outdir>/6.priority/cache` when the
    same call is run again.

    Args:
        lrdb: A dataframe of ligand-receptor interactions, e.g. hypercom.load_lrdb("mouse")
        counts: An AnnData or a dataframe with row names being cells and column names being genes: raw or normalized counts
        metadata: A dataframe of cell metadata with row names being cells, or None when there is neither sample, group nor keep
            (every cell of counts in one sample and one group)
        sample: The metadata column of the sample, or None for one sample: cells are compared only within their sample
        group: The metadata column of the group (purity), or None for one group
        keep: More metadata columns to keep, or None
        weights: A weight for prioritize_lr, or several (one result each)
        significance: Whether to add p-values from 1000 background pairs
        seed: An integer seed for the background pairs, or None
        r: The restart probability of generate_inf_mat
        inf_mat_method: "woodbury" (the default: fastest, least memory, the only one memory mode can use), "chol" or "lu"
        exact_priority: Whether to score every real pair exactly with significance
        threads: A number of threads, None for one per physical core
        memory_gb: Gigabytes the run may use, None for 90% of the computer's memory, inf for no limit
        resume: Whether to keep the pairs scored so far in `<outdir>/6.priority/cache` (ignored without outdir)
        prioritize: Whether to rank the pairs; False stops after generate_metadata, with everything score_hypercom needs
        verbose: Whether to print progress
        outdir: The output directory, or None to write no files
        backend: "auto" (the GPU when CuPy finds one, for grids of at least 2^20 entries; the CPU below), "cpu" or "gpu"
        layer: The AnnData layer of counts to read, None for X
    Returns:
        A HyperComResult; with outdir the same results are written there: 0.counts.h5ad, 1.lrs.csv, 2.hyperedges.csv, 3.adj.npz,
        4.inf_mat.npz, 5.metadata.csv and 6.priority/priority.<weight>.csv
    """
    utils.check_data_object(counts, "counts")
    lrdb = preprocess.clean_lrdb(lrdb)
    if metadata is not None or any(x is not None for x in (sample, group, keep)):
        metadata_step.check_columns(metadata, sample, group, keep)
    keep = metadata_step.keep_columns(keep)
    weights = prioritize_step.check_weights(weights)
    seed = prioritize_step.check_seed(seed)
    for flag, name in [(significance, "significance"), (exact_priority, "exact_priority"), (resume, "resume"),
                       (prioritize, "prioritize"), (verbose, "verbose")]:
        utils.check_flag(flag, name)
    memory.check_memory(memory_gb)
    utils.check_outdir(outdir)
    influence.check_restart(r)
    inf_mat_method = influence.check_method(inf_mat_method, "inf_mat_method")
    threads = utils.get_threads(threads)
    backend = score.choose_backend(backend)
    lr_genes = preprocess.lrdb_genes(lrdb)
    X, cells, genes = utils.read_counts(counts, layer, lr_genes)
    all_genes = counts.columns if isinstance(counts, pd.DataFrame) else counts.var_names
    ensembl = preprocess.looks_ensembl(all_genes)
    preprocess.warn_ensembl(all_genes)
    if metadata is None:
        metadata = pd.DataFrame(index=cells)
    meta_cells = pd.Index(metadata.index.astype(str))
    in_metadata = pd.Index(cells).isin(meta_cells)
    if not in_metadata.any():
        if pd.Index(genes).isin(meta_cells).any():
            raise ValueError(preprocess.TRANSPOSED)
        raise ValueError("no cell of counts is a row name of metadata: the row names of metadata must be the cell names of the counts")
    hypergraph.check_cell_names(cells[in_metadata])
    if outdir is not None:
        warn_stale(outdir, weights if prioritize else [])
    if not in_metadata.all():
        utils.warn(f"{int((~in_metadata).sum())} cells of counts are not in metadata and are left out")
    metadata = metadata.set_axis(meta_cells, axis=0)

    cc_counts = preprocess.filter_lr_genes(X[np.flatnonzero(in_metadata)], cells[in_metadata], genes, lr_genes)
    lrs = preprocess.lrs_expressed(cc_counts, lrdb)
    if len(lrs) == 0:
        raise ValueError(preprocess.no_interaction(cc_counts.shape[1], ensembl))
    cc_cells = np.asarray(cc_counts.obs_names, dtype=str)
    check_run_cells(cc_counts.X, cc_cells, metadata, sample, group, memory_gb, inf_mat_method, preprocess.interaction_edges(lrs), prioritize)
    if verbose:
        print(f"{cc_counts.shape[1]} ligand and receptor genes expressed; {len(lrs)} interactions of lrdb have all their genes expressed")
    hyperedges = hypergraph.hyperedge_table(cc_counts, lrs)
    adj = hypergraph.generate_adjacency_matrix(hyperedges)
    expressing = np.asarray((cc_counts.X > 0).sum(axis=1)).ravel() > 0
    graph_cells = cc_cells[expressing & pd.Index(cc_cells).isin(adj.nodes)]
    check_graph_samples(graph_cells, metadata, sample)
    path = (lambda step: None) if outdir is None else (lambda step: os.path.join(outdir, STEP_FILES[step]))
    if outdir is not None:
        os.makedirs(outdir, exist_ok=True)
        cc_counts.write_h5ad(path("counts"))
        hyperedges.to_csv(path("hyperedges"), index=False)
        adj.save(path("adj"))
    lrs = lrs.loc[preprocess.lrs_in_graph(lrs, adj.nodes)].reset_index(drop=True)
    if outdir is not None:
        lrs.to_csv(path("lrs"), index=False)
    n_cells = len(graph_cells)
    del cc_counts, hyperedges
    inf_mat = influence.influence_of(adj, r, inf_mat_method, threads)
    if outdir is not None:
        inf_mat.save(path("inf_mat"))
    if verbose:
        print(f"Hypergraph of {n_cells} cells and {len(adj.nodes) - n_cells} genes; influence matrix made (method \"{inf_mat_method}\")")
    meta = metadata_step.generate_metadata(inf_mat, without_gene_names(metadata, adj.nodes, graph_cells), sample=sample, group=group,
                                           keep=keep, outfile=path("metadata"))
    priority = None
    if prioritize:
        utils.check_outdir(path("priority"))
        priority = prioritize_step.rank_pairs(lrs, adj, inf_mat, meta, weights, significance, seed, exact_priority, threads, memory_gb,
                                              resume, verbose, path("priority"), None, backend)
    if verbose:
        print("Done" + ("" if prioritize else " (pairs not ranked: prioritize=False)")
              + (f": results in {outdir}" if outdir is not None else ""))

    return HyperComResult(priority=priority, metadata=meta, inf_mat=inf_mat, adj=adj, lrs=lrs)


def anndata_counts(adata, layer=None, use_raw=None, verbose=False):
    """Pick the counts of an AnnData as scanpy workflows keep them: a layer, else adata.raw (all genes, before scaling), else X

    Args:
        adata: An AnnData
        layer: A layer name, or None
        use_raw: Whether to read adata.raw; None reads it when X has negative values (scaled) or adata.raw has more genes
        verbose: Whether to say why adata.raw is read when use_raw is None
    Returns:
        An AnnData of counts with adata's cells
    """
    if layer is not None:
        if use_raw:
            raise ValueError("give layer or use_raw=True, not both")
        if layer not in adata.layers:
            raise ValueError(f"layer \"{layer}\" is not a layer of adata; its layers: " + (utils.name_list(adata.layers.keys()) or "none")
                             + " (layer=None reads adata.raw or X)")
        return anndata.AnnData(X=adata.layers[layer], obs=pd.DataFrame(index=adata.obs_names), var=pd.DataFrame(index=adata.var_names))
    if use_raw is None:
        more_genes = adata.raw is not None and adata.raw.n_vars > adata.n_vars
        use_raw = adata.raw is not None and (more_genes or has_negative(adata.X))
        if use_raw and verbose:
            print("Counts read from adata.raw: " + (f"it holds more genes than X ({adata.raw.n_vars} and {adata.n_vars})" if more_genes
                                                    else "X has negative values (scaled)") + "; give layer= or use_raw=False to choose")
    if use_raw:
        if adata.raw is None:
            raise ValueError("use_raw=True but adata has no raw counts (adata.raw is None): give use_raw=None, or a layer of counts")
        return anndata.AnnData(X=adata.raw.X, obs=pd.DataFrame(index=adata.obs_names), var=pd.DataFrame(index=adata.raw.var_names))

    return adata


def has_negative(X):
    data = X.data if hasattr(X, "data") and not isinstance(X, np.ndarray) else np.asarray(X)

    return data.size > 0 and np.nanmin(data) < 0


def run_anndata(adata, lrdb: pd.DataFrame, *, sample: str | None = None, group: str | None = None, keep: Sequence[str] | None = None,
                layer: str | None = None, use_raw: bool | None = None, key_added: str | None = "hypercom", **kwargs) -> HyperComResult:
    """Run the HyperCom pipeline on an AnnData

    `run_anndata` runs `run` on the counts of an AnnData as scanpy workflows keep them, with adata.obs as the cell metadata, and stores
    the ranked pairs in adata.uns[key_added]

    The counts are read from layer when given (e.g. "counts"), else from adata.raw when X has been scaled (negative values) or
    subset to highly variable genes (adata.raw holds more genes; verbose says which), else from X. Raw or log-normalized counts
    give the same results (HyperCom uses whether each gene is above 0 in each cell); scaled data stops.

    Args:
        adata: An AnnData with cells as observations and genes as variables
        lrdb: A dataframe of ligand-receptor interactions, e.g. hypercom.load_lrdb("mouse")
        sample: The adata.obs column of the sample, or None for one sample
        group: The adata.obs column of the group, or None for one group
        keep: More adata.obs columns to keep in the metadata, or None
        layer: The layer of counts to read, or None
        use_raw: Whether to read adata.raw; None decides as above
        key_added: The adata.uns key for the results ({"priority": {weight name: dataframe}, "params": {...}}; receptor columns with
            missing subunits stored as categoricals, so adata.write_h5ad() works), or None to store nothing
        **kwargs: Further arguments of `run` (weights, significance, seed, threads, memory_gb, outdir, ...)
    Returns:
        A HyperComResult
    """
    utils.check_data_object(adata, "adata")
    if not isinstance(adata, anndata.AnnData):
        raise TypeError("adata must be an AnnData with cells as observations and genes as variables, not " + utils.type_article(adata)
                        + (": the order is run_anndata(adata, lrdb, ...)" if isinstance(lrdb, anndata.AnnData) else
                           "; for counts and metadata as dataframes use hypercom.run(lrdb, counts, metadata, ...)"))
    counts = anndata_counts(adata, layer, use_raw, kwargs.get("verbose", True) is True)
    res = run(lrdb, counts, adata.obs, sample=sample, group=group, keep=keep, **kwargs)
    if key_added is not None and res.priority is not None:
        adata.uns[key_added] = {"priority": {prioritize_step.weight_name(w): h5ad_ready(df) for w, df in res.priority.items()},
                                "params": {"sample": sample, "group": group, "layer": layer,
                                           "weights": [float(w) for w in res.priority],
                                           "significance": bool(kwargs.get("significance", False))}}

    return res


def h5ad_ready(df):
    """A copy of a dataframe that adata.write_h5ad() can store: text columns with missing values (e.g. r2 of pairs without a second
    receptor subunit) become categoricals, which keep the missing values"""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_object_dtype(out[col]) and out[col].isna().any():
            out[col] = out[col].astype("category")

    return out


def add_scores(adata, scores: pd.DataFrame, key: str = "hypercom", columns: Sequence[str] = ("sender", "receiver", "hypercom")):
    """Put cell scores of score_hypercom into adata.obs (e.g. for sc.pl.umap(adata, color="hypercom_hypercom"))

    Args:
        adata: An AnnData whose obs names are the cells of the scores
        scores: A dataframe from score_hypercom
        key: The prefix of the new obs columns, key_<column>
        columns: The score columns to add
    Returns:
        None; adata.obs gets one column per score, NaN for cells without a score
    """
    if isinstance(adata, pd.DataFrame) and isinstance(scores, anndata.AnnData):
        raise TypeError("adata and scores are swapped: the order is add_scores(adata, scores, key=...)")
    if not isinstance(adata, anndata.AnnData):
        raise TypeError("adata must be an AnnData, not " + utils.type_article(adata))
    if not isinstance(scores, pd.DataFrame):
        raise TypeError("scores must be a dataframe from score_hypercom or res.score(), not " + utils.type_article(scores))
    if "cell" not in scores.columns:
        raise ValueError("scores has no column cell: give a dataframe from score_hypercom or res.score()")
    absent = [c for c in columns if c not in scores.columns]
    if absent:
        raise ValueError("not columns of scores: " + utils.name_list(absent) + " (its columns: " + utils.name_list(scores.columns) + ")")
    by_cell = scores.set_index("cell")
    for col in columns:
        adata.obs[f"{key}_{col}"] = by_cell[col].reindex(adata.obs_names).to_numpy()
