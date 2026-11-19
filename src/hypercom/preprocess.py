"""Pipeline steps 0-1: counts of the ligand and receptor genes, and the interactions whose genes are all expressed"""
import warnings

import anndata
import numpy as np
import pandas as pd

from hypercom import utils


def check_lrdb(lrdb):
    if not isinstance(lrdb, pd.DataFrame) or "ligand" not in lrdb.columns or lrdb.shape[1] < 3:
        raise ValueError("lrdb must be a dataframe of ligand-receptor interactions (interaction, ligand and receptor columns), "
                         "e.g. hypercom.load_lrdb(\"mouse\")")

    return None


def lrdb_genes(lrdb):
    genes = lrdb.iloc[:, 1:].to_numpy(dtype=object).ravel()
    genes = pd.unique(pd.Series(genes).dropna().astype(str))

    return genes


def filter_counts(counts, lrdb, layer=None, outfile="0.counts.h5ad"):
    """Filter counts matrix to ligand and receptor genes

    `filter_counts` returns the counts with only ligand and receptor genes

    This function takes a cell x gene counts table and filters it to just ligand and receptor genes with greater than 0
    expression. Missing (NaN) counts are ignored. A gene name used by several columns keeps its first column, with a warning.
    Raw and normalised counts give the same results (HyperCom uses whether each gene is above 0 in each cell); counts with
    negative values (scaled data) stop.

    Args:
        counts: An AnnData or a dataframe with row names being cells and column names being genes
        lrdb: A dataframe of ligand-receptor interactions where the first column names the interaction, the second column is named
            ligand, and subsequent columns are named r1, ..., rn, e.g. hypercom.load_lrdb("mouse")
        layer: A string naming the AnnData layer to read, None for X
        outfile: A string naming the output file (h5ad), or None to write none
    Returns:
        An AnnData with cells as observations and only the ligand and receptor genes with greater than 0 expression as variables
    """
    check_lrdb(lrdb)
    X, cells, genes = utils.read_counts(counts, layer)
    lr_genes = set(lrdb_genes(lrdb))
    in_lrdb = np.array([g in lr_genes for g in genes], dtype=bool)
    if not in_lrdb.any() and any(c in lr_genes for c in cells):
        raise ValueError("counts has genes as row names: give a cell x gene table (AnnData orientation)")
    first = ~pd.Index(genes).duplicated(keep="first")
    dup_genes = pd.unique(genes[in_lrdb & ~first])
    if len(dup_genes) > 0:
        warnings.warn("gene names used by several columns of counts, the first column is kept: " + ", ".join(dup_genes))
    features = np.flatnonzero(in_lrdb & first)
    exp = X[:, features]
    if exp.nnz > 0 and np.nanmin(exp.data) < 0:
        raise ValueError("counts has negative values (scaled data?): give raw or normalised counts; HyperCom uses whether each "
                         "gene is above 0 in each cell")
    positive = exp.copy()
    positive.data = (positive.data > 0).astype(np.float64)
    keep = np.asarray(positive.sum(axis=0)).ravel() > 0
    cc_counts = anndata.AnnData(X=exp[:, np.flatnonzero(keep)].tocsr(), obs=pd.DataFrame(index=cells),
                                var=pd.DataFrame(index=genes[features[keep]]))

    if outfile is not None:
        utils.check_outfile(outfile)
        cc_counts.write_h5ad(outfile)
    return cc_counts


def generate_lrs_table(counts, lrdb, outfile="1.lrs.csv"):
    """Generate a table of ligand-receptor interactions present in a counts matrix

    `generate_lrs_table` returns a dataframe of ligand-receptor interactions present in a counts matrix

    This function takes filtered counts and a table of ligand-receptor interactions and returns the interactions whose genes are
    all in the counts, without receptor columns that are empty for all of them. Interactions without a receptor gene are left out
    (three CellChat mouse rows have an empty r1, which the R package drops as an unexpressed gene "").

    Args:
        counts: An AnnData from filter_counts
        lrdb: A dataframe of ligand-receptor interactions as for filter_counts
        outfile: A string naming the output file, or None to write none
    Returns:
        A dataframe of ligand-receptor interactions in the format of lrdb with only interactions present in the counts
    """
    check_lrdb(lrdb)
    genes = lrdb.iloc[:, 1:]
    found = genes.isin(set(counts.var_names)) | genes.isna()
    has_receptor = lrdb.iloc[:, 2:].notna().any(axis=1)
    lrs = lrdb.loc[(found.all(axis=1) & has_receptor).to_numpy()].reset_index(drop=True)
    if len(lrs) > 0:
        lrs = lrs.loc[:, ~lrs.isna().all(axis=0)]

    if outfile is not None:
        utils.check_outfile(outfile)
        lrs.to_csv(outfile, index=False)
    return lrs
