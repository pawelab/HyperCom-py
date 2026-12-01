"""Pipeline steps 0-1: counts of the ligand and receptor genes, and the interactions whose genes are all expressed"""
import re

import anndata
import numpy as np
import pandas as pd

from hypercom import utils


def clean_lrdb(lrdb, arg="lrdb", empty_ok=False):
    """Clean a table of ligand-receptor interactions

    `clean_lrdb` returns a table of ligand-receptor interactions with checked columns and clean gene names

    This function takes a table of ligand-receptor interactions (lrdb, or lrs from generate_lrs_table) and returns it as a dataframe
    of strings: categories become strings, names lose leading and trailing spaces, and empty names become missing. It stops unless
    the first column names the interactions, the second is named ligand and the others are receptor columns named r1, r2, ...;
    unless the interaction names are present and distinct and differ from every gene name (interactions and genes both name
    hyperedges, so a shared name would merge them); and, unless empty_ok, when no interaction is left. Interactions without a
    ligand or without any receptor are left out, with a warning.

    Args:
        lrdb: A dataframe of ligand-receptor interactions
        arg: A string naming the argument in messages, "lrdb" or "lrs"
        empty_ok: A boolean of whether a table without interactions is allowed
    Returns:
        A dataframe of ligand-receptor interactions in the format of lrdb
    """
    if not isinstance(lrdb, pd.DataFrame):
        raise ValueError(f"{arg} must be a dataframe of ligand-receptor interactions (columns interaction, ligand, r1, r2, ...) like "
                         "hypercom.load_lrdb(\"mouse\")")
    cols = [str(c) for c in lrdb.columns]
    receptor_col = re.compile(r"^r[0-9]+$")
    unexpected = ([cols[1]] if len(cols) >= 2 and cols[1] != "ligand" else []) + [c for c in cols[2:] if not receptor_col.match(c)]
    if len(cols) < 3 or len(unexpected) > 0:
        hint = ""
        if any(c in cols for c in ["receptor", "interaction_name", "pathway_name"]):
            hint = (". CellChat's interaction table names receptor complexes instead of their genes: use hypercom.load_lrdb(), or put "
                    "the genes of each complex in r1, r2, ...")
        other = [c for c in unexpected if c != "ligand" and not receptor_col.match(c)]
        ligand_pos = cols.index("ligand") + 1 if "ligand" in cols else None
        raise ValueError(f"{arg} must have the columns interaction, ligand, r1, r2, ... in that order (any name for the first), like "
                         "hypercom.load_lrdb(\"mouse\")"
                         + ("; it has no column named ligand" if ligand_pos is None else "")
                         + (f"; ligand is column {ligand_pos}, not 2" if ligand_pos is not None and ligand_pos != 2 else "")
                         + ("; columns not expected: " + ", ".join(other[:10]) if len(other) > 0 else "")
                         + f". Keep interaction, ligand, r1, r2, ... in that order, e.g. {arg}[[\"interaction\", \"ligand\", \"r1\", "
                         "\"r2\"]]" + hint)

    clean = pd.DataFrame({c: [clean_name(x) for x in lrdb[c]] for c in lrdb.columns}, dtype=object)
    no_ligand = clean["ligand"].isna().to_numpy()
    no_receptor = clean.iloc[:, 2:].notna().sum(axis=1).to_numpy() == 0
    drop = no_ligand | no_receptor
    if drop.any():
        names = [str(x) for x in clean.iloc[:, 0].to_numpy()[drop][:10]]
        utils.warn(f"{int(drop.sum())} interactions of {arg} have no ligand or no receptor and are left out: " + ", ".join(names))
        clean = clean.loc[~drop].reset_index(drop=True)
    if len(clean) == 0 and not empty_ok:
        raise ValueError(f"{arg} has no interactions")

    names = clean.iloc[:, 0]
    if names.isna().any():
        raise ValueError(f"every interaction of {arg} needs a name in its first column")
    dup_names = pd.unique(names[names.duplicated()])
    if len(dup_names) > 0:
        raise ValueError(f"interaction names of {arg} must be distinct; used more than once: " + ", ".join(dup_names[:10]))
    genes = set(lrdb_genes(clean))
    gene_names = [n for n in names if n in genes]
    if len(gene_names) > 0:
        raise ValueError(f"interaction names of {arg} must differ from its gene names (both name hyperedges); named like a gene: "
                         + ", ".join(gene_names[:10]))

    return clean


def clean_name(x):
    if x is None or (not isinstance(x, str) and pd.isna(x)):
        return np.nan
    x = str(x).strip()

    return np.nan if x == "" else x


def lrdb_genes(lrdb):
    """List the genes of a table of ligand-receptor interactions

    `lrdb_genes` returns the distinct ligand and receptor genes of a table of ligand-receptor interactions, without missing names

    Args:
        lrdb: A dataframe of ligand-receptor interactions from clean_lrdb
    Returns:
        An array of strings of gene names, in order of first appearance by column
    """
    genes = lrdb.iloc[:, 1:].to_numpy(dtype=object).ravel(order="F")
    genes = pd.unique(pd.Series(genes, dtype=object).dropna().astype(str))

    return genes


def filter_counts(counts, lrdb, *, layer=None, outfile=None):
    """Filter counts matrix to ligand and receptor genes

    `filter_counts` returns the counts with only ligand and receptor genes

    This function takes a cell x gene counts table and filters it to just ligand and receptor genes with greater than 0
    expression. Missing (NaN) counts are ignored. A gene name used by several columns keeps its first column, with a warning.
    Raw and normalized counts give the same results (HyperCom uses whether each gene is above 0 in each cell); counts with
    negative values (scaled data) and counts with cells as columns stop.

    Args:
        counts: An AnnData or a dataframe with row names being cells and column names being genes: raw or normalized counts, not
            scaled data
        lrdb: A dataframe of ligand-receptor interactions where the first column names the interaction, the second column is named
            ligand, and subsequent columns are named r1, ..., rn, e.g. hypercom.load_lrdb("mouse"). Interactions without a ligand or a
            receptor are left out with a warning; interaction names must be distinct and differ from the gene names
        layer: A string naming the AnnData layer to read, None for X
        outfile: A string naming the output file (h5ad), or None to write none
    Returns:
        An AnnData with cells as observations and only the ligand and receptor genes with greater than 0 expression as variables
    """
    lrdb = clean_lrdb(lrdb)
    lr_genes = lrdb_genes(lrdb)
    X, cells, genes = utils.read_counts(counts, layer, lr_genes)
    cc_counts = filter_lr_genes(X, cells, genes, lr_genes)

    if outfile is not None:
        utils.check_outfile(outfile)
        cc_counts.write_h5ad(outfile)
    return cc_counts


TRANSPOSED = "counts has cells as columns: give a cell x gene table (AnnData orientation), e.g. counts.T"


def filter_lr_genes(X, cells, genes, lr_genes):
    """filter_counts on read counts (utils.read_counts) and the genes of a clean lrdb; an AnnData of the expressed lrdb genes"""
    lr_genes = set(lr_genes)
    in_lrdb = np.array([g in lr_genes for g in genes], dtype=bool)
    named_like_genes = [c for c in cells if c in lr_genes]
    if not in_lrdb.any() and named_like_genes:
        raise ValueError(TRANSPOSED)
    if named_like_genes:
        raise ValueError("cell names of counts must differ from the gene names of lrdb (cells and genes are both nodes of the hypergraph, "
                         "so they would merge); cells named like a gene: " + ", ".join(named_like_genes[:10])
                         + (f" and {len(named_like_genes) - 10} more" if len(named_like_genes) > 10 else "")
                         + ". Rename these cells, e.g. with their sample as prefix")
    first = ~pd.Index(genes).duplicated(keep="first")
    dup_genes = pd.unique(genes[in_lrdb & ~first])
    if len(dup_genes) > 0:
        utils.warn("gene names used by several columns of counts, the first column is kept: " + ", ".join(dup_genes))
    features = np.flatnonzero(in_lrdb & first)
    exp = X[:, features]
    if exp.nnz > 0 and np.nanmin(exp.data) < 0:
        raise ValueError("counts has negative values (scaled data?): give raw or normalized counts; HyperCom uses whether each gene is "
                         "above 0 in each cell")
    keep = nan_colsums(exp) > 0

    return anndata.AnnData(X=exp[:, np.flatnonzero(keep)].tocsr(), obs=pd.DataFrame(index=cells),
                           var=pd.DataFrame(index=genes[features[keep]]))


def nan_colsums(X):
    X = X.tocsc(copy=True)
    X.data[np.isnan(X.data)] = 0

    return np.asarray(X.sum(axis=0)).ravel()


def generate_lrs_table(counts, lrdb, *, outfile=None):
    """Generate a table of ligand-receptor interactions present in a counts matrix

    `generate_lrs_table` returns a dataframe of ligand-receptor interactions present in a counts matrix

    This function takes filtered counts and a table of ligand-receptor interactions and returns the interactions whose genes are
    all in the counts, without receptor columns that are empty for all of them.

    Args:
        counts: An AnnData from filter_counts
        lrdb: A dataframe of ligand-receptor interactions as for filter_counts
        outfile: A string naming the output file, or None to write none
    Returns:
        A dataframe of ligand-receptor interactions in the format of lrdb with only interactions present in the counts
    """
    lrs = lrs_expressed(counts, clean_lrdb(lrdb))

    if outfile is not None:
        utils.check_outfile(outfile)
        lrs.to_csv(outfile, index=False)
    return lrs


def lrs_expressed(counts, lrdb):
    """generate_lrs_table on a clean lrdb (clean_lrdb)"""
    genes = lrdb.iloc[:, 1:]
    found = genes.isin(set(counts.var_names)) | genes.isna()
    lrs = lrdb.loc[found.all(axis=1).to_numpy()].reset_index(drop=True)
    if len(lrs) > 0:
        lrs = lrs.loc[:, ~lrs.isna().all(axis=0)]

    return lrs


def lrs_in_graph(lrs, nodes):
    """Find the interactions whose genes are all nodes of the hypergraph

    Args:
        lrs: A dataframe of ligand-receptor interactions
        nodes: An array of strings of node names
    Returns:
        A boolean array, one per interaction
    """
    genes = lrs.iloc[:, 1:]
    found = genes.isin(set(np.asarray(nodes, dtype=str))) | genes.isna()

    return found.all(axis=1).to_numpy()


def interaction_edges(lrs):
    """Count the interactions of two or more distinct genes (the interaction hyperedges that join nodes)"""
    genes = lrs.iloc[:, 1:].to_numpy(dtype=object)

    return int(sum(len({g for g in row if not pd.isna(g)}) >= 2 for row in genes))
