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
                         f"hypercom.load_lrdb(\"mouse\"), not {utils.type_article(lrdb)}")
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
                         + ("; columns not expected: " + utils.name_list(other) if len(other) > 0 else "")
                         + f". Keep interaction, ligand, r1, r2, ... in that order, e.g. {arg}[[\"interaction\", \"ligand\", \"r1\", "
                         "\"r2\"]]" + hint)

    clean = pd.DataFrame({c: [clean_name(x) for x in lrdb[c]] for c in lrdb.columns}, dtype=object)
    no_ligand = clean["ligand"].isna().to_numpy()
    no_receptor = clean.iloc[:, 2:].notna().sum(axis=1).to_numpy() == 0
    drop = no_ligand | no_receptor
    if drop.any():
        names = clean.iloc[:, 0].to_numpy()[drop]
        utils.warn(f"{int(drop.sum())} interactions of {arg} have no ligand or no receptor and are left out: " + utils.name_list(names))
        clean = clean.loc[~drop].reset_index(drop=True)
    if len(clean) == 0 and not empty_ok:
        raise ValueError(f"{arg} has no interactions")

    names = clean.iloc[:, 0]
    if names.isna().any():
        raise ValueError(f"every interaction of {arg} needs a name in its first column")
    dup_names = pd.unique(names[names.duplicated()])
    if len(dup_names) > 0:
        raise ValueError(f"interaction names of {arg} must be distinct; used more than once: " + utils.name_list(dup_names))
    genes = set(lrdb_genes(clean))
    gene_names = [n for n in names if n in genes]
    if len(gene_names) > 0:
        raise ValueError(f"interaction names of {arg} must differ from its gene names (both name hyperedges); named like a gene: "
                         + utils.name_list(gene_names))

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
    expression. Missing (NaN) counts are treated as 0, with a warning. A gene name used by several columns keeps its first
    column, with a warning. Raw and normalized counts give the same results (HyperCom uses whether each gene is above 0 in each
    cell); counts with negative values (scaled data), counts with cells as columns, and cells that express a gene and are named like
    one of the kept genes stop.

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
ENSEMBL = re.compile(r"^ENS[A-Z]*G[0-9]{6,}")


def ensembl_count(genes):
    """Count the names among the first 1,000 that look like Ensembl gene IDs (e.g. ENSG00000105329, ENSMUSG00000002603)

    Args:
        genes: A list of strings of gene names
    Returns:
        A tuple of the number of such names, the number of names looked at and the first such name (None when there is none)
    """
    first = [str(g) for g in list(genes[:1000])]
    found = [g for g in first if ENSEMBL.match(g)]

    return len(found), len(first), (found[0] if found else None)


def looks_ensembl(genes):
    """Whether most of the first 1,000 gene names look like Ensembl gene IDs, as the R package's looks_ensembl"""
    k, n, _ = ensembl_count(genes)

    return n > 0 and k / n > 0.5


def warn_ensembl(genes):
    """Warn when 50 or more, but not most, of the first 1,000 gene names look like Ensembl IDs: those genes are left out (most such
    names are named in the stop when no interaction is left)"""
    k, n, example = ensembl_count(genes)
    if k >= 50 and not k / n > 0.5:
        utils.warn(f"{k} of the first 1,000 gene names of counts look like Ensembl IDs (e.g. {example}): HyperCom matches genes by "
                   "symbol, so these genes are left out; give gene symbols")

    return None


def no_interaction(n_genes, ensembl):
    """The message when no interaction of lrdb has all its genes expressed in counts, with n_genes of its genes expressed"""
    return (f"no interaction of lrdb has all its genes expressed in counts ({n_genes} of its genes are): check that lrdb is of the species "
            "of counts (mouse genes like Tgfb1, human like TGFB1) and that gene names are symbols in that case"
            + ("; the gene names of counts look like Ensembl IDs: give gene symbols as gene names" if ensembl else ""))


def filter_lr_genes(X, cells, genes, lr_genes):
    """filter_counts on read counts (utils.read_counts) and the genes of a clean lrdb; an AnnData of the expressed lrdb genes"""
    lr_genes = set(lr_genes)
    in_lrdb = np.array([g in lr_genes for g in genes], dtype=bool)
    if not in_lrdb.any() and any(c in lr_genes for c in cells):
        raise ValueError(TRANSPOSED)
    first = ~pd.Index(genes).duplicated(keep="first")
    dup_genes = pd.unique(genes[in_lrdb & ~first])
    if len(dup_genes) > 0:
        utils.warn("gene names used by several columns of counts, the first column is kept: " + utils.name_list(dup_genes))
    features = np.flatnonzero(in_lrdb & first)
    exp = X[:, features]
    if exp.nnz > 0 and np.nanmin(exp.data) < 0:
        raise ValueError("counts has negative values (scaled data?): give raw or normalized counts; HyperCom uses whether each gene is "
                         "above 0 in each cell")
    missing = int(np.isnan(exp.data).sum())
    if missing > 0:
        utils.warn(f"counts has {missing} missing values (NaN); they are treated as 0 (gene not expressed in that cell)")
    keep = nan_colsums(exp) > 0
    exp = exp[:, np.flatnonzero(keep)].tocsr()
    kept_genes = genes[features[keep]]
    check_gene_named_cells(cells, np.asarray((exp > 0).sum(axis=1)).ravel() > 0, kept_genes)

    return anndata.AnnData(X=exp, obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=kept_genes))


def check_gene_named_cells(cells, expressing, genes):
    """Stop when a cell that expresses a gene (a node of the hypergraph) is named like a gene node: the two nodes would merge. Cells
    that express no gene are not nodes, so their names do not matter

    Args:
        cells: An array of strings of cell names
        expressing: A boolean array, one per cell, of whether it expresses a gene of the hypergraph (count above 0)
        genes: A list of strings of the gene names of the hypergraph
    Returns:
        None
    """
    genes = set(genes)
    named_like_genes = [c for c, e in zip(cells, expressing, strict=True) if e and c in genes]
    if named_like_genes:
        raise ValueError("cell names of counts must differ from the gene names of lrdb (cells and genes are both nodes of the hypergraph, "
                         "so they would merge); cells named like a gene: " + utils.name_list(named_like_genes)
                         + ". Rename these cells, e.g. with their sample as prefix")

    return None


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
    lrdb = clean_lrdb(lrdb)
    if not isinstance(counts, anndata.AnnData):
        raise TypeError("counts must be an AnnData from filter_counts, not " + utils.type_article(counts))
    lrs = lrs_expressed(counts, lrdb)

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
