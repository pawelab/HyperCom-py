"""Pipeline step 5: node metadata (cells with their sample and group; gene nodes labelled "gene")"""
import numpy as np
import pandas as pd

from hypercom import utils


def keep_columns(keep):
    """The keep argument as a list of column names (one name may be given as a string), or None"""
    return [keep] if isinstance(keep, str) else (None if keep is None else list(keep))


def check_columns(metadata, sample=None, group=None, keep=None):
    """Stop unless metadata is a dataframe with distinct row names (cells) and the columns sample, group and keep"""
    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("metadata must be a pandas DataFrame with row names being cells (e.g. adata.obs), not "
                        + utils.type_article(metadata))
    for arg in [sample, group]:
        if arg is not None and not isinstance(arg, str):
            raise ValueError("sample and group must each be one column name of metadata, e.g. sample=\"sample\"")
    absent = [c for c in [sample, group, *(keep_columns(keep) or [])] if c is not None and c not in metadata.columns]
    if len(absent) > 0:
        raise ValueError("not columns of metadata: " + utils.name_list(absent) + " (its columns: "
                         + utils.name_list(metadata.columns) + ")")
    names = metadata.index.astype(str)
    if names.duplicated().any():
        dup = pd.unique(names[names.duplicated()])
        raise ValueError("the row names of metadata (cell names) must be distinct; used more than once: " + utils.name_list(dup))

    return None


def unique_names(names, taken):
    out = []
    used = set(taken)
    for name in names:
        new = name
        k = 1
        while new in used:
            new = f"{name}.{k}"
            k += 1
        used.add(new)
        out.append(new)

    return out


def generate_metadata(inf_mat, metadata, *, sample=None, group=None, keep=None, outfile=None):
    """Generate cleaned metadata table

    `generate_metadata` returns a minimal metadata dataframe

    This function takes an influence matrix and a metadata table and makes a table of the node name, sample and group of every
    node. Without sample all cells are in one sample ("all"), without group in one group ("none"). Nodes that are not cells of the
    metadata are genes: their sample and group are "gene", kept text and category columns get "gene" and kept number and boolean
    columns get NaN. A metadata row named like a gene node would make that gene a cell, so leave such rows out (e.g. a well named C3
    that expresses no gene; `run` does this). Kept columns named cell, sample or group are renamed (e.g. sample.1). Cells are compared only within their
    sample, so every sample needs at least 2 cells in the graph (cells that express a ligand or receptor gene). Sample and group are
    categories in order of first appearance in metadata, as the R package's factors.

    Args:
        inf_mat: An influence matrix from generate_inf_mat (only its node names are read)
        metadata: A dataframe containing cell metadata with row names being cells (e.g. AnnData obs)
        sample: A string that is the column name for sample in the metadata, or None for one sample
        group: A string that is the column name for group in the metadata, or None for one group
        keep: A list of strings that are additional column names to keep, or None
        outfile: A string naming the output file, or None to write none
    Returns:
        A dataframe with columns cell, sample, group and the kept columns, one row per node of the influence matrix
    """
    check_columns(metadata, sample, group, keep)
    nodes = np.asarray(inf_mat.nodes, dtype=str)
    cells = np.asarray(metadata.index.astype(str))

    sample_vals = label_values(metadata, sample, "all")
    group_vals = label_values(metadata, group, "none")

    in_graph = pd.Index(cells).isin(nodes)
    if not in_graph.any():
        raise ValueError("no node of inf_mat is a row name of metadata: the row names of metadata must be the cell names of the counts")
    check_labels(sample_vals[in_graph], group_vals[in_graph])
    check_sample_sizes(sample_vals[in_graph])

    clean_df = pd.DataFrame({"cell": cells, "sample": label_category(sample_vals), "group": label_category(group_vals)})
    keep = keep_columns(keep)
    if keep is not None:
        additional = metadata[keep].reset_index(drop=True)
        additional.columns = unique_names(list(additional.columns), clean_df.columns)
        clean_df = pd.concat([clean_df, additional], axis=1)

    kinds = {col: column_kind(clean_df[col]) for col in clean_df.columns[1:]}
    for col, kind in kinds.items():
        if kind == "category" and "gene" not in clean_df[col].cat.categories:
            clean_df[col] = clean_df[col].cat.add_categories("gene")
    clean_df = clean_df.drop_duplicates("cell").set_index("cell").reindex(nodes).rename_axis("cell").reset_index()
    genes = ~pd.Index(nodes).isin(cells)
    for col, kind in kinds.items():
        x = clean_df[col]
        if kind == "category":
            x[genes] = "gene"
        elif kind == "number":
            if genes.any():
                x = x.astype(object) if pd.api.types.is_object_dtype(x) or pd.api.types.is_bool_dtype(x) else x.astype("float64")
                x[genes] = np.nan
        else:
            x = x.astype(object)
            x[genes] = "gene"
        clean_df[col] = x

    if outfile is not None:
        utils.check_outfile(outfile)
        clean_df.to_csv(outfile, index=False)
    return clean_df


def column_kind(x):
    if isinstance(x.dtype, pd.CategoricalDtype):
        return "category"
    if pd.api.types.is_bool_dtype(x) or (pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_object_dtype(x)):
        return "number"

    return "text"


def label_values(metadata, column, single):
    """Read a sample or group column as strings

    `label_values` returns the labels of a metadata column as strings (None where missing), or one label for every row

    Args:
        metadata: A dataframe
        column: A string naming a column, or None
        single: A string, the label of every row without a column
    Returns:
        An object array of strings and None
    """
    if column is None:
        return np.array([single] * len(metadata), dtype=object)

    return np.array([None if pd.isna(x) else utils.r_label(x) for x in metadata[column]], dtype=object)


def label_category(values):
    categories = list(pd.unique(pd.Series([v for v in values if v is not None], dtype=object))) + ["gene"]
    categories = list(dict.fromkeys(categories))

    return pd.Categorical(values, categories=categories)


def check_labels(sample_vals, group_vals):
    missing_sample = int(sum(v is None for v in sample_vals))
    missing_group = int(sum(v is None for v in group_vals))
    if missing_sample > 0 or missing_group > 0:
        raise ValueError(f"sample and group must not be missing (NaN) for cells that express a ligand or receptor gene: {missing_sample} "
                         f"cells miss a sample and {missing_group} a group; fill them in, or leave these cells out of counts and metadata")
    if any(v == "gene" for v in sample_vals) or any(v == "gene" for v in group_vals):
        raise ValueError("\"gene\" labels gene nodes and cannot name a sample or group")

    return None


def check_sample_sizes(sample_vals):
    """Stop when a sample has fewer than 2 cells (naming those samples in sorted order, as R's table() lists them)"""
    sizes = pd.Series(sample_vals, dtype=object).value_counts()
    small = sorted(str(s) for s in sizes.index[sizes < 2])
    if small:
        raise ValueError("every sample needs at least 2 cells in the graph (cells that express a ligand or receptor gene), as cells "
                         "are compared only within their sample; remove the cells of: " + utils.name_list(small))

    return None


def check_metadata(metadata, significance=False):
    """Check that metadata comes from generate_metadata

    `check_metadata` stops unless metadata has columns cell, sample and group, and, with significance, gene rows

    Args:
        metadata: A dataframe
        significance: A boolean of whether p-values are asked for (their background pairs are drawn from the gene rows)
    Returns:
        None
    """
    msg = "metadata must come from generate_metadata (columns cell, sample and group)"
    if not isinstance(metadata, pd.DataFrame) or not all(c in metadata.columns for c in ["cell", "sample", "group"]):
        raise ValueError(msg)
    if significance and not (metadata["sample"].astype(object) == "gene").any():
        raise ValueError(msg + ", with its gene rows: the background pairs of the p-values are drawn from them")

    return None
