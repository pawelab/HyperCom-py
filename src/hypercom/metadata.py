"""Pipeline step 5: node metadata (cells with their sample and group; gene nodes labelled "gene")"""
import numpy as np
import pandas as pd

from hypercom import utils


def check_columns(metadata, sample, group=None, keep=None):
    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("metadata must be a dataframe with row names being cells")
    for arg in [sample, group]:
        if arg is not None and not isinstance(arg, str):
            raise ValueError("sample and group must each be one column name of metadata, e.g. sample=\"sample\"")
    absent = [c for c in [sample, group] + list(keep or []) if c is not None and c not in metadata.columns]
    if len(absent) > 0:
        raise ValueError("not columns of metadata: " + ", ".join(absent) + " (its columns: " + ", ".join(map(str, metadata.columns[:20])) + ")")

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


def generate_metadata(infMat, metadata, sample, group=None, keep=None, outfile="5.metadata.csv"):
    """Generate cleaned metadata table

    `generate_metadata` returns a minimal metadata dataframe

    This function takes an influence matrix and a metadata table and makes a table of the node name, sample and group of every
    node. Without group all cells are in one group. Nodes that are not cells of the metadata are genes: their sample, group and
    kept columns are "gene". Kept columns named cell, sample or group are renamed (e.g. sample.1). Cells are compared only within
    their sample, so every sample needs at least 2 cells in the graph (cells that express a ligand or receptor gene).

    Args:
        infMat: An influence matrix from generate_infMat (only its node names are read)
        metadata: A dataframe containing cell metadata with row names being cells (e.g. AnnData obs)
        sample: A string that is the column name for sample in the metadata
        group: A string that is the column name for group in the metadata, or None
        keep: A list of strings that are additional column names to keep, or None
        outfile: A string naming the output file, or None to write none
    Returns:
        A dataframe with columns cell, sample, group and the kept columns, one row per node of the influence matrix
    """
    check_columns(metadata, sample, group, keep)
    nodes = np.asarray(infMat.nodes, dtype=str)
    cells = np.asarray(metadata.index.astype(str))

    sample_vals = metadata[sample].astype(object).where(metadata[sample].notna(), None)
    if group is None:
        group_vals = pd.Series("none", index=metadata.index, dtype=object)
    else:
        group_vals = metadata[group].astype(object).where(metadata[group].notna(), None)
    sample_vals = sample_vals.map(lambda x: None if x is None else str(x))
    group_vals = group_vals.map(lambda x: None if x is None else str(x))

    in_graph = pd.Index(cells).isin(nodes)
    if not in_graph.any():
        raise ValueError("no node of infMat is a row name of metadata: the row names of metadata must be the cell names of the counts")
    missing_sample = int(sample_vals[in_graph].isna().sum())
    missing_group = int(group_vals[in_graph].isna().sum())
    if missing_sample > 0 or missing_group > 0:
        raise ValueError(f"sample and group must not be missing for cells in the graph: {missing_sample} cells miss a sample and "
                         f"{missing_group} a group")
    if (sample_vals == "gene").any() or (group_vals == "gene").any():
        raise ValueError("\"gene\" labels gene nodes and cannot name a sample or group")
    sizes = sample_vals[in_graph].value_counts()
    if (sizes < 2).any():
        raise ValueError("every sample needs at least 2 cells in the graph (cells that express a ligand or receptor gene), as cells "
                         "are compared only within their sample; remove the cells of: " + ", ".join(sizes.index[sizes < 2]))

    clean_df = pd.DataFrame({"cell": cells, "sample": sample_vals.to_numpy(), "group": group_vals.to_numpy()})
    if keep is not None:
        additional = metadata[list(keep)].reset_index(drop=True)
        additional.columns = unique_names(list(additional.columns), clean_df.columns)
        clean_df = pd.concat([clean_df, additional], axis=1)

    clean_df = clean_df.drop_duplicates("cell").set_index("cell").reindex(nodes).rename_axis("cell").reset_index()
    genes = ~pd.Index(nodes).isin(cells)
    for col in clean_df.columns[1:]:
        clean_df[col] = clean_df[col].astype(object)
        clean_df.loc[genes, col] = "gene"

    if outfile is not None:
        utils.check_outfile(outfile)
        clean_df.to_csv(outfile, index=False)
    return clean_df
