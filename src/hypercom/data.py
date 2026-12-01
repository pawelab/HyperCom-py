"""Bundled data: CellChat ligand-receptor databases and the alexanian2021 example"""
import importlib.resources

import anndata
import numpy as np
import pandas as pd
import scipy.sparse


def data_path(name):
    return importlib.resources.files("hypercom").joinpath("data", name)


def load_lrdb(species="mouse"):
    """Load a CellChat ligand-receptor database

    `load_lrdb` returns the CellChat ligand-receptor interactions of a species

    This function takes a species and returns its CellChat database in the format HyperCom uses: the interaction name, a column
    named ligand, and receptor subunit columns r1, ..., rn (NaN where a complex has fewer subunits), as the R package ships them.
    Human has 2240 interactions (gene symbols in capitals, e.g. TGFB1), mouse 2374 (e.g. Tgfb1).

    Args:
        species: A string, "mouse" or "human"
    Returns:
        A dataframe with columns interaction, ligand, r1, r2, ...
    """
    files = {"mouse": "cellchat_mm_lrdb.csv.gz", "human": "cellchat_hs_lrdb.csv.gz"}
    if species not in files:
        raise ValueError("species must be \"mouse\" or \"human\"")
    with data_path(files[species]).open("rb") as fh:
        lrdb = pd.read_csv(fh, compression="gzip", dtype=str, keep_default_na=False, na_values=[""])

    return lrdb


def load_example():
    """Load the alexanian2021 example data

    `load_example` returns the example dataset of the R package as AnnData

    This function returns 1000 mouse heart cells (Alexanian et al. 2021, 17,083 genes) as an AnnData of log-normalized counts
    with the cell metadata in obs: sample, condition (SHAM or TAC), celltype and UMAP coordinates (UMAP_1, UMAP_2, also in
    obsm["X_umap"] for scanpy's plots).

    Returns:
        An AnnData with cells as observations and genes as variables
    """
    with data_path("alexanian2021_counts.npz").open("rb") as fh:
        f = np.load(fh)
        X = scipy.sparse.csr_matrix((f["data"].astype(np.float64), f["indices"], f["indptr"]), shape=tuple(f["shape"]))
        cells = f["cells"]
        genes = f["genes"]
    with data_path("alexanian2021_metadata.csv.gz").open("rb") as fh:
        obs = pd.read_csv(fh, compression="gzip", dtype={"cell": str, "sample": str}).set_index("cell")
    obs = obs.loc[cells]
    adata = anndata.AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes))
    adata.obsm["X_umap"] = obs[["UMAP_1", "UMAP_2"]].to_numpy()

    return adata
