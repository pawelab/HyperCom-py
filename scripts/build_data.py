"""Build the package data of hypercom from the R package's data

Run after code/export_py_refs032.R (project root, data in reference/py/m032/data_raw): reads its data_raw folder and writes the lrdb tables and the example data
into src/hypercom/data.

    python scripts/build_data.py <data_raw_dir>
"""
import os
import sys

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse


def read_names(path):
    with open(path, encoding="utf-8") as fh:
        names = fh.read().splitlines()
    return np.array(names, dtype=str)


def build_data(raw_dir, outdir):
    """Convert the R package's data into the package data of hypercom

    `build_data` writes the lrdb tables and the example data of the R package as package data

    This function takes the folder written by export_py_refs032.R and writes the CellChat lrdb tables as gzipped CSV and the
    alexanian2021 example as a cell x gene sparse counts matrix (npz) and a metadata CSV.

    Args:
        raw_dir: A string naming the folder written by export_py_refs032.R
        outdir: A string naming the package data folder
    Returns:
        None
    """
    os.makedirs(outdir, exist_ok=True)
    for species in ["hs", "mm"]:
        lrdb = pd.read_csv(os.path.join(raw_dir, f"cellchat_{species}_lrdb.csv"), dtype=str, keep_default_na=False, na_values=[""])
        lrdb.to_csv(os.path.join(outdir, f"cellchat_{species}_lrdb.csv.gz"), index=False)

    prefix = os.path.join(raw_dir, "alexanian2021_counts")
    X = scipy.sparse.csr_matrix(scipy.io.mmread(prefix + ".mtx").T)
    X.sort_indices()
    genes = read_names(prefix + ".rows.txt")
    cells = read_names(prefix + ".cols.txt")
    np.savez_compressed(os.path.join(outdir, "alexanian2021_counts.npz"), data=X.data, indices=X.indices,
                        indptr=X.indptr, shape=np.array(X.shape), cells=cells, genes=genes)

    metadata = pd.read_csv(os.path.join(raw_dir, "alexanian2021_metadata.csv"), dtype={"cell": str, "sample": str})
    metadata.to_csv(os.path.join(outdir, "alexanian2021_metadata.csv.gz"), index=False)

    return None


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    build_data(sys.argv[1], os.path.join(here, "..", "src", "hypercom", "data"))
