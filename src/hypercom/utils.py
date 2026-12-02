"""Shared helpers: counts input, thread counts, node lookup"""
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd
import psutil
import scipy.sparse


PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ISSUES = "https://github.com/pawelab/HyperCom-py/issues"


def warn(message):
    """Warn (UserWarning) at the user's call: the first caller outside the hypercom package"""
    frame = sys._getframe(1)
    level = 2
    while frame is not None and in_package(frame.f_code.co_filename):
        frame = frame.f_back
        level += 1
    warnings.warn(message, UserWarning, stacklevel=level)


def in_package(path, package=None):
    """Whether a file is in the hypercom package folder (not merely in a folder whose name starts like it, e.g. hypercom_scripts)"""
    package = os.path.normcase(PACKAGE_DIR if package is None else package)
    path = os.path.normcase(os.path.abspath(path))

    return path.startswith(package.rstrip(os.sep) + os.sep)


def name_list(names, n=10):
    """Join names for a message: the first n, then ", ... (<N> in all)" when there are more

    Args:
        names: A list of names (any values, written with str)
        n: An integer number of names to write
    Returns:
        A string
    """
    names = [str(x) for x in names]

    return ", ".join(names[:n]) + (f", ... ({len(names)} in all)" if len(names) > n else "")


def type_article(x):
    """The type name of x with its article, for messages: "a DataFrame", "an AnnData" """
    name = type(x).__name__

    return ("an " if name[:1].lower() in "aeiou" else "a ") + name


def read_hint(path):
    """The line that reads a data file or folder into Python, by its name (see the README's "Run on your data")"""
    name = path.lower().rstrip("/\\")
    if name.endswith(".h5ad"):
        return f"adata = anndata.read_h5ad({path!r})"
    if name.endswith(".h5"):
        return f"adata = scanpy.read_10x_h5({path!r}) (10x Genomics .h5)"
    if name.endswith(".zarr"):
        return f"adata = spatialdata.read_zarr({path!r}).tables[\"table\"] (SpatialData)"
    if name.endswith((".csv", ".csv.gz", ".tsv", ".tsv.gz", ".txt", ".txt.gz")):
        return f"counts = pandas.read_csv({path!r}, index_col=0) with cells as rows, then hypercom.run(lrdb, counts, metadata, ...)"
    if name.endswith(".rds"):
        return "write it from R as an .h5ad file (see the README's \"Run on your data\"), then adata = anndata.read_h5ad(...)"
    if name.endswith((".mtx", ".mtx.gz")) or os.path.isdir(path):
        folder = path if os.path.isdir(path) else os.path.dirname(path) or "."
        return f"adata = scanpy.read_10x_mtx({folder!r}) (a 10x folder of matrix.mtx.gz, features.tsv.gz and barcodes.tsv.gz)"

    return ("adata = anndata.read_h5ad(file) for .h5ad, scanpy.read_10x_h5(file) for a 10x .h5 file, scanpy.read_10x_mtx(folder) for a "
            "10x folder")


def check_data_object(x, arg):
    """Stop when data given as arg is a SpatialData (an object with tables, found without importing spatialdata) or a file path
    instead of an AnnData or a dataframe, with the line that fixes it"""
    if hasattr(x, "tables") and not hasattr(x, "obs_names") and not isinstance(x, pd.DataFrame):  # a DataFrame may have a column "tables"
        names = [str(k) for k in x.tables.keys()] if hasattr(x.tables, "keys") else []
        table = names[0] if len(names) == 1 else "table"
        raise TypeError(f"{arg} is a SpatialData; HyperCom reads its table of cells (an AnnData with the counts and cell metadata): "
                        f"hypercom.run_anndata(sdata.tables[\"{table}\"], lrdb, ...)"
                        + (f"; its tables: {name_list(names)}" if len(names) > 1 else ""))
    if isinstance(x, (str, os.PathLike)):
        raise TypeError(f"{arg} is a file path, not data: read it first, " + read_hint(os.fspath(x)) + ", and give that")

    return None


def internal_error(what):
    """A RuntimeError for a state the code should never reach"""
    return RuntimeError(f"internal error ({what}); please report it at {ISSUES}")


def read_counts(counts, layer=None, genes=None):
    """Read a counts table into a sparse matrix with cell and gene names

    `read_counts` returns the counts as a cell x gene CSR matrix and the cell and gene names

    This function takes counts as an AnnData (cells x genes, X or a layer) or a dataframe with row names being cells and column
    names being genes, and returns a CSR matrix with sorted indices and no stored zeros. Of an AnnData backed by its file
    (read_h5ad(..., backed="r")) only the columns of genes are read into memory.

    Args:
        counts: An AnnData or a dataframe with row names being cells and column names being genes
        layer: A string naming the AnnData layer to read, None for X
        genes: A list of the gene names needed (the others may be left out), or None for all
    Returns:
        A tuple of the CSR matrix (float64), an array of cell names and an array of gene names
    """
    if isinstance(counts, pd.DataFrame):
        if layer is not None:
            raise ValueError("layer is for AnnData counts; counts is a dataframe: give layer=None")
        try:
            M = counts.to_numpy(dtype=np.float64, na_value=np.nan)
        except (ValueError, TypeError):
            raise ValueError(not_numbers(counts)) from None
        X = scipy.sparse.csr_matrix(M)
        cells = np.asarray(counts.index.astype(str))
        genes = np.asarray(counts.columns.astype(str))
    elif hasattr(counts, "obs_names") and hasattr(counts, "var_names"):
        if layer is not None and layer not in counts.layers:
            raise ValueError(f"layer \"{layer}\" is not a layer of counts; its layers: " + (name_list(counts.layers.keys()) or "none")
                             + " (layer=None reads X)")
        if getattr(counts, "isbacked", False):
            keep = np.flatnonzero(counts.var_names.isin(list(genes))) if genes is not None else np.arange(counts.n_vars)
            counts = counts[:, keep].to_memory()
        M = counts.X if layer is None else counts.layers[layer]
        X = scipy.sparse.csr_matrix(M, dtype=np.float64)
        cells = np.asarray(counts.obs_names.astype(str))
        genes = np.asarray(counts.var_names.astype(str))
    else:
        raise TypeError("counts must be an AnnData or a pandas DataFrame with cells as rows and genes as columns, not "
                        + type_article(counts))
    X.eliminate_zeros()
    X.sort_indices()

    return X, cells, genes


def not_numbers(counts):
    """The message for a counts dataframe that does not convert to numbers: its columns with text, else its columns that are not of a
    number type (columns are read by position, so repeated gene names are fine)"""
    cols = [counts.iloc[:, k] for k in range(counts.shape[1])]
    names = counts.columns
    text = [names[k] for k, x in enumerate(cols) if pd.to_numeric(x, errors="coerce").isna().sum() > x.isna().sum()]
    msg = "counts must hold numbers only, with cell names as row names and gene names as column names; "
    if text:
        return (msg + "columns with text: " + name_list(text) + ". Move a cell name column to the row names (e.g. "
                "counts.set_index(\"cell\")) and drop other text columns")
    other = [names[k] for k, x in enumerate(cols) if not pd.api.types.is_numeric_dtype(x)]

    return (msg + ("columns that are not of a number type: " + name_list(other) + ". " if other else "")
            + "Convert the counts to numbers, e.g. counts.apply(pd.to_numeric)")


def available_cores():
    """The logical cores this process may run on (its CPU affinity where the system tells, else all)"""
    try:
        return max(1, len(psutil.Process().cpu_affinity()))
    except (AttributeError, NotImplementedError, psutil.Error):
        return max(1, os.cpu_count() or 1)


def get_threads(threads=None):
    """Choose the number of threads

    `get_threads` returns the number of threads to use

    This function takes the threads argument and returns it, or one thread per physical core when it is None, never more than the
    cores this process may use (its CPU affinity, which a cluster job or container sets to its allocation); a number above them warns
    and uses them all. Results do not depend on it.

    Args:
        threads: A number of threads of at least 1, or None for one per physical core
    Returns:
        An integer number of threads
    """
    available = available_cores()
    if threads is not None:
        if not is_whole(threads) or threads < 1:
            raise ValueError(f"threads must be one whole number of at least 1 (e.g. threads=4), or None for one per physical core; got "
                             f"{threads!r}")
        if int(threads) > available:
            warn(f"threads={threads} is more than the {available} available cores: using {available}")
        return int(min(int(threads), available))
    physical = psutil.cpu_count(logical=False)

    return int(min(available, physical)) if physical else int(available)


def is_whole(x):
    """Whether x is one finite whole number (not a boolean)"""
    return (isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_)) and bool(np.isfinite(x))
            and float(x) == math.floor(x))


def check_flag(x, name):
    if not isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be True or False")

    return None


def check_outdir(outdir):
    if outdir is None:
        return None
    if not isinstance(outdir, (str, os.PathLike)) or os.fspath(outdir).strip() == "":
        raise ValueError("outdir must be one string naming the output directory (e.g. outdir=\"HyperCom\"), or None to write no files")
    if os.path.exists(outdir) and not os.path.isdir(outdir):
        raise ValueError(f"outdir names a file, not a directory: {outdir}")

    return None


def r_number(x):
    """Write a number as R's as.character() does

    `r_number` returns a number as text with 15 significant digits and no trailing zeros, in fixed or scientific notation, whichever
    is shorter (fixed when as short): 1 "1", 0.5 "0.5", 1e5 "1e+05", 123456 "123456", 2.5e-5 "2.5e-05"

    Args:
        x: A number
    Returns:
        A string
    """
    x = float(x)
    if x == 0:
        return "0"
    if not math.isfinite(x):
        return "NaN" if math.isnan(x) else ("Inf" if x > 0 else "-Inf")
    mantissa, exponent = f"{x:.14e}".split("e")
    e = int(exponent)
    digits = mantissa.lstrip("-").replace(".", "").rstrip("0")
    neg = int(x < 0)
    sci_width = neg + len(digits) + (len(digits) > 1) + (4 if abs(e) < 100 else 5)
    decimals = max(0, len(digits) - e - 1)
    fixed_width = neg + max(e, 0) + 1 + (decimals + 1 if decimals > 0 else 0)
    if fixed_width <= sci_width:
        return f"{x:.{decimals}f}"

    return ("-" if neg else "") + digits[0] + ("." + digits[1:] if len(digits) > 1 else "") + f"e{'-' if e < 0 else '+'}{abs(e):02d}"


def r_label(x):
    """Write a sample or group label as R prints it: numbers as as.character() (2.0 "2"), booleans "TRUE" and "FALSE" """
    if isinstance(x, (bool, np.bool_)):
        return "TRUE" if x else "FALSE"
    if isinstance(x, (float, np.floating)):
        return r_number(x)

    return str(x)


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
        missing = [n for n, p in zip(names, pos, strict=True) if p < 0]
        raise ValueError("not nodes of the graph: " + name_list(missing))

    return pos


def check_outfile(outfile):
    if outfile is not None:
        folder = os.path.dirname(outfile)
        if folder:
            os.makedirs(folder, exist_ok=True)

    return None
