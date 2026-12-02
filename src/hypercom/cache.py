"""Cache of prioritize_lr: the priority terms of the pairs scored so far and the term bounds of the pairs screened so far, so that a
stopped run continues where it stopped

As the R package's R/cache.R, in files Python reads without pickle (npz): fingerprint.npz (format, version, kernel, kind of influence
matrix, node names, the metadata's cell / sample / group, adjacency and influence values between 16 spread nodes, run token),
background.npz, terms.npz, bounds.npz. Files are written as .tmp and renamed. A cache from other inputs, another kernel or another
version, or a damaged one, is moved to <folder>.old with a warning; a failed write warns and the run goes on without the cache.
R and Python caches do not mix.
"""
import os
import shutil
import time

import numpy as np
import pandas as pd

from hypercom import utils

FORMAT = 1
FILES = ["fingerprint.npz", "background.npz", "terms.npz", "bounds.npz"]


class Cache:
    """An open cache: its folder, fingerprint, the terms (dataframe by pair key), bounds (lo, hi dataframes) and background"""

    def __init__(self, folder, fingerprint, terms=None, bounds=None, background=None):
        self.folder = folder
        self.fingerprint = fingerprint
        self.terms = terms
        self.bounds = bounds
        self.background = background
        self.saved = False
        self.failed = False

    @property
    def on(self):
        return not self.failed

    def stored(self, what):
        """The cached terms ({"terms": df}) or bounds ({"lo": df, "hi": df}), or None when off or empty"""
        if not self.on:
            return None
        if what == "terms":
            return None if self.terms is None else {"terms": self.terms}

        return self.bounds

    def term_rows(self, keys):
        """The row of each pair key in the cached terms, -1 for pairs not in them"""
        if not self.on or self.terms is None:
            return np.full(len(keys), -1, dtype=np.int64)

        return pd.Index(self.terms.index).get_indexer(keys)

    def write_rows(self, what, out, keys, done, other):
        """Save the terms or bounds of the pairs done so far (one row per distinct key), after the cached rows of other calls"""
        keep = done & ~pd.Index(keys).duplicated()
        idx = [k for k, x in zip(keys, keep, strict=True) if x]
        rows = {p: pd.DataFrame(m[keep], index=idx) for p, m in out.items()}
        if other is not None:
            rows = {p: pd.concat([other[p], rows[p]]) for p in rows}

        return self.write(what, rows["terms"] if what == "terms" else rows)

    def write(self, what, x):
        done = self.saved or self.save()
        self.saved = done
        if done:
            token = self.fingerprint["token"]
            if what == "terms":
                done = write_file(self.folder, "terms.npz", token=token, keys=np.asarray(x.index, dtype=str), terms=x.to_numpy())
            else:
                done = write_file(self.folder, "bounds.npz", token=token, keys=np.asarray(x["lo"].index, dtype=str), lo=x["lo"].to_numpy(),
                                  hi=x["hi"].to_numpy())
        if done:
            setattr(self, what, x)
        else:
            self.failed = True

        return done

    def save(self):
        os.makedirs(self.folder, exist_ok=True)
        done = write_file(self.folder, "fingerprint.npz", **self.fingerprint)
        if done and self.background is not None:
            bg = self.background
            done = write_file(self.folder, "background.npz", columns=np.asarray(bg.columns, dtype=str),
                              values=bg.to_numpy(dtype=str))

        return done


def cache_fingerprint(adj, inf_mat, metadata, kernel_type="exact"):
    """What a cache must have been made from: format, version, kernel, inputs (names, labels, and a probe of adj and inf_mat)"""
    from hypercom import __version__
    nodes = np.asarray(inf_mat.nodes, dtype=str)
    probe = np.unique(np.round(np.linspace(0, len(nodes) - 1, 16)).astype(np.int64))

    return {"format": np.int64(FORMAT), "version": np.str_(__version__), "kernel": np.str_(kernel_type),
            "kind": np.str_(type(inf_mat).__name__), "nodes": nodes,
            "cell": metadata["cell"].astype(str).to_numpy(dtype=str), "sample": metadata["sample"].astype(str).to_numpy(dtype=str),
            "group": metadata["group"].astype(str).to_numpy(dtype=str),
            "adj": np.asarray(adj.block(probe, probe), dtype=np.float64), "inf_mat": np.asarray(inf_mat.block(probe, probe), dtype=np.float64)}


def same_value(a, b):
    """Whether two fingerprint entries are equal: the same shape, kind of values and values"""
    a = np.asarray(a)
    b = np.asarray(b)

    return a.shape == b.shape and a.dtype.kind == b.dtype.kind and np.array_equal(a, b)


def same_fingerprint(old, new):
    if old is None or set(old) - {"token"} != set(new) - {"token"}:
        return False
    if not all(same_value(old[k], new[k]) for k in new if k not in ("token", "inf_mat")):
        return False
    tolerance = 1e-10 if str(new["kind"]) == "Influence" else 0

    return old["inf_mat"].shape == new["inf_mat"].shape and np.allclose(old["inf_mat"], new["inf_mat"], rtol=tolerance, atol=0)


def cache_mismatch(old, new):
    """Say why a cache does not fit a run, for its warning, as R's cache_mismatch: made with the other kernels (exact or memory mode,
    which follows memory_gb and the computer's memory) when that is the only difference, else what differs in the words of run's
    arguments (the version of HyperCom; the cells or genes of the hypergraph; the samples or groups of the cells; the influence matrix;
    the kind of scoring). A fingerprint that is missing, unreadable or of another layout is damaged."""
    def words(kernel_type):
        return "the exact kernels" if kernel_type == "exact" else "memory mode"

    def differ(*fields):
        return not all(same_value(old[f], new[f]) for f in fields)

    if old is None or set(old) - {"token"} != set(new) - {"token"} or differ("format"):
        return "is damaged or was made by another version of HyperCom,"
    if (str(old["kernel"]) == "exact") != (str(new["kernel"]) == "exact") and same_fingerprint({**old, "kernel": new["kernel"]}, new):
        return (f"was made with {words(str(old['kernel']))} but this run uses {words(str(new['kernel']))} (it follows memory_gb "
                "and the computer's memory),")

    graph = differ("nodes", "adj")
    influence = differ("kind") or not same_fingerprint(old, {**old, "inf_mat": new["inf_mat"]})
    what = ((["another version of HyperCom"] if differ("version") else [])
            + (["other cells or genes in the hypergraph (counts or lrdb)"] if graph else [])
            + (["other samples or groups of the cells (metadata)"] if not graph and differ("cell", "sample", "group") else [])
            + (["another influence matrix (r or inf_mat_method)"] if not graph and influence else [])
            + ([f"other scoring ({words(str(old['kernel']))} then, {words(str(new['kernel']))} now)"] if differ("kernel") else []))
    if len(what) == 0:
        return "was made from other inputs, or is damaged,"

    return "was made from other inputs (" + "; ".join(what) + "),"


def open_cache(folder, adj, inf_mat, metadata, kernel_type="exact"):
    """Open the cache of a run: reuse what a run of the same inputs saved, else move it aside

    Args:
        folder: A string naming the cache folder
        adj: An Adjacency
        inf_mat: An Influence or DenseInfluence
        metadata: A dataframe from generate_metadata
        kernel_type: "exact" or "memory"
    Returns:
        A Cache
    """
    fingerprint = cache_fingerprint(adj, inf_mat, metadata, kernel_type)
    for name in FILES:
        remove(os.path.join(folder, name + ".tmp"))
    old = read_file(folder, "fingerprint.npz")
    terms = bounds = background = None
    if same_fingerprint(old, fingerprint):
        token = str(old["token"])
        fingerprint["token"] = np.str_(token)
        saved = read_file(folder, "terms.npz")
        if saved is not None and str(saved.get("token")) == token:
            terms = pd.DataFrame(saved["terms"], index=saved["keys"])
        saved = read_file(folder, "bounds.npz")
        if saved is not None and str(saved.get("token")) == token:
            bounds = {"lo": pd.DataFrame(saved["lo"], index=saved["keys"]), "hi": pd.DataFrame(saved["hi"], index=saved["keys"])}
        saved = read_file(folder, "background.npz")
        if saved is not None:
            background = pd.DataFrame(saved["values"], columns=saved["columns"])
    else:
        fingerprint["token"] = np.str_(f"{os.getpid()}-{time.time():.17g}")
        if any(os.path.exists(os.path.join(folder, name)) for name in FILES):
            aside = folder.rstrip("/\\") + ".old"
            shutil.rmtree(aside, ignore_errors=True)
            try:
                os.replace(folder, aside)
            except OSError:
                for name in FILES:
                    remove(os.path.join(folder, name))
                aside = None
            utils.warn(f"the cache in {folder} {cache_mismatch(old, fingerprint)} and is not used"
                       + (f"; it is moved to {aside} (rename it back to continue the run it belongs to)" if aside else ""))

    return Cache(folder, fingerprint, terms, bounds, background)


def close_cache(folder):
    """Remove the cache's files, and its folder when nothing else is in it"""
    for name in FILES:
        remove(os.path.join(folder, name))
        remove(os.path.join(folder, name + ".tmp"))
    if os.path.isdir(folder) and len(os.listdir(folder)) == 0:
        shutil.rmtree(folder, ignore_errors=True)


def remove(f):
    try:
        os.remove(f)
    except OSError:
        pass


def read_file(folder, name):
    f = os.path.join(folder, name)
    if not os.path.exists(f):
        return None
    try:
        with np.load(f, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except (OSError, ValueError, KeyError, EOFError):
        return None


def write_file(folder, name, **arrays):
    f = os.path.join(folder, name)
    tmp = f + ".tmp"
    try:
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, f)
        return True
    except OSError:
        remove(tmp)
        utils.warn(f"could not write the cache file {f}; scoring goes on without the cache")
        return False
