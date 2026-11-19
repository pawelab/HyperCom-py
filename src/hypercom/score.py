"""Cell scores: sender and receiver scores of cell grids and the HyperCom score of a pair"""
import numpy as np
import pandas as pd

from hypercom import kernel_cpu
from hypercom import utils


class GridLayout:
    """The cells of a grid kernel run and every within-sample block of the influence matrix

    Cells are grouped by sample (samples in order of first appearance in the metadata, cells in metadata order within a sample).
    Block s holds F[cells of s, cells of s] row by row at blocks[offsets[s]:], so the blocks hold the sum of squared sample sizes of
    doubles. `order` gives each metadata cell's position in the layout.
    """

    def __init__(self, cells, node_idx, sample_codes, blocks, sizes):
        self.cells = cells
        self.node_idx = node_idx
        self.blocks = blocks
        self.sizes = sizes.astype(np.int64)
        self.starts = np.concatenate([[0], np.cumsum(self.sizes)[:-1]]).astype(np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes ** 2)[:-1]]).astype(np.int64)
        self.row_sample = np.repeat(np.arange(len(sizes)), sizes).astype(np.int64)
        self.n = int(self.sizes.sum())
        self.total = int((self.sizes ** 2).sum())
        self.sample_codes = sample_codes
        self.order = None
        self.gpu = None


def make_layout(infMat, metadata):
    """Lay out the cells and within-sample blocks of a grid kernel run

    `make_layout` returns a GridLayout of the metadata's cells and their within-sample blocks of the influence matrix

    This function takes an influence matrix and metadata from generate_metadata, finds the cells (rows whose sample is not "gene")
    among the nodes, groups them by sample and makes every within-sample block of the influence matrix.

    Args:
        infMat: An Influence or DenseInfluence
        metadata: A dataframe from generate_metadata
    Returns:
        A GridLayout
    """
    if metadata["sample"].isna().any():
        raise ValueError("metadata has missing samples: make it with generate_metadata")
    is_cell = (metadata["sample"] != "gene").to_numpy()
    if not is_cell.any():
        raise ValueError("metadata has no cells: make it with generate_metadata")
    cells = metadata["cell"].astype(str).to_numpy()[is_cell]
    node_idx = infMat.positions(cells)
    if len(np.unique(node_idx)) != len(node_idx):
        raise ValueError("metadata cells must be distinct nodes of infMat: make it with generate_metadata")
    codes, uniques = pd.factorize(metadata["sample"].to_numpy()[is_cell])
    order = np.argsort(codes, kind="stable")
    sizes = np.bincount(codes, minlength=len(uniques))
    if float(np.sum(sizes.astype(np.float64) ** 2)) >= 2.0 ** 52:
        raise ValueError("too many cells per sample: the sum of squared sample sizes must stay below 2^52")

    grouped = node_idx[order]
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    blocks = np.empty(int(np.sum(sizes.astype(np.int64) ** 2)), dtype=np.float64)
    off = 0
    for s, m in enumerate(sizes):
        rows = grouped[starts[s]:starts[s] + m]
        blocks[off:off + m * m] = infMat.block(rows, rows).ravel()
        off += m * m

    layout = GridLayout(cells[order], grouped, codes[order], blocks, sizes)
    layout.order = np.empty(len(order), dtype=np.int64)
    layout.order[order] = np.arange(len(order))

    return layout


def score_grids(infMat, layout, ligands, receptors, threads=1, backend="cpu"):
    """Calculate sender and receiver scores of cell grids

    `score_grids` returns the sender and receiver scores of cells for ligand and receptor subunit pairs

    This function takes an influence matrix, a GridLayout and lists of ligands and receptor subunits. For each pair it ranks all
    entries of the within-sample cell x cell grids together and averages the percent ranks of each cell as sender and as receiver.
    A pair with ligand and receptor None gives the network score.

    Args:
        infMat: An Influence or DenseInfluence
        layout: A GridLayout from make_layout
        ligands: A list of strings of ligand names, None for the network score
        receptors: A list of strings of receptor subunit names, None for the network score
        threads: An integer number of threads
        backend: A string, "cpu" or "gpu"
    Returns:
        A tuple of two float64 cell x pair arrays, sender and receiver, rows in metadata cell order
    """
    ligands = [None if pd.isna(x) else str(x) for x in ligands]
    receptors = [None if pd.isna(x) else str(x) for x in receptors]
    if any((l is None) != (r is None) for l, r in zip(ligands, receptors)):
        raise ValueError("each pair needs both a ligand and a receptor, or neither for the network score")
    lig_genes = list(dict.fromkeys(l for l in ligands if l is not None))
    rec_genes = list(dict.fromkeys(r for r in receptors if r is not None))
    lig = np.array([-1 if l is None else lig_genes.index(l) for l in ligands], dtype=np.int64)
    rec = np.array([-1 if r is None else rec_genes.index(r) for r in receptors], dtype=np.int64)
    A = infMat.block(layout.node_idx, infMat.positions(lig_genes)) if lig_genes else np.zeros((layout.n, 0))
    B = infMat.block(infMat.positions(rec_genes), layout.node_idx) if rec_genes else np.zeros((0, layout.n))

    if backend == "gpu":
        from hypercom import kernel_gpu
        sender, receiver = kernel_gpu.score_grids_gpu(layout, A, B, lig, rec, threads)
    else:
        sender, receiver = kernel_cpu.score_grids_cpu(layout, A, B, lig, rec, threads)

    return sender[layout.order], receiver[layout.order]


def average_scores(sender, receiver, cols):
    ss = sender[:, cols].mean(axis=1) if len(cols) > 1 else sender[:, cols[0]]
    rr = receiver[:, cols].mean(axis=1) if len(cols) > 1 else receiver[:, cols[0]]

    return ss, rr


def percent_rank(x):
    x = pd.Series(x)
    ranks = x.rank(method="min", na_option="keep")

    return ((ranks - 1) / (x.notna().sum() - 1)).to_numpy()


def score_hypercom(infMat, metadata, ligand=None, receptors=None, threads=None, backend="auto"):
    """Calculate the HyperCom score for each cell

    `score_hypercom` returns a dataframe containing the HyperCom score for each cell

    This function takes an influence matrix, the corresponding metadata, the ligand and receptors and gives each cell a HyperCom
    score. With a ligand and receptors this is the ligand-receptor pair score; with neither, the network score. For a receptor
    complex the scores of its subunits are averaged.

    Args:
        infMat: An influence matrix from generate_infMat
        metadata: A dataframe from generate_metadata
        ligand: A string of the ligand name, None for the network score
        receptors: A list of strings of the receptor subunit names, None for the network score
        threads: An integer number of threads, None for all cores
        backend: A string, "auto" (GPU when CuPy finds one), "cpu" or "gpu"
    Returns:
        A dataframe with one row per cell, sorted by hypercom (highest first), with columns cell, sender, receiver, dif
        (receiver - sender), avg (their mean), max (the larger) and hypercom (the sign of dif times the percent rank of its size
        times avg)
    """
    threads = utils.get_threads(threads)
    backend = choose_backend(backend)
    if (ligand is None) != (receptors is None):
        raise ValueError("give both ligand and receptors for a pair score, or neither for the network score")
    if isinstance(receptors, str):
        receptors = [receptors]
    if receptors is not None and len(receptors) == 0:
        raise ValueError("receptors must name at least one gene")
    layout = make_layout(infMat, metadata)
    if ligand is None:
        sender, receiver = score_grids(infMat, layout, [None], [None], threads, backend)
    else:
        sender, receiver = score_grids(infMat, layout, [ligand] * len(receptors), list(receptors), threads, backend)
    ss, rr = average_scores(sender, receiver, list(range(sender.shape[1])))

    is_cell = (metadata["sample"] != "gene").to_numpy()
    sr = pd.DataFrame({"cell": metadata["cell"].to_numpy()[is_cell], "sender": ss, "receiver": rr})
    if receptors is not None and all(ligand == r for r in receptors):
        sr["dif"] = 0.0
    else:
        sr["dif"] = sr["receiver"] - sr["sender"]
    sr["avg"] = (sr["receiver"] + sr["sender"]) / 2
    sr["max"] = np.maximum(sr["sender"], sr["receiver"])
    sr["hypercom"] = np.sign(sr["dif"]) * percent_rank(np.abs(sr["dif"])) * sr["avg"]
    sr = sr.sort_values("hypercom", ascending=False, kind="stable", na_position="last").reset_index(drop=True)

    return sr


def choose_backend(backend):
    if backend not in ("auto", "cpu", "gpu"):
        raise ValueError("backend must be \"auto\", \"cpu\" or \"gpu\"")
    if backend == "cpu":
        return "cpu"
    try:
        from hypercom import kernel_gpu
        available = kernel_gpu.gpu_available()
    except ImportError:
        available = False
    if backend == "gpu" and not available:
        raise RuntimeError("backend=\"gpu\" needs CuPy and a CUDA GPU (pip install hypercom[gpu])")

    return "gpu" if available else "cpu"
