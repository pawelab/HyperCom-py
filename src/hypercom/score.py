"""Cell scores: sender and receiver scores of cell grids (exact, or memory mode on log-domain keys) and the HyperCom score of a pair

The grid kernel on the CPU: for a ligand l and one receptor subunit r the grid is Q[i, j] = (F[i, l] * F[r, j]) / F[i, j] over the
cells of one sample (F the influence matrix; Q = F for the network score). The diagonal, zeros and NaN are skipped. The K remaining
entries of all samples are ranked together, percent rank (min rank - 1) / (K - 1); a cell's sender score is the mean over its row, its
receiver score the mean over its column, each as its exact integer rank sum divided once.

The kernel is the R package's, from the shared C++ core (hypercom._core; hypercom-core, vendored in csrc/core and in R's src/core):
the same source, so the same scores bit for bit as R on the same computer. It takes A and B in R's column-major (Fortran) order,
int32 sample ids from 1 and gene columns, and fills cell x grid arrays.
"""
import numpy as np
import pandas as pd

from hypercom import _core
from hypercom import memory
from hypercom import metadata as metadata_step
from hypercom import utils

X86_NAN = np.array([0xFFF8 << 48], dtype=np.uint64).view(np.float64)[0]  # a score of no entries: the core's NaN (rank_mean)


class GridLayout:
    """The cells of a grid kernel run and their within-sample blocks

    Cells are ordered as the R package orders them (grid_cells): by node position, grouped into samples in the order of the
    sample's categories (or sorted names). Block s holds F[cells of s, cells of s] column by column (R's order) at blocks[offsets[s]:]
    (exact scoring), so the blocks hold the sum of squared sample sizes of doubles; in memory mode `lam` holds the tiles of -ln F
    instead and blocks is None. `order` gives each metadata cell's position in the layout; `sample_ids` each layout cell's block
    from 1 (int32), as the core kernels take it.
    """

    def __init__(self, cells, node_idx, sample_codes, sizes):
        self.cells = cells
        self.node_idx = node_idx
        self.sizes = sizes.astype(np.int64)
        self.starts = np.concatenate([[0], np.cumsum(self.sizes)[:-1]]).astype(np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes ** 2)[:-1]]).astype(np.int64)
        self.row_sample = np.repeat(np.arange(len(sizes)), sizes).astype(np.int64)
        self.sample_ids = (self.row_sample + 1).astype(np.int32)
        self.n = int(self.sizes.sum())
        self.total = int((self.sizes ** 2).sum())
        self.sample_codes = sample_codes
        self._blocks = None
        self.gpu_blocks = None
        self.lam = None
        self.passes = None
        self.order = None
        self.gpu = None
        self.inf_mat = None
        self.sweep = None
        self.use_sweep = False
        self.verbose = False

    @property
    def blocks(self):
        """The within-sample blocks of F on the host; blocks made on the GPU (gpu_blocks) are copied here when a CPU kernel first needs
        them"""
        if self._blocks is None and self.gpu_blocks is not None:
            self._blocks = self.gpu_blocks.get()
        return self._blocks

    @blocks.setter
    def blocks(self, value):
        self._blocks = value


def sample_codes(samples):
    """Number the samples as R's factor() does: in category order for a categorical, else in sorted order (C collation)"""
    if isinstance(samples.dtype, pd.CategoricalDtype):
        present = samples.cat.remove_unused_categories()
        return present.cat.codes.to_numpy().astype(np.int64), len(present.cat.categories)
    values = samples.astype(str).to_numpy()
    uniques = np.array(sorted(set(values)), dtype=object)

    return pd.Index(uniques).get_indexer(values).astype(np.int64), len(uniques)


def grid_cells(inf_mat, metadata):
    """Find the cells of the metadata in an influence matrix

    `grid_cells` returns a GridLayout (without blocks) of the metadata's cells: their node positions in increasing order, grouped
    by sample

    Args:
        inf_mat: An Influence or DenseInfluence
        metadata: A dataframe from generate_metadata
    Returns:
        A GridLayout
    """
    if metadata["sample"].isna().any():
        raise ValueError("metadata has missing samples: make metadata with generate_metadata")
    is_cell = (metadata["sample"].astype(object) != "gene").to_numpy()
    if not is_cell.any():
        raise ValueError("metadata has no cells: make it with generate_metadata from metadata whose row names are the cell names")
    cells = metadata["cell"].astype(str).to_numpy()[is_cell]
    index = pd.Index(inf_mat.nodes)
    node_idx = index.get_indexer(cells)
    if (node_idx < 0).any() or len(np.unique(node_idx)) != len(node_idx):
        raise ValueError("the cells of metadata must be distinct nodes of inf_mat: make metadata with generate_metadata from the same "
                         "inf_mat")
    codes, n_samples = sample_codes(metadata["sample"][is_cell].reset_index(drop=True))
    by_node = np.argsort(node_idx, kind="stable")
    order = by_node[np.argsort(codes[by_node], kind="stable")]
    sizes = np.bincount(codes, minlength=n_samples)
    sizes = sizes[sizes > 0]
    memory.check_cell_pairs(sizes)

    layout = GridLayout(cells[order], node_idx[order], codes[order], sizes)
    layout.order = np.empty(len(order), dtype=np.int64)
    layout.order[order] = np.arange(len(order))

    return layout


def make_layout(inf_mat, metadata, threads=1, kern=None, backend="cpu"):
    """Lay out the cells of a grid kernel run with what the kernels read

    `make_layout` returns a GridLayout of the metadata's cells with their within-sample blocks of F (exact) or the tiles of -ln F
    (memory mode, made once per run and kept in the kernel)

    Args:
        inf_mat: An Influence or DenseInfluence
        metadata: A dataframe from generate_metadata
        threads: An integer number of threads
        kern: A Kernel from memory.choose_kernel, or None for the exact kernels
        backend: A string, "cpu", "gpu" or "auto": memory mode's tiles are made on the GPU when the grids go there (gpu_for)
    Returns:
        A GridLayout
    """
    layout = grid_cells(inf_mat, metadata)
    layout.inf_mat = inf_mat
    layout.verbose = kern is not None and kern.verbose
    sweep = gpu_for(backend, layout) and gpu_sweeps(inf_mat, layout, "lambda" if kern is not None and kern.type == "memory" else "blocks")
    if kern is not None and kern.type == "memory":
        from hypercom import memory_mode
        if kern.lam is None:
            if sweep:
                kern.lam = memory_mode.lambda_shell(inf_mat, layout)
            elif gpu_for(backend, layout) and gpu_builds(inf_mat, layout, "lambda"):
                kern.lam = memory_mode.lambda_blocks_gpu(inf_mat, layout)
            else:
                kern.lam = memory_mode.lambda_blocks(inf_mat, layout, threads)
        layout.lam = kern.lam
        layout.passes = kern.passes
        layout.use_sweep = kern.lam.shell
        return layout

    from hypercom import influence
    if sweep:
        layout.use_sweep = True
        return layout
    if isinstance(inf_mat, influence.Influence) and gpu_for(backend, layout) and gpu_builds(inf_mat, layout, "blocks"):
        from hypercom import kernel_gpu
        layout.gpu_blocks = kernel_gpu.blocks_gpu(inf_mat, layout)
        return layout
    blocks = np.empty(layout.total, dtype=np.float64)
    for s, m in enumerate(layout.sizes):
        rows = layout.node_idx[layout.starts[s]:layout.starts[s] + m]
        # column-major: entry (i, j) at j m + i, as R and the core read it
        np.copyto(blocks[layout.offsets[s]:layout.offsets[s] + m * m].reshape(m, m), inf_mat.block(rows, rows).T)
    layout.blocks = blocks

    return layout


def grid_inputs(inf_mat, layout, ligands, receptors):
    """Gather what the grid kernels read besides the blocks

    `grid_inputs` returns the values of the cells to the distinct ligands (A) and of the distinct receptors to the cells (B), in layout
    order and Fortran (R's column-major) order, with the column of A and row of B of each grid (-1 for the network grid)

    Args:
        inf_mat: An Influence or DenseInfluence
        layout: A GridLayout
        ligands: A list of strings of ligand names, None for the network score
        receptors: A list of strings of receptor subunit names, None for the network score
    Returns:
        A tuple of A, B, lig and rec
    """
    ligands = [None if x is None or (not isinstance(x, str) and pd.isna(x)) else str(x) for x in ligands]
    receptors = [None if x is None or (not isinstance(x, str) and pd.isna(x)) else str(x) for x in receptors]
    check_genes([g for g in ligands + receptors if g is not None], inf_mat.nodes)
    if any((l is None) != (r is None) for l, r in zip(ligands, receptors, strict=True)):
        raise ValueError("each pair needs both a ligand and a receptor, or neither for the network score")
    lig_genes = list(dict.fromkeys(l for l in ligands if l is not None))
    rec_genes = list(dict.fromkeys(r for r in receptors if r is not None))
    lig_pos = {g: k for k, g in enumerate(lig_genes)}
    rec_pos = {g: k for k, g in enumerate(rec_genes)}
    lig = np.array([-1 if l is None else lig_pos[l] for l in ligands], dtype=np.int64)
    rec = np.array([-1 if r is None else rec_pos[r] for r in receptors], dtype=np.int64)
    A = inf_mat.block(layout.node_idx, inf_mat.positions(lig_genes)) if lig_genes else np.zeros((layout.n, 0))
    B = inf_mat.block(inf_mat.positions(rec_genes), layout.node_idx) if rec_genes else np.zeros((0, layout.n))

    return np.asfortranarray(A), np.asfortranarray(B), lig, rec


def check_genes(genes, nodes):
    nodes = set(nodes)
    absent = [g for g in dict.fromkeys(genes) if g not in nodes]
    if len(absent) > 0:
        raise ValueError("not nodes of inf_mat (not expressed, not in lrdb, not connected to the rest of the hypergraph, or another "
                         "species or case): " + utils.name_list(absent))

    return None


def score_grids(inf_mat, layout, ligands, receptors, threads=1, backend="cpu", inputs=None):
    """Calculate sender and receiver scores of cell grids

    `score_grids` returns the sender and receiver scores of cells for ligand and receptor subunit pairs

    This function takes an influence matrix, a GridLayout and lists of ligands and receptor subunits. For each pair it ranks all
    entries of the within-sample cell x cell grids together and averages the percent ranks of each cell as sender and as receiver.
    A pair with ligand and receptor None gives the network score. In memory mode (a layout with tiles) the entries are ranked by
    their log-domain integer keys (memory_mode).

    Args:
        inf_mat: An Influence or DenseInfluence
        layout: A GridLayout from make_layout
        ligands: A list of strings of ligand names, None for the network score
        receptors: A list of strings of receptor subunit names, None for the network score
        threads: An integer number of threads
        backend: A string, "cpu" or "gpu"
    Returns:
        A tuple of two float64 cell x pair arrays, sender and receiver, rows in metadata cell order
    """
    A, B, lig, rec = inputs if inputs is not None else grid_inputs(inf_mat, layout, ligands, receptors)
    if layout.lam is not None:
        from hypercom import memory_mode
        sender, receiver = memory_mode.score_grids_lambda(layout, A, B, lig, rec, threads, backend)
    elif gpu_for(backend, layout):
        from hypercom import kernel_gpu
        return kernel_gpu.score_grids_gpu(layout, A, B, lig, rec, threads, order=layout.order)
    else:
        sender, receiver = score_grids_cpu(layout, A, B, lig, rec, threads)

    return sender[layout.order], receiver[layout.order]


def rank_mean(rank_sum, count, denom):
    """Divide exact rank sums once, as the R package does

    `rank_mean` returns each score as one correctly rounded division of its integer rank sum by count x (K - 1)

    This function takes the integer sums of (min rank - 1), the valid entries counted and K - 1, and returns sum / (count x (K - 1)):
    both operands are exact while count x K < 2^53, so the score is the same on every computer and equal to R's (csrc/core/grid_common.h).
    No valid entry gives NaN with x86's bits (sign set), as the core does: arm64's 0 / 0 clears the sign. The GPU backend divides its
    sums with it.

    Args:
        rank_sum: An int64 array of rank sums
        count: An int64 array of valid entries
        denom: A float64, the grid's valid entries minus 1
    Returns:
        A float64 array of scores
    """
    d = count.astype(np.float64) * denom
    with np.errstate(divide="ignore", invalid="ignore"):
        out = rank_sum.astype(np.float64) / d
    out[(rank_sum == 0) & (d == 0)] = X86_NAN
    return out


def core_inputs(A, B, lig, rec):
    """A and B in Fortran order (no copy when they are) and the int32 gene columns the core takes"""
    return (np.asfortranarray(A, dtype=np.float64), np.asfortranarray(B, dtype=np.float64), np.ascontiguousarray(lig, dtype=np.int32),
            np.ascontiguousarray(rec, dtype=np.int32))


def score_grids_cpu(layout, A, B, lig, rec, threads, passes=1):
    """Score many grids on the CPU

    `score_grids_cpu` returns the sender and receiver scores of a list of grids

    Args:
        layout: A GridLayout from make_layout
        A: A float64 cell x ligand array in layout order
        B: A float64 receptor x cell array in layout order
        lig: An integer array of the column of A of each grid, -1 for the network score
        rec: An integer array of the row of B of each grid, -1 for the network score
        threads: An integer number of threads
        passes: An integer number of passes for a big grid on several threads (the same scores at any)
    Returns:
        A tuple of two float64 cell x grid arrays (Fortran order), sender and receiver, in layout order
    """
    A, B, lig, rec = core_inputs(A, B, lig, rec)
    sender = np.zeros((layout.n, len(lig)), order="F")
    receiver = np.zeros((layout.n, len(lig)), order="F")
    _core.score_blocks(layout.blocks, A, B, layout.sample_ids, lig, rec, threads, passes, sender, receiver)

    return sender, receiver


def average_scores(sender, receiver, cols):
    """Average the cell scores of the subunits of a receptor complex: the columns added in order, divided by their number"""
    ss = sender[:, cols[0]].copy()
    rr = receiver[:, cols[0]].copy()
    if len(cols) > 1:
        for k in cols[1:]:
            ss += sender[:, k]
            rr += receiver[:, k]
        ss /= len(cols)
        rr /= len(cols)

    return ss, rr


def percent_rank(x):
    x = pd.Series(x)
    ranks = x.rank(method="min", na_option="keep")

    return ((ranks - 1) / (x.notna().sum() - 1)).to_numpy()


def score_hypercom(inf_mat, metadata, ligand=None, receptors=None, threads=None, memory_gb=None, verbose=False, backend="auto"):
    """Calculate the HyperCom score for each cell

    `score_hypercom` returns a dataframe containing the HyperCom score for each cell

    This function takes an influence matrix, the corresponding metadata (e.g. `res["inf_mat"]` and `res["metadata"]` of `HyperCom`),
    a ligand and its receptor genes, and scores every cell of the hypergraph as sender and receiver of the pair. For each pair of
    cells i and j of the same sample, a score says how strongly cell i reaches the ligand and the receptor reaches cell j, relative to
    how strongly i reaches j: `F[i, ligand] * F[receptor, j] / F[i, j]` in the influence matrix F. These scores (of every sample)
    are percent-ranked together; a cell's sender score is its mean rank as cell i, and its receiver score its mean rank as cell j.
    For a receptor complex the scores of its subunits are averaged. With neither ligand nor receptors, the network score ranks
    `F[i, j]` itself. Scores are the same at any number of threads. As in `prioritize_lr`, the cells are scored in memory mode when
    exact scoring does not fit in memory_gb.

    Args:
        inf_mat: An influence matrix from generate_inf_mat
        metadata: A dataframe from generate_metadata
        ligand: A string of the ligand name, None for the network score
        receptors: A list of strings of the receptor subunit names, None for the network score
        threads: A number of threads, None for one per physical core
        memory_gb: A number of gigabytes the run may use, None for 90% of the computer's memory
        verbose: A boolean of whether to print the memory the scoring needs
        backend: A string, "auto" (the GPU when CuPy finds one, for grids of at least 2^20 entries; the CPU below), "cpu" or "gpu"
    Returns:
        A dataframe with one row per cell, sorted by hypercom (highest first), with columns cell, sender, receiver, dif
        (receiver - sender), avg (their mean), max (the larger) and hypercom (the sign of dif times the percent rank of its size
        times avg). A cell without a score (no path of hyperedges to the pair's genes) gets NaN
    """
    from hypercom import influence
    influence.check_inf_mat(inf_mat)
    threads = utils.get_threads(threads)
    metadata_step.check_metadata(metadata)
    memory.check_memory(memory_gb)
    utils.check_flag(verbose, "verbose")
    backend = choose_backend(backend)
    if (ligand is None) != (receptors is None):
        raise ValueError("give both ligand and receptors for a pair score, or neither for the network score")
    if ligand is not None and not isinstance(ligand, str):
        raise ValueError("ligand must be one gene")
    if isinstance(receptors, str):
        receptors = [receptors]
    if receptors is not None and len(receptors) == 0:
        raise ValueError("receptors must name at least one gene")
    kern = memory.choose_kernel(inf_mat, metadata, memory_gb, verbose, backend)
    layout = make_layout(inf_mat, metadata, threads, kern, backend)
    if ligand is None:
        sender, receiver = score_grids(inf_mat, layout, [None], [None], threads, backend)
    else:
        sender, receiver = score_grids(inf_mat, layout, [ligand] * len(receptors), list(receptors), threads, backend)
    ss, rr = average_scores(sender, receiver, list(range(sender.shape[1])))

    is_cell = (metadata["sample"].astype(object) != "gene").to_numpy()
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


GPU_MIN_ENTRIES = 1 << 20
_told_cpu: list = []


def gpu_for(backend, layout):
    """Whether a layout's grids go to the GPU: always with backend "gpu"; with "auto" (a GPU found) when they have at least
    GPU_MIN_ENTRIES within-sample entries, below which the CPU core is faster (a GPU grid costs ~1.5 ms of launches and waits, a CPU
    grid ~2.3 ns per entry on 16 threads)"""
    return backend == "gpu" or (backend == "auto" and layout.total >= GPU_MIN_ENTRIES)


def gpu_builds(inf_mat, layout, what):
    """Whether the GPU makes the layout's blocks of F (what "blocks") or memory mode's tiles ("lambda") from the factors: when the
    card holds them with the factors and the kernels' least working memory (else they are made on the host, as for the CPU)"""
    from hypercom import kernel_gpu
    from hypercom import influence
    if not isinstance(inf_mat, influence.Influence):
        return False
    factors = (len(inf_mat.hp) - 1) * len(inf_mat.nodes) * 8 * 2 + len(inf_mat.hi) * 20
    if what == "blocks":
        need = layout.total * (8 + kernel_gpu.SEARCH_BYTES) + factors
    else:
        if int(layout.sizes.max(initial=0)) > 65535:
            return False
        need = layout.total * 8 + factors
    return kernel_gpu.card_fits(need, 256 << 20)


def gpu_sweeps(inf_mat, layout, what):
    """Whether the GPU scores the layout's grids by sweeps of chunks (kernel_sweep) instead of holding F's blocks or Λ's tiles whole:
    a factored influence matrix whose layout the whole-grid kernels cannot hold (a sample above 65535 cells, 2^32 entries or more, or
    too little GPU memory), or kernel_sweep._SWEEP (set by tests)"""
    from hypercom import influence
    from hypercom import kernel_gpu
    from hypercom import kernel_sweep
    if not isinstance(inf_mat, influence.Influence):
        return False
    if kernel_sweep.wanted():
        return True
    budget = kernel_gpu.gpu_budget()
    if budget < kernel_sweep.MIN_ROOM:
        return False
    if int(layout.sizes.max(initial=0)) > 65535 or layout.total >= 2 ** 32:
        return True
    if what == "lambda":
        need = layout.total * (3 + kernel_gpu.BUCKET_BYTES)
    else:
        need = layout.total * (8 + kernel_gpu.BUCKET_BYTES)
    return not kernel_gpu.card_fits(need, 256 << 20)


def choose_backend(backend):
    """The backend of a run: "cpu", "gpu", or "auto" when a GPU is found for backend "auto" (each layout's grids then go to the GPU or
    the CPU by their size, gpu_for)"""
    if backend not in ("auto", "cpu", "gpu"):
        raise ValueError("backend must be \"auto\", \"cpu\" or \"gpu\"")
    if backend == "cpu":
        return "cpu"
    from hypercom import kernel_gpu
    available, why = kernel_gpu.gpu_status()
    if backend == "gpu" and not available:
        raise RuntimeError(f"backend=\"gpu\" cannot run: {why}. Or use backend=\"cpu\" (same results)")
    if backend == "auto" and not available and kernel_gpu.cp is not None and not _told_cpu:
        _told_cpu.append(True)
        utils.warn(f"the GPU is not used: {why}. Running on the CPU (same results; backend=\"cpu\" hides this line)")

    if backend == "gpu":
        return "gpu"
    return "auto" if available else "cpu"
