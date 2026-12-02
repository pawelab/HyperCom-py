"""Priority terms of ligand-receptor pairs: pairs are scored (or screened, for bounds) in batches of whole ligands, each grid of a
ligand and a receptor subunit once, with a cache of the pairs done so far; then each pair's terms from its cells and cell scores

As the R package's R/terms.R. R's mean() adds in long double and corrects once by the mean of the residuals, which rounds the exact
mean correctly in practice; `r_mean` does the same with a compensated (double-double) sum, so terms match R's to the bit.
"""
import decimal
import math
import time

import numpy as np
import pandas as pd

from hypercom import _core
from hypercom import memory
from hypercom import score

TERMS = ["frac", "pct_min", "max", "balance", "purity"]
CACHE_BUDGET = memory.CORE["cache_budget"]
GRID_ENTRY_BYTES = memory.CORE["grid_entry_bytes"]


def r_mean(x):
    """The mean of a float64 array as R's mean() gives it: the exact sum (compensated) divided once; NaN if any is NaN, empty NaN
    (hypercom._core: double-double arithmetic, compiled without fused multiply-adds)"""
    return _core.r_mean(np.ascontiguousarray(x, dtype=np.float64))


def gini_impurity(counts):
    """Gini impurity of labels from their counts: the probability that a label drawn at random is mislabelled

    The products are summed correctly rounded (math.fsum), as R's long double sum gives them: with 3 or more labels a double sum
    can be 1 ulp off, and cells spread evenly over the groups then get a purity of ~1e-16 instead of 0."""
    counts = np.asarray(counts, dtype=np.float64)
    counts = counts[counts > 0]
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts / total

    return math.fsum((p * (1 - p)).tolist())


def group_purity(groups, gini_max):
    """How far the groups of a pair's cells are from evenly mixed, at least 0; one group gives 1, no cells NaN"""
    if gini_max <= 0:
        return 1.0
    if len(groups) == 0:
        return np.nan

    return max(0.0, gini_max - gini_impurity(pd.Series(groups).value_counts(sort=False).to_numpy()))


def gene_expression(adj, cells, genes):
    """Find the cells that express each gene

    `gene_expression` returns the fraction of cells expressing each gene and which cells do, from the cell x gene block of the
    adjacency (a cell and a gene share a hyperedge when the cell expresses the gene)

    Args:
        adj: An Adjacency
        cells: An array of strings of cell names
        genes: A list of strings of gene names
    Returns:
        A tuple of a dict of each gene's fraction of cells and a dict of each gene's boolean array over the cells
    """
    C = (adj.H[adj.positions(cells)] @ adj.H[adj.positions(genes)].T).toarray()
    frac = {g: C[:, k].sum() / len(cells) for k, g in enumerate(genes)}
    expressed = {g: C[:, k] > 0 for k, g in enumerate(genes)}

    return frac, expressed


def pair_cells(genes, frac, expressed, groups, gini_max):
    """Find the cells of a pair: those expressing any of its genes, their fraction of all cells, pct_min and purity"""
    present = np.zeros(len(groups), dtype=bool)
    for g in genes:
        present |= expressed[g]

    return {"present": present, "frac": present.sum() / len(groups), "pct_min": min(frac[g] for g in genes),
            "purity": group_purity(groups[present], gini_max)}


def balance_of(n_receivers, n):
    """Balance (Gini impurity of senders and receivers over 0.5) of n cells of which n_receivers are receivers"""
    return gini_impurity([n - n_receivers, n_receivers]) / 0.5


def exact_terms(sender, receiver, cols, same, pc):
    """The five priority terms of a pair from its cells' scores: frac, pct_min, max, balance and purity"""
    ss, rr = score.average_scores(sender, receiver, cols)
    present = pc["present"]
    max_score = r_mean(np.maximum(ss, rr)[present])
    if same:
        balance = 0.0
    else:
        d = (rr - ss)[present]
        d = d[~np.isnan(d)]
        balance = balance_of(int(np.sum(d > 0)), len(d))

    return [pc["frac"], pc["pct_min"], max_score, balance, pc["purity"]]


def term_bounds(sb, cols, same, pc, eps):
    """Bound the priority terms of a pair from its cells' score bounds

    `term_bounds` returns lower and upper bounds of the five priority terms: frac, pct_min and purity are exact; the score bounds,
    averaged over a complex's subunits as the scores are, are widened by eps; the mean of each cell's larger score lies between the
    means of the larger lower and of the larger upper bounds, widened by the pair's cells times 2^-52, and the balance between the
    smallest and largest impurity of the possible numbers of receivers. A cell without a score bound gives NaN for max and balance.

    Args:
        sb: A dict of four cell x grid arrays from screen.screen_grids
        cols: A list of the columns of the pair's subunit grids
        same: A boolean of whether the ligand is the pair's only receptor subunit
        pc: A dict from pair_cells
        eps: A float, the widening of each score bound
    Returns:
        A tuple of two lists of five terms, lo and hi
    """
    unit = 2.0 ** -52
    present = pc["present"]
    slo, rlo = score.average_scores(sb["sender_lo"], sb["receiver_lo"], cols)
    shi, rhi = score.average_scores(sb["sender_hi"], sb["receiver_hi"], cols)
    sl = np.maximum(0, slo[present] - eps)
    rl = np.maximum(0, rlo[present] - eps)
    sh = shi[present] + eps
    rh = rhi[present] + eps
    n = len(sl)
    if np.isnan(sl).any() or np.isnan(rl).any() or np.isnan(sh).any() or np.isnan(rh).any():
        max_score = balance = (np.nan, np.nan)
    else:
        max_score = (max(0.0, r_mean(np.maximum(sl, rl)) - n * unit), r_mean(np.maximum(sh, rh)) + n * unit)
        if same:
            balance = (0.0, 0.0)
        else:
            balance = bound_balance(n, int(np.sum(rl > sh)), int(np.sum(rh > sl)))
    lo = [pc["frac"], pc["pct_min"], max_score[0], balance[0], pc["purity"]]
    hi = [pc["frac"], pc["pct_min"], max_score[1], balance[1], pc["purity"]]

    return lo, hi


def bound_balance(n, t0, t1):
    """The smallest and largest balance of n cells of which between t0 and t1 are receivers (concave: ends, or the middle)"""
    ends = [balance_of(t0, n), balance_of(t1, n)]
    middle = {min(t1, max(t0, m)) for m in (n // 2, -(-n // 2))}

    return min(ends), max(ends + [balance_of(m, n) for m in middle])


def pair_keys(ligands, subunits):
    """Name pairs by their genes: the ligand and its receptor subunits, in order, tab-separated"""
    return ["\t".join([lig] + list(sub)) for lig, sub in zip(ligands, subunits, strict=True)]


def lrs_subunits(lrs):
    """The ligands and each pair's receptor subunits (without missing ones) of a table of ligand-receptor pairs"""
    ligands = lrs["ligand"].astype(str).tolist()
    receptors = lrs.iloc[:, 2:].to_numpy(dtype=object)
    subunits = [[str(r) for r in row if not pd.isna(r)] for row in receptors]

    return ligands, subunits


def lrs_keys(lrs):
    ligands, subunits = lrs_subunits(lrs)

    return pair_keys(ligands, subunits)


def pair_grids(ligands, receptors):
    """The distinct (ligand, receptor subunit) grids of pairs, in order of first appearance by receptor column"""
    grids = []
    for col in range(receptors.shape[1]):
        for lig, rec in zip(ligands, receptors[:, col], strict=True):
            if not pd.isna(rec):
                grids.append((lig, str(rec)))

    return list(dict.fromkeys(grids))


def batch_pairs(ligands, receptors, size):
    """Group pairs into batches of whole ligands with about size distinct grids each; rows in their original order"""
    grids = pair_grids(ligands, receptors)
    ligand_order = list(dict.fromkeys(ligands))
    per_ligand = pd.Series([g[0] for g in grids]).value_counts().reindex(ligand_order, fill_value=0).to_numpy()
    batch = {}
    b = 0
    filled = 0
    for k, lig in enumerate(ligand_order):
        if filled > 0 and filled + per_ligand[k] > size:
            b += 1
            filled = 0
        batch[lig] = b
        filled += per_ligand[k]
    rows = {}
    for i, lig in enumerate(ligands):
        rows.setdefault(batch[lig], []).append(i)

    return [rows[k] for k in sorted(rows)]


def batch_size(threads, cells, sample_sizes, n_grids, nbytes=16):
    """Grids per kernel call: at least one per thread, at most about 64 MB of cell scores, and about 20 batches or more for big grids"""
    size = max(threads, min(max(256, 32 * threads), (1 << 26) // (nbytes * cells)))
    if GRID_ENTRY_BYTES * memory.cell_pairs(sample_sizes) > CACHE_BUDGET:
        size = max(threads, min(size, -(-n_grids // 20)))

    return int(size)


def format_duration(seconds):
    if seconds < 90:
        return f"{max(1, round(seconds))} s"
    if seconds < 5400:
        return f"{round(seconds / 60)} min"

    return f"{round(seconds / 3600, 1)} h"


class Progress:
    """Pairs done, reported about every 5 s and at the end with the time left from the grids done so far"""

    def __init__(self, total, done, grids, what, verbose):
        self.total = total
        self.done = done
        self.grids = grids
        self.grids_done = 0
        self.what = what
        self.verbose = verbose
        self.t0 = time.time()
        self.shown = self.t0

    def add(self, pairs, grids):
        self.done += pairs
        self.grids_done += grids
        last = self.done == self.total
        if self.verbose and (time.time() - self.shown >= 5 or last):
            left = (time.time() - self.t0) / max(self.grids_done, 1) * (self.grids - self.grids_done)
            print(f"  {self.done} of {self.total} {self.what}" + ("" if last else f", about {format_duration(left)} left"))
            self.shown = time.time()


class RunInputs:
    """What every pair_terms call of a run shares: the cells, groups, expression of the genes, and the grid layout (made once)"""

    def __init__(self, adj, inf_mat, metadata, threads, kern, backend):
        is_cell = (metadata["sample"].astype(object) != "gene").to_numpy()
        self.adj = adj
        self.inf_mat = inf_mat
        self.metadata = metadata
        self.threads = threads
        self.kern = kern
        self.backend = backend
        self.cells = metadata["cell"].astype(str).to_numpy()[is_cell]
        self.groups = metadata["group"].astype(str).to_numpy()[is_cell]
        self.sizes = metadata["sample"].astype(object)[is_cell].value_counts().to_numpy()
        self.gini_max = 1 - 1 / len(np.unique(self.groups))
        self.eps = 1e-12 + float(self.sizes.max()) * 2.0 ** -52
        self.frac = {}
        self.expressed = {}
        self.layout = None

    def expression(self, genes):
        new = [g for g in genes if g not in self.frac]
        if new:
            frac, expressed = gene_expression(self.adj, self.cells, new)
            self.frac.update(frac)
            self.expressed.update(expressed)

    def grid_layout(self):
        if self.layout is None:
            self.layout = score.make_layout(self.inf_mat, self.metadata, self.threads, self.kern, self.backend)
        return self.layout


def pair_terms(lrs, run, cached=None, bounds=False, label="real", verbose=False):
    """Score or screen ligand-receptor pairs in batches

    `pair_terms` returns the priority terms of each ligand-receptor pair, or lower and upper bounds of them

    This function takes the ligand-receptor pairs and the run's inputs and returns the five terms of each pair's priority score:
    exact from the cell scores of its grids (score.score_grids, exact_terms), or, with bounds, bounds of them from one screening pass
    (screen.screen_grids, term_bounds). Pairs are done in batches of whole ligands: each ligand and receptor subunit grid once,
    whatever the number of pairs using it. With a cache, pairs whose genes are in it take its terms or bounds and are not done again,
    and those of all pairs done so far are written to it after each batch.

    Args:
        lrs: A dataframe of ligand-receptor pairs in the format of lrdb
        run: A RunInputs
        cached: A cache.Cache, or None
        bounds: A boolean of whether to screen the pairs for bounds of their terms instead of scoring them
        label: A string naming the pairs in progress messages when screening ("background" or "real")
        verbose: A boolean of whether to print the pairs done about every 5 s
    Returns:
        A dict with "terms" (a pair x 5 array), or with bounds "lo" and "hi"
    """
    ligands, subunits = lrs_subunits(lrs)
    receptors = lrs.iloc[:, 2:].to_numpy(dtype=object)
    genes = list(dict.fromkeys(ligands + [r for sub in subunits for r in sub]))
    score.check_genes(genes, run.inf_mat.nodes)
    run.expression(genes)

    what = "bounds" if bounds else "terms"
    parts = ["lo", "hi"] if bounds else ["terms"]
    pairs_done = f"{label} pairs screened" if bounds else "pairs scored"
    keys = pair_keys(ligands, subunits)
    out = {p: np.full((len(lrs), len(TERMS)), np.nan) for p in parts}
    done = np.zeros(len(lrs), dtype=bool)
    other = None
    store = cached.stored(what) if cached is not None else None
    if store is not None:
        hit = pd.Index(store[parts[0]].index).get_indexer(keys)
        done = hit >= 0
        for p in parts:
            out[p][done] = store[p].to_numpy()[hit[done]]
        other = {p: m.loc[~m.index.isin(keys)] for p, m in store.items()}
        if verbose and done.any():
            print(f"  Continuing from the cache in {cached.folder}: {int(done.sum())} of {len(lrs)} "
                  + pairs_done.replace("pairs ", "pairs already ", 1))
    todo = np.flatnonzero(~done)

    lig_todo = [ligands[i] for i in todo]
    n_grids = len(pair_grids(lig_todo, receptors[todo]))
    size = batch_size(run.threads, len(run.cells), run.sizes, n_grids, 32 if bounds else 16)
    if n_grids > 0 and run.grid_layout().use_sweep:
        from hypercom import kernel_sweep
        size = max(size, kernel_sweep.BATCH)
    progress = Progress(len(lrs), int(done.sum()), n_grids, pairs_done, verbose)
    try:
        run_batches(run, lrs, ligands, receptors, subunits, todo, size, bounds, out, keys, done, other, what, cached, progress)
    finally:
        if bounds:
            from hypercom import screen_cpu
            screen_cpu.release()

    return out


def run_batches(run, lrs, ligands, receptors, subunits, todo, size, bounds, out, keys, done, other, what, cached, progress):
    """The batches of pair_terms: each batch's grids scored (or screened, ids kept from batch to batch), then its pairs' terms

    On the GPU the work overlaps: while the GPU scores or screens a batch, a worker thread makes the batch before's terms and the next
    batch's influence columns (A, B: the core, without the GIL; CuPy too releases the GIL while it waits for the GPU). Each batch's
    terms come from its own grids only, so the results are the same either way."""
    from concurrent.futures import ThreadPoolExecutor

    def finish(rows, col, sb, sender, receiver):
        for i in rows:
            cols = [col[(ligands[i], r)] for r in subunits[i]]
            pc = pair_cells([ligands[i]] + subunits[i], run.frac, run.expressed, run.groups, run.gini_max)
            same = all(ligands[i] == r for r in subunits[i])
            if bounds:
                out["lo"][i], out["hi"][i] = term_bounds(sb, cols, same, pc, run.eps)
            else:
                out["terms"][i] = exact_terms(sender, receiver, cols, same, pc)
        done[rows] = True
        if cached is not None and cached.on:
            cached.write_rows(what, out, keys, done, other)

    layout = run.grid_layout()
    overlap = score.gpu_for(run.backend, layout)
    batches = list(batch_pairs([ligands[i] for i in todo], receptors[todo], size))

    def grids_of(batch):
        rows = todo[batch]
        return rows, pair_grids([ligands[i] for i in rows], receptors[rows])

    def inputs_of(batch):
        grids = grids_of(batch)[1]
        return score.grid_inputs(run.inf_mat, layout, [g[0] for g in grids], [g[1] for g in grids])

    pending = None
    with ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(inputs_of, batches[0]) if overlap and batches else None
        for bi, batch in enumerate(batches):
            rows, grids = grids_of(batch)
            col = {g: k for k, g in enumerate(grids)}
            inputs = None
            if nxt is not None:
                inputs = nxt.result()
                nxt = pool.submit(inputs_of, batches[bi + 1]) if bi + 1 < len(batches) else None
            sb = sender = receiver = None
            if bounds:
                from hypercom import screen
                sb = screen.screen_grids(run.inf_mat, layout, [g[0] for g in grids], [g[1] for g in grids], run.threads, run.backend,
                                         keep_ids=True, inputs=inputs)
            else:
                sender, receiver = score.score_grids(run.inf_mat, layout, [g[0] for g in grids], [g[1] for g in grids], run.threads,
                                                     run.backend, inputs=inputs)
            if pending is not None:
                pending.result()
                pending = None
            if overlap:
                pending = pool.submit(finish, rows, col, sb, sender, receiver)
            else:
                finish(rows, col, sb, sender, receiver)
            progress.add(len(rows), len(grids))
        if pending is not None:
            pending.result()

def calculate_priority(lrs, run, cached=None, verbose=False):
    """The priority terms of each ligand-receptor pair from the exact cell scores of its grids (a pair x 5 array)"""
    return pair_terms(lrs, run, cached, verbose=verbose)["terms"]


def score_priority(terms, weight=1):
    """Combine priority terms into priority scores

    `score_priority` returns the priority score of each ligand-receptor pair for one weight: the weighted geometric mean of its
    terms, frac weighted by weight and the others by 1 (a term of weight 0 is left out, as R's weighted.mean does). Each row's sum
    is correctly rounded (math.fsum), as R's long double sum of five terms gives it.

    Args:
        terms: A float64 pair x 5 array of priority terms
        weight: A weight of at least 0 for frac
    Returns:
        A float64 array of priority scores
    """
    w = [float(weight), 1.0, 1.0, 1.0, 1.0]
    total = math.fsum(w)
    out = np.empty(len(terms))
    for i, row in enumerate(np.asarray(terms, dtype=np.float64)):
        logs = [r_log(t) * wk for t, wk in zip(row, w, strict=True) if wk != 0]
        s = math.fsum(logs) if not any(math.isnan(v) for v in logs) else math.nan
        out[i] = cr_exp(s / total) if not math.isnan(s) else math.nan

    return out


def r_log(x):
    if math.isnan(x) or x < 0:
        return math.nan
    if x == 0:
        return -math.inf

    return math.log(x)


def cr_exp(x):
    """exp correctly rounded (40 digits, then the nearest double), as R's exp gives it where the C runtime's can be 1 ulp off"""
    if not math.isfinite(x):
        return math.exp(x)
    with decimal.localcontext() as ctx:
        ctx.prec = 40
        return float(decimal.Decimal(x).exp())
