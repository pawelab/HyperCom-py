"""Pipeline step 6: priority scores of ligand-receptor pairs and their p-values"""
import os
import time
import warnings

import numpy as np
import pandas as pd

from hypercom import score
from hypercom import utils

TERMS = ["frac", "pct_min", "max", "balance", "purity"]


def generate_background_lrs(lrs, metadata, count=1000, rng=None):
    """Generate a background set of random gene interactions

    `generate_background_lrs` returns a dataframe of random gene interactions

    This function draws, for the ligand and every receptor column of lrs, count gene nodes at random with replacement, so a
    background interaction always has as many genes as the largest complex of lrs.

    Args:
        lrs: A dataframe of ligand-receptor interactions from generate_lrs_table
        metadata: A dataframe from generate_metadata
        count: An integer number of interactions to generate
        rng: A numpy random Generator
    Returns:
        A dataframe of random gene interactions with the columns of lrs
    """
    rng = np.random.default_rng() if rng is None else rng
    nodes = metadata["cell"].to_numpy()[(metadata["sample"] == "gene").to_numpy()]
    background = pd.DataFrame({lrs.columns[0]: ["background"] * count})
    for col in lrs.columns[1:]:
        background[col] = rng.choice(nodes, count, replace=True)

    return background


def gini_impurity(counts):
    counts = np.asarray(counts, dtype=np.float64)
    counts = counts[counts > 0]
    total = counts.sum()
    if total == 0:
        return 0.0

    return float(np.sum((counts / total) * (1 - counts / total)))


def group_purity(groups, gini_max):
    if gini_max <= 0:
        return 1.0
    gini = gini_impurity(pd.Series(groups).value_counts().to_numpy()) if len(groups) > 0 else np.nan
    purity = gini_max - gini

    return np.nan if np.isnan(purity) else max(0.0, purity)


def gene_expression(adj, cells, genes):
    """Find the cells that express each gene

    `gene_expression` returns the fraction of cells expressing each gene and which cells do

    This function takes the adjacency, the cells and the genes and reads the cell x gene block of the adjacency (a cell and a gene
    share a hyperedge when the cell expresses the gene).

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


def pair_terms(genes, ss, rr, same, frac, expressed, groups, gini_max):
    present = np.zeros(len(groups), dtype=bool)
    for g in genes:
        present |= expressed[g]
    n_present = int(present.sum())
    pct_min = min(frac[g] for g in genes)
    purity = group_purity(groups[present], gini_max)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        max_score = np.mean(np.maximum(ss, rr)[present]) if n_present > 0 else np.nan
    if same:
        balance = 0.0
    else:
        d = (rr - ss)[present]
        d = d[~np.isnan(d)]
        up = int(np.sum(d > 0))
        balance = gini_impurity([len(d) - up, up]) / 0.5

    return [n_present / len(groups), pct_min, max_score, balance, purity]


def batch_size(threads, n_cells):
    return max(threads, min(max(256, 32 * threads), (1 << 26) // (16 * n_cells)))


def calculate_priority(lrs, adj, infMat, metadata, layout=None, threads=1, backend="cpu", verbose=False):
    """Score ligand receptor pairs based on signalling strength and specificity

    `calculate_priority` returns the terms of the priority score of each ligand-receptor pair

    This function takes the ligand-receptor pairs, the adjacency, the influence matrix and the metadata and returns the five terms
    of each pair's priority score. Pairs are scored in batches of whole ligands: each distinct ligand and receptor subunit grid is
    scored once per batch, and only one batch of cell scores is in memory at a time.

    Args:
        lrs: A dataframe of ligand-receptor interactions from generate_lrs_table
        adj: An Adjacency
        infMat: An influence matrix from generate_infMat
        metadata: A dataframe from generate_metadata
        layout: A GridLayout from score.make_layout, or None to make one
        threads: An integer number of threads
        backend: A string, "cpu" or "gpu"
        verbose: A boolean of whether to print the pairs scored about every 5 s
    Returns:
        A float64 array with one row per pair and columns frac, pct_min, max, balance and purity
    """
    layout = score.make_layout(infMat, metadata) if layout is None else layout
    is_cell = (metadata["sample"] != "gene").to_numpy()
    cells = metadata["cell"].astype(str).to_numpy()[is_cell]
    groups = metadata["group"].astype(str).to_numpy()[is_cell]
    gini_max = 1 - 1 / len(np.unique(groups))

    ligands = lrs["ligand"].astype(str).to_numpy()
    receptors = lrs.iloc[:, 2:].to_numpy(dtype=object)
    subunits = [[str(r) for r in row if pd.notna(r)] for row in receptors]
    genes = list(dict.fromkeys(list(ligands) + [r for row in subunits for r in row]))
    infMat.positions(genes)
    frac, expressed = gene_expression(adj, cells, genes)

    terms = np.full((len(lrs), len(TERMS)), np.nan)
    size = batch_size(threads, len(cells))
    batches = []
    current = []
    filled = 0
    for lig in dict.fromkeys(ligands):
        rows = np.flatnonzero(ligands == lig)
        n_grids = len({r for i in rows for r in subunits[i]})
        if filled > 0 and filled + n_grids > size:
            batches.append(current)
            current = []
            filled = 0
        current.extend(rows)
        filled += n_grids
    if current:
        batches.append(current)

    done = 0
    t0 = time.time()
    shown = t0
    for rows in batches:
        grids = list(dict.fromkeys((ligands[i], r) for i in rows for r in subunits[i]))
        col = {g: k for k, g in enumerate(grids)}
        sender, receiver = score.score_grids(infMat, layout, [g[0] for g in grids], [g[1] for g in grids], threads, backend)
        for i in rows:
            cols = [col[(ligands[i], r)] for r in subunits[i]]
            ss, rr = score.average_scores(sender, receiver, cols)
            same = all(ligands[i] == r for r in subunits[i])
            terms[i] = pair_terms([ligands[i]] + subunits[i], ss, rr, same, frac, expressed, groups, gini_max)
        done += len(rows)
        if verbose and (time.time() - shown >= 5 or done == len(lrs)):
            left = (time.time() - t0) / done * (len(lrs) - done)
            print(f"  {done} of {len(lrs)} pairs scored" + (f", about {left:.0f} s left" if done < len(lrs) else ""))
            shown = time.time()

    return terms


def score_priority(terms, weight=1):
    """Combine priority terms into priority scores

    `score_priority` returns the priority score of each ligand-receptor pair for one weight

    This function takes the priority terms of calculate_priority and returns their weighted geometric mean, the first term (frac)
    weighted by weight and the others by 1. A term of weight 0 is left out, as R's weighted.mean does.

    Args:
        terms: A float64 array of priority terms from calculate_priority, one row per pair
        weight: A weight of at least 0 for frac
    Returns:
        A float64 array of priority scores
    """
    w = np.array([weight, 1, 1, 1, 1], dtype=np.float64)
    use = w != 0
    with np.errstate(divide="ignore", invalid="ignore"):
        priority = np.exp((np.log(terms[:, use]) * w[use]).sum(axis=1) / w.sum())

    return priority


def permutation_test(x, background):
    background = background[~np.isnan(background)]
    if len(background) == 0 or np.isnan(x):
        return np.nan

    return float(np.sum(np.abs(background) >= abs(x)) / len(background))


def p_adjust_bh(p):
    p = np.asarray(p, dtype=np.float64)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    n = len(q)
    if n == 0:
        return out
    o = np.argsort(-q, kind="stable")
    i = np.arange(n, 0, -1)
    adj = np.minimum(1, np.minimum.accumulate(n / i * q[o]))
    res = np.empty(n)
    res[o] = adj
    out[ok] = res

    return out


def check_weights(weights):
    weights = list(weights)
    if len(weights) == 0 or not all(isinstance(w, (int, float, np.integer, np.floating)) and np.isfinite(w) and w >= 0 for w in weights):
        raise ValueError("weights must be numbers of at least 0, e.g. [1, 0.5]")
    names = [weight_name(w) for w in weights]
    if len(set(names)) != len(names):
        raise ValueError("weights must differ: each names a result and an output file")

    return weights


def weight_name(weight):
    return f"{weight:g}"


def prioritize_lr(lrs, adj, infMat, metadata, weights=(1,), significance=False, outdir="6.priority", threads=None, seed=None,
                  background=None, backend="auto", verbose=True):
    """Order ligand-receptor pairs by signaling strength and specificity

    `prioritize_lr` returns the ligand-receptor pairs ordered by priority, one table per weight

    This function takes the ligand-receptor pairs, the adjacency, the influence matrix and the metadata and ranks the pairs by a
    priority score: the weighted geometric mean of five terms of the cells that express a pair's genes (their fraction of all cells,
    the smallest fraction of cells expressing one of its genes, the mean of each cell's larger score as sender or receiver, how
    evenly they split into senders and receivers, and how much they concentrate in some groups). Cells are scored once for all
    weights. With significance, the p-value of a pair is the fraction of 1000 background pairs of random genes whose priority is
    at least as high (steps of 0.001, 0 when none is as high); p_adj is its Benjamini-Hochberg adjustment. Background pairs
    without a priority (NaN) are left out, with a warning.

    Args:
        lrs: A dataframe of ligand-receptor interactions from generate_lrs_table
        adj: An Adjacency from generate_adjacency_matrix
        infMat: An influence matrix from generate_infMat
        metadata: A dataframe from generate_metadata
        weights: A list of weights of at least 0, one result each, for the fraction of cells expressing a pair's genes: 1 weighs
            it like the other four terms, less than 1 favors pairs of fewer cells, 0 leaves it out
        significance: A boolean of whether to add p-values
        outdir: A string naming the output directory, or None to write no files
        threads: An integer number of threads, None for all cores
        seed: An integer seed for the background pairs, or None
        background: A dataframe of background pairs with the columns of lrs to use instead of drawing them, or None
        backend: A string, "auto" (GPU when CuPy finds one), "cpu" or "gpu"
        verbose: A boolean of whether to print progress
    Returns:
        A dict of dataframes keyed by weight name ("1", "0.5"), each the pairs ordered by their priority column, with columns p
        and p_adj when significance is True
    """
    weights = check_weights(weights)
    threads = utils.get_threads(threads)
    backend = score.choose_backend(backend)
    if significance and background is None:
        background = generate_background_lrs(lrs, metadata, rng=np.random.default_rng(seed))
    if verbose:
        print(f"Scoring {len(lrs)} ligand-receptor pairs" + (f" and {len(background)} background pairs" if significance else "")
              + f" on {threads} thread{'s' if threads > 1 else ''} ({backend})")

    layout = score.make_layout(infMat, metadata)
    terms = calculate_priority(lrs, adj, infMat, metadata, layout, threads, backend, verbose)
    if significance:
        if verbose:
            print(f"Scoring {len(background)} background pairs")
        bg_terms = calculate_priority(background, adj, infMat, metadata, layout, threads, backend, verbose)
        no_priority = int(np.isnan(score_priority(bg_terms, weights[0])).sum())
        if no_priority > 0:
            warnings.warn(f"{no_priority} of {len(background)} background pairs have no priority (NaN) and are left out of the "
                          f"p-values, which use the other {len(background) - no_priority}")

    if outdir is not None:
        os.makedirs(outdir, exist_ok=True)
    lrs_list = {}
    for weight in weights:
        current = lrs.copy()
        current["priority"] = score_priority(terms, weight)
        current = current.sort_values("priority", ascending=False, kind="stable", na_position="last").reset_index(drop=True)
        if significance:
            bg_priority = score_priority(bg_terms, weight)
            current["p"] = [permutation_test(x, bg_priority) for x in current["priority"]]
            current["p_adj"] = p_adjust_bh(current["p"])

        outfile = None
        if outdir is not None:
            outfile = os.path.join(outdir, f"priority.{weight_name(weight)}.csv")
            current.to_csv(outfile, index=False)
        if verbose:
            print(f"Weight {weight_name(weight)}: top pair {current.iloc[0, 0]}" + (f", written to {outfile}" if outfile else ""))
        lrs_list[weight_name(weight)] = current

    return lrs_list
