"""Pipeline step 6: priority scores of ligand-receptor pairs and their p-values"""
from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
import pandas as pd

from hypercom import influence
from hypercom import memory
from hypercom import metadata as metadata_step
from hypercom import preprocess
from hypercom import score
from hypercom import terms as terms_step
from hypercom import utils

BACKGROUND_PAIRS = 1000


def generate_background_lrs(lrs, metadata, count=BACKGROUND_PAIRS, rng=None):
    """Generate a background set of random gene interactions

    `generate_background_lrs` returns a dataframe of random gene interactions

    This function draws, for the ligand and every receptor column of lrs, count gene nodes at random with replacement, so a
    background interaction always has as many genes as the largest complex of lrs.

    Args:
        lrs: A dataframe of ligand-receptor interactions from generate_lrs_table
        metadata: A dataframe from generate_metadata
        count: An integer number of interactions to generate
        rng: A numpy random Generator, or None for a fresh one
    Returns:
        A dataframe of random gene interactions with the columns of lrs
    """
    rng = np.random.default_rng() if rng is None else rng
    nodes = metadata["cell"].to_numpy()[(metadata["sample"].astype(object) == "gene").to_numpy()]
    background = pd.DataFrame({lrs.columns[0]: ["background"] * count})
    for col in lrs.columns[1:]:
        background[col] = rng.choice(nodes, count, replace=True)

    return background


def permutation_test(x, background):
    """The fraction of background priorities (NaN left out) at least as large as x; NaN when none or x is NaN"""
    background = background[~np.isnan(background)]
    if len(background) == 0 or np.isnan(x):
        return np.nan

    return float(np.sum(np.abs(background) >= abs(x)) / len(background))


def p_adjust_bh(p):
    """Benjamini-Hochberg adjusted p-values, as R's p.adjust(method="BH") (NaN kept, not counted)"""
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
    """Return the weights as a list of numbers of at least 0 that print differently (each names a result and a file)"""
    if isinstance(weights, (int, float, np.integer, np.floating)) and not isinstance(weights, bool):
        weights = [weights]
    try:
        weights = list(weights)
    except TypeError:
        raise ValueError("weights must be numbers of at least 0, e.g. [1, 0.5]") from None
    if len(weights) == 0:
        raise ValueError("weights is empty: give at least one weight of at least 0, e.g. weights=1 or [1, 0.5]")
    if not all(isinstance(w, (int, float, np.integer, np.floating)) and not isinstance(w, bool)
                                    and np.isfinite(w) and w >= 0 for w in weights):
        raise ValueError("weights must be numbers of at least 0, e.g. [1, 0.5]")
    names = [weight_name(w) for w in weights]
    if len(set(names)) != len(names):
        raise ValueError("weights must differ: each names a result and an output file")

    return weights


def check_seed(seed):
    """Return the seed as an integer (numpy's random generator takes whole numbers of at least 0), or None"""
    if seed is None:
        return None
    if not utils.is_whole(seed) or seed < 0:
        raise ValueError(f"seed must be one whole number of at least 0 (e.g. seed=1), or None; got {seed!r}")

    return int(seed)


def weight_name(weight):
    """The name of a weight in results and file names, as R writes it (15 significant digits: 0.5 "0.5", 1e5 "1e+05")"""
    return utils.r_number(weight)


def priority_filename(weight):
    return f"priority.{weight_name(weight)}.csv"


def prioritize_lr(lrs: pd.DataFrame, adj, inf_mat, metadata: pd.DataFrame, *, weights: float | Sequence[float] = 1,
                  significance: bool = False, seed: int | None = None, exact_priority: bool = False, threads: int | None = None,
                  memory_gb: float | None = None, resume: bool = True, verbose: bool = True, outdir: str | None = None,
                  background: pd.DataFrame | None = None, backend: str = "auto") -> dict[float, pd.DataFrame]:
    """Rank ligand-receptor pairs by signaling strength and specificity

    `prioritize_lr` returns the ligand-receptor pairs ranked by a priority score, one table per weight

    The priority of a pair is the weighted geometric mean of five terms of the cells that express any of its genes: frac (their
    fraction of all cells, weighted by weight; the others have weight 1), pct_min (the smallest fraction of cells expressing one of
    the genes), max (the mean of each cell's larger score as sender or receiver), balance (how evenly the cells split into senders
    and receivers) and purity (how concentrated they are in some groups; 1 without groups). Cells are scored once for all weights.

    With significance, 1000 background pairs of random genes of the hypergraph are scored like the real pairs: the p-value of a
    pair is the fraction of background pairs whose priority is at least as high (steps of 0.001, 0 when none), p_adj its
    Benjamini-Hochberg adjustment; background pairs without a priority (NaN) are left out, with a warning. Pairs are first screened:
    a quick pass bounds each priority, and only pairs whose rank or p-value the bounds cannot settle are scored fully. The other
    real pairs' priorities are the middle of their bounds, typically within ~1e-9 of exact, while p, p_adj and order are exact;
    exact_priority=True scores every pair exactly. Results equal the R package's (HyperCom 0.3.2) given the same background.

    Memory grows with the pairs of cells in the same sample (the sum over samples of the squared number of cells): exact scoring
    needs about 20 bytes per pair plus about 1.1 GB. When that is more than memory_gb, pairs are scored in memory mode (about 6
    bytes per pair, priorities within ~1e-11 of exact; needs the default influence method "woodbury"); when neither fits, the run
    stops at the start with the estimate.

    With outdir and resume, the pairs scored so far are kept in `<outdir>/cache`: a stopped run continues where it stopped when
    the same call is run again (the cache is removed once the priority files are written).

    Args:
        lrs: A dataframe of ligand-receptor interactions from generate_lrs_table
        adj: An Adjacency from generate_adjacency_matrix
        inf_mat: An influence matrix from generate_inf_mat
        metadata: A dataframe from generate_metadata (with its gene rows for significance)
        weights: A weight of at least 0 for frac, or several (one result each): 1 weighs it like the other terms, less favors pairs
            of fewer cells, 0 leaves it out
        significance: Whether to add p-values (columns p and p_adj)
        seed: An integer seed for the background pairs, or None
        exact_priority: Whether to score every real pair exactly with significance
        threads: A number of threads, None for one per physical core; results do not depend on it
        memory_gb: Gigabytes the run may use, None for 90% of the computer's memory, inf for no limit
        resume: Whether to keep the pairs scored so far in `<outdir>/cache` (ignored without outdir)
        verbose: Whether to print progress
        outdir: A directory for the files priority.<weight>.csv (and the cache), or None to write no files
        background: A dataframe of background pairs with the columns of lrs to use instead of drawing them (e.g. R's), or None
        backend: "auto" (the GPU when CuPy finds one, for grids of at least 2^20 entries; the CPU below), "cpu" or "gpu"
    Returns:
        A dict of dataframes keyed by weight, each the pairs of lrs ordered by decreasing priority: the columns of lrs, priority,
        and with significance p and p_adj
    """
    weights = check_weights(weights)
    seed = check_seed(seed)
    for flag, name in [(significance, "significance"), (exact_priority, "exact_priority"), (resume, "resume"), (verbose, "verbose")]:
        utils.check_flag(flag, name)
    memory.check_memory(memory_gb)
    utils.check_outdir(outdir)
    influence.check_inf_mat(inf_mat, adj)
    metadata_step.check_metadata(metadata, significance)
    lrs = preprocess.clean_lrdb(lrs, "lrs", empty_ok=True)
    in_graph = preprocess.lrs_in_graph(lrs, inf_mat.nodes)
    if len(lrs) > 0 and not in_graph.any():
        raise ValueError("no interaction of lrs has all its genes in inf_mat: make lrs, adj and inf_mat from the same counts")
    if not in_graph.all():
        utils.warn(f"{int((~in_graph).sum())} interactions of lrs have genes that are not nodes of inf_mat (not connected to the rest of "
                   "the hypergraph) and are left out")
        lrs = lrs.loc[in_graph].reset_index(drop=True)
    backend = score.choose_backend(backend)
    threads = utils.get_threads(threads)

    return rank_pairs(lrs, adj, inf_mat, metadata, weights, significance, seed, exact_priority, threads, memory_gb, resume, verbose,
                      outdir, background, backend)


def rank_pairs(lrs, adj, inf_mat, metadata, weights, significance, seed, exact_priority, threads, memory_gb, resume, verbose, outdir,
               background, backend):
    """prioritize_lr on checked arguments: lrs from clean_lrdb with all genes in inf_mat, weights from check_weights, seed from
    check_seed, threads from utils.get_threads and backend from score.choose_backend"""
    from hypercom import cache as cache_step
    from hypercom import screen

    kern = memory.choose_kernel(inf_mat, metadata, memory_gb, verbose, backend)
    cached = None
    if resume and outdir is not None:
        cached = cache_step.open_cache(os.path.join(outdir, "cache"), adj, inf_mat, metadata, kern.type)
    if significance and background is None:
        if seed is None and cached is not None and cached.background is not None and list(cached.background.columns) == list(lrs.columns):
            background = cached.background
        else:
            background = generate_background_lrs(lrs, metadata, rng=np.random.default_rng(seed))
    if verbose:
        print(f"Scoring {len(lrs)} ligand-receptor pairs" + (f" and screening {len(background)} background pairs" if significance else "")
              + f" on {threads} thread{'s' if threads > 1 else ''}")
    if cached is not None and significance:
        cached.background = background

    run = terms_step.RunInputs(adj, inf_mat, metadata, threads, kern, backend)
    if len(lrs) == 0:
        sp = {"priority": np.empty((0, len(weights))), "background": np.empty((0, len(weights)))}
        terms = np.empty((0, len(terms_step.TERMS)))
    elif significance:
        sp = screen.screened_priority(lrs, background, weights, run, cached, exact_priority, verbose)
        if verbose and not exact_priority:
            print(f"  {sp['refined_real']} of {len(lrs)} real pairs needed full scoring; the others' priorities are estimated, typically "
                  "within ~1e-9, with exact p-values and order (exact_priority=True scores all)")
        if sp["no_priority"] > 0:
            utils.warn(f"{sp['no_priority']} of {len(background)} background pairs have no priority (NaN) and are left out of the "
                       f"p-values, which use the other {len(background) - sp['no_priority']}")
    else:
        terms = terms_step.calculate_priority(lrs, run, cached, verbose)

    if outdir is not None:
        os.makedirs(outdir, exist_ok=True)
    results = {}
    for k, weight in enumerate(weights):
        current = lrs.copy()
        current["priority"] = sp["priority"][:, k] if significance else terms_step.score_priority(terms, weight)
        current = current.sort_values("priority", ascending=False, kind="stable", na_position="last").reset_index(drop=True)
        if significance:
            current["p"] = [permutation_test(x, sp["background"][:, k]) for x in current["priority"]]
            current["p_adj"] = p_adjust_bh(current["p"])

        outfile = None
        if outdir is not None:
            outfile = os.path.join(outdir, priority_filename(weight))
            current.to_csv(outfile, index=False)
        if verbose:
            print(f"Weight {weight_name(weight)}: top pair {current.iloc[0, 0] if len(current) else None}"
                  + (f", written to {outfile}" if outfile else ""))
        results[weight] = current
    if cached is not None:
        cache_step.close_cache(cached.folder)

    return results
