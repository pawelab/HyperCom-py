"""Screening for prioritize_lr with p-values: bounds of the priorities of background and real pairs from one screening pass over their
grids (screen_cpu, or f2 in memory mode), so that only the pairs whose priority could fall on either side of another pair's are
scored exactly. The p-values and the order are those of scoring every pair exactly. As the R package's R/screen.R.
"""
import numpy as np

from hypercom import score
from hypercom import screen_cpu
from hypercom import terms as terms_step

MARGIN = 1e-12


def screen_grids(inf_mat, layout, ligands, receptors, threads=1, backend="cpu", keep_ids=False, inputs=None):
    """Bound the sender and receiver scores of cell grids

    `screen_grids` returns lower and upper bounds of the sender and receiver scores of cells for ligand and receptor subunit pairs,
    from one screening pass without ranking. Every grid needs a ligand and a receptor (the network score is not screened).

    Args:
        inf_mat: An Influence or DenseInfluence
        layout: A GridLayout from score.make_layout (blocks, or tiles in memory mode)
        ligands: A list of strings of ligand names
        receptors: A list of strings of receptor subunit names
        threads: An integer number of threads
        backend: A string, "cpu" or "gpu"
        keep_ids: A boolean of whether to keep the CPU kernel's bucket ids for the next call (freed by screen_cpu.release), as new
            memory is slow to first touch
    Returns:
        A dict of four cell x grid arrays, sender_lo, sender_hi, receiver_lo and receiver_hi, rows in metadata cell order
    """
    if any(x is None for x in list(ligands) + list(receptors)):
        raise ValueError("screening needs a ligand and a receptor for every grid: the network score (no ligand or receptor) is scored, "
                         "not screened")
    A, B, lig, rec = inputs if inputs is not None else score.grid_inputs(inf_mat, layout, ligands, receptors)
    if layout.lam is not None:
        from hypercom import f2
        sb = f2.screen_lambda(layout, A, B, lig, rec, threads, backend, keep_ids)
    elif score.gpu_for(backend, layout):
        from hypercom import kernel_gpu
        return kernel_gpu.screen_grids_gpu(layout, A, B, lig, rec, threads, order=layout.order)
    else:
        sb = screen_cpu.screen_blocks(layout, A, B, lig, rec, threads, keep_ids)

    return {k: v[layout.order] for k, v in sb.items()}


def widen_bounds(lower, upper):
    """Priority bounds widened by 1e-12 relative, unless they are equal (an exact priority); with point, whether they are"""
    with np.errstate(invalid="ignore"):
        point = np.isfinite(lower) & (lower == upper)
        return np.where(point, lower, lower * (1 - MARGIN)), np.where(point, upper, upper * (1 + MARGIN)), point


def ambiguous(lower, upper, x):
    """Which intervals (lower, upper] hold at least one real priority x, or have an end that is not a number"""
    x = np.unique(x[~np.isnan(x)])
    with np.errstate(invalid="ignore"):
        holds = np.searchsorted(x, upper, side="right") > np.searchsorted(x, lower, side="right")

    return ~np.isfinite(lower) | ~np.isfinite(upper) | holds


def meets(lower1, upper1, lower2, upper2):
    """For each interval [lower1, upper1], whether it meets (overlaps or touches) at least one interval [lower2, upper2]"""
    if len(lower2) == 0:
        return np.zeros(len(lower1), dtype=bool)
    o = np.argsort(lower2, kind="stable")
    lower2 = lower2[o]
    upper2 = np.maximum.accumulate(upper2[o])
    k = np.searchsorted(lower2, upper1, side="right")

    return (k > 0) & (upper2[np.maximum(k, 1) - 1] >= lower1)


def meets_other(lower, upper):
    """For each interval [lower, upper], whether another interval of the set overlaps or touches it"""
    hit = np.zeros(len(lower), dtype=bool)
    if len(lower) < 2:
        return hit
    o = np.argsort(lower, kind="stable")
    before = np.concatenate([[-np.inf], np.maximum.accumulate(upper[o])[:-1]])
    after = np.concatenate([lower[o][1:], [np.inf]])
    hit[o] = (before >= lower[o]) | (after <= upper[o])

    return hit


def nonfinite_rows(m):
    return (~np.isfinite(m)).any(axis=1)


def screened_priority(lrs, background, weights, run, cached=None, exact_real=False, verbose=False):
    """Calculate the priorities of real and background pairs from screening

    `screened_priority` returns, for each weight, the priority of each real pair (exact, or the midpoint of its bounds) and of each
    background pair (exact, or a bound on the same side of every real priority), with the p-values and the order of exact scoring

    Pairs whose terms are in the cache take them. Without exact_real the real pairs are screened, with it scored exactly. Background
    pairs take the bounds or terms of a real pair with the same genes, the others are screened; those without finite bounds are
    scored at once. Priority bounds are widened by 1e-12 relative. A screened real pair is scored exactly when its bounds are not
    finite, its interval meets a background pair's or another real pair's, or its balance is undecided; every other real pair's
    midpoint gives the exact p-value and order. Last, background pairs whose interval (L, U] holds an exact real priority are scored
    exactly; for every other one L is on the same side of each real priority as the exact priority.

    Args:
        lrs: A dataframe of ligand-receptor pairs
        background: A dataframe of background pairs from generate_background_lrs
        weights: A list of weights
        run: A terms.RunInputs
        cached: A cache.Cache, or None
        exact_real: A boolean of whether to score every real pair exactly
        verbose: A boolean of whether to print progress
    Returns:
        A dict with priority (pair x weight), refined_real (the screened real pairs scored exactly), background (background pair x
        weight) and no_priority (background pairs without a priority)
    """
    sp = terms_step.score_priority
    n_real = len(lrs)
    n_bg = len(background)
    real_keys = terms_step.lrs_keys(lrs)
    if exact_real:
        terms = terms_step.calculate_priority(lrs, run, cached, verbose)
        known = np.ones(n_real, dtype=bool)
    else:
        terms = np.full((n_real, 5), np.nan)
        hit = cached.term_rows(real_keys) if cached is not None else np.full(n_real, -1)
        known = hit >= 0
        if known.any():
            terms[known] = cached.terms.to_numpy()[hit[known]]
    lo = terms.copy()
    hi = terms.copy()
    if not known.all():
        rb = terms_step.pair_terms(lrs.loc[~known], run, cached, bounds=True, label="real", verbose=verbose)
        lo[~known] = rb["lo"]
        hi[~known] = rb["hi"]

    keys = terms_step.lrs_keys(background)
    first = {}
    for k, key in enumerate(real_keys):
        first.setdefault(key, k)
    twin = np.array([first.get(key, -1) for key in keys], dtype=np.int64)
    bg_known = twin >= 0
    bg_lo = np.full((n_bg, 5), np.nan)
    bg_hi = np.full((n_bg, 5), np.nan)
    bg_terms = np.full((n_bg, 5), np.nan)
    bg_lo[bg_known] = lo[twin[bg_known]]
    bg_hi[bg_known] = hi[twin[bg_known]]
    hit = cached.term_rows(keys) if cached is not None else np.full(n_bg, -1)
    bg_exact = ~bg_known & (hit >= 0)
    if bg_exact.any():
        bg_terms[bg_exact] = cached.terms.to_numpy()[hit[bg_exact]]
        bg_lo[bg_exact] = bg_terms[bg_exact]
        bg_hi[bg_exact] = bg_terms[bg_exact]
    bg_known |= bg_exact
    todo = np.flatnonzero(~bg_known)
    if len(todo) > 0:
        bb = terms_step.pair_terms(background.iloc[todo], run, cached, bounds=True, label="background", verbose=verbose)
        bg_lo[todo] = bb["lo"]
        bg_hi[todo] = bb["hi"]
    odd = ~bg_known & (nonfinite_rows(bg_lo) | nonfinite_rows(bg_hi))
    if odd.any():
        bg_terms[odd] = terms_step.calculate_priority(background.loc[odd], run, cached, verbose)
        bg_lo[odd] = bg_terms[odd]
        bg_hi[odd] = bg_terms[odd]
    bg_exact |= odd

    with np.errstate(invalid="ignore"):
        need = ~known & ~(hi[:, 3] <= lo[:, 3])
    if not known.all():
        for w in weights:
            r_lo, r_hi, r_point = widen_bounds(sp(lo, w), sp(hi, w))
            b_lo, b_hi, _ = widen_bounds(sp(bg_lo, w), sp(bg_hi, w))
            fin = np.isfinite(r_lo) & np.isfinite(r_hi)
            bfin = np.isfinite(b_lo) & np.isfinite(b_hi)
            other = np.zeros(n_real, dtype=bool)
            other[fin] = meets_other(r_lo[fin], r_hi[fin])
            with np.errstate(invalid="ignore"):
                need |= ~known & (~fin | (~r_point & (other | meets(r_lo, r_hi, b_lo[bfin], b_hi[bfin]))))
    if need.any():
        if verbose:
            print(f"  Fully scoring the {int(need.sum())} real pairs whose rank or p-value screening could not settle")
        terms[need] = terms_step.calculate_priority(lrs.loc[need], run, cached, verbose)
        lo[need] = terms[need]
        hi[need] = terms[need]
    exact = known | need
    from_real = (twin >= 0) & exact[np.maximum(twin, 0)]
    bg_terms[from_real] = terms[twin[from_real]]
    bg_exact |= from_real

    refine = np.zeros(n_bg, dtype=bool)
    priority = np.full((n_real, len(weights)), np.nan)
    bg_priority = np.full((n_bg, len(weights)), np.nan)
    for i, w in enumerate(weights):
        plo = sp(lo, w)
        phi = sp(hi, w)
        with np.errstate(invalid="ignore"):
            point = np.isfinite(plo) & (plo == phi)
        priority[:, i] = (plo + phi) / 2
        priority[point, i] = plo[point]
        priority[exact, i] = sp(terms[exact], w)
        b_lo, b_hi, b_point = widen_bounds(sp(bg_lo, w), sp(bg_hi, w))
        bg_priority[:, i] = b_lo
        refine |= ~bg_exact & ~b_point & ambiguous(b_lo, b_hi, priority[exact | point, i])
    if refine.any():
        if verbose:
            print(f"  Fully scoring the {int(refine.sum())} background pairs that screening could not place above or below a real pair")
        bg_terms[refine] = terms_step.calculate_priority(background.loc[refine], run, cached, verbose)
    bg_done = bg_exact | refine
    for i, w in enumerate(weights):
        bg_priority[bg_done, i] = sp(bg_terms[bg_done], w)

    return {"priority": priority, "refined_real": int(need.sum()), "background": bg_priority,
            "no_priority": int(np.isnan(bg_terms[bg_done]).any(axis=1).sum())}
