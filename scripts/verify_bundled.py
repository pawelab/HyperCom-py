"""Check the Python port against R HyperCom 0.3.2 on the full bundled data, every step and every scoring mode

    python scripts/verify_bundled.py <reference/py/m032/full> <threads> <backend> <outfile.csv>

References from code/export_py_refs032.R. The contract (wiki python/port.md): graph steps, influence matrix, cell scores (exact and
memory mode), p and p_adj (with R's background pairs) and the order of the pairs identical to R's; priorities identical except in
the last bit where R's exp (its C runtime's) is not correctly rounded (max relative 4.5e-16). The port's own seeded draws (seeds
1-5) must agree with R's seed 1 like R's seeds 2-6 do (two-sided Mann-Whitney p >= 0.05 on the mean |p| difference and the share
of p_adj < 0.05 calls that differ; R seeds from code/export_py_seed_spread.R).

The influence matrix is the one step whose last bits depend on the computer (LAPACK's inverse; tests/conftest.py). On the reference
computer (HYPERCOM_REFERENCE_MACHINE=1, the desktop) it must equal R's to the bit and the later steps start from the port's own;
elsewhere it must be within conftest.INFMAT_RTOL and the later steps start from R 0.3.2's woodbury factors (factors_* in the
reference directory, code/export_py_factors032.R ... full), so every other check stays exact on any computer.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
import conftest
import hypercom

PRIORITY_RTOL = 4.5e-16


def check(rows, name, value, limit, seconds=np.nan):
    ok = bool(value <= limit)
    rows.append({"check": name, "value": value, "limit": limit, "ok": ok, "seconds": seconds})
    print(f"{name}: {value:.3g} (limit {limit:g}) {'ok' if ok else 'FAIL'}" + (f", {seconds:.2f} s" if seconds == seconds else ""))


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)

    return out, time.perf_counter() - t0


def differ(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    return int(np.sum(~((a == b) | (np.isnan(a) & np.isnan(b)))))


def differ_text(a, b):
    """Cells of two tables that differ as text, NaN as "nan" (pandas 3's astype(str) keeps NaN missing, and NaN != NaN)"""
    return int((a.to_numpy(dtype=object).astype(str) != b.to_numpy(dtype=object).astype(str)).sum())


def compare_priority(rows, label, got, want, seconds=np.nan):
    check(rows, f"{label}: pairs out of R's order", int(np.sum(got["interaction"].to_numpy() != want["interaction"].to_numpy())), 0, seconds)
    check(rows, f"{label}: priority max rel", conftest.max_rel(got["priority"], want["priority"].astype(float)), PRIORITY_RTOL)
    rows.append({"check": f"{label}: priorities not identical (info)", "value": differ(got["priority"], want["priority"]), "limit": np.inf,
                 "ok": True, "seconds": np.nan})
    if "p" in want.columns:
        check(rows, f"{label}: p differ", differ(got["p"], want["p"]), 0)
        check(rows, f"{label}: p_adj differ", differ(got["p_adj"], want["p.adj"]), 0)


def seed_agreement(p, p_adj, p_ref, p_adj_ref):
    p = np.asarray(p, dtype=np.float64)
    p_ref = np.asarray(p_ref, dtype=np.float64)
    calls = np.asarray(p_adj, dtype=np.float64) < 0.05
    calls_ref = np.asarray(p_adj_ref, dtype=np.float64) < 0.05

    return float(np.nanmean(np.abs(p - p_ref))), float(np.mean(calls != calls_ref))


def verify(ref, threads, backend):
    """Run every check, print each and return them as a dataframe (check, value, limit, ok, seconds)"""
    rows = []
    read = lambda name: conftest.read_table(os.path.join(ref, name))
    with open(os.path.join(ref, "memory_gb.txt"), encoding="utf-8") as fh:
        memory_gb = float(fh.read())
    adata = hypercom.load_example()
    res, s = timed(hypercom.run, hypercom.load_lrdb("mouse"), adata, adata.obs, sample="sample", group="condition", prioritize=False,
                   outdir=None, threads=threads, backend=backend, verbose=False)
    lrs = read("lrs.csv")
    check(rows, "1 lrs differ from R (cells)", differ_text(res.lrs, lrs), 0, s)
    F, nodes, _ = conftest.read_dense(os.path.join(ref, "infMat"))
    check(rows, "3 nodes differ", int(np.sum(res.inf_mat.nodes != nodes)), 0)
    if conftest.REFERENCE_MACHINE:
        check(rows, "4 influence matrix entries differ", differ(res.inf_mat.to_dense(), F), 0)
        inf_mat = res.inf_mat
    else:
        check(rows, "4 influence matrix max rel (not the reference computer)", conftest.max_rel(res.inf_mat.to_dense(), F),
              conftest.INFMAT_RTOL)
        inf_mat = conftest.r_factors(res.adj, ref)
        check(rows, "4 R's factors' influence matrix entries differ", differ(inf_mat.to_dense(), F), 0)
    md = read("metadata.csv")
    check(rows, "5 metadata cells differ", differ_text(res.metadata, md), 0)

    pairs = {"network": (None, None), "Thbs1_Sdc4": ("Thbs1", ["Sdc4"]), "Tgfb1_Tgfbr1_Tgfbr2": ("Tgfb1", ["Tgfbr1", "Tgfbr2"])}
    for mode, mem in [("exact", None), ("memory", memory_gb)]:
        for name, (lig, rec) in pairs.items():
            got, s = timed(hypercom.score_hypercom, inf_mat, res.metadata, lig, rec, threads=threads, memory_gb=mem, backend=backend)
            want = read(("memory_" if mem else "") + f"scores_{name}.csv")
            bad = int(np.sum(got["cell"].to_numpy() != want["cell"].to_numpy()))
            bad += sum(differ(got[c], want[c]) for c in ["sender", "receiver", "hypercom"])
            check(rows, f"scores {name} ({mode}): cells or scores differ", bad, 0, s)

    background = read("background_seed1.csv")
    runs = [("6 no p-values", "priority", {}), ("6 no p-values, memory mode", "memory_priority", {"memory_gb": memory_gb}),
            ("6 p-values, default", "sig_default", {"significance": True, "background": background}),
            ("6 p-values, exact_priority", "sig_exact", {"significance": True, "background": background, "exact_priority": True}),
            ("6 p-values, memory mode", "sig_memory_default", {"significance": True, "background": background, "memory_gb": memory_gb}),
            ("6 p-values, memory mode, exact_priority", "sig_memory_exact",
             {"significance": True, "background": background, "memory_gb": memory_gb, "exact_priority": True})]
    for label, prefix, kwargs in runs:
        priority, s = timed(hypercom.prioritize_lr, res.lrs, res.adj, inf_mat, res.metadata, weights=[1, 0.5], outdir=None,
                            threads=threads, backend=backend, verbose=False, **kwargs)
        for w in [1, 0.5]:
            compare_priority(rows, f"{label} w={w:g}", priority[w], read(f"{prefix}.{w:g}.csv"), s if w == 1 else np.nan)

    seeds_file = os.path.join(ref, "r_seed_p.csv")
    if os.path.exists(seeds_file):
        seeds = pd.read_csv(seeds_file)
        base = seeds[seeds["seed"] == 1].set_index("interaction")
        spread = []
        for k in range(2, 7):
            other = seeds[seeds["seed"] == k].set_index("interaction").loc[base.index]
            spread.append(seed_agreement(other["p"], other["p.adj"], base["p"], base["p.adj"]))
        spread = pd.DataFrame(spread, columns=["mean_abs", "calls"])
        t0 = time.perf_counter()
        own = []
        for seed in range(1, 6):
            g = hypercom.prioritize_lr(res.lrs, res.adj, inf_mat, res.metadata, significance=True, seed=seed, outdir=None, threads=threads,
                                       backend=backend, verbose=False)[1].set_index("interaction").loc[base.index]
            own.append(seed_agreement(g["p"], g["p_adj"], base["p"], base["p.adj"]))
        own = pd.DataFrame(own, columns=["mean_abs", "calls"])
        s = (time.perf_counter() - t0) / 5
        print("R seeds 2-6 vs R seed 1:", spread.round(4).to_dict("list"))
        print("Python seeds 1-5 vs R seed 1:", own.round(4).to_dict("list"))
        for metric, label in [("mean_abs", "mean |p - p(R seed 1)|"), ("calls", "p_adj < 0.05 calls differing from R seed 1")]:
            test = scipy.stats.mannwhitneyu(own[metric], spread[metric], alternative="two-sided")
            rows.append({"check": f"6 own RNG: {label}, Python seeds 1-5 vs R seeds 2-6, Mann-Whitney p (ok >= 0.05)", "value": test.pvalue,
                         "limit": 0.05, "ok": bool(test.pvalue >= 0.05), "seconds": s if metric == "mean_abs" else np.nan})
            print(f"6 own RNG: {label}: Python median {own[metric].median():.4f}, R median {spread[metric].median():.4f}, Mann-Whitney p "
                  f"{test.pvalue:.3f} {'ok' if test.pvalue >= 0.05 else 'FAIL'}")

    return pd.DataFrame(rows)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    report = verify(sys.argv[1], int(sys.argv[2]), sys.argv[3])
    report.to_csv(sys.argv[4], index=False)
    print(f"{int(report['ok'].sum())} of {len(report)} checks ok")
    sys.exit(0 if report["ok"].all() else 1)
