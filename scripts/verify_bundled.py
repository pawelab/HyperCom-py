"""Check the Python port against the R package on the full bundled data, step by step, under the tolerance contract

    python scripts/verify_bundled.py <reference/py/full> <threads> <backend> <outfile.csv>

References: handwritten b999a01's goldens (steps 0-5, priorities, p-values) and R's woodbury build (cell scores, which keep exact ties
that handwritten's lu breaks). R's background pairs (set.seed(1)) are passed in, so p and p_adj must be equal; the port's own seeded
draws (seeds 1-5) must agree with R's seed 1 like R's seeds 2-6 do: their agreement (mean |p| difference, share of
p_adj < 0.05 calls that differ) must not differ by a two-sided Mann-Whitney test at 0.05 (code/export_py_seed_spread.R).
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
from hypercom import prioritize


def check(rows, name, value, limit, seconds=np.nan):
    rows.append({"check": name, "value": value, "limit": limit, "ok": bool(value <= limit), "seconds": seconds})
    print(f"{name}: {value:.3g} (limit {limit:g}) {'ok' if value <= limit else 'FAIL'}" + (f", {seconds:.2f} s" if seconds == seconds else ""))

    return None


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)

    return out, time.perf_counter() - t0


def order_errors(got, want, rtol):
    wp = want["priority"].astype(float).to_numpy()
    same = got["interaction"].to_numpy() == want["interaction"].to_numpy()
    tie = np.zeros(len(wp), dtype=bool)
    tie[:-1] |= np.isclose(wp[:-1], wp[1:], rtol=rtol, atol=0)
    tie[1:] |= tie[:-1]

    return int(np.sum(~(same | tie | np.isnan(wp))))


def compare_priority(rows, label, got, want):
    g = got.set_index("interaction")
    w = want.set_index("interaction").loc[g.index]
    check(rows, f"{label} priority max rel", conftest.max_rel(g["priority"], w["priority"].astype(float)), conftest.PRIORITY_RTOL)
    check(rows, f"{label} pairs out of order", order_errors(got, want, conftest.PRIORITY_RTOL), 0)
    check(rows, f"{label} top 20 differ", int(np.sum(got["interaction"].to_numpy()[:20] != want["interaction"].to_numpy()[:20])), 0)

    return g, w


def seed_agreement(p, p_adj, p_ref, p_adj_ref):
    p = np.asarray(p, dtype=np.float64)
    p_ref = np.asarray(p_ref, dtype=np.float64)
    calls = np.asarray(p_adj, dtype=np.float64) < 0.05
    calls_ref = np.asarray(p_adj_ref, dtype=np.float64) < 0.05

    return float(np.nanmean(np.abs(p - p_ref))), float(np.mean(calls != calls_ref))


def verify(ref, threads, backend):
    """Compare every step of the port with the R package on the bundled data

    `verify` returns one row per check of the tolerance contract

    Args:
        ref: A string naming the folder written by export_py_refs.R for the full data
        threads: An integer number of threads
        backend: A string, "cpu" or "gpu"
    Returns:
        A dataframe with columns check, value, limit, ok and seconds
    """
    rows = []
    adata = hypercom.load_example()
    lrdb = hypercom.load_lrdb("mouse")

    counts, s = timed(hypercom.filter_counts, adata, lrdb, outfile=None)
    M, cells, genes = conftest.read_sparse(os.path.join(ref, "counts"))
    same = list(counts.obs_names) == list(cells) and list(counts.var_names) == list(genes) and np.array_equal(counts.X.toarray(), M.toarray())
    check(rows, "0 counts differ", 0 if same else 1, 0, s)

    lrs, s = timed(hypercom.generate_lrs_table, counts, lrdb, outfile=None)
    want = conftest.read_table(os.path.join(ref, "1.lrs.csv"))
    check(rows, "1 lrs differ", 0 if lrs.reset_index(drop=True).astype(object).equals(want.astype(object)) else 1, 0, s)

    hyperedges, s = timed(hypercom.generate_hyperedges, counts, lrs, outfile=None)
    want = conftest.read_table(os.path.join(ref, "2.hyperedges.csv"))
    same = list(hyperedges["edge"]) == list(want["edge"]) and list(hyperedges["node"]) == list(want["node"])
    check(rows, "2 hyperedges differ", 0 if same else 1, 0, s)

    adj, s = timed(hypercom.generate_adjacency_matrix, hyperedges, outfile=None)
    M, nodes, _ = conftest.read_sparse(os.path.join(ref, "adj"))
    A = M.toarray()
    A = np.triu(A) + np.triu(A, 1).T
    check(rows, "3 adjacency differs", 0 if list(adj.nodes) == list(nodes) and np.array_equal(adj.to_dense(), A) else 1, 0, s)

    infMat, s = timed(hypercom.generate_infMat, adj, outfile=None)
    F, _, _ = conftest.read_dense(os.path.join(ref, "infMat"))
    check(rows, "4 infMat (woodbury) max rel vs handwritten lu", conftest.max_rel(infMat.to_dense(), F), conftest.INFMAT_RTOL, s)

    metadata, s = timed(hypercom.generate_metadata, infMat, adata.obs, sample="sample", group="condition", outfile=None)
    want = conftest.read_table(os.path.join(ref, "5.metadata.csv"))
    same = all(list(metadata[c].astype(str)) == list(want[c]) for c in ["cell", "sample", "group"])
    check(rows, "5 metadata differs", 0 if same else 1, 0, s)

    pairs = {"network": (None, None), "Thbs1_Sdc4": ("Thbs1", ["Sdc4"]), "Tgfb1_Tgfbr1_Tgfbr2": ("Tgfb1", ["Tgfbr1", "Tgfbr2"])}
    for name, (lig, rec) in pairs.items():
        got, s = timed(hypercom.score_hypercom, infMat, metadata, ligand=lig, receptors=rec, threads=threads, backend=backend)
        got = got.set_index("cell")
        want = conftest.read_table(os.path.join(ref, f"woodbury_scores_{name}.csv")).set_index("cell").loc[got.index]
        worst = max(conftest.max_abs(got[c], want[c].astype(float)) for c in ["sender", "receiver"])
        check(rows, f"scores {name} max abs vs R woodbury", worst, conftest.SCORE_ATOL, s)
        rho = scipy.stats.spearmanr(got["hypercom"], want["hypercom"].astype(float)).statistic
        check(rows, f"scores {name} hypercom 1 - spearman", 1 - rho, 1e-4)
        handwritten = conftest.read_table(os.path.join(ref, f"scores_{name}.csv")).set_index("cell").loc[got.index]
        worst = max(conftest.max_abs(got[c], handwritten[c].astype(float)) for c in ["sender", "receiver"])
        rows.append({"check": f"scores {name} max abs vs handwritten lu (info)", "value": worst, "limit": np.inf, "ok": True,
                     "seconds": np.nan})
        print(f"scores {name} max abs vs handwritten lu (info): {worst:.3g}")

    background = conftest.read_table(os.path.join(ref, "background_seed1.csv"))
    priority, s = timed(hypercom.prioritize_lr, lrs, adj, infMat, metadata, weights=[1, 0.5], significance=True,
                        background=background, outdir=None, threads=threads, backend=backend, verbose=False)
    for w in ["1", "0.5"]:
        want = conftest.read_table(os.path.join(ref, f"priority.{w}.csv"))
        g, m = compare_priority(rows, f"6 priority w={w} vs handwritten", priority[w], want)
        check(rows, f"6 p w={w} differ", int(np.sum(g["p"].to_numpy() != m["p"].astype(float).to_numpy())), 0, s if w == "1" else np.nan)
        check(rows, f"6 p_adj w={w} max rel", conftest.max_rel(g["p_adj"], m["p.adj"].astype(float)), 1e-14)
        want = conftest.read_table(os.path.join(ref, f"woodbury_priority.{w}.csv"))
        compare_priority(rows, f"6 priority w={w} vs R woodbury", priority[w], want)

    seeds = pd.read_csv(os.path.join(ref, "r_seed_p.csv"))
    base = seeds[seeds["seed"] == 1].set_index("interaction")
    spread = []
    for k in range(2, 7):
        other = seeds[seeds["seed"] == k].set_index("interaction").loc[base.index]
        spread.append(seed_agreement(other["p"], other["p.adj"], base["p"], base["p.adj"]))
    spread = pd.DataFrame(spread, columns=["mean_abs", "calls"])
    t0 = time.perf_counter()
    own = []
    for seed in range(1, 6):
        g = prioritize.prioritize_lr(lrs, adj, infMat, metadata, weights=[1], significance=True, seed=seed, outdir=None,
                                     threads=threads, backend=backend, verbose=False)["1"].set_index("interaction").loc[base.index]
        own.append(seed_agreement(g["p"], g["p_adj"], base["p"], base["p.adj"]))
    own = pd.DataFrame(own, columns=["mean_abs", "calls"])
    s = (time.perf_counter() - t0) / 5
    print("R seeds 2-6 vs R seed 1:", spread.round(4).to_dict("list"))
    print("Python seeds 1-5 vs R seed 1:", own.round(4).to_dict("list"))
    for metric, label in [("mean_abs", "mean |p - p(R seed 1)|"), ("calls", "p_adj < 0.05 calls differing from R seed 1")]:
        test = scipy.stats.mannwhitneyu(own[metric], spread[metric], alternative="two-sided")
        rows.append({"check": f"6 own RNG: {label}, Python seeds 1-5 vs R seeds 2-6, Mann-Whitney p (ok >= 0.05)", "value": test.pvalue,
                     "limit": 0.05, "ok": bool(test.pvalue >= 0.05), "seconds": s if metric == "mean_abs" else np.nan})
        print(f"6 own RNG: {label}: Python median {own[metric].median():.4f}, R median {spread[metric].median():.4f}, "
              f"Mann-Whitney p {test.pvalue:.3f} {'ok' if test.pvalue >= 0.05 else 'FAIL'}")

    return pd.DataFrame(rows)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    report = verify(sys.argv[1], int(sys.argv[2]), sys.argv[3])
    report.to_csv(sys.argv[4], index=False)
    print(f"{int(report['ok'].sum())} of {len(report)} checks ok")
    sys.exit(0 if report["ok"].all() else 1)
