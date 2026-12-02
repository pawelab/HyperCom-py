"""The whole pipeline and its checks: run() against R 0.3.2's cases (no sample, no metadata, kept columns, a disconnected part,
lrdb checks), outputs and files, run_anndata(), and stopping a run and resuming it"""
import os
import warnings

import anndata
import numpy as np
import pandas as pd
import pytest
import scipy.sparse

import hypercom
from hypercom import preprocess
from hypercom import score
from hypercom import screen
from conftest import CASES, FIXTURE032, assert_same_priority, counts_anndata, read_table


def run(fixture_inputs, *args, **kwargs):
    counts, metadata, lrdb = fixture_inputs
    kwargs = {"outdir": None, "threads": 2, "verbose": False, "backend": "cpu", **kwargs}
    return hypercom.run(lrdb, counts, *args, **kwargs)


def test_no_sample(fixture_inputs):
    counts, metadata, lrdb = fixture_inputs
    res = run(fixture_inputs, metadata, group="condition")
    assert_same_priority(res.priority[1], read_table(os.path.join(CASES, "nosample_priority.1.csv")))
    assert set(res.metadata["sample"].astype(str)) == {"all", "gene"}


def test_no_metadata(fixture_inputs):
    res = run(fixture_inputs)
    assert_same_priority(res.priority[1], read_table(os.path.join(CASES, "nometadata_priority.1.csv")))
    assert set(res.metadata["group"].astype(str)) == {"none", "gene"}


def test_same_as_one_sample_column(fixture_inputs):
    counts, metadata, lrdb = fixture_inputs
    md = metadata.assign(one="all")
    a = run(fixture_inputs, metadata, group="condition").priority[1]
    b = run(fixture_inputs, md, sample="one", group="condition").priority[1]
    pd.testing.assert_frame_equal(a, b)


def test_kept_columns(fixture_inputs):
    counts, metadata, lrdb = fixture_inputs
    md = metadata.assign(flag=metadata["UMAP_1"] > 0)
    res = run(fixture_inputs, md, sample="sample", group="condition", keep=["celltype", "UMAP_1", "flag"], prioritize=False)
    want = read_table(os.path.join(CASES, "keep_metadata.csv"))
    genes = (res.metadata["sample"].astype(str) == "gene").to_numpy()
    assert (res.metadata.loc[genes, "celltype"] == "gene").all()
    assert res.metadata.loc[genes, ["UMAP_1", "flag"]].isna().all().all()
    assert res.metadata["UMAP_1"].astype(str).replace("nan", "").tolist() == want["UMAP_1"].fillna("").tolist() or \
        np.allclose(res.metadata["UMAP_1"].astype(float), want["UMAP_1"].astype(float), equal_nan=True, rtol=0, atol=0)
    assert res.metadata.loc[~genes, "flag"].tolist() == (want.loc[~genes, "flag"] == "TRUE").tolist()


def test_disconnected_part_left_out():
    counts = counts_anndata(os.path.join(CASES, "disconnected_counts"))
    lrdb = read_table(os.path.join(CASES, "disconnected_lrdb.csv"))
    md = pd.read_csv(os.path.join(CASES, "disconnected_metadata.csv"), dtype={"cell": str, "sample": str}).set_index("cell")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = hypercom.run(lrdb, counts, md, sample="sample", group="condition", outdir=None, threads=2, verbose=False, backend="cpu")
    with open(os.path.join(CASES, "disconnected_warnings.txt"), encoding="utf-8") as fh:
        want_warning = fh.read().strip()
    assert want_warning in [str(w.message) for w in caught]
    with open(os.path.join(CASES, "disconnected_nodes.txt"), encoding="utf-8") as fh:
        assert list(res.adj.nodes) == fh.read().splitlines()
    assert res.lrs["interaction"].tolist() == read_table(os.path.join(CASES, "disconnected_lrs.csv"))["interaction"].tolist()
    assert_same_priority(res.priority[1], read_table(os.path.join(CASES, "disconnected_priority.1.csv")))


def bad_lrdbs(lrdb):
    cases = {}
    x = lrdb.copy()
    x.columns = ["interaction", "lig"] + list(x.columns[2:])
    cases["second_column"] = x
    x = lrdb.copy()
    x.columns = ["interaction", "ligand", "receptor"] + list(x.columns[3:])
    cases["receptor_column"] = x
    x = lrdb.copy()
    x.loc[1, "interaction"] = x.loc[0, "interaction"]
    cases["duplicate_name"] = x
    x = lrdb.copy()
    x.loc[0, "interaction"] = np.nan
    cases["missing_name"] = x
    x = lrdb.copy()
    x.loc[0, "interaction"] = "Thbs1"
    cases["gene_name"] = x
    x = lrdb.copy()
    x.loc[0, "ligand"] = ""
    cases["empty_ligand"] = x
    x = lrdb.copy()
    x.loc[0, ["r1", "r2", "r3", "r4"]] = np.nan
    cases["no_receptor"] = x
    x = lrdb.copy()
    x["ligand"] = " "
    cases["all_empty"] = x
    x = lrdb.copy()
    x["ligand"] = pd.Categorical(" " + x["ligand"])
    cases["factor_spaces"] = x

    return cases


def test_lrdb_checks(fixture_inputs):
    counts, metadata, lrdb = fixture_inputs
    want = read_table(os.path.join(CASES, "lrdb_checks.csv")).set_index("case")
    for case, table in bad_lrdbs(lrdb).items():
        kind = want.loc[case, "kind"]
        r_text = str(want.loc[case, "text"]).split(" | ")[-1]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if kind == "error":
                with pytest.raises(ValueError) as err:
                    preprocess.clean_lrdb(table)
                text = str(err.value)
            else:
                preprocess.clean_lrdb(table)
                text = " | ".join(str(w.message) for w in caught)
                if kind == "ok":
                    assert text == "", case
                    continue
        assert text.split(";")[0].split(":")[0] == r_text.split(";")[0].split(":")[0].replace("cellchat.mm.lrdb", "hypercom.load_lrdb(\"mouse\")"), case
    clean = preprocess.clean_lrdb(bad_lrdbs(lrdb)["factor_spaces"])
    assert clean.equals(read_table(os.path.join(CASES, "lrdb_factor_spaces_clean.csv")).astype(object))


def test_negative_counts(fixture_inputs):
    counts, metadata, lrdb = fixture_inputs
    X = counts.X.tolil()
    X[0, list(counts.var_names).index(lrdb["ligand"][0])] = -1
    neg = anndata.AnnData(X=X.tocsr(), obs=counts.obs, var=counts.var)
    with open(os.path.join(CASES, "negative_counts_error.txt"), encoding="utf-8") as fh:
        want = fh.read().strip()
    with pytest.raises(ValueError, match=r"counts has negative values \(scaled data\?\)") as err:
        hypercom.filter_counts(neg, lrdb, outfile=None)
    assert str(err.value) == want


def test_outputs_and_files(fixture_inputs, tmp_path):
    counts, metadata, lrdb = fixture_inputs
    out = tmp_path / "run"
    res = run(fixture_inputs, metadata, sample="sample", group="condition", weights=[1, 0.5], outdir=str(out))
    assert isinstance(res, hypercom.HyperComResult)
    files = sorted(os.listdir(out))
    assert files == ["0.counts.h5ad", "1.lrs.csv", "2.hyperedges.csv", "3.adj.npz", "4.inf_mat.npz", "5.metadata.csv", "6.priority"]
    assert sorted(os.listdir(out / "6.priority")) == ["priority.0.5.csv", "priority.1.csv"]
    written = pd.read_csv(out / "6.priority" / "priority.1.csv", float_precision="round_trip")
    assert_same_priority(written, read_table(os.path.join(FIXTURE032, "priority.1.csv")))
    assert res.score("Thbs1", "Sdc4", threads=2, backend="cpu")["cell"].tolist() == \
        read_table(os.path.join(FIXTURE032, "scores_single.csv"))["cell"].tolist()
    with pytest.warns(UserWarning, match="priorities of other weights"):
        run(fixture_inputs, metadata, sample="sample", weights=2, outdir=str(out))


def test_prioritize_false_and_no_outdir(fixture_inputs, tmp_path, monkeypatch):
    counts, metadata, lrdb = fixture_inputs
    monkeypatch.chdir(tmp_path)
    res = run(fixture_inputs, metadata, sample="sample", prioritize=False)
    assert res.priority is None and os.listdir(tmp_path) == []
    out = tmp_path / "x"
    run(fixture_inputs, metadata, sample="sample", prioritize=False, outdir=str(out))
    assert "6.priority" not in os.listdir(out)


@pytest.mark.parametrize("kwargs,pattern", [({"significance": 1}, "significance must be True or False"),
                                            ({"memory_gb": -1}, "memory_gb must be"), ({"threads": 0}, "threads must be"),
                                            ({"weights": [1, 1.0]}, "weights must differ"), ({"inf_mat_method": "qr"}, "inf_mat_method"),
                                            ({"sample": "nope"}, "not columns of metadata")])
def test_argument_checks(fixture_inputs, kwargs, pattern):
    counts, metadata, lrdb = fixture_inputs
    with pytest.raises(ValueError, match=pattern):
        run(fixture_inputs, metadata, **kwargs)


def test_memory_stop(fixture_inputs, tmp_path):
    counts, metadata, lrdb = fixture_inputs
    with pytest.raises(MemoryError, match="scoring needs about"):
        run(fixture_inputs, metadata, sample="sample", memory_gb=0.5, outdir=str(tmp_path / "m"))
    assert not os.path.exists(tmp_path / "m")


def test_missing_sample_stops_before_files(fixture_inputs, tmp_path):
    counts, metadata, lrdb = fixture_inputs
    md = metadata.copy()
    md.iloc[0, md.columns.get_loc("sample")] = np.nan
    with pytest.raises(ValueError, match="must not be missing"):
        run(fixture_inputs, md, sample="sample", outdir=str(tmp_path / "m"))
    assert not os.path.exists(tmp_path / "m")


def test_run_anndata(fixture_inputs, tmp_path):
    counts, metadata, lrdb = fixture_inputs
    want = run(fixture_inputs, metadata, sample="sample", group="condition").priority[1]
    adata = anndata.AnnData(X=counts.X.copy(), obs=metadata.copy(), var=counts.var.copy())
    adata.layers["counts"] = counts.X.copy()
    adata.raw = adata.copy()
    adata.X = scipy.sparse.csr_matrix(adata.X.toarray() - 0.5)
    res = hypercom.run_anndata(adata, lrdb, sample="sample", group="condition", outdir=None, threads=2, verbose=False, backend="cpu")
    pd.testing.assert_frame_equal(res.priority[1], want)
    pd.testing.assert_frame_equal(adata.uns["hypercom"]["priority"]["1"].astype(want.dtypes.to_dict()), want)
    adata.write_h5ad(tmp_path / "a.h5ad")
    back = anndata.read_h5ad(tmp_path / "a.h5ad").uns["hypercom"]["priority"]["1"]
    pd.testing.assert_frame_equal(back.astype(want.dtypes.to_dict()), want)
    res = hypercom.run_anndata(adata, lrdb, sample="sample", group="condition", layer="counts", outdir=None, threads=2, verbose=False,
                              backend="cpu", key_added=None)
    pd.testing.assert_frame_equal(res.priority[1], want)
    scores = res.score("Thbs1", "Sdc4", threads=2, backend="cpu")
    hypercom.add_scores(adata, scores, key="thbs1_sdc4")
    assert adata.obs["thbs1_sdc4_hypercom"].notna().sum() == len(scores)


def stop_after_one(fn):
    """fn for its first call, then a KeyboardInterrupt (as Ctrl-C) at each call"""
    calls = {"n": 0}

    def stop(*args, **kw):
        calls["n"] += 1
        if calls["n"] > 1:
            raise KeyboardInterrupt
        return fn(*args, **kw)

    return stop


def test_resume(fixture_steps, tmp_path, monkeypatch):
    from hypercom import terms
    monkeypatch.setattr(terms, "batch_size", lambda *args: 2)
    s = fixture_steps
    kwargs = {"weights": [1, 0.5], "significance": True, "seed": 3, "threads": 2, "verbose": False, "backend": "cpu"}
    out = tmp_path / "p"
    for target, exact in [("score_grids", True), ("screen_grids", False)]:
        kwargs["exact_priority"] = exact
        want = hypercom.prioritize_lr(s["lrs"], s["adj"], s["inf_mat"], s["metadata"], outdir=None, **kwargs)
        module = score if target == "score_grids" else screen
        real = getattr(module, target)
        monkeypatch.setattr(module, target, stop_after_one(real))
        with pytest.raises(KeyboardInterrupt):
            hypercom.prioritize_lr(s["lrs"], s["adj"], s["inf_mat"], s["metadata"], outdir=str(out), **kwargs)
        assert os.path.exists(out / "cache" / "fingerprint.npz")
        monkeypatch.setattr(module, target, real)
        got = hypercom.prioritize_lr(s["lrs"], s["adj"], s["inf_mat"], s["metadata"], outdir=str(out), **kwargs)
        for w in want:
            pd.testing.assert_frame_equal(got[w], want[w])
        assert not os.path.exists(out / "cache")


def test_cache_mismatch_moved_aside(fixture_inputs, fixture_steps, tmp_path, monkeypatch):
    s = fixture_steps
    out = tmp_path / "p"
    real = screen.screen_grids
    monkeypatch.setattr(screen, "screen_grids", stop_after_one(real))
    kwargs = {"significance": True, "seed": 1, "threads": 2, "verbose": False, "backend": "cpu", "outdir": str(out)}
    with pytest.raises(KeyboardInterrupt):
        hypercom.prioritize_lr(s["lrs"], s["adj"], s["inf_mat"], s["metadata"], **kwargs)
    monkeypatch.setattr(screen, "screen_grids", real)
    counts, metadata, lrdb = fixture_inputs
    other = hypercom.generate_metadata(s["inf_mat"], metadata, sample="sample", outfile=None)
    with pytest.warns(UserWarning, match=r"was made from other inputs \(other samples or groups of the cells \(metadata\)\), and is not used"):
        hypercom.prioritize_lr(s["lrs"], s["adj"], s["inf_mat"], other, **kwargs)
    assert os.path.exists(tmp_path / "p" / "cache.old")


def test_cache_mismatch_names_what_changed(fixture_steps):
    """The cache warning says what differs, in run's argument names, as R's cache_mismatch"""
    from hypercom import cache
    s = fixture_steps
    fp = cache.cache_fingerprint(s["adj"], s["inf_mat"], s["metadata"])
    old = {**fp, "token": np.str_("1-1")}
    cases = [({"kernel": np.str_("memory")}, "was made with the exact kernels but this run uses memory mode (it follows memory_gb and the "
                                            "computer's memory),"),
             ({"version": np.str_("0.0.0")}, "was made from other inputs (another version of HyperCom),"),
             ({"nodes": fp["nodes"][::-1]}, "was made from other inputs (other cells or genes in the hypergraph (counts or lrdb)),"),
             ({"inf_mat": fp["inf_mat"] * 2}, "was made from other inputs (another influence matrix (r or inf_mat_method)),"),
             ({"version": np.str_("0.0.0"), "kernel": np.str_("memory"), "group": fp["sample"]},
              "was made from other inputs (another version of HyperCom; other samples or groups of the cells (metadata); other scoring "
              "(the exact kernels then, memory mode now)),")]
    for change, words in cases:
        assert cache.cache_mismatch(old, {**fp, **change}) == words
    assert cache.cache_mismatch(None, fp) == "is damaged or was made by another version of HyperCom,"
    assert cache.cache_mismatch({**old, "format": np.int64(0)}, fp) == "is damaged or was made by another version of HyperCom,"
