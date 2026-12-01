"""What a new user may get wrong, and the input checks of run() and the steps: each stops with a message that says what is wrong
and what to do (before any file is written), or gives the results of the correct input"""
import os
import re
import warnings

import anndata
import numpy as np
import pandas as pd
import pytest

import hypercom
from hypercom import utils


def run(fixture_inputs, counts=None, metadata=None, lrdb=None, **kwargs):
    c, m, lr = fixture_inputs
    kwargs = {"sample": "sample", "group": "condition", "outdir": None, "threads": 2, "verbose": False, "backend": "cpu", **kwargs}
    return hypercom.run(lr if lrdb is None else lrdb, c if counts is None else counts, m if metadata is None else metadata, **kwargs)


@pytest.fixture(scope="module")
def want(fixture_inputs):
    return run(fixture_inputs).priority[1]


def same_priority(res, want):
    pd.testing.assert_frame_equal(res.priority[1], want)


def counts_frame(counts):
    return pd.DataFrame(counts.X.toarray(), index=counts.obs_names, columns=counts.var_names)


def stops_before_files(fixture_inputs, tmp_path, pattern, **kwargs):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=pattern):
        run(fixture_inputs, outdir=str(out), **kwargs)
    assert not out.exists()


def test_transposed_counts(fixture_inputs):
    counts, metadata, lrdb = fixture_inputs
    gxc = counts_frame(counts).T
    for md in (metadata, None):
        with pytest.raises(ValueError, match=r"counts has cells as columns: give a cell x gene table .*counts\.T"):
            run(fixture_inputs, counts=gxc, metadata=md, sample=None if md is None else "sample", group=None if md is None else "condition")


def test_lrdb_of_another_species(fixture_inputs):
    with pytest.raises(ValueError, match=r"no interaction of lrdb has all its genes expressed .*load_lrdb\(\"human\"\)"):
        run(fixture_inputs, lrdb=hypercom.load_lrdb("human"))


def test_scaled_counts(fixture_inputs):
    counts, metadata, lrdb = fixture_inputs
    scaled = counts_frame(counts) - 0.5
    with pytest.raises(ValueError, match=r"counts has negative values \(scaled data\?\): give raw or normalized counts"):
        run(fixture_inputs, counts=scaled)


def test_dataframe_and_nan_counts(fixture_inputs, want):
    counts, metadata, lrdb = fixture_inputs
    df = counts_frame(counts)
    same_priority(run(fixture_inputs, counts=df), want)
    same_priority(run(fixture_inputs, counts=df.mask(df == 0)), want)
    same_priority(run(fixture_inputs, counts=np.log1p(df)), want)


def test_text_column_in_counts(fixture_inputs):
    counts, metadata, lrdb = fixture_inputs
    df = counts_frame(counts)
    df.insert(0, "celltype", metadata["celltype"].to_numpy())
    with pytest.raises(ValueError, match=r"counts must hold numbers only.*columns with text: celltype"):
        run(fixture_inputs, counts=df)


def test_numeric_and_boolean_labels(fixture_inputs, want):
    counts, metadata, lrdb = fixture_inputs
    for kind in (int, float):
        res = run(fixture_inputs, metadata=metadata.assign(sample=metadata["sample"].astype(kind)))
        same_priority(res, want)
        assert set(res.metadata["sample"].astype(str)) == set(metadata["sample"]) | {"gene"}
    flag = metadata.assign(tac=metadata["condition"] == "TAC")
    res = run(fixture_inputs, metadata=flag, group="tac")
    assert list(res.metadata["group"].cat.categories) == ["FALSE", "TRUE", "gene"] or \
        list(res.metadata["group"].cat.categories) == ["TRUE", "FALSE", "gene"]
    same_priority(res, want)


def test_duplicate_cells(fixture_inputs, tmp_path):
    counts, metadata, lrdb = fixture_inputs
    dup = counts.copy()
    dup.obs_names = [dup.obs_names[1]] + list(dup.obs_names[1:])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for md in (metadata, None):
            stops_before_files(fixture_inputs, tmp_path, "cell names used by several cells of counts", counts=dup, metadata=md,
                               sample=None if md is None else "sample", group=None if md is None else "condition")


def test_duplicate_metadata_rows(fixture_inputs, tmp_path):
    counts, metadata, lrdb = fixture_inputs
    stops_before_files(fixture_inputs, tmp_path, r"row names of metadata \(cell names\) must be distinct",
                       metadata=pd.concat([metadata, metadata.iloc[:2].assign(sample="3")]))


def test_cell_named_like_a_gene(fixture_inputs, tmp_path):
    counts, metadata, lrdb = fixture_inputs
    renamed = counts.copy()
    renamed.obs_names = ["Thbs1"] + list(renamed.obs_names[1:])
    md = metadata.set_axis(renamed.obs_names, axis=0)
    stops_before_files(fixture_inputs, tmp_path, "cell names of counts must differ from the gene names of lrdb.*Thbs1", counts=renamed,
                       metadata=md)
    with pytest.raises(ValueError, match="cells named like a gene: Thbs1"):
        hypercom.generate_hyperedges(renamed, hypercom.generate_lrs_table(renamed, lrdb))


def test_one_cell_sample(fixture_inputs, tmp_path):
    counts, metadata, lrdb = fixture_inputs
    md = metadata.copy()
    md.iloc[0, md.columns.get_loc("sample")] = "solo"
    md.iloc[1, md.columns.get_loc("sample")] = "alone"
    stops_before_files(fixture_inputs, tmp_path, r"every sample needs at least 2 cells .*remove the cells of: alone, solo$", metadata=md)


def test_keep_as_string(fixture_inputs):
    a = run(fixture_inputs, keep="celltype", prioritize=False).metadata
    b = run(fixture_inputs, keep=["celltype"], prioritize=False).metadata
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("kwargs,pattern", [({"outdir": ""}, "outdir must be one string naming the output directory"),
                                            ({"layer": "nope"}, "layer \"nope\" is not a layer of counts"),
                                            ({"seed": 1.5, "significance": True}, "seed must be one whole number"),
                                            ({"seed": -1, "significance": True}, "seed must be one whole number"),
                                            ({"seed": "a", "significance": True}, "seed must be one whole number"),
                                            ({"threads": 2.7}, "threads must be one whole number"),
                                            ({"threads": "2"}, "threads must be one whole number")])
def test_arguments_checked_first(fixture_inputs, tmp_path, monkeypatch, kwargs, pattern):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=pattern):
        run(fixture_inputs, **{"outdir": str(tmp_path / "out"), **kwargs})
    assert os.listdir(tmp_path) == []


def test_backed_anndata(fixture_inputs, tmp_path, want):
    counts, metadata, lrdb = fixture_inputs
    adata = anndata.AnnData(X=counts.X.copy(), obs=metadata.copy(), var=counts.var.copy())
    adata.write_h5ad(tmp_path / "a.h5ad")
    backed = anndata.read_h5ad(tmp_path / "a.h5ad", backed="r")
    same_priority(run(fixture_inputs, counts=backed), want)
    res = hypercom.run_scanpy(backed, lrdb, sample="sample", group="condition", outdir=None, threads=2, verbose=False, backend="cpu")
    same_priority(res, want)
    backed.file.close()


def test_weight_names_as_r(fixture_inputs, tmp_path):
    s = run(fixture_inputs, prioritize=False)
    out = tmp_path / "p"
    got = hypercom.prioritize_lr(s.lrs, s.adj, s.inf_mat, s.metadata, weights=[0.1234561, 0.1234562, 1e5, 2.5e-5], threads=2, verbose=False,
                                 backend="cpu", outdir=str(out))
    assert len(got) == 4
    assert sorted(os.listdir(out)) == ["priority.0.1234561.csv", "priority.0.1234562.csv", "priority.1e+05.csv", "priority.2.5e-05.csv"]
    assert [utils.r_number(x) for x in [1, 0.5, 0, 123456, 1e-4, 1 / 3, 1e15]] == ["1", "0.5", "0", "123456", "1e-04", "0.333333333333333",
                                                                                     "1e+15"]


def test_empty_lrs(fixture_inputs):
    s = run(fixture_inputs, prioritize=False)
    for significance in (False, True):
        got = hypercom.prioritize_lr(s.lrs.iloc[:0], s.adj, s.inf_mat, s.metadata, significance=significance, seed=1, threads=2,
                                     verbose=False, backend="cpu")[1]
        assert len(got) == 0
        assert list(got.columns) == list(s.lrs.columns) + ["priority"] + (["p", "p_adj"] if significance else [])


def test_stale_priorities_warn(fixture_inputs, tmp_path):
    out = tmp_path / "run"
    os.makedirs(out / "6.priority")
    (out / "6.priority" / "priority.1.csv").write_text("x\n")
    with pytest.warns(UserWarning, match=r"earlier run, which are kept although this run ranks no pairs \(prioritize=False\)") as rec:
        run(fixture_inputs, outdir=str(out), prioritize=False)
    assert rec[0].filename == __file__


def test_warnings_point_at_the_call(fixture_inputs):
    counts, metadata, lrdb = fixture_inputs
    with pytest.warns(UserWarning, match="cells of counts are not in metadata") as rec:
        run(fixture_inputs, metadata=metadata.iloc[1:], prioritize=False)
    assert rec[0].filename == __file__


def test_memory_message_numbers_differ():
    from hypercom import kernel
    K = 1e8
    for memory_gb, words in [(0.5, " but 0.5 GB is available"), (kernel.kernel_memory(K)["memory"] / 1e9 * (1 - 1e-9), "slightly more")]:
        with pytest.raises(MemoryError) as err:
            kernel.kernel_type(K, memory_gb)
        text = str(err.value)
        assert words in text and "give more with the memory_gb argument" in text
        numbers = re.findall(r"([0-9.,]+) GB", text)
        assert len(numbers) == 3 and (numbers[1] != numbers[2] or "slightly more" in text)


def test_readme_quick_start(tmp_path, monkeypatch):
    """The README's quick start runs as written (its scanpy plot when scanpy is installed)"""
    readme = os.path.join(os.path.dirname(__file__), "..", "README.md")
    with open(readme, encoding="utf-8") as fh:
        blocks = re.findall(r"```python\n(.*?)```", fh.read(), flags=re.S)
    monkeypatch.chdir(tmp_path)
    ns = {}
    exec(compile(blocks[0], "README quick start", "exec"), ns)
    assert ns["res"].priority[1]["p"].notna().all() and "thbs1_sdc4_hypercom" in ns["adata"].obs
    assert sorted(os.listdir(tmp_path / "HyperCom" / "6.priority")) == ["priority.1.csv"]
    if len(blocks) > 1:
        pytest.importorskip("scanpy")
        import matplotlib
        matplotlib.use("Agg")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            exec(compile(blocks[1], "README plot", "exec"), ns)
