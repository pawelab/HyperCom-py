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
    species = r"check that lrdb is of the species of counts \(mouse genes like Tgfb1, human like TGFB1\) and that gene names are symbols"
    with pytest.raises(ValueError, match=r"no interaction of lrdb has all its genes expressed .*" + species + " in that case$"):
        run(fixture_inputs, lrdb=hypercom.load_lrdb("human"))
    counts, metadata, lrdb = fixture_inputs
    upper = counts_frame(counts)
    upper.columns = upper.columns.str.upper()
    with pytest.raises(ValueError, match=species + " in that case$"):
        run(fixture_inputs, counts=upper)


def test_ensembl_gene_names(fixture_inputs, want):
    counts, metadata, lrdb = fixture_inputs
    df = counts_frame(counts)
    ids = [f"ENSMUSG{k:011d}" for k in range(df.shape[1])]
    with pytest.raises(ValueError, match=r"symbols in that case; the gene names of counts look like Ensembl IDs: give gene symbols"):
        run(fixture_inputs, counts=df.set_axis(ids, axis=1))
    extra = pd.DataFrame(0.0, index=df.index, columns=ids[:60])
    with pytest.warns(UserWarning, match=r"^60 of the first 1,000 gene names of counts look like Ensembl IDs \(e\.g\. ENSMUSG00000000000\): "
                      "HyperCom matches genes by symbol, so these genes are left out; give gene symbols$"):
        same_priority(run(fixture_inputs, counts=pd.concat([df, extra], axis=1)), want)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        same_priority(run(fixture_inputs, counts=pd.concat([df, extra.iloc[:, :49]], axis=1)), want)
    from hypercom import preprocess
    assert preprocess.looks_ensembl(ids) and not preprocess.looks_ensembl(list(df.columns) + ids[:60])
    assert preprocess.looks_ensembl(["ENSG00000105329"]) and not preprocess.looks_ensembl([])


def test_scaled_counts(fixture_inputs):
    counts, metadata, lrdb = fixture_inputs
    scaled = counts_frame(counts) - 0.5
    with pytest.raises(ValueError, match=r"counts has negative values \(scaled data\?\): give raw or normalized counts"):
        run(fixture_inputs, counts=scaled)


def test_dataframe_and_nan_counts(fixture_inputs, want):
    counts, metadata, lrdb = fixture_inputs
    df = counts_frame(counts)
    same_priority(run(fixture_inputs, counts=df), want)
    nan = df.mask(df == 0)
    from hypercom import preprocess
    lr_genes = set(preprocess.lrdb_genes(preprocess.clean_lrdb(lrdb)))
    n = int(nan.loc[:, [g in lr_genes for g in nan.columns]].isna().to_numpy().sum())
    with pytest.warns(UserWarning, match=rf"^counts has {n} missing values \(NaN\); they are treated as 0 \(gene not expressed in that "
                      r"cell\)$") as rec:
        same_priority(run(fixture_inputs, counts=nan), want)
    assert rec[0].filename == __file__
    same_priority(run(fixture_inputs, counts=np.log1p(df)), want)
    sparse = counts.copy()
    sparse.X = sparse.X.copy()
    sparse.X.data[:5] = np.nan
    n = int(np.isnan(sparse.X.toarray()[:, [g in lr_genes for g in sparse.var_names]]).sum())
    with pytest.warns(UserWarning, match=rf"^counts has {n} missing values \(NaN\)"):
        hypercom.filter_counts(sparse, lrdb)


def test_text_column_in_counts(fixture_inputs):
    counts, metadata, lrdb = fixture_inputs
    df = counts_frame(counts)
    df.insert(0, "celltype", metadata["celltype"].to_numpy())
    with pytest.raises(ValueError, match=r"counts must hold numbers only.*columns with text: celltype"):
        run(fixture_inputs, counts=df)
    repeated = pd.concat([df, df.iloc[:, [1]]], axis=1)
    with pytest.raises(ValueError, match=r"counts must hold numbers only.*columns with text: celltype\. Move"):
        run(fixture_inputs, counts=repeated)
    missing = counts_frame(counts).astype(object)
    missing.iloc[0, 0] = pd.NA
    with pytest.raises(ValueError, match=r"columns that are not of a number type: " + re.escape(str(missing.columns[0])) + r", .*"
                       r"Convert the counts to numbers, e\.g\. counts\.apply\(pd\.to_numeric\)"):
        run(fixture_inputs, counts=missing)
    assert utils.read_counts(missing.apply(pd.to_numeric))[0].shape == missing.shape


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


def test_gene_named_cell_without_expression(fixture_inputs):
    """A cell that expresses no gene of the hypergraph is not a node, so its name may be a gene's (plate wells like C3), and so may a
    cell's named like a gene of lrdb that no cell expresses: both run as with other names"""
    counts, metadata, lrdb = fixture_inputs
    df = counts_frame(counts)
    df.iloc[0] = 0.0
    want = run(fixture_inputs, counts=df).priority[1]
    renamed = df.rename(index={df.index[0]: "Thbs1"})
    md = metadata.rename(index={df.index[0]: "Thbs1"})
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        same_priority(run(fixture_inputs, counts=renamed, metadata=md), want)
    lr = hypercom.filter_counts(renamed, lrdb)
    hypercom.generate_hyperedges(lr, hypercom.generate_lrs_table(lr, lrdb))
    kept = set(hypercom.filter_counts(counts, lrdb).var_names)
    unexpressed = [g for g in hypercom.preprocess.lrdb_genes(hypercom.preprocess.clean_lrdb(lrdb)) if g not in kept][0]
    name = counts.obs_names[1]
    want = run(fixture_inputs).priority[1]
    same_priority(run(fixture_inputs, counts=counts_frame(counts).rename(index={name: unexpressed}),
                      metadata=metadata.rename(index={name: unexpressed})), want)


def test_duplicate_names_of_cells_left_out(fixture_inputs):
    """Cells of counts that metadata leaves out are not checked for duplicate names: they are left out, with a warning"""
    counts, metadata, lrdb = fixture_inputs
    df = counts_frame(counts)
    dup = pd.concat([df, df.iloc[:2].set_axis(["extra", "extra"], axis=0)])
    with pytest.warns(UserWarning, match="^2 cells of counts are not in metadata and are left out$"):
        same_priority(run(fixture_inputs, counts=dup), run(fixture_inputs).priority[1])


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
    res = hypercom.run_anndata(backed, lrdb, sample="sample", group="condition", outdir=None, threads=2, verbose=False, backend="cpu")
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
    """As R: the numbers get more digits while the estimate and the budget would print alike"""
    from hypercom import memory
    K = 1e8
    need = memory.kernel_memory(K)["memory"]
    for memory_gb, words in [(0.5, " but 0.5 GB is available"), (need / 1e9 * (1 - 1e-5), f" but {need / 1e9 * (1 - 1e-5):.6g} GB is available")]:
        with pytest.raises(MemoryError) as err:
            memory.kernel_type(K, memory_gb)
        text = str(err.value)
        assert words in text and "give more with the memory_gb argument" in text
        numbers = re.findall(r"([0-9.,]+) GB", text)
        assert len(set(numbers)) == len(numbers)


def test_memory_checked_only_when_ranking(fixture_inputs):
    """As R: prioritize=False skips the memory check of the pair scoring; a full influence matrix's stop names inf_mat_method"""
    run(fixture_inputs, memory_gb=0.001, prioritize=False)
    with pytest.raises(MemoryError, match=r"but 0\.001 GB is available"):
        run(fixture_inputs, memory_gb=0.001)
    with pytest.raises(MemoryError, match=r"memory mode needs an influence matrix kept as its factors, made by inf_mat_method=\"woodbury\""):
        run(fixture_inputs, memory_gb=0.001, inf_mat_method="lu")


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


def test_sample_of_cells_left_out_of_the_graph(fixture_inputs, want):
    """A sample whose only cells in the graph are not connected to the rest of the hypergraph does not stop the run before any file is
    written: these cells are left out (with a warning) before the sample sizes are checked, as generate_metadata does"""
    counts, metadata, lrdb = fixture_inputs
    df = counts_frame(counts)
    df["Fakel"] = 0.0
    df["Faker"] = 0.0
    lonely = pd.DataFrame(0.0, index=["lonely"], columns=df.columns)
    lonely[["Fakel", "Faker"]] = 1.0
    fake = pd.DataFrame({lrdb.columns[0]: ["FAKEL_FAKER"], "ligand": ["Fakel"], "r1": ["Faker"]})
    lr = pd.concat([lrdb, fake], ignore_index=True)
    md = pd.concat([metadata, pd.DataFrame({"sample": ["alone"], "condition": ["TAC"]}, index=["lonely"])])
    with pytest.warns(UserWarning, match="^1 cells and 2 genes are not connected to the rest of the hypergraph and are left out$"):
        same_priority(run(fixture_inputs, counts=pd.concat([df, lonely]), metadata=md, lrdb=lr), want)


def test_swapped_adj_and_inf_mat(fixture_inputs):
    s = run(fixture_inputs, prioritize=False)
    with pytest.raises(TypeError, match=r"adj and inf_mat are swapped: .*prioritize_lr\(lrs, adj, inf_mat, metadata\)"):
        hypercom.prioritize_lr(s.lrs, s.inf_mat, s.adj, s.metadata, verbose=False)
    with pytest.raises(TypeError, match="adj must be an Adjacency from generate_adjacency_matrix, not a DataFrame"):
        hypercom.prioritize_lr(s.lrs, s.lrs, s.inf_mat, s.metadata, verbose=False)
    with pytest.raises(TypeError, match="inf_mat must be an influence matrix from generate_inf_mat .*, not an Adjacency"):
        hypercom.prioritize_lr(s.lrs, s.adj, s.adj, s.metadata, verbose=False)
    with pytest.raises(TypeError, match="inf_mat must be an influence matrix from generate_inf_mat .*, not an Adjacency"):
        hypercom.score_hypercom(s.adj, s.metadata, "Thbs1", "Sdc4")


class FakeSpatialData:
    """What a SpatialData shows HyperCom: tables of cells keyed by name (spatialdata is not imported)"""

    def __init__(self, tables):
        self.tables = tables


def test_spatialdata_and_paths_named(fixture_inputs, tmp_path):
    """A SpatialData or a file path given for the data stops with the line that reads it; the SpatialData's table runs"""
    counts, metadata, lrdb = fixture_inputs
    adata = anndata.AnnData(X=counts.X.copy(), obs=metadata.copy(), var=counts.var.copy())
    sdata = FakeSpatialData({"table": adata})
    for call in (lambda: hypercom.run_anndata(sdata, lrdb), lambda: hypercom.run(lrdb, sdata)):
        with pytest.raises(TypeError, match=r"is a SpatialData; HyperCom reads its table of cells .*: "
                                            r'hypercom\.run_anndata\(sdata\.tables\["table"\], lrdb, \.\.\.\)$'):
            call()
    with pytest.raises(TypeError, match=r'sdata\.tables\["table"\].*; its tables: cells, table$'):
        hypercom.run_anndata(FakeSpatialData({"cells": adata, "table": adata}), lrdb)
    res = hypercom.run_anndata(sdata.tables["table"], lrdb, sample="sample", group="condition", outdir=None, threads=2, verbose=False,
                               backend="cpu", prioritize=False)
    assert res.priority is None and len(res.lrs) > 0
    for path, fix in [("data/x.h5ad", r"adata = anndata\.read_h5ad\('data/x\.h5ad'\)"),
                      ("filtered_feature_bc_matrix.h5", r"adata = scanpy\.read_10x_h5\('filtered_feature_bc_matrix\.h5'\)"),
                      (str(tmp_path), r"adata = scanpy\.read_10x_mtx\("),
                      ("run/matrix.mtx.gz", r"adata = scanpy\.read_10x_mtx\('run'\)"),
                      ("counts.csv", r"counts = pandas\.read_csv\('counts\.csv', index_col=0\)"),
                      ("seurat.rds", r"write it from R as an \.h5ad file")]:
        with pytest.raises(TypeError, match=r"^adata is a file path, not data: read it first, " + fix):
            hypercom.run_anndata(path, lrdb)
    with pytest.raises(TypeError, match=r"^counts is a file path, not data: read it first, adata = anndata\.read_h5ad"):
        hypercom.run(lrdb, tmp_path / "x.h5ad")

def test_wrong_objects_named(fixture_inputs):
    counts, metadata, lrdb = fixture_inputs
    adata = anndata.AnnData(X=counts.X.copy(), obs=metadata.copy(), var=counts.var.copy())
    with pytest.raises(TypeError, match=r"adata must be an AnnData .*, not a DataFrame: the order is run_anndata\(adata, lrdb, \.\.\.\)"):
        hypercom.run_anndata(lrdb, adata)
    with pytest.raises(TypeError, match=r"not a DataFrame; for counts and metadata as dataframes use hypercom\.run"):
        hypercom.run_anndata(counts_frame(counts), lrdb)
    lr_counts = hypercom.filter_counts(adata, lrdb)
    with pytest.raises(TypeError, match="hyperedges must be a dataframe from generate_hyperedges .*, not an AnnData"):
        hypercom.generate_adjacency_matrix(lr_counts)
    with pytest.raises(TypeError, match="counts must be an AnnData from filter_counts, not a DataFrame"):
        hypercom.generate_lrs_table(counts_frame(counts), lrdb)
    lrs = hypercom.generate_lrs_table(lr_counts, lrdb)
    with pytest.raises(TypeError, match="counts must be an AnnData from filter_counts, not a DataFrame"):
        hypercom.generate_hyperedges(counts_frame(counts), lrs)
    with pytest.raises(ValueError, match=r"lrdb must be a dataframe .*, not a str"):
        hypercom.filter_counts(adata, "mouse")
    s = run(fixture_inputs, prioritize=False).score("Thbs1", "Sdc4")
    with pytest.raises(TypeError, match=r"adata and scores are swapped: the order is add_scores\(adata, scores, key=\.\.\.\)"):
        hypercom.add_scores(s, adata, key="x")
    with pytest.raises(ValueError, match="scores has no column cell"):
        hypercom.add_scores(adata, s.drop(columns="cell"))
    with pytest.raises(ValueError, match="not columns of scores: nope"):
        hypercom.add_scores(adata, s, columns=["nope"])
    with pytest.raises(TypeError, match="counts must be an AnnData or a pandas DataFrame .*, not a ndarray"):
        hypercom.filter_counts(counts.X.toarray(), lrdb)


def test_long_lists_in_messages(fixture_inputs):
    counts, metadata, lrdb = fixture_inputs
    assert utils.name_list(range(3)) == "0, 1, 2"
    assert utils.name_list(range(25)) == "0, 1, 2, 3, 4, 5, 6, 7, 8, 9, ... (25 in all)"
    with pytest.raises(ValueError, match=r"remove the cells of: [^,]+(, [^,]+){9}, \.\.\. \([0-9]+ in all\)$") as err:
        run(fixture_inputs, sample="UMAP_1")
    assert len(str(err.value)) < 600


def test_warning_points_past_similar_folder_names(tmp_path, monkeypatch):
    """utils.warn skips the frames of the package folder only, not of a folder whose name starts like it (hypercom_scripts)"""
    package = tmp_path / "hypercom"
    monkeypatch.setattr(utils, "PACKAGE_DIR", str(package))
    assert utils.in_package(str(package / "pipeline.py")) and utils.in_package(str(package / "sub" / "x.py"))
    assert not utils.in_package(str(tmp_path / "hypercom_scripts" / "run.py"))
    user = str(tmp_path / "hypercom_scripts" / "run.py")
    with pytest.warns(UserWarning, match="^x$") as rec:
        exec(compile("utils.warn('x')", user, "exec"), {"utils": utils})
    assert rec[0].filename == user


def test_empty_weights(fixture_inputs):
    with pytest.raises(ValueError, match=r"^weights is empty: give at least one weight of at least 0, e\.g\. weights=1 or \[1, 0\.5\]$"):
        run(fixture_inputs, weights=[])


def test_memory_message_says_what_helps():
    """When most of the estimate is the fixed base, only more memory helps; else splitting the samples does too"""
    from hypercom import memory
    with pytest.raises(MemoryError) as err:
        memory.kernel_type(1e6, 0.5)
    text = str(err.value)
    assert "give more with the memory_gb argument (most of the estimate is a fixed base of about 1.07 GB" in text
    assert "split" not in text
    with pytest.raises(MemoryError) as err:
        memory.kernel_type(1e10, 1)
    assert "give more with the memory_gb argument, or split the cells into more samples" in str(err.value)


def test_run_anndata_says_it_reads_raw(fixture_inputs, capsys):
    counts, metadata, lrdb = fixture_inputs
    adata = anndata.AnnData(X=counts.X.toarray(), obs=metadata.copy(), var=counts.var.copy())
    adata.raw = adata.copy()
    adata.X = adata.X - 1.0
    hypercom.run_anndata(adata, lrdb, sample="sample", group="condition", outdir=None, threads=2, backend="cpu", prioritize=False)
    assert "Counts read from adata.raw: X has negative values (scaled)" in capsys.readouterr().out
    hypercom.run_anndata(adata, lrdb, sample="sample", group="condition", outdir=None, threads=2, backend="cpu", prioritize=False,
                        verbose=False)
    assert capsys.readouterr().out == ""


def test_gpu_without_compiler_says_what_to_install(fixture_inputs, want, monkeypatch):
    """CuPy installed without NVIDIA's compiler and headers (pip install cupy-cuda12x alone): backend="gpu" stops naming the install
    line, "auto" runs on the CPU with one warning per process"""
    from hypercom import kernel_gpu
    from hypercom import score
    why = f"CuPy cannot compile the GPU kernels (RuntimeError: ...); without a CUDA toolkit, {kernel_gpu.INSTALL} adds NVIDIA's compiler"
    monkeypatch.setattr(kernel_gpu, "_status", [(False, why)])
    monkeypatch.setattr(kernel_gpu, "cp", object())
    monkeypatch.setattr(score, "_told_cpu", [])
    with pytest.raises(RuntimeError, match=re.escape("cupy-cuda12x[ctk]")):
        run(fixture_inputs, backend="gpu")
    with pytest.warns(UserWarning, match="the GPU is not used: CuPy cannot compile") as caught:
        res = run(fixture_inputs, backend="auto")
    assert len([w for w in caught if "GPU is not used" in str(w.message)]) == 1
    same_priority(res, want)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        run(fixture_inputs, backend="auto")


def test_gpu_check_on_a_non_ascii_path(tmp_path, monkeypatch):
    """The GPU's kernel headers in a folder named with é: under Windows NVRTC cannot open them, so the check says so and names the
    folder (and "auto" then runs on the CPU) instead of passing and the run failing at its first kernel"""
    import shutil
    import sys
    from hypercom import kernel_gpu
    if not kernel_gpu.gpu_status()[0]:
        pytest.skip("no GPU")
    cuda_dir = str(tmp_path / "cuda_é")
    shutil.copytree(kernel_gpu.CUDA_DIR, cuda_dir)
    monkeypatch.setattr(kernel_gpu, "CUDA_DIR", cuda_dir)
    ok, why = kernel_gpu.check_gpu()
    assert ok or why.startswith(f"NVIDIA's compiler cannot open the GPU kernels' header files in {cuda_dir}")
    assert not ok or sys.platform != "win32"


def test_gpu_check_when_cupy_missing(monkeypatch):
    from hypercom import kernel_gpu
    monkeypatch.setattr(kernel_gpu, "cp", None)
    assert kernel_gpu.check_gpu() == (False, f"CuPy is not installed ({kernel_gpu.INSTALL})")
