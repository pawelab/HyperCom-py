# hypercom (Python)

- **What it does:** finds which ligand-receptor pairs drive cell-cell communication in single-cell RNA-seq data, and scores every
  single cell as a sender and receiver of each pair.
- **How:** cells and genes form a hypergraph; a random walk on it measures how strongly each cell reaches each gene.
- **What it is:** the Python version of the R package [HyperCom](https://github.com/pawelab/HyperCom) (Moy and Przytycki, 2026,
  doi:10.64898/2026.09.30.755742), for AnnData / scanpy users. Same method, same results.
- **Optional GPU acceleration:** on an NVIDIA GPU, scoring is about **10× faster** than on 16 CPU threads (11-17× on 20,000 cells,
  [table](#options)). Python only; the same results as the CPU.

Status: development version (0.2.0.dev0), not yet on PyPI.

## Install

> **Using R?** Install the R package [HyperCom](https://github.com/pawelab/HyperCom#install) instead: the same method and results,
> from a Seurat object, a SingleCellExperiment or a counts matrix. The GPU backend is in Python only.

Python 3.10 or newer.

| how | command | needs |
|---|---|---|
| a wheel from the [Releases page](https://github.com/pawelab/HyperCom-py/releases) (Windows, Linux, macOS) | `pip install hypercom-<version>-<tag>.whl` | the wheel of your Python: `cp310` for 3.10, `cp311` for 3.11, `cp312-abi3` for 3.12 or newer (`python --version` tells) |
| from GitHub | `pip install "hypercom @ git+https://github.com/pawelab/HyperCom-py"` | a C++17 compiler (Visual Studio Build Tools on Windows, `build-essential` on Linux, Xcode command line tools on macOS) |
| scanpy (optional) | `pip install scanpy` | only for the plots and the 10x readers below: HyperCom itself reads an AnnData |
| the GPU backend (optional, about 10× faster) | `pip install "cupy-cuda12x[ctk]"` | an NVIDIA GPU of compute capability 8.0 or newer (RTX 30 series, A100 or newer) and its driver; no CUDA toolkit |

From a clone, `pip install ".[scanpy]"` or `pip install ".[gpu]"` adds the extras.

About the GPU install:
- `[ctk]` matters: it adds NVIDIA's CUDA compiler (NVRTC) and headers as pip packages, about 2.3 GB. HyperCom builds its GPU kernels
  at run time, so `cupy-cuda12x` alone cannot run them. A CUDA 12 toolkit installed on its own works too.
- CuPy may warn "CUDA path could not be detected" when it is imported; with `[ctk]` that is harmless.
- The NVIDIA driver must support CUDA 12: version 527.41 or newer on Windows, 525.60.13 on Linux (NVIDIA's minimums, not tested here;
  tested with 621).
- The first GPU run compiles the kernels (15 to 30 seconds); later runs load them from CuPy's cache.
- On Windows, keep the Python environment in a folder whose path has only plain (ASCII) letters: the CUDA compiler fails on others.
- `hypercom.kernel_gpu.gpu_status()` says whether the GPU can run and, if not, what is missing. `backend="auto"` then runs on the CPU
  with one line saying why.

## Quick start

On the bundled example: 1,000 mouse heart cells, two conditions (SHAM, TAC). Takes under a minute.

```python
import hypercom

adata = hypercom.load_example()                      # an AnnData: log-normalized counts, metadata in adata.obs
lrdb = hypercom.load_lrdb("mouse")                   # CellChat ligand-receptor pairs; "human" for human data

res = hypercom.run_anndata(adata, lrdb, sample="sample", group="condition", significance=True, seed=1)

print(res.priority[1].head())                        # pairs ranked by priority, with p and p_adj
scores = res.score("Thbs1", "Sdc4")                  # every cell as sender and receiver of one pair
hypercom.add_scores(adata, scores, key="thbs1_sdc4") # into adata.obs, e.g. adata.obs["thbs1_sdc4_hypercom"]
```

The results are also written to the folder `HyperCom` (`outdir=None` writes nothing). With scanpy installed, plot the cell scores:

```python
import scanpy as sc

sc.pl.umap(adata, color="thbs1_sdc4_hypercom", cmap="coolwarm", vcenter=0)   # senders < 0 < receivers
```

A full walk-through, with outputs, is the notebook [docs/tutorial.ipynb](docs/tutorial.ipynb).

## Your data

HyperCom takes an AnnData: cells as rows, `adata.obs_names` = cell names, `adata.var_names` = gene symbols, sample and group columns
in `adata.obs`. One line gets it from the usual formats (`import anndata`, `import scanpy as sc`):

| your data | in Python |
|---|---|
| 10x Cell Ranger folder (`matrix.mtx.gz`, `features.tsv.gz`, `barcodes.tsv.gz`) | `adata = sc.read_10x_mtx(folder)` |
| 10x `.h5` file | `adata = sc.read_10x_h5(file)` |
| `.h5ad` file | `adata = anndata.read_h5ad(file)` |
| SpatialData (Xenium, CosMx, MERFISH, Visium through spatialdata-io) | `hypercom.run_anndata(sdata.tables["table"], lrdb, ...)` |
| Seurat or SingleCellExperiment in R | in R: `zellkonverter::writeH5AD(Seurat::as.SingleCellExperiment(obj), "obj.h5ad")` (Bioconductor; for an SCE drop `as.SingleCellExperiment`; the first call installs its own Python, a few minutes), then `anndata.read_h5ad` |
| a counts table, cells as rows | `counts = pandas.read_csv(file, index_col=0)`, then `hypercom.run(lrdb, counts, metadata)` |

- **Several samples** read one by one: `adata = anndata.concat({"s1": a1, "s2": a2}, label="sample", index_unique="-")` adds the
  `sample` column and keeps cell names unique.
- **Imaging panels** (Xenium, CosMx, MERFISH; a few hundred genes): many ligand-receptor pairs drop out because their genes are not
  measured. `run_anndata` prints how many interactions of `lrdb` have all their genes expressed. Not tested here on such a panel.

## Inputs

| input | what it must be |
|---|---|
| counts | raw or log-normalized, **not scaled** (no negative values): HyperCom only uses whether a gene is above 0 in a cell (missing values count as 0, with a warning). `run_anndata` reads `layer=` if given, else `adata.raw` when X is scaled or holds only highly variable genes (it says so), else X |
| gene names | symbols of the species of `lrdb`, in its case (`Tgfb1` for mouse, `TGFB1` for human), not Ensembl IDs |
| cell names | unique (when merging samples, prefix barcodes with the sample) and different from gene names |
| `sample` | column of `adata.obs`; cells are compared only within their sample, so each sample needs 2 or more cells that express a ligand or receptor gene. Leave it out for one sample |
| `group` | column of `adata.obs`, e.g. condition; feeds the purity term of the priority. Leave it out for one group |
| `lrdb` | `hypercom.load_lrdb("mouse")` (genes like `Tgfb1`) or `"human"` (`TGFB1`), or your own table with columns interaction, ligand, r1, r2, ... |

Without a table of metadata, `hypercom.run(lrdb, counts)` takes counts as an AnnData or a pandas DataFrame (cells as rows).

## Options

| argument | default | what it does |
|---|---|---|
| `significance`, `seed` | `False`, `None` | p-values from 1000 background pairs of random genes; `seed` makes them reproducible |
| `weights` | `1` | weight of the fraction of cells expressing a pair; less favors pairs of fewer cells; several give one table each (`res.priority[0.5]`) |
| `exact_priority` | `False` | with p-values, score every pair fully (the default screens: same p-values and order, priorities within ~1e-9) |
| `keep` | `None` | more `adata.obs` columns to keep in `res.metadata` |
| `threads` | one per physical core | results do not depend on it |
| `memory_gb` | 90% of the computer's memory | when exact scoring needs more, a leaner mode is used (priorities within ~1e-11); on a cluster give the job's memory |
| `resume` | `True` | a stopped run continues from `<outdir>/6.priority/cache` when the same call runs again |
| `prioritize` | `True` | `False` skips ranking the pairs (most of the time), for `res.score(...)` on chosen pairs |
| `outdir` | `"HyperCom"` | folder for the results; `None` writes nothing |
| `backend` | `"auto"` | `"auto"` uses a GPU when CuPy finds one and the data is big enough; `"cpu"` or `"gpu"` to choose. Same results either way |

Time and memory grow with the square of the number of cells **per sample**: 1,000 cells take seconds, 20,000 cells in three
samples about a minute on 16 CPU threads. Exact scoring needs about 20 bytes per pair of cells in the same sample, plus about
1.1 GB.

| Scoring 20,000 cells | 16 CPU threads | GPU | speed-up |
|---|---|---|---|
| exact | 55 s | 4.1 s | 13× |
| with p-values | 241 s | 22 s | 11× |
| memory mode (less memory) | 79 s | 4.7 s | 17× |

<sub>`prioritize_lr` on 104 ligand-receptor pairs (every 10th of the CellChat mouse pairs expressed) for 20,000 cells in three samples,
resampled from a mouse single-cell dataset. Intel i9-12900K (16 threads) vs NVIDIA RTX 5070 Ti (16 GB); the same results on both.</sub>

## Outputs

| in `res` | file in `outdir` | contents |
|---|---|---|
| `res.priority[1]` | `6.priority/priority.1.csv` | pairs ranked by priority: interaction, ligand, receptor subunits r1, r2, ..., priority, and with `significance` p and p_adj |
| `res.score(ligand, receptors)` | | per cell: sender, receiver, dif, avg, max and hypercom (negative for senders, positive for receivers) |
| `res.metadata` | `5.metadata.csv` | cell, sample, group (and `keep` columns) of every node; genes have "gene" |
| `res.inf_mat` | `4.inf_mat.npz` | influence matrix (`hypercom.load_inf_mat`) |
| `res.adj` | `3.adj.npz` | adjacency of the hypergraph (`hypercom.load_adjacency`) |
| `res.lrs` | `1.lrs.csv` | interactions whose genes are all expressed |
| | `0.counts.h5ad`, `2.hyperedges.csv` | counts of the ligand and receptor genes; hyperedges |

`run_anndata` also stores the tables in `adata.uns["hypercom"]` (`adata.write_h5ad()` keeps them), keyed by the weight as text:
`adata.uns["hypercom"]["priority"]["1"]`.

## Coming from R

| R | Python |
|---|---|
| `HyperCom()`, `HyperCom_seurat()`, `HyperCom_sce()` | `hypercom.run()`, `hypercom.run_anndata()` |
| `res$priority[["1"]]`, `res$infMat` | `res.priority[1]`, `res.inf_mat` |
| `score_hypercom(res$infMat, res$metadata, ...)` | `res.score(...)` or `hypercom.score_hypercom(res.inf_mat, res.metadata, ...)` |
| `generate_infMat()`, `infmat.method` | `generate_inf_mat()`, `inf_mat_method` |
| `exact.priority`, `memory.gb` | `exact_priority`, `memory_gb` |
| column `p.adj` | `p_adj` |
| `cellchat.mm.lrdb`, `alexanian2021.counts` | `load_lrdb("mouse")`, `load_example()` |
| gene x cell counts | cell x gene (AnnData) |
| files `.rds` | `.h5ad`, `.npz`, `.csv` |

The steps can be run one by one, as in R: `filter_counts`, `generate_lrs_table`, `generate_hyperedges`, `generate_adjacency_matrix`,
`generate_inf_mat`, `generate_metadata`, `prioritize_lr` (they write no file unless given `outfile` / `outdir`). A run stopped in R
cannot be resumed in Python or the reverse.

## How exact is it?

- **Same as R, given the same influence matrix.** The scoring and screening kernels are the R package's C++ code, compiled into this
  package. Started from R's influence matrix, the scores, priorities, p-values and order are R's to the last bit (the test suite
  checks this against R's outputs).
- **Python's own influence matrix is R's to the bit**: both invert it with the same C++ code, not a LAPACK library (exception: R
  built by GCC on 64-bit ARM Linux fuses multiply-adds, last bits). R HyperCom 0.3.2 used R's LAPACK, so its matrices differ from
  today's in the last bits (about 1e-14).
- **P-values use numpy's random numbers**, so with the same `seed` they differ from R's by sampling. To get R's p-values, pass R's
  background pairs: `hypercom.prioritize_lr(..., background=r_background)`.
- Results do not depend on `threads` or `backend`.

## Help

Report problems at https://github.com/pawelab/HyperCom-py/issues.
