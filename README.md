# hypercom (Python)

Python port of [HyperCom](https://github.com/pawelab/HyperCom), a hypergraph method for cell-resolved cell-cell communication
(Moy and Przytycki, 2026, doi:10.64898/2026.09.30.755742), for scanpy / AnnData users. It follows R HyperCom 0.3.2 and gives its
results: the same scores, p-values and ranking, bit for bit. Status: development version, not released.

## Install

| how | command |
|---|---|
| a wheel (Windows x64, Linux x86-64 / aarch64, macOS; Python 3.10+) from a release of this repository | `pip install hypercom-<version>-<tag>.whl` |
| from source (needs a C++17 compiler: MSVC, GCC or clang) | `pip install .` in a clone |
| with the GPU backend | add `cupy-cuda12x`, or `pip install ".[gpu]"` |

The kernels are R HyperCom's C++, shared with the R package (`csrc/core`, from `pawelab/hypercom-core`). Building from source on
Windows uses MSVC, whose code for the kernels is ~7% slower; the wheels are built with clang-cl. For the same speed from source, add
Visual Studio's "C++ Clang tools" and set `CMAKE_GENERATOR_TOOLSET=ClangCL` before `pip install .` (`hypercom._core.COMPILER` shows
which compiler built yours).

## Run it

```python
import scanpy as sc
import hypercom

adata = hypercom.load_example()                      # or your own AnnData
lrdb = hypercom.load_lrdb("mouse")                   # or "human"
res = hypercom.run_scanpy(adata, lrdb, sample="sample", group="condition", significance=True, seed=1)

res.priority[1].head()                               # pairs ranked by priority, with p and p_adj
scores = res.score("Thbs1", "Sdc4")                  # every cell as sender and receiver of one pair
hypercom.add_scores(adata, scores, key="thbs1_sdc4")
sc.pl.umap(adata, color="thbs1_sdc4_hypercom")       # needs a UMAP in adata
```

- **Counts**: raw or log-normalized; HyperCom only uses whether a gene is above 0 in a cell. `run_scanpy` reads `layer=` if given,
  else `adata.raw` when X is scaled or subset to highly variable genes, else X. Scaled data (negative values) stops.
- **sample**: cells are compared only within their sample. Leave it out for one sample. **group** (e.g. condition) feeds the
  purity term; leave it out for one group.
- Results are in `res` and `adata.uns["hypercom"]`, and written to `outdir` ("HyperCom"; `outdir=None` writes nothing).

## Options

| argument | default | what it does |
|---|---|---|
| `weights` | `1` | weight of the fraction of cells expressing a pair; several give one table each (`res.priority[0.5]`) |
| `significance`, `seed` | `False`, `None` | p-values from 1000 background pairs |
| `exact_priority` | `False` | with p-values, score every pair fully (default: screened, same p-values and order, priorities ~1e-9) |
| `threads` | one per physical core | results do not depend on it |
| `memory_gb` | 90% of RAM | above it, big samples are scored in memory mode (5.5-11 B per cell pair, ~1e-11 from exact) |
| `resume` | `True` | a stopped run continues from `outdir/6.priority/cache` when run again |
| `prioritize` | `True` | `False` stops after the influence matrix, for `res.score(...)` on chosen pairs |
| `backend` | `"auto"` | `"auto"`: the GPU when CuPy works and the pairs of cells within samples number 2^20 or more (one sample of 1,024 cells), else the CPU; `"gpu"` / `"cpu"` force one (NVIDIA, compute capability 8.0 or newer, `pip install hypercom[gpu]`). Same results either way |

Time and memory grow with the square of the cells per sample: 1,000 cells take seconds; 20,000 cells in samples of 10k/6.7k/3.3k
about 1 min on 16 threads, as R, or 4-5 s on a GPU (RTX 5070 Ti; p-values ~23 s) (exact scoring needs ~18 bytes per pair of cells in the same sample; R 16).

## Steps

`run` chains `filter_counts`, `generate_lrs_table`, `generate_hyperedges`, `generate_adjacency_matrix`, `generate_inf_mat`,
`generate_metadata` and `prioritize_lr`; each can be called alone. `run(lrdb, counts, metadata)` takes a cell x gene AnnData or
dataframe and a metadata dataframe (both optional beyond counts).

## Coming from R

| R | Python |
|---|---|
| `HyperCom()`, `HyperCom_seurat()`, `HyperCom_sce()` | `hypercom.run()`, `hypercom.run_scanpy()` |
| `res$priority[["1"]]`, `res$infMat` | `res.priority[1]`, `res.inf_mat` |
| `generate_infMat()`, `infmat.method` | `generate_inf_mat()`, `inf_mat_method` |
| `exact.priority`, `memory.gb` | `exact_priority`, `memory_gb` |
| columns `p.adj`, `pct.min` | `p_adj`, `pct_min` |
| `cellchat.mm.lrdb`, `alexanian2021.counts` | `load_lrdb("mouse")`, `load_example()` |
| gene x cell counts | cell x gene (AnnData) |
| files `.rds` | `.h5ad`, `.npz`, `.csv` |

Differences: the background pairs of the p-values come from numpy's random numbers, so with the same `seed` the p-values differ
from R's by sampling only (pass R's pairs as `prioritize_lr(..., background=)` to get R's exactly). A stopped R run cannot be resumed
in Python or the reverse.
