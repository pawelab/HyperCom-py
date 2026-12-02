# hypercom 0.2.0

First version of the Python port of the R package HyperCom: the same method and results as R HyperCom 0.3.3.

* **API.** `hypercom.run()` runs the whole pipeline on counts (AnnData or a DataFrame, cells as rows) and cell metadata;
  `hypercom.run_anndata()` runs it on an AnnData as scanpy keeps it (counts from a layer, `adata.raw` or X; results also in
  `adata.uns`; scanpy itself is needed only for plots); `add_scores()` puts cell scores into `adata.obs`. `run()` returns a
  `HyperComResult` (`res.priority[1]`, `res.score(...)`). The steps `filter_counts`, `generate_lrs_table`, `generate_hyperedges`,
  `generate_adjacency_matrix`, `generate_inf_mat`, `generate_metadata`, `prioritize_lr` and `score_hypercom` can be run one by one;
  they write a file only when given `outfile` / `outdir`.
* **Same results as R.** The scoring, screening and influence kernels are the R package's C++ code (the shared core), compiled into
  the extension `hypercom._core`: started from the same influence matrix, scores, priorities, p-values and order equal R's to the
  last bit, on x86-64 and arm64 (Apple silicon) alike.
* **The influence matrix is R's to the bit.** The inverse of woodbury's hyperedge matrix is the shared core's too (no LAPACK), so
  R and Python make the same matrix on every computer and BLAS (R 0.3.2's, made with LAPACK, differs in the last bits).
* **R 0.3.x features:** optional `sample` and metadata, `prioritize=False`, p-values with screening (`exact_priority` for exact
  priorities), memory mode when exact scoring does not fit `memory_gb`, `resume` from `<outdir>/6.priority/cache`, cells and genes
  outside the largest connected part of the hypergraph left out with a warning.
* **GPU backend** (optional, CuPy, NVIDIA compute capability 8.0 or newer): the same results as the CPU; `backend="auto"` uses it for
  big data. Installed with `pip install "cupy-cuda12x[ctk]"` (CuPy and NVIDIA's CUDA compiler as pip packages, no CUDA toolkit).
  Whether the GPU can run is checked once by compiling a small kernel; `backend="gpu"` stops naming what is missing, `"auto"` then
  runs on the CPU with one line.
* **Input checks before any file is written**, each saying what to do: transposed counts, scaled (negative) counts, a database of
  another species, duplicate cell or metadata row names, cells named like genes, text columns in a counts table, missing sample or
  group labels, samples of one cell, a SpatialData or a file path given for the data, and every argument (`seed`, `threads`, `layer`,
  `outdir`, ...). Steps given each other's objects (e.g. `adj` and `inf_mat` swapped) say so. Missing (NaN) counts count as 0, with a
  warning; gene names that look like Ensembl IDs are named in the message or a warning; long lists in messages show their first 10
  names.
