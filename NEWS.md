# hypercom 0.3.3

Fixes the GPU check on Windows when the Python environment's folder path has a letter beyond plain ASCII (such as an accent). Results
are unchanged. The version number now matches the R package HyperCom 0.3.3, which has the same method and results.

* **A folder path with an accent no longer stops the run.** NVIDIA's compiler cannot open files under such a path on Windows. 0.2.1
  still reported the GPU as ready; then `backend="auto"` stopped at the first GPU kernel with CuPy's "cannot open source file".
  Now `hypercom.kernel_gpu.gpu_status()` names the folder and says to move the environment. `backend="auto"` runs on the CPU with
  that warning, and `backend="gpu"` stops with it.

# hypercom 0.2.1

Fixes the GPU running out of memory on large data. The CPU is unchanged. On the GPU, results are byte-identical to 0.2.0's
memory mode. Where 0.2.0 used exact scoring with its F in host memory, 0.2.1 uses memory mode: same order and p-values, priorities
within about 1e-8 (`exact_priority=True` scores every pair fully).

* **No more out-of-memory errors on large data on the GPU.** 0.2.0 stopped with CuPy's out-of-memory error at about 58,000 cells
  and more on a 16 GB card, and at 200,000 cells on an H200. Screening now runs in batches, and GPU memory is sized from what
  is really free. 60,000 cells now run on a 16 GB card (598 s), and 194,473 cells on one H200 (1 h 46 min).
* **The GPU uses more of large cards:** up to 90 % of the card and leaves at least 3 GiB free (for example 126 GiB of an H200).
* **If the card still runs out**, the influence values move to host memory and scoring goes on, slower, with the same results.
* **Memory mode is used on the GPU whenever exact scoring does not fit on the card**, because it is faster there.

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
