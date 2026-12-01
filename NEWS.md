# hypercom 0.2.0 (development)

Follows R HyperCom 0.3.2 (`52d3880`) and gives its results bit for bit: graph steps, influence matrix, cell scores, p-values,
p_adj and order (priorities to the last bit, but for R's exp rounding 1 in ~2,000 of them 1 ulp apart).

* **Pythonic API.** `hypercom.run()` (was `HyperCom()`), `hypercom.run_scanpy()` for scanpy's AnnData (counts from a layer,
  `adata.raw` or X; results in `adata.uns`), `add_scores()` puts cell scores in `adata.obs`; `generate_inf_mat`, `inf_mat`,
  `inf_mat_method`; options after the data arguments are keyword-only; `run()` returns a `HyperComResult` (`res.priority[1]`,
  `res.score(...)`); `weights` takes one number or several; priority tables keyed by weight.
* **R 0.3.x behaviour.** `sample` and `metadata` optional; `prioritize=False`; `outdir=None`; cells and genes outside the largest
  connected part of the hypergraph are left out with a warning; lrdb checks (`clean_lrdb`); checks of labels and memory before any
  file is written; kept number and boolean metadata columns get NaN on gene rows; R 0.3.1's `load_lrdb("human")` fixes; integer
  rank sums divided once.
* **The kernels are R's C++** (2026-11-29): grid scoring, screening, the woodbury influence steps and memory mode's tiles come from
  the shared core of the R package (`csrc/core`, vendored from `pawelab/hypercom-core`), built as the extension `hypercom._core`
  (nanobind, scikit-build-core). R and Python run the same source, so the same scores on the same computer by construction. **numba
  is no longer used** (nor `OMP_WAIT_POLICY`); installing from source needs a C++ compiler, wheels are built in GitHub Actions.
  Memory mode always ranks in 3 passes, as R (no longer 1-3 by `memory_gb`). Results unchanged.
* **CPU memory mode ~20% faster, exact scoring ~7%** (2026-12-01, the shared core's CPU kernels): each stored tile read once for both
  cells of a pair when screening, smaller pieces of each grid shared out among the threads, each memory-mode pass looking up only
  its own entries. Results identical to the last bit; peak memory unchanged. The GPU kernels are unchanged.
* **Screening** of background and real pairs with p-values (R's bucket table, so R's bounds and estimates): `exact_priority`.
* **Memory mode** (log-domain integer keys in tiles, 3 passes) when exact scoring does not fit `memory_gb`.
* **Resume**: `resume=True` keeps the pairs scored so far in `outdir/6.priority/cache`.
* **R's speed on the CPU**: R's team kernel for big grids (equal-count buckets, 2-byte bucket ids, 6-byte keys written with
  non-temporal stores, buckets ranked in place in cache, sums in position order) in numba, chunks of equal entries taken
  dynamically, idle threads sleeping (`OMP_WAIT_POLICY=PASSIVE` unless set): 20k cells exact 58 s (R 57-63 s, before 122 s), 18 bytes
  per pair (R 16). Memory mode on the same kernel, in as few passes as `memory_gb` allows (1-3; 20k cells at 3 GB: 109 s, R 96 s,
  before 312 s); screening in the same chunks.
* **Full GPU backend**: exact scoring (keys sorted with their positions, ranks added from sorted order), screening and memory mode on
  the GPU, the CPU's integer sums, so the same results: 20k cells exact 15 s, memory mode 25 s, with p-values 59 s.
* **GPU parameters from the card** (compute capability 8.0 or newer, RTX 30 series / A100 on): shared-memory bucket tables in whole
  32 KB steps of a block's shared memory (96 KB on RTX 30-50 cards, as tuned on the RTX 5070 Ti; 160 KB A100, 224 KB H100), L2
  slices half the L2 cache; older cards run on the CPU.
* **Memory mode on the GPU when exact scoring would not fit the card**: with the GPU backend, memory mode is chosen when its tiles
  fit on the card and the exact F blocks do not, even when host memory allows exact scoring (F would stream over PCIe for every
  pass). 100k cells in one sample on an A100 80 GB: 24.6 min against 57.4; 50k on an RTX 5070 Ti 16 GB: 4.5 min against 12.5.
  Order, p-values, p_adj and calls the same; priorities as in memory mode (estimated within ~1e-9 unless `exact_priority=True`).
  `HYPERCOM_GPU_MEMORY_MODE=0` keeps exact scoring.
