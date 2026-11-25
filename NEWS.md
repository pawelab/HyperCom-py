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
* **Screening** of background and real pairs with p-values (R's bucket table, so R's bounds and estimates): `exact_priority`.
* **Memory mode** (log-domain integer keys in tiles, 3 passes) when exact scoring does not fit `memory_gb`.
* **Resume**: `resume=True` keeps the pairs scored so far in `outdir/6.priority/cache`.
* **Faster CPU kernel**: values bucketed from a key sample, buckets sorted, ranks by walking them (R's design).
