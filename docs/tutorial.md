# HyperCom tutorial (Python)

This tutorial runs HyperCom on 1,000 mouse heart cells and shows how to:

1. check your input,
2. run the whole analysis with one call,
3. read the ranked ligand-receptor pairs,
4. score and plot the cells that send and receive a signal,
5. run large data (time, memory, runs that stop).

The last section runs each step on its own, for those who want to see how HyperCom works. Every code block runs in seconds. The
plots need matplotlib (`pip install scanpy` installs it).

```python
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import hypercom
```

## 1. Check your input

HyperCom needs three inputs. Most failed runs come from one of them, so check them first.

| input | what it must be |
|---|---|
| **Counts** | An AnnData (or a pandas DataFrame) with **cells as rows** and genes as columns: `obs_names` are cell names, `var_names` gene symbols. **No negative values:** raw or normalized counts are fine; scaled data is not. HyperCom only uses whether each gene is above 0 in each cell. |
| **Cell metadata** (optional) | `adata.obs`, or a DataFrame with one row per cell and the cell names as row names. Optionally a **sample** column (library or replicate) and a **group** column (condition). Without them, all cells are one sample and one group. |
| **Ligand-receptor database** | `hypercom.load_lrdb("human")` (genes like `TGFB1`) or `hypercom.load_lrdb("mouse")` (`Tgfb1`). |

Also:

- **Gene names must be symbols** of the database's species, in its case (`Tgfb1` mouse, `TGFB1` human), not Ensembl IDs.
- **Cell names must be unique** and differ from gene names. When you merge samples, add the sample name to each barcode.
- **Cells are compared only within their sample**, so each sample needs at least 2 cells that express a ligand or receptor gene.
- Cells in the counts but not in the metadata are left out, with a warning.

### The example data

A 1,000-cell subset of the heart failure data of [Alexanian et al., 2021](https://doi.org/10.1038/s41586-021-03674-1): hearts after
sham surgery (SHAM) or transverse aortic constriction (TAC), with log-normalized counts.

```python
adata = hypercom.load_example()
print(adata)
print(adata.obs.head())
print(pd.crosstab(adata.obs["sample"], adata.obs["condition"]))
```

```python
fig, ax = plt.subplots(figsize=(6, 4))
for celltype, cells in adata.obs.groupby("celltype", observed=True):
    ax.scatter(cells["UMAP_1"], cells["UMAP_2"], s=2, label=celltype)
ax.set_xlabel("UMAP_1")
ax.set_ylabel("UMAP_2")
ax.legend(markerscale=4, fontsize=6, frameon=False)
plt.show()
```

The data is mouse, so we use the mouse database. Each row is one interaction: its name, the ligand, then the receptor genes (NaN
when the receptor has fewer subunits).

```python
lrdb = hypercom.load_lrdb("mouse")
print(lrdb.shape)
print(lrdb.head(2))
```

## 2. Run HyperCom

One call runs the whole analysis.

- HyperCom uses one thread per physical core (`threads` sets the number).
- `significance=True` adds p-values; `seed` makes them reproducible.
- `prioritize=False` skips ranking the pairs, which takes most of the time, for scoring chosen pairs only (section 4):
  `res.priority` is then None and `6.priority` is not written.

```python
res = hypercom.run_anndata(adata, lrdb, sample="sample", group="condition", significance=True, seed=1,
                          outdir="overview", verbose=False)
```

`run_anndata` reads the counts and metadata from the AnnData. With counts and metadata as separate tables, use
`hypercom.run(lrdb, counts, metadata, sample="sample", group="condition", ...)` with the same options.

`res` holds the results, and they are also saved to `outdir` (`outdir=None` saves nothing):

| file | contents | in `res` |
|---|---|---|
| `0.counts.h5ad` | counts of the ligand and receptor genes | |
| `1.lrs.csv` | interactions whose genes are all expressed | `res.lrs` |
| `2.hyperedges.csv` | hyperedges of the hypergraph | |
| `3.adj.npz` | adjacency matrix (`hypercom.load_adjacency`) | `res.adj` |
| `4.inf_mat.npz` | influence matrix (`hypercom.load_inf_mat`) | `res.inf_mat` |
| `5.metadata.csv` | metadata of cells and genes | `res.metadata` |
| `6.priority/priority.<weight>.csv` | ranked pairs, one file per weight | `res.priority` |

```python
for folder, _, files in os.walk("overview"):
    for f in sorted(files):
        print(os.path.join(folder, f))
```

`run_anndata` also keeps the ranked pairs in `adata.uns["hypercom"]`, so `adata.write_h5ad(...)` saves them with the data.

## 3. Ranked ligand-receptor pairs

`res.priority` has one table per weight, sorted from the highest priority. A pair ranks high when the cells that express its
genes:

- are a large fraction of all cells, and each of its genes is expressed in many cells,
- send or receive the signal strongly,
- split evenly into senders and receivers,
- and, with `group`, concentrate in some groups (here SHAM or TAC).

There is one ranking for the whole dataset, not one per group.

With `significance=True`, the tables also have p-values:

- **p:** the fraction of 1,000 background pairs of random genes that rank at least as high. It moves in steps of 0.001, and 0 means
  none did (report it as p < 0.001). Background pairs that get no priority are left out, with a warning.
- **p_adj:** p with the Benjamini-Hochberg adjustment.
- To save time, pairs are first screened and only the pairs whose rank or p-value is in doubt are scored fully. The other
  priorities are estimates, typically within ~1e-9 of exact; p-values and order are exact. `exact_priority=True` gives exact
  values.

```python
print(res.priority[1][["interaction", "priority", "p", "p_adj"]].head())
```

`weights` sets how much the fraction of cells counts. The default, 1, weighs it like the other terms; smaller values favor pairs
specific to fewer cells. Several weights give one table each (see `prioritize_lr` below).

## 4. Score cells

```python
top = res.priority[1].iloc[0]
top_receptors = [top[c] for c in res.priority[1].columns if c.startswith("r") and c[1:].isdigit() and pd.notna(top[c])]
print(top["interaction"], top["ligand"], top_receptors)
```

`res.score` (or `hypercom.score_hypercom(res.inf_mat, res.metadata, ...)`) scores every cell for the top pair:

- **sender, receiver:** from 0 to 1, how strongly the cell sends or receives the signal, compared with the other cells of its
  sample.
- **dif** = receiver - sender; **avg** is their mean; **max** the larger of the two.
- **hypercom:** one score per cell, negative for senders and positive for receivers.
- **NaN** (rare): the cell has no score, e.g. no path in the hypergraph to the pair's genes.

```python
top_scores = res.score(top["ligand"], top_receptors)
print(top_scores[["cell", "sender", "receiver", "max", "hypercom"]].head())
```

How the scores are made: each pair of cells i and j of a sample gets a score for how strongly cell i reaches the ligand and the
receptor reaches cell j, relative to how strongly i reaches j. These scores are percent-ranked together. A cell's sender score is
its average rank as cell i, and its receiver score its average rank as cell j. hypercom is the sign of dif times the percent rank
of its size among the cells, times avg.

On the UMAP, senders are blue and receivers orange. Cells that express no ligand or receptor gene are not in the hypergraph and
stay grey.

```python
hypercom.add_scores(adata, top_scores, key="top")
fig, ax = plt.subplots(figsize=(6, 4))
scored = adata.obs["top_hypercom"].notna()
ax.scatter(adata.obs.loc[~scored, "UMAP_1"], adata.obs.loc[~scored, "UMAP_2"], s=2, color="grey")
limit = np.nanmax(np.abs(adata.obs["top_hypercom"]))
points = ax.scatter(adata.obs.loc[scored, "UMAP_1"], adata.obs.loc[scored, "UMAP_2"], s=2, c=adata.obs.loc[scored, "top_hypercom"],
                    cmap="PuOr_r", vmin=-limit, vmax=limit)
fig.colorbar(points, label="hypercom")
ax.set_title(top["interaction"])
plt.show()
```

With scanpy, `sc.pl.umap(adata, color="top_hypercom", cmap="PuOr_r", vcenter=0)` draws the same plot (`vcenter=0` centres the
colours, so senders and receivers get opposite colours).

Split by condition: the number of cells with the strongest sender and receiver scores (top 10% of hypercom at each end) in each
group. `res.metadata` comes from `generate_metadata`, which names the column given as `group` (here condition) `group`, and the one
given as `sample` `sample` (without them, every cell's group is "none" and its sample "all").

```python
top_scores = top_scores.merge(res.metadata, on="cell")
low, high = top_scores["hypercom"].quantile([0.1, 0.9])
print("strongest senders:", top_scores.loc[top_scores["hypercom"] <= low, "group"].astype(str).value_counts().to_dict())
print("strongest receivers:", top_scores.loc[top_scores["hypercom"] >= high, "group"].astype(str).value_counts().to_dict())
```

```python
fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
for ax, kind in zip(axes, ["sender", "receiver"]):
    for group, cells in top_scores.groupby(top_scores["group"].astype(str)):
        ax.hist(cells[kind].dropna(), bins=30, alpha=0.5, label=group)
    ax.set_xlabel(kind + " score")
axes[0].legend(frameon=False)
fig.suptitle(top["interaction"])
plt.show()
```

For a receptor complex, give all its subunits; their scores are averaged.

```python
tgfb1_tgfbr = res.score("Tgfb1", ["Tgfbr1", "Tgfbr2"])
print(tgfb1_tgfbr[["cell", "sender", "receiver", "hypercom"]].head())
```

## 5. Large data

### Run time and memory

Time and memory depend on the number of cells **per sample** (they grow with its square), so more samples of the same size cost
little. The data of this tutorial takes seconds; 20,000 cells in three samples about a minute on 16 CPU threads; one sample of
10,000 cells with p-values several minutes. A GPU (`backend="auto"` uses it when CuPy finds one) is several times faster.

- **Pairs:** time also grows with the number of ligand-receptor pairs expressed (about 1,000 here).
- **P-values** (1,000 background pairs) take about two thirds of the time.
- **Cell scores only:** `prioritize=False` skips ranking the pairs, which is almost all of the time. Each `res.score` call then
  takes a while on large data.

### Where the memory goes

- **Scoring the pairs** takes most of the memory: about 20 bytes for every pair of cells in the same sample, plus about 1.1 GB for
  the rest of the run. The number of such pairs is the sum over samples of the squared number of cells, so before a run you can
  estimate the memory in GB (an upper bound: only cells that express a ligand or receptor gene count):

```python
sizes = adata.obs["sample"].value_counts().to_numpy()
print(f"about {(sizes.astype(float) ** 2).sum() * 20 / 1e9 + 1.1:.2f} GB")
```

- **The influence matrix** is kept, with the default `inf_mat_method="woodbury"`, as smaller pieces from which any entry can be
  computed, so its memory grows with the number of cells, not its square.

### Fitting the memory

- **Automatic.** Before scoring, HyperCom compares its estimate with `memory_gb` (default: 90% of the computer's memory, or of a
  container's or cluster job's limit on Linux). If exact scoring does not fit, it uses a leaner one: about 6 bytes per pair of
  cells, a little slower, with priorities within ~1e-11. With `verbose=True` you see e.g.
  `Scoring needs at most about 56.5 GB of memory (memory mode; exact scoring would need 199 GB)`. If even that does not fit, the run
  stops at once, giving the estimate.
- **On a cluster, give the job's memory**, e.g. `memory_gb=64` for a job that asks for 64 GB: the computer may have more memory
  than the job may use.
- **The leaner scoring needs the default `inf_mat_method="woodbury"`.**
- **"... cells and ... genes are not connected to the rest of the hypergraph and are left out".** This warning counts cells and
  genes that no chain of shared genes and interactions links to the rest. They could neither send nor receive anything, so they get
  no scores. A few are normal; if many cells are left out, check the database species and the gene names.
- **Splitting a sample into more samples** saves memory but changes which cells are compared, and so the results.

### Runs that stop

Scoring the pairs takes almost all the time: hours on large data. As it goes, HyperCom saves the scored pairs in
`<outdir>/6.priority/cache`. **If a run stops** (cluster time limit, crash, closed session), **run the same call again.** The
earlier steps repeat (seconds) and scoring continues from the cache. Each scoring step that finds pairs in the cache says so, e.g.

```
  Continuing from the cache in overview/6.priority/cache: 297 of 1042 pairs already scored
```

- **Same results** as a run that never stopped. Without `seed`, the run keeps the background pairs it drew before the stop.
- **The cache is deleted** once the priority files are written.
- **The cache is kept for other `weights`, `seed` or `significance`:** the scores of the pairs do not depend on them.
- **The cache is not used**, but moved to `cache.old` with a warning, when the second call has other counts, metadata, `sample`,
  `group`, `r` or `lrdb` (another hypergraph), or the cache is damaged. Rename `cache.old` back to continue the run it belongs to.
- `resume=False` turns the cache off. A run stopped in R cannot be continued in Python or the reverse.

## 6. Step by step: how HyperCom works

This section runs each step of `run` on its own. The steps write no files unless given `outfile` (or `outdir` for
`prioritize_lr`).

### Filter the counts

To save memory, keep only the genes of the database that are expressed (above 0).

```python
lr_counts = hypercom.filter_counts(adata, lrdb)
print(lr_counts.shape)
```

Then keep only the interactions whose genes are all expressed.

```python
lrs = hypercom.generate_lrs_table(lr_counts, lrdb)
print(lrs.shape)
```

### Build the hypergraph

A hyperedge links any number of nodes. HyperCom makes two types:

1. **expression edges:** a ligand or receptor gene and the cells that express it,
2. **interaction edges:** the genes of one ligand-receptor interaction.

They are stored as a table with an edge and a node column (a node belongs to that edge), each edge with weight 1. Cells and genes
not connected to the rest are left out (see section 5).

```python
hyperedges = hypercom.generate_hyperedges(lr_counts, lrs)
print(hyperedges.head(2))
```

The adjacency matrix has the cells, ligand genes and receptor genes as nodes; each entry is the number of hyperedges two nodes
share. It is not stored in full: `adj` keeps which nodes are in which hyperedge, which is much smaller; `adj.block(rows, cols)`
gives a part of the matrix and `adj.to_dense()` the whole.

```python
adj = hypercom.generate_adjacency_matrix(hyperedges)
print(adj)
print(adj.block(adj.positions(["Thbs1", "Sdc4"]), [0, 1, 2]))
```

### Compute the influence matrix

A random walk with restart on the adjacency matrix gives the influence matrix: entry (i, j) is the share of a walk started at node
i that ends at node j, so each row sums to 1. At every step the walk returns to its start with the restart probability `r`, so
about `r` of each node's influence stays on itself and the rest spreads over the nodes it shares hyperedges with.
`generate_inf_mat` and `run` take `r` (default 0.5). Like `adj`, `inf_mat` is not stored in full.

```python
inf_mat = hypercom.generate_inf_mat(adj, r=0.5)
print(inf_mat)
print(inf_mat.block(inf_mat.positions(["Thbs1", "Sdc4"]), [0, 1, 2]))
```

### Prepare the metadata

The matrices now have genes as well as cells, so the metadata gets a row per gene too, with "gene" in each column. To save memory,
only the cell, sample and group columns are kept; `keep` adds others.

```python
node_meta = hypercom.generate_metadata(inf_mat, adata.obs, sample="sample", group="condition")
print(node_meta.head())
```

### Rank the pairs

`prioritize_lr` ranks the pairs (section 3). The priority is the weighted geometric mean of five terms of the cells that express the
pair's genes:

| term | what it measures |
|---|---|
| frac | their fraction of all cells (its weight is `weights`; the others have weight 1) |
| pct_min | the smallest fraction of cells expressing one of the pair's genes |
| max | the mean of each cell's larger score, as sender or as receiver |
| balance | how evenly they split into senders and receivers |
| purity | how concentrated they are in some groups (1 without `group`; 0, and so priority 0, when spread exactly evenly) |

Here two weights give two tables.

```python
priority = hypercom.prioritize_lr(lrs, adj, inf_mat, node_meta, weights=[1, 0.5], verbose=False)
print(priority[1].head())
print(priority[0.5].head())
```

## Citation

Moy JK, Przytycki PF. HyperCom (2026). doi:10.64898/2026.09.30.755742
