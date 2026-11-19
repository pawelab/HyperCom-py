# hypercom (Python)

Python port of [HyperCom](https://github.com/pawelab/HyperCom), a hypergraph method for cell-resolved cell-cell communication
(Moy and Przytycki, 2026, doi:10.64898/2026.09.30.755742). Works on AnnData. The R package is the reference implementation; this
port matches it to numerical tolerance, not bit for bit. Status: development version, not released.

```python
import hypercom

adata = hypercom.load_example()
lrdb = hypercom.load_lrdb("mouse")
res = hypercom.HyperCom_anndata(adata, lrdb, sample="sample", group="condition", weights=[1, 0.5], significance=True, seed=1)
res["priority"]["1"].head()
```

GPU (optional, NVIDIA): `pip install hypercom[gpu]`; `backend="auto"` uses the GPU when CuPy finds one.
