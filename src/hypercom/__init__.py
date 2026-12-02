"""HyperCom: cell-resolved cell-cell communication from a hypergraph of ligand-receptor expression

Python port of the HyperCom R package (github.com/pawelab/HyperCom): the same steps and results, with Python names. `hypercom.run()`
runs the whole pipeline, `hypercom.run_anndata()` runs it on an AnnData (scanpy's data object; scanpy itself is needed only for
plots).
"""
from hypercom.data import load_example
from hypercom.data import load_lrdb
from hypercom.hypergraph import Adjacency
from hypercom.hypergraph import generate_adjacency_matrix
from hypercom.hypergraph import generate_hyperedges
from hypercom.hypergraph import load_adjacency
from hypercom.influence import DenseInfluence
from hypercom.influence import Influence
from hypercom.influence import generate_inf_mat
from hypercom.influence import load_inf_mat
from hypercom.metadata import generate_metadata
from hypercom.pipeline import HyperComResult
from hypercom.pipeline import add_scores
from hypercom.pipeline import run
from hypercom.pipeline import run_anndata
from hypercom.preprocess import filter_counts
from hypercom.preprocess import generate_lrs_table
from hypercom.prioritize import prioritize_lr
from hypercom.score import score_hypercom

__version__ = "0.2.0.dev0"

__all__ = ["Adjacency", "DenseInfluence", "HyperComResult", "Influence", "__version__", "add_scores", "filter_counts",
           "generate_adjacency_matrix", "generate_hyperedges", "generate_inf_mat", "generate_lrs_table", "generate_metadata",
           "load_adjacency", "load_example", "load_inf_mat", "load_lrdb", "prioritize_lr", "run", "run_anndata", "score_hypercom"]
