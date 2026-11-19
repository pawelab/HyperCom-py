"""HyperCom: cell-resolved cell-cell communication from a hypergraph of ligand-receptor expression

Python port of the HyperCom R package (github.com/pawelab/HyperCom). The R package is the reference implementation; this port
matches it to numerical tolerance, not bit for bit.
"""
from hypercom.data import load_example
from hypercom.data import load_lrdb
from hypercom.hypergraph import Adjacency
from hypercom.hypergraph import generate_adjacency_matrix
from hypercom.hypergraph import generate_hyperedges
from hypercom.hypergraph import load_adjacency
from hypercom.influence import DenseInfluence
from hypercom.influence import Influence
from hypercom.influence import generate_infMat
from hypercom.influence import load_infMat
from hypercom.metadata import generate_metadata
from hypercom.pipeline import HyperCom
from hypercom.pipeline import HyperCom_anndata
from hypercom.preprocess import filter_counts
from hypercom.preprocess import generate_lrs_table
from hypercom.prioritize import prioritize_lr
from hypercom.score import score_hypercom

__version__ = "0.1.0.dev0"
