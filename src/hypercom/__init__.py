"""HyperCom: cell-resolved cell-cell communication from a hypergraph of ligand-receptor expression

Python port of the HyperCom R package (github.com/pawelab/HyperCom), following R HyperCom 0.3.2: same steps, same results (the
exact scores to the bit), with Python names. `hypercom.run()` runs the whole pipeline, `hypercom.run_scanpy()` runs it on a scanpy
AnnData.
"""
import os

# Idle OpenMP threads (numba's parallel loops) sleep instead of spinning between the kernels' stages: spinning threads take the
# power and memory bandwidth the working ones need (the big-grid kernel ran 21 % faster on 8 P + 8 E cores). Before numba starts
# its threads; a value the user set is kept.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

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
from hypercom.pipeline import run_scanpy
from hypercom.preprocess import filter_counts
from hypercom.preprocess import generate_lrs_table
from hypercom.prioritize import prioritize_lr
from hypercom.score import score_hypercom

__version__ = "0.2.0.dev0"
