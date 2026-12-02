"""Pipeline steps 2-3: hyperedges, and the adjacency matrix of the hypergraph kept as its incidence"""

import anndata
import numpy as np
import pandas as pd
import scipy.sparse
import scipy.sparse.csgraph

from hypercom import preprocess
from hypercom import utils


def generate_hyperedges(counts, lrs, *, outfile=None):
    """Generate a table of hyperedges

    `generate_hyperedges` returns a dataframe of hyperedges

    This function takes filtered counts and a table of ligand-receptor interactions and returns a table of hyperedges: one per
    ligand-receptor interaction (its genes) and one per gene (the gene and the cells that express it). Cells are nodes named by
    the cell names of counts, so they must be unique (prefix barcodes with their sample when merging samples), and a cell that
    expresses a gene must not be named like a gene. Only the largest
    connected part of the hypergraph is kept (the first of equally large parts): cells and genes that no path of hyperedges joins
    to it could neither send nor receive anything, and are left out with a warning that counts them.

    Args:
        counts: An AnnData from filter_counts
        lrs: A dataframe of ligand-receptor interactions from generate_lrs_table
        outfile: A string naming the output file, or None to write none
    Returns:
        A dataframe with one row per node of each hyperedge: columns edge (an interaction or a gene), node (a gene or cell in it)
        and weight (1)
    """
    if not isinstance(counts, anndata.AnnData):
        raise TypeError("counts must be an AnnData from filter_counts, not " + utils.type_article(counts))
    edges = hyperedge_table(counts, preprocess.clean_lrdb(lrs, "lrs", empty_ok=True))

    if outfile is not None:
        utils.check_outfile(outfile)
        edges.to_csv(outfile, index=False)
    return edges


def hyperedge_table(counts, lrs):
    """generate_hyperedges on a clean lrs (preprocess.clean_lrdb)"""
    cells = np.asarray(counts.obs_names.astype(str))
    check_cell_names(cells)
    count_genes = np.asarray(counts.var_names.astype(str))

    lr = lrs.iloc[:, 1:].to_numpy(dtype=object)
    lr_edge = np.repeat(lrs.iloc[:, 0].astype(str).to_numpy(), lr.shape[1])
    lr_row = np.repeat(np.arange(len(lrs)), lr.shape[1])
    lr_node = lr.ravel()
    has_node = pd.notna(lr_node)
    lr_edges = pd.DataFrame({"edge": lr_edge[has_node], "node": lr_node[has_node].astype(str), "row": lr_row[has_node]})
    lr_edges = lr_edges.drop_duplicates(["edge", "node"])

    X = counts.X.tocsr()
    X.sort_indices()
    expressed = (X.data != 0) & ~np.isnan(X.data)
    cell_idx = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))

    genes = pd.unique(np.concatenate([count_genes, lr_edges["node"].to_numpy(dtype=str)]))
    preprocess.check_gene_named_cells(cells, np.bincount(cell_idx[expressed], minlength=X.shape[0]) > 0, genes)
    gene_pos = pd.Index(genes)
    gene_idx = gene_pos.get_indexer(count_genes)
    L = len(lrs)
    edge = np.concatenate([lr_edges["row"].to_numpy(), L + gene_idx, L + gene_idx[X.indices[expressed]]])
    node = np.concatenate([gene_pos.get_indexer(lr_edges["node"].to_numpy(dtype=str)), gene_idx, len(genes) + cell_idx[expressed]])
    left = outside_nodes(edge, node, L + len(genes), len(genes) + X.shape[0])
    genes_left = set(genes[left[:len(genes)]])
    cells_left = left[len(genes):]
    if left.any():
        utils.warn(f"{int(cells_left.sum())} cells and {len(genes_left)} genes are not connected to the rest of the hypergraph and are "
                   "left out")
        lr_edges = lr_edges.loc[~lr_edges["node"].isin(genes_left)]
        expressed = expressed & ~cells_left[cell_idx]

    gene_kept = np.array([g not in genes_left for g in count_genes], dtype=bool)
    gene_edges = pd.DataFrame({"edge": count_genes[gene_kept], "node": count_genes[gene_kept]})
    exp_edges = pd.DataFrame({"edge": count_genes[X.indices[expressed]], "node": cells[cell_idx[expressed]]})

    edges = pd.concat([lr_edges[["edge", "node"]], gene_edges, exp_edges], ignore_index=True)
    edges["weight"] = 1

    return edges


def check_cell_names(cells):
    """Stop when cell names are used by several cells"""
    dup_cells = pd.unique(cells[pd.Index(cells).duplicated()])
    if len(dup_cells) > 0:
        raise ValueError("cell names used by several cells of counts (prefix them with their sample when merging samples): "
                         + utils.name_list(dup_cells))

    return None


def outside_nodes(edge, node, n_edge, n_node):
    """Find the nodes outside the largest connected part of a hypergraph

    `outside_nodes` returns which nodes are in a hyperedge with another node but not in the largest connected part

    This function takes the (hyperedge, node) memberships as 0-based integer arrays and the numbers of hyperedges and nodes. Only
    hyperedges of at least two distinct nodes join nodes. Parts are compared by their nodes in such hyperedges; of equally large
    parts the one holding the lowest node index is kept, as the R package's which.max over its component labels does.

    Args:
        edge: An integer array of hyperedge indices
        node: An integer array of node indices
        n_edge: An integer number of hyperedges
        n_node: An integer number of nodes
    Returns:
        A boolean array, one per node
    """
    pairs = np.unique(np.asarray(edge, dtype=np.int64) * (n_node + 1) + np.asarray(node, dtype=np.int64))
    e = pairs // (n_node + 1)
    v = pairs % (n_node + 1)
    linked = np.bincount(e, minlength=n_edge)[e] >= 2
    in_graph = np.zeros(n_node, dtype=bool)
    in_graph[v[linked]] = True
    if not in_graph.any():
        return in_graph
    G = scipy.sparse.coo_matrix((np.ones(int(linked.sum())), (v[linked], n_node + e[linked])), shape=(n_node + n_edge, n_node + n_edge))
    n_comp, label = scipy.sparse.csgraph.connected_components(G, directed=False)
    label = label[:n_node]
    first = np.full(n_comp, n_node, dtype=np.int64)
    np.minimum.at(first, label[in_graph], np.flatnonzero(in_graph))
    size = np.bincount(label[in_graph], minlength=n_comp)
    best = np.lexsort((first, -size))[0]

    return in_graph & (label != best)


def hyperedge_incidence(hyperedges):
    """Count how often each node is in each hyperedge

    `hyperedge_incidence` returns the node x hyperedge incidence counts of the nodes that share a hyperedge with another node

    This function takes a dataframe of hyperedges and returns how often each node is in each hyperedge, for the hyperedges with at
    least two distinct nodes (the only ones that add to the adjacency) and the nodes in one of them. Nodes are sorted by name in
    code-point order (the C locale), hyperedges kept in order of appearance.

    Args:
        hyperedges: A dataframe of hyperedges with columns named edge and node
    Returns:
        A tuple of the sparse node x hyperedge CSR matrix of counts, the node names and the hyperedge names
    """
    if "node" not in hyperedges.columns or "edge" not in hyperedges.columns:
        raise ValueError("hyperedges must have columns named node and edge")
    found = hyperedges["node"].notna() & hyperedges["edge"].notna()
    node = hyperedges.loc[found, "node"].astype(str).to_numpy()
    edge = hyperedges.loc[found, "edge"].astype(str).to_numpy()
    nodes = np.array(sorted(set(node)), dtype=object)
    edges = pd.unique(edge)
    node_idx = pd.Index(nodes).get_indexer(node)
    edge_idx = pd.Index(edges).get_indexer(edge)

    H = scipy.sparse.csc_matrix((np.ones(len(node)), (node_idx, edge_idx)), shape=(len(nodes), len(edges)))
    H.sum_duplicates()
    keep_edges = np.flatnonzero(np.diff(H.indptr) >= 2)
    H = H[:, keep_edges].tocsr()
    keep_nodes = np.flatnonzero(np.asarray(H.sum(axis=1)).ravel() > 0)
    H = H[keep_nodes, :]
    H.sort_indices()

    return H, nodes[keep_nodes].astype(str), edges[keep_edges].astype(str)


class Adjacency:
    """Adjacency matrix of a hypergraph, stored as its incidence

    The adjacency matrix is H H' with the diagonal set to zero, H the node x hyperedge incidence counts. Each entry is the number
    of hyperedges two nodes share. `block(rows, cols)` makes a dense block, `to_dense()` the whole matrix (nodes squared doubles).
    """

    def __init__(self, H, nodes, edges):
        self.H = H.tocsr()
        self.nodes = np.asarray(nodes, dtype=str)
        self.edges = np.asarray(edges, dtype=str)

    @property
    def shape(self):
        return (len(self.nodes), len(self.nodes))

    def __repr__(self):
        return f"HyperCom adjacency matrix of {len(self.nodes)} nodes, stored as their incidence in {len(self.edges)} hyperedges"

    def positions(self, names):
        return utils.node_positions(list(names), self.nodes)

    def block(self, rows, cols):
        rows = np.asarray(rows)
        cols = np.asarray(cols)
        A = (self.H[rows] @ self.H[cols].T).toarray()
        same = rows[:, None] == cols[None, :]
        A[same] = 0

        return A

    def to_dense(self):
        idx = np.arange(len(self.nodes))

        return self.block(idx, idx)

    def save(self, outfile):
        utils.check_outfile(outfile)
        np.savez(outfile, kind="adjacency", data=self.H.data, indices=self.H.indices, indptr=self.H.indptr,
                 shape=np.array(self.H.shape), nodes=self.nodes, edges=self.edges)

        return None


def generate_adjacency_matrix(hyperedges, *, outfile=None):
    """Generate adjacency matrix of hypergraph

    `generate_adjacency_matrix` returns the adjacency matrix of the hypergraph

    This function takes a dataframe of hyperedges and returns its adjacency matrix: each entry is the number of hyperedges two
    nodes share, and the diagonal is zero. Nodes are ordered by name in code-point order (R's C locale), so the order does not
    depend on the locale. Nodes that share no hyperedge with another node are dropped. The node x node matrix is not stored:
    memory grows with the hyperedge table, not the number of nodes squared.

    Args:
        hyperedges: A dataframe of hyperedges from generate_hyperedges, with columns edge and node
        outfile: A string naming the output file (npz), or None to write none
    Returns:
        An Adjacency holding H, the sparse node x hyperedge incidence counts
    """
    if not isinstance(hyperedges, pd.DataFrame):
        raise TypeError("hyperedges must be a dataframe from generate_hyperedges (columns edge and node), not "
                        + utils.type_article(hyperedges))
    adj = Adjacency(*hyperedge_incidence(hyperedges))

    if outfile is not None:
        adj.save(outfile)
    return adj


def load_adjacency(path):
    f = np.load(path)
    H = scipy.sparse.csr_matrix((f["data"], f["indices"], f["indptr"]), shape=tuple(f["shape"]))

    return Adjacency(H, f["nodes"], f["edges"])
