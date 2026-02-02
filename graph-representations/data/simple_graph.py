"""
Simple graph generator - standard undirected/directed graphs.
"""

import numpy as np
from typing import Tuple, Optional


class SimpleGraph:
    """
    A simple graph represented by nodes and edges.

    This is the most basic graph type where edges connect exactly two nodes,
    and the natural representation is a square adjacency matrix A where
    A[i,j] = 1 if there's an edge from node i to node j.
    """

    def __init__(self, n_nodes: int, edges: Optional[list] = None, directed: bool = False):
        """
        Initialize a simple graph.

        Parameters
        ----------
        n_nodes : int
            Number of nodes in the graph
        edges : list of tuples, optional
            List of (i, j) edges. If None, creates an empty graph.
        directed : bool
            If True, edges are directed (i->j only). Default False (undirected).
        """
        self.n_nodes = n_nodes
        self.directed = directed
        self.edges = edges if edges is not None else []

    @classmethod
    def random_erdos_renyi(cls, n_nodes: int, p: float = 0.3,
                           directed: bool = False, seed: int = None) -> 'SimpleGraph':
        """
        Generate a random Erdos-Renyi graph.

        Parameters
        ----------
        n_nodes : int
            Number of nodes
        p : float
            Probability of edge between any two nodes
        directed : bool
            Whether the graph is directed
        seed : int, optional
            Random seed for reproducibility
        """
        if seed is not None:
            np.random.seed(seed)

        edges = []
        for i in range(n_nodes):
            start = 0 if directed else i + 1
            for j in range(start, n_nodes):
                if i != j and np.random.random() < p:
                    edges.append((i, j))

        return cls(n_nodes, edges, directed)

    @classmethod
    def karate_club(cls) -> 'SimpleGraph':
        """
        Return Zachary's Karate Club graph - a classic social network.
        34 nodes representing members, edges represent friendships.
        """
        edges = [
            (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8),
            (0, 10), (0, 11), (0, 12), (0, 13), (0, 17), (0, 19), (0, 21), (0, 31),
            (1, 2), (1, 3), (1, 7), (1, 13), (1, 17), (1, 19), (1, 21), (1, 30),
            (2, 3), (2, 7), (2, 8), (2, 9), (2, 13), (2, 27), (2, 28), (2, 32),
            (3, 7), (3, 12), (3, 13), (4, 6), (4, 10), (5, 6), (5, 10), (5, 16),
            (6, 16), (8, 30), (8, 32), (8, 33), (9, 33), (13, 33), (14, 32), (14, 33),
            (15, 32), (15, 33), (18, 32), (18, 33), (19, 33), (20, 32), (20, 33),
            (22, 32), (22, 33), (23, 25), (23, 27), (23, 29), (23, 32), (23, 33),
            (24, 25), (24, 27), (24, 31), (25, 31), (26, 29), (26, 33), (27, 33),
            (28, 31), (28, 33), (29, 32), (29, 33), (30, 32), (30, 33), (31, 32),
            (31, 33), (32, 33)
        ]
        return cls(34, edges, directed=False)

    @classmethod
    def path_graph(cls, n_nodes: int) -> 'SimpleGraph':
        """Create a path graph: 0-1-2-...-n"""
        edges = [(i, i+1) for i in range(n_nodes - 1)]
        return cls(n_nodes, edges, directed=False)

    @classmethod
    def cycle_graph(cls, n_nodes: int) -> 'SimpleGraph':
        """Create a cycle graph: 0-1-2-...-n-0"""
        edges = [(i, (i+1) % n_nodes) for i in range(n_nodes)]
        return cls(n_nodes, edges, directed=False)

    def get_adjacency_matrix(self) -> np.ndarray:
        """
        Return the adjacency matrix representation.

        Returns
        -------
        A : np.ndarray of shape (n_nodes, n_nodes)
            A[i,j] = 1 if edge (i,j) exists, 0 otherwise
        """
        A = np.zeros((self.n_nodes, self.n_nodes))
        for i, j in self.edges:
            A[i, j] = 1
            if not self.directed:
                A[j, i] = 1
        return A

    def get_degree_matrix(self) -> np.ndarray:
        """Return the diagonal degree matrix."""
        A = self.get_adjacency_matrix()
        degrees = A.sum(axis=1)
        return np.diag(degrees)

    def get_edge_list(self) -> list:
        """Return the edge list."""
        return self.edges.copy()

    def __repr__(self):
        return f"SimpleGraph(n_nodes={self.n_nodes}, n_edges={len(self.edges)}, directed={self.directed})"
