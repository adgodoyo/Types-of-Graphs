"""
Standard adjacency matrix representation for simple graphs.
"""

import numpy as np
from typing import Optional


class AdjacencyMatrix:
    """
    Standard adjacency matrix representation for simple graphs.

    For an undirected graph, A is symmetric: A[i,j] = A[j,i]
    For a directed graph, A[i,j] = 1 means edge from i to j

    This is the CORRECT representation for:
    - Simple undirected graphs
    - Simple directed graphs
    - Weighted graphs (use weights instead of 1s)

    This is INCORRECT for:
    - Bipartite graphs (loses partition structure)
    - Temporal graphs (loses time dimension)
    - Hypergraphs (cannot represent multi-way edges)
    """

    def __init__(self, matrix: np.ndarray):
        """
        Initialize from an existing matrix.

        Parameters
        ----------
        matrix : np.ndarray
            Square adjacency matrix
        """
        assert matrix.ndim == 2, "Adjacency matrix must be 2D"
        assert matrix.shape[0] == matrix.shape[1], "Adjacency matrix must be square"
        self.matrix = matrix
        self.n_nodes = matrix.shape[0]

    @classmethod
    def from_edge_list(cls, n_nodes: int, edges: list,
                       directed: bool = False, weighted: bool = False) -> 'AdjacencyMatrix':
        """
        Create adjacency matrix from edge list.

        Parameters
        ----------
        n_nodes : int
            Number of nodes
        edges : list
            List of (i, j) or (i, j, weight) tuples
        directed : bool
            If False, add edges in both directions
        weighted : bool
            If True, expect (i, j, weight) tuples
        """
        A = np.zeros((n_nodes, n_nodes))
        for edge in edges:
            if weighted:
                i, j, w = edge
            else:
                i, j = edge
                w = 1

            A[i, j] = w
            if not directed:
                A[j, i] = w

        return cls(A)

    def is_symmetric(self) -> bool:
        """Check if the matrix is symmetric (undirected graph)."""
        return np.allclose(self.matrix, self.matrix.T)

    def get_degree_matrix(self) -> np.ndarray:
        """
        Return the diagonal degree matrix D.

        D[i,i] = sum of edges connected to node i
        """
        degrees = self.matrix.sum(axis=1)
        return np.diag(degrees)

    def get_in_degree_matrix(self) -> np.ndarray:
        """Return diagonal matrix of in-degrees (for directed graphs)."""
        in_degrees = self.matrix.sum(axis=0)
        return np.diag(in_degrees)

    def get_out_degree_matrix(self) -> np.ndarray:
        """Return diagonal matrix of out-degrees (for directed graphs)."""
        out_degrees = self.matrix.sum(axis=1)
        return np.diag(out_degrees)

    def normalize_symmetric(self) -> np.ndarray:
        """
        Return symmetrically normalized adjacency: D^{-1/2} A D^{-1/2}

        This is used in spectral graph theory and GCNs.
        """
        D = self.get_degree_matrix()
        D_inv_sqrt = np.diag(np.power(np.diag(D) + 1e-10, -0.5))
        return D_inv_sqrt @ self.matrix @ D_inv_sqrt

    def normalize_random_walk(self) -> np.ndarray:
        """
        Return random walk normalized adjacency: D^{-1} A

        Row i sums to 1 (transition probabilities).
        """
        D = self.get_degree_matrix()
        D_inv = np.diag(1.0 / (np.diag(D) + 1e-10))
        return D_inv @ self.matrix

    def get_laplacian(self) -> np.ndarray:
        """
        Return the unnormalized graph Laplacian: L = D - A

        Properties:
        - Symmetric for undirected graphs
        - Positive semi-definite
        - Smallest eigenvalue is 0
        - Multiplicity of 0 eigenvalue = number of connected components
        """
        D = self.get_degree_matrix()
        return D - self.matrix

    def get_normalized_laplacian(self) -> np.ndarray:
        """
        Return the normalized Laplacian: L_norm = I - D^{-1/2} A D^{-1/2}

        Properties:
        - Eigenvalues in [0, 2]
        - Better numerical properties than unnormalized
        """
        A_norm = self.normalize_symmetric()
        return np.eye(self.n_nodes) - A_norm

    def eigendecomposition(self) -> tuple:
        """
        Compute eigenvalues and eigenvectors of the adjacency matrix.

        Returns
        -------
        eigenvalues : np.ndarray
            Sorted eigenvalues
        eigenvectors : np.ndarray
            Corresponding eigenvectors (columns)
        """
        eigenvalues, eigenvectors = np.linalg.eigh(self.matrix)
        idx = np.argsort(eigenvalues)
        return eigenvalues[idx], eigenvectors[:, idx]

    def spectral_gap(self) -> float:
        """
        Compute the spectral gap (difference between two largest eigenvalues).

        Related to mixing time and connectivity.
        """
        eigenvalues, _ = self.eigendecomposition()
        return eigenvalues[-1] - eigenvalues[-2]

    def power(self, k: int) -> np.ndarray:
        """
        Compute A^k.

        A^k[i,j] = number of walks of length k from i to j.
        """
        return np.linalg.matrix_power(self.matrix, k)

    def k_hop_neighbors(self, node: int, k: int) -> set:
        """
        Find all nodes reachable in exactly k hops from a node.
        """
        Ak = self.power(k)
        neighbors = set(np.where(Ak[node] > 0)[0])
        neighbors.discard(node)
        return neighbors

    def __repr__(self):
        sym = "symmetric" if self.is_symmetric() else "asymmetric"
        density = np.sum(self.matrix > 0) / (self.n_nodes ** 2)
        return f"AdjacencyMatrix(n={self.n_nodes}, {sym}, density={density:.3f})"
