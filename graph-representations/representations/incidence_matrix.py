"""
Incidence matrix representation for hypergraphs.
"""

import numpy as np
from typing import List, Set, Tuple


class IncidenceMatrix:
    """
    Incidence matrix representation for hypergraphs.

    For a hypergraph with n nodes and m hyperedges, the incidence matrix H
    has shape (n, m) where H[v, e] = 1 if node v is in hyperedge e.

    WHY THIS MATTERS:
    - Clique expansion creates artificial edges that distort structure
    - A 5-node hyperedge becomes 10 pairwise edges in clique expansion
    - The hypergraph Laplacian has fundamentally different spectral properties
    - Diffusion on hypergraphs involves the hyperedge as a unit, not pairs

    The incidence matrix is the foundation of algebraic hypergraph theory.
    """

    def __init__(self, matrix: np.ndarray, edge_weights: np.ndarray = None):
        """
        Initialize from an incidence matrix.

        Parameters
        ----------
        matrix : np.ndarray
            Incidence matrix of shape (n_nodes, n_hyperedges)
        edge_weights : np.ndarray, optional
            Weights for each hyperedge (default: all 1s)
        """
        self.H = matrix
        self.n_nodes, self.n_edges = matrix.shape
        self.edge_weights = edge_weights if edge_weights is not None else np.ones(self.n_edges)

    @classmethod
    def from_hyperedges(cls, n_nodes: int, hyperedges: List[Set[int]],
                        weights: List[float] = None) -> 'IncidenceMatrix':
        """
        Create from list of hyperedges.

        Parameters
        ----------
        n_nodes : int
            Number of nodes
        hyperedges : list of sets
            Each set contains node indices in that hyperedge
        weights : list of float, optional
            Weight for each hyperedge
        """
        n_edges = len(hyperedges)
        H = np.zeros((n_nodes, n_edges))

        for e_idx, edge in enumerate(hyperedges):
            for v in edge:
                H[v, e_idx] = 1

        weight_arr = np.array(weights) if weights else None
        return cls(H, weight_arr)

    def get_incidence(self) -> np.ndarray:
        """Return the incidence matrix H."""
        return self.H.copy()

    def get_node_degrees(self) -> np.ndarray:
        """Return degree of each node (number of hyperedges it belongs to)."""
        return self.H.sum(axis=1)

    def get_edge_sizes(self) -> np.ndarray:
        """Return size of each hyperedge (number of nodes in it)."""
        return self.H.sum(axis=0)

    def get_degree_matrix(self) -> np.ndarray:
        """Return diagonal matrix of node degrees."""
        return np.diag(self.get_node_degrees())

    def get_edge_degree_matrix(self) -> np.ndarray:
        """Return diagonal matrix of hyperedge sizes."""
        return np.diag(self.get_edge_sizes())

    def get_edge_weight_matrix(self) -> np.ndarray:
        """Return diagonal matrix of hyperedge weights."""
        return np.diag(self.edge_weights)

    def get_clique_expansion(self) -> np.ndarray:
        """
        Return the clique-expanded adjacency matrix.

        WARNING: This is the INCORRECT representation!

        A = H @ W @ H^T - D

        where W is the edge weight matrix and D is the degree matrix.
        The diagonal subtraction removes self-loops.
        """
        W = self.get_edge_weight_matrix()
        A = self.H @ W @ self.H.T
        np.fill_diagonal(A, 0)
        return A

    def get_hypergraph_laplacian(self) -> np.ndarray:
        """
        Return the hypergraph Laplacian.

        L = D_v - H @ W @ D_e^{-1} @ H^T

        where:
        - D_v is the node degree matrix
        - D_e is the hyperedge size matrix
        - W is the edge weight matrix

        This normalizes by hyperedge size, which is crucial for
        correct diffusion dynamics.
        """
        D_v = self.get_degree_matrix()
        D_e = self.get_edge_degree_matrix()
        W = self.get_edge_weight_matrix()

        # D_e^{-1} with safety for zero edges
        D_e_inv = np.diag(1.0 / (np.diag(D_e) + 1e-10))

        # Adjacency part: H @ W @ D_e^{-1} @ H^T
        A = self.H @ W @ D_e_inv @ self.H.T

        return D_v - A

    def get_normalized_laplacian(self) -> np.ndarray:
        """
        Return the normalized hypergraph Laplacian.

        L_norm = I - D_v^{-1/2} @ H @ W @ D_e^{-1} @ H^T @ D_v^{-1/2}
        """
        D_v = self.get_degree_matrix()
        D_e = self.get_edge_degree_matrix()
        W = self.get_edge_weight_matrix()

        # Inverse square roots
        d_v = np.diag(D_v)
        d_e = np.diag(D_e)

        D_v_inv_sqrt = np.diag(np.power(d_v + 1e-10, -0.5))
        D_e_inv = np.diag(1.0 / (d_e + 1e-10))

        # Normalized adjacency
        A_norm = D_v_inv_sqrt @ self.H @ W @ D_e_inv @ self.H.T @ D_v_inv_sqrt

        return np.eye(self.n_nodes) - A_norm

    def get_clique_laplacian(self) -> np.ndarray:
        """
        Return the Laplacian of the clique-expanded graph.

        This is the INCORRECT Laplacian that ignores hyperedge structure.
        """
        A = self.get_clique_expansion()
        D = np.diag(A.sum(axis=1))
        return D - A

    def laplacian_eigenvalues_comparison(self) -> dict:
        """
        Compare eigenvalues of hypergraph Laplacian vs clique Laplacian.

        This demonstrates how clique expansion distorts spectral properties.
        """
        L_hyper = self.get_hypergraph_laplacian()
        L_clique = self.get_clique_laplacian()

        eig_hyper = np.sort(np.linalg.eigvalsh(L_hyper))
        eig_clique = np.sort(np.linalg.eigvalsh(L_clique))

        return {
            'hypergraph': eig_hyper,
            'clique_expansion': eig_clique,
            'spectral_gap_hyper': eig_hyper[1] if len(eig_hyper) > 1 else 0,
            'spectral_gap_clique': eig_clique[1] if len(eig_clique) > 1 else 0
        }

    def hyperedge_co_occurrence(self) -> np.ndarray:
        """
        Compute hyperedge co-occurrence (similarity) matrix.

        S[e1, e2] = number of nodes shared by hyperedges e1 and e2

        S = H^T @ H
        """
        S = self.H.T @ self.H
        return S

    def node_co_membership(self) -> np.ndarray:
        """
        Compute node co-membership matrix.

        C[v1, v2] = number of hyperedges containing both v1 and v2

        C = H @ H^T
        """
        C = self.H @ self.H.T
        return C

    def dual_hypergraph(self) -> 'IncidenceMatrix':
        """
        Return the dual hypergraph.

        The dual swaps the roles of nodes and hyperedges:
        - Original nodes become hyperedges
        - Original hyperedges become nodes

        The incidence matrix is transposed: H_dual = H^T
        """
        return IncidenceMatrix(self.H.T)

    def expansion_ratio(self) -> float:
        """
        Compute the expansion ratio: (clique edges) / (hyperedges).

        This shows how much the clique expansion inflates the structure.
        A hyperedge of size k contributes k*(k-1)/2 clique edges.
        """
        sizes = self.get_edge_sizes()
        clique_edges = sum(s * (s - 1) // 2 for s in sizes)
        return clique_edges / self.n_edges if self.n_edges > 0 else 0

    def average_edge_size(self) -> float:
        """Return the average hyperedge size."""
        return self.get_edge_sizes().mean()

    def diffusion_step_comparison(self, signal: np.ndarray, alpha: float = 0.5) -> dict:
        """
        Compare one step of diffusion using hypergraph vs clique Laplacian.

        Parameters
        ----------
        signal : np.ndarray
            Initial signal on nodes
        alpha : float
            Diffusion coefficient

        Returns dict with signals after one diffusion step.
        """
        L_hyper = self.get_normalized_laplacian()
        L_clique = self.get_clique_laplacian()

        # Normalize clique Laplacian
        d = np.diag(L_clique) + 1e-10
        L_clique_norm = np.eye(self.n_nodes) - np.diag(1/d) @ (np.diag(d) - L_clique)

        # Diffusion: x_{t+1} = (1 - alpha) * x_t + alpha * A_norm * x_t
        #          = x_t - alpha * L_norm * x_t
        signal_hyper = signal - alpha * L_hyper @ signal
        signal_clique = signal - alpha * L_clique_norm @ signal

        return {
            'hypergraph': signal_hyper,
            'clique': signal_clique,
            'difference': np.linalg.norm(signal_hyper - signal_clique)
        }

    def __repr__(self):
        avg_size = self.average_edge_size()
        return f"IncidenceMatrix(n_nodes={self.n_nodes}, n_edges={self.n_edges}, avg_size={avg_size:.1f})"
