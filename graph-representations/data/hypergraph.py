"""
Hypergraph generator - graphs where edges can connect more than two nodes.
"""

import numpy as np
from typing import List, Set, Optional


class Hypergraph:
    """
    A hypergraph where hyperedges can connect any number of nodes.

    The natural representation is an incidence matrix H of shape (n_nodes, n_edges)
    where H[v, e] = 1 if node v is in hyperedge e.

    CRITICAL INSIGHT: The common practice of "clique expansion" (replacing each
    hyperedge with a clique of pairwise edges) fundamentally distorts the structure:
    - A hyperedge {1, 2, 3} becomes edges {(1,2), (1,3), (2,3)}
    - This loses the information that these three nodes were in a SINGLE interaction
    - Spectral properties change dramatically
    - Diffusion dynamics are incorrect

    Common examples: co-authorship networks, group memberships, chemical reactions.
    """

    def __init__(self, n_nodes: int, hyperedges: Optional[List[Set[int]]] = None):
        """
        Initialize a hypergraph.

        Parameters
        ----------
        n_nodes : int
            Number of nodes
        hyperedges : list of sets, optional
            Each set contains the nodes in that hyperedge.
        """
        self.n_nodes = n_nodes
        self.hyperedges = hyperedges if hyperedges is not None else []

    @classmethod
    def random(cls, n_nodes: int, n_hyperedges: int,
               min_size: int = 2, max_size: int = 5,
               seed: int = None) -> 'Hypergraph':
        """
        Generate a random hypergraph.

        Parameters
        ----------
        n_nodes : int
            Number of nodes
        n_hyperedges : int
            Number of hyperedges to generate
        min_size, max_size : int
            Min and max number of nodes per hyperedge
        seed : int, optional
            Random seed
        """
        if seed is not None:
            np.random.seed(seed)

        hyperedges = []
        for _ in range(n_hyperedges):
            size = np.random.randint(min_size, max_size + 1)
            edge = set(np.random.choice(n_nodes, size=size, replace=False))
            hyperedges.append(edge)

        return cls(n_nodes, hyperedges)

    @classmethod
    def coauthorship_example(cls) -> 'Hypergraph':
        """
        Create a small co-authorship hypergraph for demonstration.

        Each hyperedge represents a paper, connecting all its authors.
        This is a canonical example where clique expansion fails:
        - Paper with 5 authors creates 10 pairwise edges
        - But 5 two-author papers also create up to 10 edges
        - These are very different collaboration patterns!
        """
        # 8 researchers
        hyperedges = [
            {0, 1, 2},      # Paper 1: Alice, Bob, Carol (3 authors)
            {2, 3, 4, 5},   # Paper 2: Carol, David, Eve, Frank (4 authors)
            {0, 3},         # Paper 3: Alice, David (2 authors)
            {1, 4, 6},      # Paper 4: Bob, Eve, Grace (3 authors)
            {5, 6, 7},      # Paper 5: Frank, Grace, Henry (3 authors)
            {0, 1, 2, 3, 4},# Paper 6: Big collaboration (5 authors)
        ]
        graph = cls(8, hyperedges)
        graph.node_labels = ['Alice', 'Bob', 'Carol', 'David', 'Eve', 'Frank', 'Grace', 'Henry']
        graph.edge_labels = ['Paper 1', 'Paper 2', 'Paper 3', 'Paper 4', 'Paper 5', 'Paper 6']
        return graph

    @classmethod
    def group_membership(cls, n_people: int = 10, n_groups: int = 5,
                         seed: int = 42) -> 'Hypergraph':
        """
        Generate a group membership hypergraph.

        Each hyperedge is a group (club, team, committee) and contains
        all members of that group.
        """
        if seed is not None:
            np.random.seed(seed)

        hyperedges = []
        for _ in range(n_groups):
            # Groups have 3-6 members
            size = np.random.randint(3, 7)
            members = set(np.random.choice(n_people, size=size, replace=False))
            hyperedges.append(members)

        return cls(n_people, hyperedges)

    def get_incidence_matrix(self) -> np.ndarray:
        """
        Return the incidence matrix H.

        This is the CORRECT representation for hypergraphs.

        Returns
        -------
        H : np.ndarray of shape (n_nodes, n_hyperedges)
            H[v, e] = 1 if node v is in hyperedge e
        """
        n_edges = len(self.hyperedges)
        H = np.zeros((self.n_nodes, n_edges))
        for e_idx, edge in enumerate(self.hyperedges):
            for v in edge:
                H[v, e_idx] = 1
        return H

    def get_clique_expansion(self) -> np.ndarray:
        """
        Return the clique-expanded adjacency matrix.

        WARNING: This is the INCORRECT representation that loses
        higher-order structure. Use only for comparison/demonstration.

        Each hyperedge is replaced by a clique (all pairwise edges).

        Returns
        -------
        A : np.ndarray of shape (n_nodes, n_nodes)
            A[i, j] = number of hyperedges containing both i and j
        """
        A = np.zeros((self.n_nodes, self.n_nodes))
        for edge in self.hyperedges:
            nodes = list(edge)
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    A[nodes[i], nodes[j]] += 1
                    A[nodes[j], nodes[i]] += 1
        return A

    def get_node_degrees(self) -> np.ndarray:
        """
        Return the degree of each node (number of hyperedges it belongs to).
        """
        H = self.get_incidence_matrix()
        return H.sum(axis=1)

    def get_edge_sizes(self) -> np.ndarray:
        """
        Return the size of each hyperedge (number of nodes).
        """
        return np.array([len(e) for e in self.hyperedges])

    def get_degree_matrix(self) -> np.ndarray:
        """Return diagonal matrix of node degrees."""
        return np.diag(self.get_node_degrees())

    def get_edge_degree_matrix(self) -> np.ndarray:
        """Return diagonal matrix of hyperedge sizes."""
        return np.diag(self.get_edge_sizes())

    def pairwise_co_membership(self) -> np.ndarray:
        """
        Compute how many hyperedges each pair of nodes shares.

        This is H @ H^T (with diagonal removed).
        """
        H = self.get_incidence_matrix()
        co_member = H @ H.T
        np.fill_diagonal(co_member, 0)
        return co_member

    def hyperedge_similarity(self) -> np.ndarray:
        """
        Compute hyperedge similarity based on shared nodes.

        This is H^T @ H (with diagonal removed).
        """
        H = self.get_incidence_matrix()
        similarity = H.T @ H
        np.fill_diagonal(similarity, 0)
        return similarity

    def clique_expansion_edge_count(self) -> int:
        """
        Count how many pairwise edges the clique expansion creates.

        This demonstrates the inflation: a hyperedge of size k creates
        k*(k-1)/2 pairwise edges.
        """
        total = 0
        for edge in self.hyperedges:
            k = len(edge)
            total += k * (k - 1) // 2
        return total

    def true_interaction_count(self) -> int:
        """
        Count the true number of group interactions (hyperedges).
        """
        return len(self.hyperedges)

    def __repr__(self):
        avg_size = np.mean([len(e) for e in self.hyperedges]) if self.hyperedges else 0
        return f"Hypergraph(n_nodes={self.n_nodes}, n_hyperedges={len(self.hyperedges)}, avg_size={avg_size:.1f})"
