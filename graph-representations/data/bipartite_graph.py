"""
Bipartite graph generator - graphs with two distinct node sets.
"""

import numpy as np
from typing import Tuple, Optional, List


class BipartiteGraph:
    """
    A bipartite graph with two disjoint node sets U and V.

    In a bipartite graph, edges only connect nodes from U to nodes in V,
    never within the same set. The natural representation is a rectangular
    biadjacency matrix B of shape (|U|, |V|) where B[i,j] = 1 if there's
    an edge between u_i and v_j.

    IMPORTANT: Using a square adjacency matrix for bipartite graphs is
    mathematically incorrect and leads to:
    - Incorrect eigenvalue computation
    - Degree inflation when projecting to single-mode networks
    - Loss of the bipartite structure constraint

    Common examples: user-item interactions, author-paper networks,
    drug-target interactions.
    """

    def __init__(self, n_left: int, n_right: int, edges: Optional[List[Tuple[int, int]]] = None):
        """
        Initialize a bipartite graph.

        Parameters
        ----------
        n_left : int
            Number of nodes in the left partition (U)
        n_right : int
            Number of nodes in the right partition (V)
        edges : list of tuples, optional
            List of (u, v) edges where u is in U and v is in V.
            Indices are 0-based within each partition.
        """
        self.n_left = n_left
        self.n_right = n_right
        self.edges = edges if edges is not None else []

    @classmethod
    def random(cls, n_left: int, n_right: int, p: float = 0.3,
               seed: int = None) -> 'BipartiteGraph':
        """
        Generate a random bipartite graph.

        Parameters
        ----------
        n_left : int
            Number of left nodes
        n_right : int
            Number of right nodes
        p : float
            Probability of edge between any left-right pair
        seed : int, optional
            Random seed
        """
        if seed is not None:
            np.random.seed(seed)

        edges = []
        for i in range(n_left):
            for j in range(n_right):
                if np.random.random() < p:
                    edges.append((i, j))

        return cls(n_left, n_right, edges)

    @classmethod
    def user_item_example(cls) -> 'BipartiteGraph':
        """
        Create a small user-item interaction graph for demonstration.

        5 users, 4 items with realistic interaction patterns.
        """
        # Users: Alice(0), Bob(1), Carol(2), David(3), Eve(4)
        # Items: Book(0), Movie(1), Game(2), Music(3)
        edges = [
            (0, 0), (0, 1),           # Alice likes Book, Movie
            (1, 1), (1, 2), (1, 3),   # Bob likes Movie, Game, Music
            (2, 0), (2, 3),           # Carol likes Book, Music
            (3, 2), (3, 3),           # David likes Game, Music
            (4, 0), (4, 1), (4, 2),   # Eve likes Book, Movie, Game
        ]
        graph = cls(5, 4, edges)
        graph.left_labels = ['Alice', 'Bob', 'Carol', 'David', 'Eve']
        graph.right_labels = ['Book', 'Movie', 'Game', 'Music']
        return graph

    def get_biadjacency_matrix(self) -> np.ndarray:
        """
        Return the biadjacency matrix B.

        This is the CORRECT representation for bipartite graphs.

        Returns
        -------
        B : np.ndarray of shape (n_left, n_right)
            B[i,j] = 1 if edge (i,j) exists
        """
        B = np.zeros((self.n_left, self.n_right))
        for i, j in self.edges:
            B[i, j] = 1
        return B

    def get_full_adjacency_matrix(self) -> np.ndarray:
        """
        Return the full adjacency matrix (block form).

        This embeds the bipartite graph in a square matrix:

            A = | 0   B  |
                | B^T 0  |

        This preserves the bipartite structure while allowing
        standard graph operations.

        Returns
        -------
        A : np.ndarray of shape (n_left + n_right, n_left + n_right)
        """
        B = self.get_biadjacency_matrix()
        n_total = self.n_left + self.n_right
        A = np.zeros((n_total, n_total))
        A[:self.n_left, self.n_left:] = B
        A[self.n_left:, :self.n_left] = B.T
        return A

    def get_user_similarity_correct(self) -> np.ndarray:
        """
        Compute user-user similarity using the correct formula.

        S = B @ B^T gives the co-interaction matrix where
        S[i,j] = number of items both user i and user j interacted with.

        This is derived from the biadjacency matrix, preserving
        the bipartite structure.
        """
        B = self.get_biadjacency_matrix()
        return B @ B.T

    def get_item_similarity_correct(self) -> np.ndarray:
        """
        Compute item-item similarity using the correct formula.

        S = B^T @ B gives the co-interaction matrix where
        S[i,j] = number of users who interacted with both item i and item j.
        """
        B = self.get_biadjacency_matrix()
        return B.T @ B

    def project_to_left(self) -> np.ndarray:
        """
        Project to a left-node graph (e.g., user-user network).

        WARNING: This projection loses information about edge weights
        and can create degree inflation artifacts. Use with caution
        and prefer the original bipartite representation when possible.
        """
        S = self.get_user_similarity_correct()
        # Remove self-loops
        np.fill_diagonal(S, 0)
        return S

    def project_to_right(self) -> np.ndarray:
        """
        Project to a right-node graph (e.g., item-item network).

        WARNING: Same caveats as project_to_left.
        """
        S = self.get_item_similarity_correct()
        np.fill_diagonal(S, 0)
        return S

    def get_left_degrees(self) -> np.ndarray:
        """Return degree of each left node (number of right neighbors)."""
        B = self.get_biadjacency_matrix()
        return B.sum(axis=1)

    def get_right_degrees(self) -> np.ndarray:
        """Return degree of each right node (number of left neighbors)."""
        B = self.get_biadjacency_matrix()
        return B.sum(axis=0)

    def __repr__(self):
        return f"BipartiteGraph(n_left={self.n_left}, n_right={self.n_right}, n_edges={len(self.edges)})"
