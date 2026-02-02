"""
Block adjacency matrix representation for bipartite graphs.
"""

import numpy as np
from typing import Tuple


class BlockAdjacencyMatrix:
    """
    Block adjacency matrix representation for bipartite graphs.

    For a bipartite graph with node sets U (size m) and V (size n),
    the correct representation is the biadjacency matrix B (m x n)
    or equivalently the block matrix:

        A = | 0   B  |
            | B^T 0  |

    This preserves the bipartite constraint: no edges within U or V.

    WHY THIS MATTERS:
    - Eigenvalue spectrum of block matrix has specific structure (symmetric around 0)
    - Random walk has period 2 (alternates between U and V)
    - Projections B @ B^T and B^T @ B have clear interpretations
    - Using a general adjacency matrix loses these guarantees
    """

    def __init__(self, biadjacency: np.ndarray):
        """
        Initialize from biadjacency matrix.

        Parameters
        ----------
        biadjacency : np.ndarray
            Matrix B of shape (n_left, n_right) where B[i,j] = 1
            if there's an edge between left node i and right node j
        """
        self.B = biadjacency
        self.n_left, self.n_right = biadjacency.shape
        self.n_total = self.n_left + self.n_right

    @classmethod
    def from_edges(cls, n_left: int, n_right: int, edges: list) -> 'BlockAdjacencyMatrix':
        """
        Create from edge list.

        Parameters
        ----------
        n_left, n_right : int
            Number of nodes in each partition
        edges : list of (i, j) tuples
            Edges from left partition to right partition
        """
        B = np.zeros((n_left, n_right))
        for i, j in edges:
            B[i, j] = 1
        return cls(B)

    def get_biadjacency(self) -> np.ndarray:
        """Return the biadjacency matrix B."""
        return self.B.copy()

    def get_full_adjacency(self) -> np.ndarray:
        """
        Return the full block adjacency matrix.

            A = | 0   B  |
                | B^T 0  |
        """
        A = np.zeros((self.n_total, self.n_total))
        A[:self.n_left, self.n_left:] = self.B
        A[self.n_left:, :self.n_left] = self.B.T
        return A

    def get_left_projection(self) -> np.ndarray:
        """
        Return the left projection: B @ B^T

        This is an (n_left x n_left) matrix where entry (i,j) is
        the number of right nodes that both left nodes i and j connect to.

        WARNING: This projection loses information!
        """
        return self.B @ self.B.T

    def get_right_projection(self) -> np.ndarray:
        """
        Return the right projection: B^T @ B

        This is an (n_right x n_right) matrix where entry (i,j) is
        the number of left nodes that both right nodes i and j connect to.

        WARNING: This projection loses information!
        """
        return self.B.T @ self.B

    def get_left_degrees(self) -> np.ndarray:
        """Return degrees of left nodes."""
        return self.B.sum(axis=1)

    def get_right_degrees(self) -> np.ndarray:
        """Return degrees of right nodes."""
        return self.B.sum(axis=0)

    def get_bipartite_laplacian(self) -> np.ndarray:
        """
        Return the bipartite Laplacian.

        L = | D_L   -B  |
            | -B^T  D_R |

        where D_L and D_R are degree matrices of left and right nodes.
        """
        D_L = np.diag(self.get_left_degrees())
        D_R = np.diag(self.get_right_degrees())

        L = np.zeros((self.n_total, self.n_total))
        L[:self.n_left, :self.n_left] = D_L
        L[self.n_left:, self.n_left:] = D_R
        L[:self.n_left, self.n_left:] = -self.B
        L[self.n_left:, :self.n_left] = -self.B.T

        return L

    def singular_value_decomposition(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute SVD of the biadjacency matrix.

        B = U @ S @ V^T

        This is more natural for bipartite graphs than eigendecomposition
        of the full adjacency matrix.

        Returns
        -------
        U : np.ndarray
            Left singular vectors (embedding of left nodes)
        S : np.ndarray
            Singular values
        Vt : np.ndarray
            Right singular vectors transposed (embedding of right nodes)
        """
        return np.linalg.svd(self.B, full_matrices=False)

    def eigenspectrum_comparison(self) -> dict:
        """
        Compare eigenvalue spectra of different representations.

        Returns dict with:
        - 'biadjacency_svd': Singular values of B
        - 'full_adjacency': Eigenvalues of full block matrix
        - 'left_projection': Eigenvalues of B @ B^T
        - 'right_projection': Eigenvalues of B^T @ B

        DEMONSTRATES: The relationship between these spectra
        """
        # SVD of biadjacency
        _, S, _ = self.singular_value_decomposition()

        # Eigenvalues of full adjacency (should be +/- singular values)
        A = self.get_full_adjacency()
        eig_full = np.linalg.eigvalsh(A)

        # Eigenvalues of projections (should be squares of singular values)
        eig_left = np.linalg.eigvalsh(self.get_left_projection())
        eig_right = np.linalg.eigvalsh(self.get_right_projection())

        return {
            'biadjacency_svd': np.sort(S)[::-1],
            'full_adjacency': np.sort(eig_full)[::-1],
            'left_projection': np.sort(eig_left)[::-1],
            'right_projection': np.sort(eig_right)[::-1]
        }

    def normalized_biadjacency(self) -> np.ndarray:
        """
        Return normalized biadjacency: D_L^{-1/2} B D_R^{-1/2}

        Used in bipartite spectral clustering.
        """
        d_L = self.get_left_degrees()
        d_R = self.get_right_degrees()

        # Avoid division by zero
        d_L_inv_sqrt = np.diag(np.power(d_L + 1e-10, -0.5))
        d_R_inv_sqrt = np.diag(np.power(d_R + 1e-10, -0.5))

        return d_L_inv_sqrt @ self.B @ d_R_inv_sqrt

    def bipartite_random_walk(self, start: int, steps: int, is_left: bool = True) -> list:
        """
        Simulate a random walk on the bipartite graph.

        The walk alternates between left and right partitions.

        Parameters
        ----------
        start : int
            Starting node index (within its partition)
        steps : int
            Number of steps
        is_left : bool
            Whether start node is in left partition
        """
        path = [(start, 'L' if is_left else 'R')]
        current = start
        in_left = is_left

        for _ in range(steps):
            if in_left:
                # Move to right partition
                neighbors = np.where(self.B[current] > 0)[0]
            else:
                # Move to left partition
                neighbors = np.where(self.B[:, current] > 0)[0]

            if len(neighbors) == 0:
                break

            current = np.random.choice(neighbors)
            in_left = not in_left
            path.append((current, 'L' if in_left else 'R'))

        return path

    def __repr__(self):
        n_edges = int(self.B.sum())
        return f"BlockAdjacencyMatrix(n_left={self.n_left}, n_right={self.n_right}, n_edges={n_edges})"
