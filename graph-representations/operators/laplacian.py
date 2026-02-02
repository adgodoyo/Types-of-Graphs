"""
Laplacian operators for graphs.

The graph Laplacian is fundamental to:
- Spectral graph theory
- Graph signal processing
- Graph neural networks
- Clustering and embedding
"""

import numpy as np
from typing import Tuple, Optional


def graph_laplacian(adjacency: np.ndarray) -> np.ndarray:
    """
    Compute the unnormalized graph Laplacian.

    L = D - A

    where D is the degree matrix and A is the adjacency matrix.

    Properties:
    - Symmetric for undirected graphs
    - Positive semi-definite
    - Smallest eigenvalue is 0 with eigenvector [1,1,...,1]
    - Multiplicity of 0 = number of connected components
    - L @ x = sum of differences across edges

    Parameters
    ----------
    adjacency : np.ndarray
        Adjacency matrix (n x n)

    Returns
    -------
    L : np.ndarray
        Unnormalized Laplacian
    """
    degrees = adjacency.sum(axis=1)
    D = np.diag(degrees)
    return D - adjacency


def normalized_laplacian(adjacency: np.ndarray) -> np.ndarray:
    """
    Compute the symmetric normalized Laplacian.

    L_sym = I - D^{-1/2} A D^{-1/2}

    Properties:
    - Eigenvalues in [0, 2]
    - Used in spectral clustering
    - Better numerical properties than unnormalized

    Parameters
    ----------
    adjacency : np.ndarray
        Adjacency matrix

    Returns
    -------
    L_sym : np.ndarray
        Symmetric normalized Laplacian
    """
    n = adjacency.shape[0]
    degrees = adjacency.sum(axis=1)

    # Handle zero degrees
    degrees = np.maximum(degrees, 1e-10)

    D_inv_sqrt = np.diag(np.power(degrees, -0.5))
    A_norm = D_inv_sqrt @ adjacency @ D_inv_sqrt

    return np.eye(n) - A_norm


def random_walk_laplacian(adjacency: np.ndarray) -> np.ndarray:
    """
    Compute the random walk Laplacian.

    L_rw = I - D^{-1} A

    Properties:
    - NOT symmetric
    - Row sums are 0
    - Related to random walk on the graph
    - Used in PageRank-type algorithms

    Parameters
    ----------
    adjacency : np.ndarray
        Adjacency matrix

    Returns
    -------
    L_rw : np.ndarray
        Random walk Laplacian
    """
    n = adjacency.shape[0]
    degrees = adjacency.sum(axis=1)
    degrees = np.maximum(degrees, 1e-10)

    D_inv = np.diag(1.0 / degrees)
    A_rw = D_inv @ adjacency

    return np.eye(n) - A_rw


def signless_laplacian(adjacency: np.ndarray) -> np.ndarray:
    """
    Compute the signless Laplacian.

    Q = D + A

    Properties:
    - Positive semi-definite
    - Smallest eigenvalue is 0 iff graph is bipartite
    - Useful for detecting bipartiteness

    Parameters
    ----------
    adjacency : np.ndarray
        Adjacency matrix

    Returns
    -------
    Q : np.ndarray
        Signless Laplacian
    """
    degrees = adjacency.sum(axis=1)
    D = np.diag(degrees)
    return D + adjacency


def laplacian_eigendecomposition(adjacency: np.ndarray,
                                  normalized: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute eigendecomposition of the Laplacian.

    Parameters
    ----------
    adjacency : np.ndarray
        Adjacency matrix
    normalized : bool
        Whether to use normalized Laplacian

    Returns
    -------
    eigenvalues : np.ndarray
        Sorted eigenvalues
    eigenvectors : np.ndarray
        Corresponding eigenvectors (columns)
    """
    if normalized:
        L = normalized_laplacian(adjacency)
    else:
        L = graph_laplacian(adjacency)

    eigenvalues, eigenvectors = np.linalg.eigh(L)

    # Sort by eigenvalue
    idx = np.argsort(eigenvalues)
    return eigenvalues[idx], eigenvectors[:, idx]


def spectral_gap(adjacency: np.ndarray) -> float:
    """
    Compute the spectral gap (algebraic connectivity).

    This is the second smallest eigenvalue of the Laplacian.
    Related to:
    - Graph connectivity (0 = disconnected)
    - Mixing time of random walks
    - Expansion properties

    Parameters
    ----------
    adjacency : np.ndarray
        Adjacency matrix

    Returns
    -------
    gap : float
        Spectral gap (second smallest Laplacian eigenvalue)
    """
    eigenvalues, _ = laplacian_eigendecomposition(adjacency, normalized=False)
    return eigenvalues[1] if len(eigenvalues) > 1 else 0.0


def fiedler_vector(adjacency: np.ndarray) -> np.ndarray:
    """
    Compute the Fiedler vector (second smallest Laplacian eigenvector).

    Used for:
    - Graph partitioning (sign of entries)
    - 1D graph embedding
    - Spectral clustering

    Parameters
    ----------
    adjacency : np.ndarray
        Adjacency matrix

    Returns
    -------
    fiedler : np.ndarray
        Fiedler vector
    """
    _, eigenvectors = laplacian_eigendecomposition(adjacency, normalized=True)
    return eigenvectors[:, 1]


def spectral_clustering(adjacency: np.ndarray, n_clusters: int = 2,
                        normalized: bool = True) -> np.ndarray:
    """
    Perform spectral clustering using Laplacian eigenvectors.

    Parameters
    ----------
    adjacency : np.ndarray
        Adjacency matrix
    n_clusters : int
        Number of clusters
    normalized : bool
        Whether to use normalized Laplacian

    Returns
    -------
    labels : np.ndarray
        Cluster assignment for each node
    """
    # Get first k eigenvectors
    eigenvalues, eigenvectors = laplacian_eigendecomposition(adjacency, normalized)
    embedding = eigenvectors[:, :n_clusters]

    # Normalize rows for normalized spectral clustering
    if normalized:
        norms = np.linalg.norm(embedding, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)
        embedding = embedding / norms

    # Simple k-means (without sklearn dependency)
    labels = _simple_kmeans(embedding, n_clusters)

    return labels


def _simple_kmeans(X: np.ndarray, k: int, max_iter: int = 100) -> np.ndarray:
    """
    Simple k-means clustering.
    """
    n = X.shape[0]

    # Initialize centroids randomly
    idx = np.random.choice(n, k, replace=False)
    centroids = X[idx].copy()

    labels = np.zeros(n, dtype=int)

    for _ in range(max_iter):
        # Assign to nearest centroid
        old_labels = labels.copy()
        for i in range(n):
            distances = [np.linalg.norm(X[i] - centroids[j]) for j in range(k)]
            labels[i] = np.argmin(distances)

        # Update centroids
        for j in range(k):
            mask = labels == j
            if mask.sum() > 0:
                centroids[j] = X[mask].mean(axis=0)

        # Check convergence
        if np.all(labels == old_labels):
            break

    return labels


def graph_fourier_transform(adjacency: np.ndarray, signal: np.ndarray) -> np.ndarray:
    """
    Compute the Graph Fourier Transform of a signal.

    GFT(signal) = U^T @ signal

    where U is the matrix of Laplacian eigenvectors.

    Parameters
    ----------
    adjacency : np.ndarray
        Adjacency matrix
    signal : np.ndarray
        Signal on nodes

    Returns
    -------
    gft : np.ndarray
        Fourier coefficients
    """
    _, U = laplacian_eigendecomposition(adjacency)
    return U.T @ signal


def inverse_graph_fourier_transform(adjacency: np.ndarray,
                                     coefficients: np.ndarray) -> np.ndarray:
    """
    Compute the inverse Graph Fourier Transform.

    iGFT(coefficients) = U @ coefficients

    Parameters
    ----------
    adjacency : np.ndarray
        Adjacency matrix
    coefficients : np.ndarray
        Fourier coefficients

    Returns
    -------
    signal : np.ndarray
        Reconstructed signal
    """
    _, U = laplacian_eigendecomposition(adjacency)
    return U @ coefficients


def spectral_filter(adjacency: np.ndarray, signal: np.ndarray,
                    filter_func: callable) -> np.ndarray:
    """
    Apply a spectral filter to a graph signal.

    filtered = U @ diag(g(lambda)) @ U^T @ signal

    where g is the filter function applied to eigenvalues.

    Parameters
    ----------
    adjacency : np.ndarray
        Adjacency matrix
    signal : np.ndarray
        Input signal
    filter_func : callable
        Function to apply to eigenvalues

    Returns
    -------
    filtered : np.ndarray
        Filtered signal
    """
    eigenvalues, U = laplacian_eigendecomposition(adjacency)

    # Apply filter to eigenvalues
    filtered_eigenvalues = filter_func(eigenvalues)

    # Reconstruct
    return U @ np.diag(filtered_eigenvalues) @ U.T @ signal


def low_pass_filter(adjacency: np.ndarray, signal: np.ndarray,
                    cutoff: float = 0.5) -> np.ndarray:
    """
    Apply a low-pass filter (smoothing).

    Attenuates high-frequency components (large eigenvalues).
    """
    def filter_func(eigenvalues):
        return np.exp(-eigenvalues / cutoff)

    return spectral_filter(adjacency, signal, filter_func)


def high_pass_filter(adjacency: np.ndarray, signal: np.ndarray,
                     cutoff: float = 0.5) -> np.ndarray:
    """
    Apply a high-pass filter (sharpening).

    Attenuates low-frequency components (small eigenvalues).
    """
    def filter_func(eigenvalues):
        return 1 - np.exp(-eigenvalues / cutoff)

    return spectral_filter(adjacency, signal, filter_func)
