"""
Hypergraph Laplacian operators.

Hypergraph Laplacians are fundamentally different from clique-expanded Laplacians.
Using the wrong one leads to incorrect spectral properties and dynamics.
"""

import numpy as np
from typing import Tuple, Dict, Optional


def hypergraph_laplacian(incidence: np.ndarray,
                          edge_weights: np.ndarray = None) -> np.ndarray:
    """
    Compute the hypergraph Laplacian.

    L = D_v - H @ W @ D_e^{-1} @ H^T

    where:
    - D_v is the node degree matrix
    - D_e is the hyperedge size matrix
    - W is the edge weight matrix
    - H is the incidence matrix

    This accounts for hyperedge sizes: larger hyperedges contribute less
    per node than smaller ones.

    Parameters
    ----------
    incidence : np.ndarray
        Incidence matrix H (n_nodes x n_edges)
    edge_weights : np.ndarray, optional
        Weights for each hyperedge

    Returns
    -------
    L : np.ndarray
        Hypergraph Laplacian
    """
    n_nodes, n_edges = incidence.shape

    if edge_weights is None:
        edge_weights = np.ones(n_edges)

    W = np.diag(edge_weights)

    # Node degrees: sum over edges, weighted
    d_v = incidence @ edge_weights
    D_v = np.diag(d_v)

    # Edge sizes
    d_e = incidence.sum(axis=0)
    d_e = np.maximum(d_e, 1e-10)
    D_e_inv = np.diag(1.0 / d_e)

    # Hypergraph adjacency: H @ W @ D_e^{-1} @ H^T
    A = incidence @ W @ D_e_inv @ incidence.T

    return D_v - A


def hypergraph_normalized_laplacian(incidence: np.ndarray,
                                     edge_weights: np.ndarray = None) -> np.ndarray:
    """
    Compute the normalized hypergraph Laplacian.

    L_norm = I - D_v^{-1/2} @ H @ W @ D_e^{-1} @ H^T @ D_v^{-1/2}

    Parameters
    ----------
    incidence : np.ndarray
        Incidence matrix
    edge_weights : np.ndarray, optional
        Edge weights

    Returns
    -------
    L_norm : np.ndarray
        Normalized hypergraph Laplacian
    """
    n_nodes, n_edges = incidence.shape

    if edge_weights is None:
        edge_weights = np.ones(n_edges)

    W = np.diag(edge_weights)

    # Node degrees
    d_v = incidence @ edge_weights
    d_v = np.maximum(d_v, 1e-10)
    D_v_inv_sqrt = np.diag(np.power(d_v, -0.5))

    # Edge sizes
    d_e = incidence.sum(axis=0)
    d_e = np.maximum(d_e, 1e-10)
    D_e_inv = np.diag(1.0 / d_e)

    # Normalized adjacency
    A_norm = D_v_inv_sqrt @ incidence @ W @ D_e_inv @ incidence.T @ D_v_inv_sqrt

    return np.eye(n_nodes) - A_norm


def clique_laplacian(incidence: np.ndarray,
                      edge_weights: np.ndarray = None) -> np.ndarray:
    """
    Compute the Laplacian of the clique-expanded graph.

    WARNING: This is the INCORRECT representation for hypergraphs!

    Each hyperedge is replaced by a clique, giving adjacency:
    A_clique = H @ W @ H^T - diag(d_v * w)

    Parameters
    ----------
    incidence : np.ndarray
        Incidence matrix
    edge_weights : np.ndarray, optional
        Edge weights

    Returns
    -------
    L_clique : np.ndarray
        Laplacian of clique-expanded graph
    """
    n_nodes, n_edges = incidence.shape

    if edge_weights is None:
        edge_weights = np.ones(n_edges)

    W = np.diag(edge_weights)

    # Clique adjacency (with self-loops)
    A_with_selfloops = incidence @ W @ incidence.T

    # Remove self-loops
    A_clique = A_with_selfloops.copy()
    np.fill_diagonal(A_clique, 0)

    # Degree matrix
    d_clique = A_clique.sum(axis=1)
    D_clique = np.diag(d_clique)

    return D_clique - A_clique


def compare_hypergraph_spectra(incidence: np.ndarray,
                                edge_weights: np.ndarray = None) -> Dict:
    """
    Compare spectral properties of hypergraph vs clique Laplacians.

    This demonstrates how clique expansion distorts the spectrum.

    Parameters
    ----------
    incidence : np.ndarray
        Incidence matrix
    edge_weights : np.ndarray, optional
        Edge weights

    Returns
    -------
    comparison : dict
        Contains eigenvalues, spectral gaps, and other metrics for both
    """
    L_hyper = hypergraph_laplacian(incidence, edge_weights)
    L_clique = clique_laplacian(incidence, edge_weights)
    L_hyper_norm = hypergraph_normalized_laplacian(incidence, edge_weights)

    # Eigenvalues
    eig_hyper = np.sort(np.linalg.eigvalsh(L_hyper))
    eig_clique = np.sort(np.linalg.eigvalsh(L_clique))
    eig_hyper_norm = np.sort(np.linalg.eigvalsh(L_hyper_norm))

    # Spectral gaps (second smallest eigenvalue)
    gap_hyper = eig_hyper[1] if len(eig_hyper) > 1 else 0
    gap_clique = eig_clique[1] if len(eig_clique) > 1 else 0
    gap_hyper_norm = eig_hyper_norm[1] if len(eig_hyper_norm) > 1 else 0

    # Largest eigenvalues
    max_hyper = eig_hyper[-1]
    max_clique = eig_clique[-1]

    return {
        'hypergraph_eigenvalues': eig_hyper,
        'clique_eigenvalues': eig_clique,
        'normalized_eigenvalues': eig_hyper_norm,
        'hypergraph_spectral_gap': gap_hyper,
        'clique_spectral_gap': gap_clique,
        'normalized_spectral_gap': gap_hyper_norm,
        'hypergraph_spectral_radius': max_hyper,
        'clique_spectral_radius': max_clique,
        'gap_distortion': abs(gap_clique - gap_hyper) / (gap_hyper + 1e-10),
        'radius_distortion': abs(max_clique - max_hyper) / (max_hyper + 1e-10)
    }


def hypergraph_embedding(incidence: np.ndarray, dim: int = 2,
                          normalized: bool = True) -> np.ndarray:
    """
    Compute spectral embedding of hypergraph nodes.

    Uses the smallest non-trivial eigenvectors of the hypergraph Laplacian.

    Parameters
    ----------
    incidence : np.ndarray
        Incidence matrix
    dim : int
        Embedding dimension
    normalized : bool
        Whether to use normalized Laplacian

    Returns
    -------
    embedding : np.ndarray
        Node embedding (n_nodes x dim)
    """
    if normalized:
        L = hypergraph_normalized_laplacian(incidence)
    else:
        L = hypergraph_laplacian(incidence)

    eigenvalues, eigenvectors = np.linalg.eigh(L)

    # Skip the trivial eigenvector
    idx = np.argsort(eigenvalues)
    embedding = eigenvectors[:, idx[1:dim+1]]

    return embedding


def clique_embedding(incidence: np.ndarray, dim: int = 2) -> np.ndarray:
    """
    Compute spectral embedding using the INCORRECT clique Laplacian.

    For comparison with correct hypergraph embedding.
    """
    L = clique_laplacian(incidence)

    # Normalize
    d = np.diag(L)
    d = np.maximum(d, 1e-10)
    D_inv_sqrt = np.diag(np.power(d, -0.5))
    L_norm = D_inv_sqrt @ L @ D_inv_sqrt

    eigenvalues, eigenvectors = np.linalg.eigh(L_norm)

    idx = np.argsort(eigenvalues)
    embedding = eigenvectors[:, idx[1:dim+1]]

    return embedding


def embedding_distortion(incidence: np.ndarray, dim: int = 2) -> float:
    """
    Compute how much the clique embedding differs from hypergraph embedding.

    Uses Procrustes distance after optimal alignment.
    """
    emb_hyper = hypergraph_embedding(incidence, dim)
    emb_clique = clique_embedding(incidence, dim)

    # Center embeddings
    emb_hyper = emb_hyper - emb_hyper.mean(axis=0)
    emb_clique = emb_clique - emb_clique.mean(axis=0)

    # Optimal rotation (Procrustes)
    U, _, Vt = np.linalg.svd(emb_hyper.T @ emb_clique)
    R = Vt.T @ U.T

    emb_clique_aligned = emb_clique @ R

    # Frobenius distance
    return np.linalg.norm(emb_hyper - emb_clique_aligned) / np.sqrt(emb_hyper.shape[0])


def hypergraph_cheeger_constant(incidence: np.ndarray) -> Tuple[float, float]:
    """
    Compute bounds on the Cheeger constant from the spectral gap.

    The Cheeger constant measures how easy it is to "cut" the hypergraph.
    Cheeger inequality: lambda_2 / 2 <= h <= sqrt(2 * lambda_2)

    Returns
    -------
    lower_bound : float
    upper_bound : float
    """
    L = hypergraph_normalized_laplacian(incidence)
    eigenvalues = np.sort(np.linalg.eigvalsh(L))
    lambda_2 = eigenvalues[1] if len(eigenvalues) > 1 else 0

    lower = lambda_2 / 2
    upper = np.sqrt(2 * lambda_2)

    return lower, upper
