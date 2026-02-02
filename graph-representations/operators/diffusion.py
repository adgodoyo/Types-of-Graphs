"""
Diffusion operators for different graph types.

Diffusion (or heat equation, or smoothing) on graphs is a fundamental operation
that reveals how information/heat/probability spreads through the network structure.

The key insight: using the WRONG representation leads to WRONG diffusion dynamics.
"""

import numpy as np
from typing import List, Tuple, Optional


def simple_diffusion(adjacency: np.ndarray, signal: np.ndarray,
                     n_steps: int = 10, alpha: float = 0.5) -> np.ndarray:
    """
    Run diffusion on a simple graph.

    The diffusion equation:
        x_{t+1} = (1 - alpha) * x_t + alpha * D^{-1} A * x_t
                = x_t - alpha * L_rw * x_t

    where L_rw = I - D^{-1}A is the random walk Laplacian.

    Parameters
    ----------
    adjacency : np.ndarray
        Adjacency matrix A (n x n)
    signal : np.ndarray
        Initial signal on nodes (n,)
    n_steps : int
        Number of diffusion steps
    alpha : float
        Diffusion rate (0 = no diffusion, 1 = full mixing)

    Returns
    -------
    trajectory : np.ndarray
        Signal at each time step (n_steps+1 x n)
    """
    n = adjacency.shape[0]
    degrees = adjacency.sum(axis=1)

    # Handle isolated nodes
    degrees = np.maximum(degrees, 1e-10)

    # Random walk normalized adjacency
    D_inv = np.diag(1.0 / degrees)
    A_rw = D_inv @ adjacency

    # Diffusion operator
    diffusion_op = (1 - alpha) * np.eye(n) + alpha * A_rw

    # Run diffusion
    trajectory = np.zeros((n_steps + 1, n))
    trajectory[0] = signal

    x = signal.copy()
    for t in range(n_steps):
        x = diffusion_op @ x
        trajectory[t + 1] = x

    return trajectory


def temporal_diffusion(temporal_tensor: np.ndarray, signal: np.ndarray,
                       alpha: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run diffusion on a temporal graph respecting causality.

    At each time step t, diffusion only uses edges present at that time.
    This is the CORRECT way to model spreading on temporal networks.

    Also computes what would happen with INCORRECT static diffusion
    for comparison.

    Parameters
    ----------
    temporal_tensor : np.ndarray
        Temporal adjacency tensor (T x n x n)
    signal : np.ndarray
        Initial signal on nodes (n,)
    alpha : float
        Diffusion rate

    Returns
    -------
    temporal_trajectory : np.ndarray
        Signal evolution with correct temporal diffusion (T+1 x n)
    static_trajectory : np.ndarray
        Signal evolution with incorrect static diffusion (T+1 x n)
    """
    T, n, _ = temporal_tensor.shape

    # Temporal diffusion (correct)
    temporal_traj = np.zeros((T + 1, n))
    temporal_traj[0] = signal

    x_temporal = signal.copy()
    for t in range(T):
        A_t = temporal_tensor[t]
        degrees_t = A_t.sum(axis=1)
        degrees_t = np.maximum(degrees_t, 1e-10)
        D_inv_t = np.diag(1.0 / degrees_t)

        # Diffusion at this time step
        x_temporal = (1 - alpha) * x_temporal + alpha * D_inv_t @ A_t @ x_temporal
        temporal_traj[t + 1] = x_temporal

    # Static diffusion (incorrect)
    A_static = (temporal_tensor.sum(axis=0) > 0).astype(float)
    static_traj = simple_diffusion(A_static, signal, n_steps=T, alpha=alpha)

    return temporal_traj, static_traj


def bipartite_diffusion(biadjacency: np.ndarray, signal_left: np.ndarray,
                        n_steps: int = 10, alpha: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run diffusion on a bipartite graph.

    Correct bipartite diffusion alternates between partitions:
    1. Signal on left nodes spreads to right nodes
    2. Signal on right nodes spreads back to left nodes

    This respects the bipartite structure where information must
    pass through the opposite partition.

    Parameters
    ----------
    biadjacency : np.ndarray
        Biadjacency matrix B (n_left x n_right)
    signal_left : np.ndarray
        Initial signal on left nodes (n_left,)
    n_steps : int
        Number of diffusion steps (each step = left->right->left)
    alpha : float
        Diffusion rate

    Returns
    -------
    left_trajectory : np.ndarray
        Signal on left nodes over time
    right_trajectory : np.ndarray
        Signal on right nodes over time
    """
    n_left, n_right = biadjacency.shape

    # Degree normalization
    d_left = biadjacency.sum(axis=1)
    d_right = biadjacency.sum(axis=0)

    d_left = np.maximum(d_left, 1e-10)
    d_right = np.maximum(d_right, 1e-10)

    D_left_inv = np.diag(1.0 / d_left)
    D_right_inv = np.diag(1.0 / d_right)

    # Normalized transition matrices
    # Left to Right: D_R^{-1} B^T
    L_to_R = D_right_inv @ biadjacency.T
    # Right to Left: D_L^{-1} B
    R_to_L = D_left_inv @ biadjacency

    # Trajectories
    left_traj = np.zeros((n_steps + 1, n_left))
    right_traj = np.zeros((n_steps + 1, n_right))

    left_traj[0] = signal_left
    # Initial right signal from diffusion
    right_traj[0] = alpha * L_to_R @ signal_left

    x_left = signal_left.copy()
    x_right = right_traj[0].copy()

    for t in range(1, n_steps + 1):
        # Left receives from right
        x_left = (1 - alpha) * x_left + alpha * R_to_L @ x_right
        # Right receives from (new) left
        x_right = (1 - alpha) * x_right + alpha * L_to_R @ x_left

        left_traj[t] = x_left
        right_traj[t] = x_right

    return left_traj, right_traj


def hypergraph_diffusion(incidence: np.ndarray, signal: np.ndarray,
                         n_steps: int = 10, alpha: float = 0.5,
                         edge_weights: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run diffusion on a hypergraph.

    Correct hypergraph diffusion:
    1. Signal from nodes aggregates to hyperedges
    2. Hyperedges distribute signal back to all their nodes

    This is different from clique-expanded diffusion!

    Parameters
    ----------
    incidence : np.ndarray
        Incidence matrix H (n_nodes x n_edges)
    signal : np.ndarray
        Initial signal on nodes
    n_steps : int
        Number of diffusion steps
    alpha : float
        Diffusion rate
    edge_weights : np.ndarray, optional
        Weights for each hyperedge

    Returns
    -------
    hyper_trajectory : np.ndarray
        Correct hypergraph diffusion (n_steps+1 x n_nodes)
    clique_trajectory : np.ndarray
        Incorrect clique-expanded diffusion (n_steps+1 x n_nodes)
    """
    n_nodes, n_edges = incidence.shape

    if edge_weights is None:
        edge_weights = np.ones(n_edges)

    W = np.diag(edge_weights)

    # Node degrees and edge sizes
    d_v = incidence.sum(axis=1)
    d_e = incidence.sum(axis=0)

    d_v = np.maximum(d_v, 1e-10)
    d_e = np.maximum(d_e, 1e-10)

    D_v_inv = np.diag(1.0 / d_v)
    D_e_inv = np.diag(1.0 / d_e)

    # Hypergraph diffusion operator: D_v^{-1} H W D_e^{-1} H^T
    hyper_op = D_v_inv @ incidence @ W @ D_e_inv @ incidence.T
    hyper_diffusion = (1 - alpha) * np.eye(n_nodes) + alpha * hyper_op

    # Clique expansion adjacency
    A_clique = incidence @ W @ incidence.T
    np.fill_diagonal(A_clique, 0)
    d_clique = A_clique.sum(axis=1)
    d_clique = np.maximum(d_clique, 1e-10)
    D_clique_inv = np.diag(1.0 / d_clique)
    clique_diffusion = (1 - alpha) * np.eye(n_nodes) + alpha * D_clique_inv @ A_clique

    # Run both diffusions
    hyper_traj = np.zeros((n_steps + 1, n_nodes))
    clique_traj = np.zeros((n_steps + 1, n_nodes))

    hyper_traj[0] = signal
    clique_traj[0] = signal

    x_hyper = signal.copy()
    x_clique = signal.copy()

    for t in range(n_steps):
        x_hyper = hyper_diffusion @ x_hyper
        x_clique = clique_diffusion @ x_clique

        hyper_traj[t + 1] = x_hyper
        clique_traj[t + 1] = x_clique

    return hyper_traj, clique_traj


def compare_diffusion_all(
    simple_adj: np.ndarray,
    bipartite_biadj: np.ndarray,
    temporal_tensor: np.ndarray,
    hyper_incidence: np.ndarray,
    n_steps: int = 10,
    alpha: float = 0.5
) -> dict:
    """
    Run diffusion experiments on all graph types and compare results.

    Parameters
    ----------
    simple_adj : np.ndarray
        Adjacency matrix for simple graph
    bipartite_biadj : np.ndarray
        Biadjacency matrix for bipartite graph
    temporal_tensor : np.ndarray
        Temporal tensor for temporal graph
    hyper_incidence : np.ndarray
        Incidence matrix for hypergraph
    n_steps : int
        Number of diffusion steps
    alpha : float
        Diffusion rate

    Returns
    -------
    results : dict
        Dictionary containing all diffusion trajectories and comparisons
    """
    results = {}

    # Simple graph
    n_simple = simple_adj.shape[0]
    signal_simple = np.zeros(n_simple)
    signal_simple[0] = 1.0  # Delta at node 0
    results['simple'] = {
        'trajectory': simple_diffusion(simple_adj, signal_simple, n_steps, alpha),
        'type': 'simple'
    }

    # Bipartite graph
    n_left = bipartite_biadj.shape[0]
    signal_left = np.zeros(n_left)
    signal_left[0] = 1.0
    left_traj, right_traj = bipartite_diffusion(bipartite_biadj, signal_left, n_steps, alpha)
    results['bipartite'] = {
        'left_trajectory': left_traj,
        'right_trajectory': right_traj,
        'type': 'bipartite'
    }

    # Temporal graph
    n_temporal = temporal_tensor.shape[1]
    signal_temporal = np.zeros(n_temporal)
    signal_temporal[0] = 1.0
    temporal_traj, static_traj = temporal_diffusion(temporal_tensor, signal_temporal, alpha)
    results['temporal'] = {
        'correct': temporal_traj,
        'incorrect_static': static_traj,
        'type': 'temporal',
        'difference': np.linalg.norm(temporal_traj[-1] - static_traj[-1])
    }

    # Hypergraph
    n_hyper = hyper_incidence.shape[0]
    signal_hyper = np.zeros(n_hyper)
    signal_hyper[0] = 1.0
    hyper_traj, clique_traj = hypergraph_diffusion(hyper_incidence, signal_hyper, n_steps, alpha)
    results['hypergraph'] = {
        'correct': hyper_traj,
        'incorrect_clique': clique_traj,
        'type': 'hypergraph',
        'difference': np.linalg.norm(hyper_traj[-1] - clique_traj[-1])
    }

    return results


def convergence_rate(trajectory: np.ndarray) -> float:
    """
    Estimate the convergence rate of diffusion.

    Returns the ratio ||x_{t+1} - x_t|| / ||x_t - x_{t-1}||
    averaged over the trajectory.
    """
    rates = []
    for t in range(1, len(trajectory) - 1):
        diff_prev = np.linalg.norm(trajectory[t] - trajectory[t-1])
        diff_curr = np.linalg.norm(trajectory[t+1] - trajectory[t])
        if diff_prev > 1e-10:
            rates.append(diff_curr / diff_prev)

    return np.mean(rates) if rates else 0.0


def steady_state_distance(trajectory: np.ndarray) -> np.ndarray:
    """
    Compute distance from steady state over time.

    Assumes the last state is close to steady state.
    """
    steady = trajectory[-1]
    distances = [np.linalg.norm(trajectory[t] - steady) for t in range(len(trajectory))]
    return np.array(distances)
