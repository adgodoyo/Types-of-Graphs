"""
Temporal tensor representation for time-varying graphs.
"""

import numpy as np
from typing import List, Tuple, Optional


class TemporalTensor:
    """
    Temporal tensor representation for time-varying graphs.

    A temporal graph is represented as a 3D tensor A[t, i, j] where:
    - t indexes time steps (0, 1, ..., T-1)
    - A[t, i, j] = 1 if edge (i, j) exists at time t

    WHY THIS MATTERS:
    - Flattening to a single matrix loses causality
    - Static diffusion can create impossible paths
    - Temporal reachability != static reachability
    - The correct Laplacian must incorporate time ordering

    This is the foundation of temporal network analysis,
    epidemic spreading models, and causal inference on networks.
    """

    def __init__(self, tensor: np.ndarray):
        """
        Initialize from a 3D tensor.

        Parameters
        ----------
        tensor : np.ndarray
            Tensor of shape (n_timesteps, n_nodes, n_nodes)
        """
        assert tensor.ndim == 3, "Temporal tensor must be 3D"
        assert tensor.shape[1] == tensor.shape[2], "Spatial dimensions must be square"

        self.tensor = tensor
        self.n_timesteps, self.n_nodes, _ = tensor.shape

    @classmethod
    def from_temporal_edges(cls, n_nodes: int, n_timesteps: int,
                            edges: List[Tuple[int, int, int]]) -> 'TemporalTensor':
        """
        Create from list of (time, i, j) edges.
        """
        tensor = np.zeros((n_timesteps, n_nodes, n_nodes))
        for t, i, j in edges:
            tensor[t, i, j] = 1
            tensor[t, j, i] = 1  # Undirected
        return cls(tensor)

    def get_snapshot(self, t: int) -> np.ndarray:
        """Return the adjacency matrix at time t."""
        return self.tensor[t].copy()

    def get_flattened(self, method: str = 'union') -> np.ndarray:
        """
        Flatten to a single adjacency matrix.

        WARNING: This loses temporal information!

        Parameters
        ----------
        method : str
            'union': Edge exists if it exists at any time
            'sum': Edge weight = number of times it appears
            'mean': Edge weight = fraction of times it appears
        """
        if method == 'union':
            return (self.tensor.sum(axis=0) > 0).astype(float)
        elif method == 'sum':
            return self.tensor.sum(axis=0)
        elif method == 'mean':
            return self.tensor.mean(axis=0)
        else:
            raise ValueError(f"Unknown method: {method}")

    def temporal_degree_sequence(self) -> np.ndarray:
        """
        Compute degree of each node at each time step.

        Returns
        -------
        degrees : np.ndarray of shape (n_timesteps, n_nodes)
        """
        return self.tensor.sum(axis=2)

    def activity_timeline(self, node: int) -> np.ndarray:
        """
        Return the activity (degree) of a node over time.
        """
        return self.tensor[:, node, :].sum(axis=1)

    def temporal_walk_matrix(self) -> np.ndarray:
        """
        Compute the temporal walk matrix.

        W[i, j] = 1 if there exists a time-respecting path from i to j
        starting at any time.

        This is computed by chaining adjacency matrices in time order:
        W = A_0 @ A_1 @ ... @ A_{T-1}

        But more correctly, we track reachability through time.
        """
        # Start with identity (each node reaches itself)
        reach = np.eye(self.n_nodes)

        for t in range(self.n_timesteps):
            A_t = self.tensor[t]
            # Nodes reachable at time t can spread to their neighbors
            reach = reach @ (np.eye(self.n_nodes) + A_t)
            reach = (reach > 0).astype(float)

        return reach

    def static_walk_matrix(self) -> np.ndarray:
        """
        Compute reachability on the flattened (static) graph.

        This demonstrates how static analysis over-estimates reachability.
        """
        A_static = self.get_flattened('union')

        # Compute transitive closure
        reach = np.eye(self.n_nodes)
        power = np.eye(self.n_nodes)

        for _ in range(self.n_nodes):
            power = power @ (np.eye(self.n_nodes) + A_static)
            reach = (reach + power > 0).astype(float)

        return reach

    def reachability_comparison(self, source: int) -> dict:
        """
        Compare temporal vs static reachability from a source node.

        Returns
        -------
        dict with:
            'temporal': nodes reachable via time-respecting paths
            'static': nodes reachable on flattened graph
            'spurious': nodes only reachable in static (false positives)
        """
        temporal_reach = set(np.where(self.temporal_walk_matrix()[source] > 0)[0])
        static_reach = set(np.where(self.static_walk_matrix()[source] > 0)[0])

        return {
            'temporal': temporal_reach,
            'static': static_reach,
            'spurious': static_reach - temporal_reach
        }

    def causal_path_exists(self, source: int, target: int, start_time: int = 0) -> bool:
        """
        Check if a time-respecting path exists from source to target.

        Parameters
        ----------
        source : int
            Source node
        target : int
            Target node
        start_time : int
            Earliest time the path can start
        """
        reachable = {source}

        for t in range(start_time, self.n_timesteps):
            A_t = self.tensor[t]
            new_reachable = set()
            for node in reachable:
                neighbors = set(np.where(A_t[node] > 0)[0])
                new_reachable.update(neighbors)
            reachable.update(new_reachable)

            if target in reachable:
                return True

        return target in reachable

    def temporal_laplacian(self, t: int) -> np.ndarray:
        """
        Return the Laplacian at a specific time step.

        L_t = D_t - A_t
        """
        A_t = self.tensor[t]
        D_t = np.diag(A_t.sum(axis=1))
        return D_t - A_t

    def supra_adjacency(self) -> np.ndarray:
        """
        Construct the supra-adjacency matrix for multilayer analysis.

        This is a (T*n x T*n) matrix that encodes both:
        - Intra-layer edges (within each time slice)
        - Inter-layer edges (between consecutive time slices)

        Inter-layer edges connect node i at time t to node i at time t+1.
        """
        n_total = self.n_timesteps * self.n_nodes
        supra = np.zeros((n_total, n_total))

        for t in range(self.n_timesteps):
            # Intra-layer edges
            start = t * self.n_nodes
            end = (t + 1) * self.n_nodes
            supra[start:end, start:end] = self.tensor[t]

            # Inter-layer edges (to next time step)
            if t < self.n_timesteps - 1:
                next_start = (t + 1) * self.n_nodes
                next_end = (t + 2) * self.n_nodes
                # Identity coupling (node i connects to itself in next layer)
                supra[start:end, next_start:next_end] = np.eye(self.n_nodes)
                supra[next_start:next_end, start:end] = np.eye(self.n_nodes)

        return supra

    def temporal_betweenness_centrality(self) -> np.ndarray:
        """
        Compute a simplified temporal betweenness centrality.

        This counts how many time-respecting shortest paths pass through each node.
        """
        centrality = np.zeros(self.n_nodes)

        for source in range(self.n_nodes):
            for target in range(self.n_nodes):
                if source != target:
                    # Find time-respecting shortest path
                    path = self._find_temporal_shortest_path(source, target)
                    if path is not None:
                        for node in path[1:-1]:
                            centrality[node] += 1

        # Normalize
        n = self.n_nodes
        if n > 2:
            centrality /= (n - 1) * (n - 2)

        return centrality

    def _find_temporal_shortest_path(self, source: int, target: int) -> Optional[List[int]]:
        """Find shortest time-respecting path using BFS."""
        from collections import deque

        # (node, time, path)
        queue = deque([(source, 0, [source])])
        visited = {(source, 0)}

        while queue:
            node, time, path = queue.popleft()

            if node == target:
                return path

            # Try edges at current time and later
            for t in range(time, self.n_timesteps):
                A_t = self.tensor[t]
                for neighbor in np.where(A_t[node] > 0)[0]:
                    if (neighbor, t) not in visited:
                        visited.add((neighbor, t))
                        queue.append((neighbor, t, path + [neighbor]))

        return None

    def __repr__(self):
        n_edges = int(self.tensor.sum()) // 2  # Undirected
        return f"TemporalTensor(T={self.n_timesteps}, n={self.n_nodes}, total_edges={n_edges})"
