"""
Temporal graph generator - graphs that evolve over time.
"""

import numpy as np
from typing import List, Tuple, Optional


class TemporalGraph:
    """
    A temporal (time-varying) graph where edges can appear and disappear over time.

    The natural representation is a 3D tensor A[t, i, j] where:
    - t is the time step
    - A[t, i, j] = 1 if there's an edge from i to j at time t

    CRITICAL INSIGHT: Flattening a temporal graph into a single static adjacency
    matrix (by summing or OR-ing over time) destroys causal structure and can
    lead to:
    - Spurious paths that never existed (temporal shortcuts)
    - Violation of causality in diffusion/spreading processes
    - Incorrect reachability analysis

    Common examples: contact networks, communication networks, financial transactions.
    """

    def __init__(self, n_nodes: int, n_timesteps: int,
                 temporal_edges: Optional[List[Tuple[int, int, int]]] = None):
        """
        Initialize a temporal graph.

        Parameters
        ----------
        n_nodes : int
            Number of nodes (constant across time)
        n_timesteps : int
            Number of discrete time steps
        temporal_edges : list of tuples, optional
            List of (t, i, j) edges where t is the time step.
        """
        self.n_nodes = n_nodes
        self.n_timesteps = n_timesteps
        self.temporal_edges = temporal_edges if temporal_edges is not None else []

    @classmethod
    def random(cls, n_nodes: int, n_timesteps: int, p: float = 0.2,
               seed: int = None) -> 'TemporalGraph':
        """
        Generate a random temporal graph where edges appear independently at each time.
        """
        if seed is not None:
            np.random.seed(seed)

        edges = []
        for t in range(n_timesteps):
            for i in range(n_nodes):
                for j in range(i + 1, n_nodes):
                    if np.random.random() < p:
                        edges.append((t, i, j))

        return cls(n_nodes, n_timesteps, edges)

    @classmethod
    def spreading_example(cls) -> 'TemporalGraph':
        """
        Create a temporal graph demonstrating information spreading.

        Shows how information can spread from node 0 to node 4 through
        time-respecting paths, but NOT through paths that violate causality.

        Time 0: 0 -- 1
        Time 1: 1 -- 2
        Time 2: 2 -- 3
        Time 3: 3 -- 4

        Valid path: 0 -> 1 -> 2 -> 3 -> 4 (time-respecting)
        Invalid in static view: 0 -> 3 (no direct contact at same time)
        """
        edges = [
            (0, 0, 1),  # Time 0: Node 0 contacts Node 1
            (1, 1, 2),  # Time 1: Node 1 contacts Node 2
            (2, 2, 3),  # Time 2: Node 2 contacts Node 3
            (3, 3, 4),  # Time 3: Node 3 contacts Node 4
            # Add some noise edges that don't form valid temporal paths
            (3, 0, 2),  # Time 3: Node 0 contacts Node 2 (too late!)
            (0, 3, 4),  # Time 0: Node 3 contacts Node 4 (too early!)
        ]
        return cls(5, 4, edges)

    @classmethod
    def contact_network(cls, n_nodes: int = 10, n_timesteps: int = 5,
                        seed: int = 42) -> 'TemporalGraph':
        """
        Generate a realistic contact network where:
        - Some edges persist across multiple timesteps
        - Some edges appear and disappear
        - Clustering tends to be preserved
        """
        if seed is not None:
            np.random.seed(seed)

        edges = []
        # Create some persistent edges (friendships)
        persistent = []
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                if np.random.random() < 0.15:
                    persistent.append((i, j))

        for t in range(n_timesteps):
            # Persistent edges appear with high probability
            for i, j in persistent:
                if np.random.random() < 0.8:
                    edges.append((t, i, j))

            # Random contacts
            for i in range(n_nodes):
                for j in range(i + 1, n_nodes):
                    if (i, j) not in persistent and np.random.random() < 0.05:
                        edges.append((t, i, j))

        return cls(n_nodes, n_timesteps, edges)

    def get_temporal_tensor(self) -> np.ndarray:
        """
        Return the temporal adjacency tensor.

        This is the CORRECT representation for temporal graphs.

        Returns
        -------
        A : np.ndarray of shape (n_timesteps, n_nodes, n_nodes)
            A[t, i, j] = 1 if edge (i, j) exists at time t
        """
        A = np.zeros((self.n_timesteps, self.n_nodes, self.n_nodes))
        for t, i, j in self.temporal_edges:
            A[t, i, j] = 1
            A[t, j, i] = 1  # Undirected
        return A

    def get_flattened_adjacency(self) -> np.ndarray:
        """
        Return the flattened (aggregated) adjacency matrix.

        WARNING: This is often INCORRECT for temporal analysis as it
        destroys causal structure. Use only for comparison/demonstration.

        Returns
        -------
        A : np.ndarray of shape (n_nodes, n_nodes)
            A[i, j] = 1 if edge (i, j) exists at ANY time
        """
        A = np.zeros((self.n_nodes, self.n_nodes))
        for t, i, j in self.temporal_edges:
            A[i, j] = 1
            A[j, i] = 1
        return A

    def get_snapshot(self, t: int) -> np.ndarray:
        """Return the adjacency matrix at a specific time step."""
        A = np.zeros((self.n_nodes, self.n_nodes))
        for time, i, j in self.temporal_edges:
            if time == t:
                A[i, j] = 1
                A[j, i] = 1
        return A

    def time_respecting_paths(self, source: int, target: int) -> List[List[Tuple[int, int]]]:
        """
        Find all time-respecting paths from source to target.

        A time-respecting path is a sequence of edges where each subsequent
        edge occurs at a time >= the previous edge.

        Returns list of paths, where each path is a list of (time, node) tuples.
        """
        paths = []

        def dfs(current_node: int, current_time: int, path: List[Tuple[int, int]]):
            if current_node == target:
                paths.append(path.copy())
                return

            # Find edges from current_node at time >= current_time
            for t, i, j in self.temporal_edges:
                if t >= current_time:
                    next_node = None
                    if i == current_node:
                        next_node = j
                    elif j == current_node:
                        next_node = i

                    if next_node is not None and (t, next_node) not in path:
                        path.append((t, next_node))
                        dfs(next_node, t, path)
                        path.pop()

        dfs(source, 0, [(0, source)])
        return paths

    def temporal_reachability(self, source: int) -> np.ndarray:
        """
        Compute which nodes are reachable from source via time-respecting paths.

        Returns
        -------
        reachable : np.ndarray of shape (n_nodes,)
            reachable[i] = minimum time at which node i is reachable, or -1 if unreachable
        """
        reachable = np.full(self.n_nodes, -1)
        reachable[source] = 0

        # BFS with time constraints
        frontier = [(source, 0)]
        while frontier:
            current, current_time = frontier.pop(0)

            for t, i, j in self.temporal_edges:
                if t >= current_time:
                    neighbor = None
                    if i == current:
                        neighbor = j
                    elif j == current:
                        neighbor = i

                    if neighbor is not None:
                        if reachable[neighbor] == -1 or t < reachable[neighbor]:
                            reachable[neighbor] = t
                            frontier.append((neighbor, t))

        return reachable

    def static_reachability(self, source: int) -> np.ndarray:
        """
        Compute reachability using the INCORRECT static (flattened) graph.

        This demonstrates how flattening creates spurious reachability.
        """
        A = self.get_flattened_adjacency()
        reachable = np.zeros(self.n_nodes)
        reachable[source] = 1

        # BFS on static graph
        frontier = [source]
        visited = {source}
        while frontier:
            current = frontier.pop(0)
            for neighbor in range(self.n_nodes):
                if A[current, neighbor] == 1 and neighbor not in visited:
                    visited.add(neighbor)
                    reachable[neighbor] = 1
                    frontier.append(neighbor)

        return reachable

    def __repr__(self):
        return f"TemporalGraph(n_nodes={self.n_nodes}, n_timesteps={self.n_timesteps}, n_edges={len(self.temporal_edges)})"
