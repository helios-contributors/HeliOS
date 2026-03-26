"""
Inter-satellite link topology calculation.
"""

import numpy as np
import networkx as nx
from scipy.spatial.distance import cdist

class ISLTopology:
    """Manages inter-satellite link connectivity."""

    def __init__(self, max_range_km=5000, max_neighbors=4):
        """
        Args:
            max_range_km: Maximum ISL range in km
            max_neighbors: Max number of ISL connections per satellite
        """
        self.max_range = max_range_km
        self.max_neighbors = max_neighbors
        self._failure_rng = np.random.default_rng(seed=9999)

    def compute_topology(self, positions, link_failure_rate=0.0):
        """
        Compute ISL connectivity graph at current time.

        Args:
            positions: List of position dicts from propagator

        Returns:
            networkx.Graph: ISL topology
        """
        n_sats = len(positions)
        G = nx.Graph()
        G.add_nodes_from(range(n_sats))

        # Build (n_sats, 3) position matrix and compute all pairwise
        # distances in a single C-level call (replaces O(n²) Python loop)
        pos_matrix = np.array([p['position'] for p in positions])
        dist_matrix = cdist(pos_matrix, pos_matrix)

        # Mask self-distances so they are never selected as neighbors
        np.fill_diagonal(dist_matrix, np.inf)

        for i in range(n_sats):
            row = dist_matrix[i]
            in_range = np.where(row <= self.max_range)[0]

            if len(in_range) == 0:
                continue

            # Keep only the closest max_neighbors
            if len(in_range) > self.max_neighbors:
                sorted_idx = in_range[np.argsort(row[in_range])]
                neighbors = sorted_idx[:self.max_neighbors]
            else:
                neighbors = in_range

            for j in neighbors:
                d = dist_matrix[i, j]
                G.add_edge(i, int(j), distance=d,
                          latency=d / 299792.458,  # Speed of light delay (ms)
                          bandwidth=200e6)  # 200 Mbps

        # Apply stochastic link failures if requested
        if link_failure_rate > 0.0:
            edges_to_remove = [
                (u, v) for u, v in G.edges()
                if self._failure_rng.random() < link_failure_rate
            ]
            G.remove_edges_from(edges_to_remove)

        return G

    def get_neighbors(self, graph, sat_id):
        """Get list of neighbor satellite IDs."""
        return list(graph.neighbors(sat_id))

    def get_route(self, graph, source, destination, max_hops=3):
        """
        Find shortest path between satellites.

        Args:
            graph: ISL topology graph
            source: Source satellite ID
            destination: Destination satellite ID
            max_hops: Maximum number of hops allowed

        Returns:
            list: Path as sequence of satellite IDs, or None if no path
        """
        try:
            path = nx.shortest_path(graph, source, destination)
            if len(path) - 1 <= max_hops:
                return path
            return None
        except nx.NetworkXNoPath:
            return None
