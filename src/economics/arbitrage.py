"""
Inter-satellite compute arbitrage logic.
"""

import numpy as np

class ArbitrageRouter:
    """Routes tasks to neighbors based on price differentials."""

    def __init__(self, link_cost_factor=0.1, latency_penalty=0.5):
        """
        Args:
            link_cost_factor: Cost of ISL transfer (fraction of base price)
            latency_penalty: Latency cost per hop (in price units)
        """
        self.P_link_factor = link_cost_factor
        self.delta_lat = latency_penalty

    def should_offload(self, local_price, neighbor_prices, task_wtp):
        """
        Decide whether to offload task to neighbor.

        Args:
            local_price: Local spot price
            neighbor_prices: dict {neighbor_id: price}
            task_wtp: Task's willingness to pay

        Returns:
            int or None: Neighbor ID to offload to, or None for local execution
        """
        cost_local = local_price

        # Check if local execution is even viable
        if task_wtp < cost_local:
            # Task cannot afford local execution
            pass  # Still check remote options

        best_neighbor = None
        best_cost = cost_local

        for neighbor_id, neighbor_price in neighbor_prices.items():
            # Remote cost = neighbor price + link cost + latency penalty
            link_cost = self.P_link_factor * local_price
            cost_remote = neighbor_price + link_cost + self.delta_lat

            if cost_remote < best_cost and task_wtp >= cost_remote:
                best_cost = cost_remote
                best_neighbor = neighbor_id

        return best_neighbor

    def transfer_task(self, task, embedding, destination):
        """
        Prepare task for ISL transfer.

        Args:
            task: Task dictionary
            embedding: Feature embedding (512 floats = 2KB)
            destination: Destination satellite ID

        Returns:
            dict: Transfer package
        """
        # Only transfer embedding, not raw image (saves 2000x bandwidth)
        package = {
            'task_spec': task,
            'embedding': embedding,  # 2KB
            'destination': destination,
            'size_bytes': 2048 + 1024  # embedding + metadata
        }

        return package
