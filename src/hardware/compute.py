"""
Compute resource model (GPU/NPU accelerator).
"""

import numpy as np

class ComputeModel:
    """Models edge AI accelerator (e.g., NVIDIA Jetson)."""

    def __init__(self, max_tops=275, idle_power_w=7, max_power_w=40):
        """
        Args:
            max_tops: Maximum TOPS (INT8 operations per second)
            idle_power_w: Idle power consumption
            max_power_w: Maximum power consumption under full load
        """
        self.max_tops = max_tops
        self.idle_power = idle_power_w
        self.max_power = max_power_w

        self.current_utilization = 0.0  # 0-1

    def execute_task(self, ops_count, dt_seconds):
        """
        Execute a task requiring ops_count operations.

        Args:
            ops_count: Number of operations (e.g., MACs for CNN)
            dt_seconds: Time available for execution

        Returns:
            dict: {
                'completed': bool,
                'power_w': float,
                'execution_time': float
            }
        """
        # Check if we can complete in available time
        max_ops = self.max_tops * 1e12 * dt_seconds

        if ops_count > max_ops:
            # Task too large for time window
            return {
                'completed': False,
                'power_w': 0,
                'execution_time': 0
            }

        # Execution time
        exec_time = ops_count / (self.max_tops * 1e12)

        # Utilization during execution
        utilization = ops_count / max_ops

        # Power consumption (linear model)
        power = self.idle_power + utilization * (self.max_power - self.idle_power)

        return {
            'completed': True,
            'power_w': power,
            'execution_time': exec_time
        }

    def get_idle_power(self):
        """Get power consumption when idle."""
        return self.idle_power
