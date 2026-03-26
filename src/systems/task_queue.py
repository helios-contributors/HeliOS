"""
Variable-duration task execution queue for multi-model framework.

Tracks concurrent executing tasks with different durations, power consumption,
and completion times. Replaces the unit-length task assumption.
"""

import threading
from typing import List, Dict, Any


class ExecutingTaskQueue:
    """
    Manages variable-duration tasks currently executing on a satellite.

    Tasks can have different durations (0.5s, 1.3s, 2.3s) depending on the
    model tier (light/standard/heavy). Multiple tasks can execute concurrently,
    with their power consumption summed for battery/thermal updates.
    """

    def __init__(self):
        """Initialize empty executing queue."""
        self.executing: List[Dict[str, Any]] = []
        self.lock = threading.Lock()  # Thread-safe operations

    def add_task(self, task_id: int, image_id: str, current_time: float,
                 duration_s: float, power_w: float, model_tier: str = None) -> None:
        """
        Add a new task to the executing queue.

        Args:
            task_id: Agent task identifier (0-3 for fire/flood/ship/monitor)
            image_id: Unique image identifier
            current_time: Simulation time when task starts (seconds)
            duration_s: Task execution duration (0.5, 1.3, or 2.3 seconds)
            power_w: Power draw during execution (3, 6, or 10 watts)
            model_tier: Optional model tier name ('light', 'standard', 'heavy')
        """
        with self.lock:
            self.executing.append({
                'task_id': task_id,
                'image_id': image_id,
                'start_time': current_time,
                'end_time': current_time + duration_s,
                'power_w': power_w,
                'duration_s': duration_s,
                'model_tier': model_tier
            })

    def get_active_power(self, current_time: float) -> float:
        """
        Sum power from all currently executing tasks.

        Args:
            current_time: Simulation time (seconds)

        Returns:
            Total power draw in watts from tasks with end_time > current_time
        """
        with self.lock:
            return sum(
                task['power_w']
                for task in self.executing
                if task['end_time'] > current_time
            )

    def remove_completed(self, current_time: float) -> List[Dict[str, Any]]:
        """
        Remove and return completed tasks.

        Args:
            current_time: Simulation time (seconds)

        Returns:
            List of completed task dicts (end_time <= current_time)
        """
        with self.lock:
            completed = [
                task for task in self.executing
                if task['end_time'] <= current_time
            ]
            self.executing = [
                task for task in self.executing
                if task['end_time'] > current_time
            ]
            return completed

    def get_queue_length(self) -> int:
        """
        Get current number of executing tasks.

        Returns:
            Number of tasks in queue (not yet completed)
        """
        with self.lock:
            return len(self.executing)

    def get_executing_tasks(self) -> List[Dict[str, Any]]:
        """
        Get copy of currently executing tasks.

        Returns:
            List of task dicts (for debugging/logging)
        """
        with self.lock:
            return list(self.executing)  # Return copy
