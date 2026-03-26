"""
Priority queue baseline with value-based image ordering.
"""

import heapq

# Physical TTL: satellite ground-track window before imaging opportunity expires
# 5-minute pass window (300s) — same constraint applied to all systems for fairness
TASK_TTL_SECONDS = 300


class PriorityQueueSystem:
    """
    Improved baseline with priority queuing.

    Images are ordered by combined expected value across all agent types.
    Uses shared backbone inference: one forward pass per image delivers
    results to ALL agent types simultaneously (multi-task learning model).
    """

    def __init__(self, critical_battery=0.15, safe_battery=0.30):
        """
        Args:
            critical_battery: Hard cutoff — drop all tasks
            safe_battery: Threshold for low-priority image deferral
        """
        self.critical_battery = critical_battery
        self.safe_battery = safe_battery

        # Single heap ordered by combined expected value (max-heap via negation)
        self.task_heap = []
        self.counter = 0  # Tie-breaker

    def add_image(self, image_event, task_agents):
        """
        Queue image as a single combined inference task, ordered by value.

        Priority = combined expected value across all agent types.
        All agents share one backbone pass (multi-task learning).

        Args:
            image_event: Image event dict (includes 'content')
            task_agents: List of task agents
        """
        # Extract category for fMoW category-conditioned EV (gives Priority genuine
        # selection advantage: port → high P(ship), airport → high P(fire), etc.)
        category = image_event.get('category', None)

        agent_specs = []
        combined_ev = 0.0
        for agent in task_agents:
            model_tier, ev, model_spec = agent.choose_best_model_baseline(image_category=category)
            agent_specs.append({
                'task_id': agent.task_id,
                'model_tier': model_tier,
                'model_spec': model_spec,
                'expected_value': ev,
            })
            combined_ev += ev

        if not agent_specs:
            return

        # Shared backbone: compute = max; energy/power = sum (parallel heads)
        backbone_compute_gflops = max(
            s['model_spec']['compute_gflops'] for s in agent_specs
        )
        total_energy_wh = sum(
            s['model_spec']['energy_wh'] for s in agent_specs
        )
        total_power_w = sum(
            s['model_spec']['power_w'] for s in agent_specs
        )

        task = {
            'image_id': image_event['image_id'],
            'timestamp': image_event['time'],
            'arrival_time': image_event['time'],  # For TTL expiry
            'image_content': image_event.get('content', {}),
            'agent_specs': agent_specs,
            'combined_ev': combined_ev,
            # Resource costs for this combined inference task
            'backbone_compute_gflops': backbone_compute_gflops,
            'total_energy_wh': total_energy_wh,
            'total_power_w': total_power_w,
        }

        # Max-heap by combined_ev (negate for min-heap implementation)
        heapq.heappush(self.task_heap, (-combined_ev, self.counter, task))
        self.counter += 1

    def execute_tasks(self, battery_soc, compute_budget, battery_energy,
                      current_time=None):
        """
        Execute combined inference tasks by priority (highest combined_ev first).

        Args:
            battery_soc: Current battery state of charge
            compute_budget: Available compute in FLOPs
            battery_energy: Available battery energy in Wh
            current_time: Current simulation datetime for TTL expiry (optional)

        Returns:
            dict: Execution results; each entry in 'executed' covers all agents.
        """
        # Expire tasks that have aged past the satellite pass window
        ttl_expired = 0
        if current_time is not None and self.task_heap:
            live_heap = []
            for entry in self.task_heap:
                neg_ev, cnt, task = entry
                age_s = (current_time - task['arrival_time']).total_seconds()
                if age_s <= TASK_TTL_SECONDS:
                    live_heap.append(entry)
                else:
                    ttl_expired += 1
            self.task_heap = live_heap
            heapq.heapify(self.task_heap)

        executed = []
        skipped = []
        dropped = 0
        used_compute = 0.0
        used_energy = 0.0

        if battery_soc < self.critical_battery:
            battery_dropped = len(self.task_heap)
            self.task_heap = []
            return {
                'executed': [],
                'dropped': ttl_expired + battery_dropped,
                'reason': 'battery_critical'
            }

        while self.task_heap:
            neg_ev, cnt, task = heapq.heappop(self.task_heap)

            # Low-priority images skipped when battery is below safe threshold
            # (combined_ev in synthetic mode is constant; in fMoW mode it varies)
            is_low_priority = task['combined_ev'] < 5.0  # below flood WTP level
            if is_low_priority and battery_soc < self.safe_battery:
                dropped += 1
                continue

            task_compute = task['backbone_compute_gflops'] * 1e9
            task_energy = task['total_energy_wh']

            if (used_compute + task_compute <= compute_budget and
                    used_energy + task_energy <= battery_energy):
                executed.append(task)
                used_compute += task_compute
                used_energy += task_energy
            else:
                # Re-queue: doesn't fit this cycle but not dropped
                heapq.heappush(self.task_heap, (neg_ev, self.counter, task))
                self.counter += 1
                break  # Budget exhausted; stop trying

        return {
            'executed': executed,
            'dropped': ttl_expired + dropped,
            'reason': 'battery_low' if battery_soc < self.safe_battery else None,
        }
