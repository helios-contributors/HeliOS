"""
Energy-limited Scheduling Algorithm (ESA) baseline.

Implements the Lyapunov drift-plus-penalty scheduler from:
    Huang & Neely, "Utility Optimal Scheduling in Energy Harvesting Networks",
    IEEE/ACM Transactions on Networking, 2013.

Virtual energy queue Q(t) accumulates the gap between energy consumed and
energy harvested.  Each timestep, images are ranked by Lyapunov weight:

    w_i = V * combined_ev_i - Q(t) * energy_wh_i

Images with positive weight are greedily admitted (highest weight first) until
the compute budget is exhausted.  After execution, Q is updated:

    Q(t+1) = max(Q(t) + consumed_Wh - solar_Wh, 0)

When Q is high (energy debt has accumulated) the penalty term Q * energy_wh
suppresses low-value images, conserving energy.  When Q is near zero (battery
full / no deficit) the scheduler admits greedily up to the compute ceiling.

Parameter V controls the reward/energy tradeoff.  With V=2.0 and typical
combined_ev~3, images are suppressed once Q exceeds ~120 Wh, keeping
time-average consumption close to time-average solar harvest.
"""

import heapq

TASK_TTL_SECONDS = 300


class ESASystem:
    """
    Lyapunov drift-plus-penalty scheduler for satellite edge inference.

    Identical external interface to StaticQuerySystem and PriorityQueueSystem:
      add_image(image_event, task_agents)
      execute_tasks(battery_soc, compute_budget, battery_energy,
                    solar_power_w=0.0, dt=1.0, current_time=None)
    """

    def __init__(self, V=2.0, critical_battery=0.15):
        """
        Args:
            V:                Lyapunov reward-energy tradeoff parameter.
                              Higher V → higher throughput, more energy use.
                              Lower V → more conservative, lower SoC swings.
            critical_battery: Hard SoC cutoff — drop all pending images.
        """
        self.V = V
        self.critical_battery = critical_battery
        self.Q = 0.0          # Virtual energy queue (Wh accumulated deficit)
        self.task_queue = []  # List of pending image tasks
        self.counter = 0      # Tie-breaker for equal Lyapunov weights

    def add_image(self, image_event, task_agents):
        """
        Queue image as a single combined inference task.

        All agent types share one backbone pass (multi-task learning).
        Backbone compute = max(model_computes); energy = sum across agents.

        Args:
            image_event: Image event dict (includes 'content', optionally 'category')
            task_agents:  List of TaskAgent objects
        """
        category = image_event.get('category', None)

        agent_specs = []
        combined_ev = 0.0
        for agent in task_agents:
            model_tier, ev, model_spec = agent.choose_best_model_baseline(
                image_category=category
            )
            agent_specs.append({
                'task_id':    agent.task_id,
                'model_tier': model_tier,
                'model_spec': model_spec,
                'expected_value': ev,
            })
            combined_ev += ev

        if not agent_specs:
            return

        backbone_compute_gflops = max(
            s['model_spec']['compute_gflops'] for s in agent_specs
        )
        total_energy_wh = sum(
            s['model_spec']['energy_wh'] for s in agent_specs
        )
        total_power_w = sum(
            s['model_spec']['power_w'] for s in agent_specs
        )

        self.task_queue.append({
            'image_id':               image_event['image_id'],
            'timestamp':              image_event['time'],
            'arrival_time':           image_event['time'],
            'image_content':          image_event.get('content', {}),
            'category':               category or '',
            'agent_specs':            agent_specs,
            'combined_ev':            combined_ev,
            'backbone_compute_gflops': backbone_compute_gflops,
            'total_energy_wh':        total_energy_wh,
            'total_power_w':          total_power_w,
        })

    def execute_tasks(self, battery_soc, compute_budget, battery_energy,
                      solar_power_w=0.0, dt=1.0, current_time=None):
        """
        Admit images via Lyapunov drift-plus-penalty, then update virtual queue.

        Args:
            battery_soc:    Current battery state of charge [0, 1]
            compute_budget: Available compute in FLOPs for this timestep
            battery_energy: Available battery energy in Wh
            solar_power_w:  Current solar power generation (W) — used to update Q
            dt:             Timestep duration (seconds)
            current_time:   Current simulation datetime for TTL expiry (optional)

        Returns:
            dict with keys 'executed', 'dropped', 'reason', 'Q'
        """
        # --- TTL expiry ---
        ttl_expired = 0
        if current_time is not None:
            live = []
            for task in self.task_queue:
                age_s = (current_time - task['arrival_time']).total_seconds()
                if age_s <= TASK_TTL_SECONDS:
                    live.append(task)
                else:
                    ttl_expired += 1
            self.task_queue = live

        # --- Hard battery floor: drop everything ---
        if battery_soc < self.critical_battery:
            battery_dropped = len(self.task_queue)
            self.task_queue = []
            # Q update: no tasks executed, solar still charges Q down
            solar_Wh = solar_power_w * dt / 3600.0
            self.Q = max(0.0, self.Q - solar_Wh)
            return {
                'executed': [],
                'dropped': ttl_expired + battery_dropped,
                'reason': 'battery_critical',
                'Q': self.Q,
            }

        # --- Lyapunov ranking: w_i = V * ev_i - Q * energy_wh_i ---
        # Sort descending by weight; images with negative weight are skipped.
        ranked = sorted(
            self.task_queue,
            key=lambda t: self.V * t['combined_ev'] - self.Q * t['total_energy_wh'],
            reverse=True,
        )

        executed = []
        rejected = []      # negative Lyapunov weight — not admitted this step
        used_compute = 0.0
        used_energy  = 0.0
        budget_hit   = False

        for task in ranked:
            lyapunov_weight = self.V * task['combined_ev'] - self.Q * task['total_energy_wh']

            # Negative weight: Lyapunov says energy cost exceeds value gain
            if lyapunov_weight < 0:
                rejected.append(task)
                continue

            task_compute = task['backbone_compute_gflops'] * 1e9
            task_energy  = task['total_energy_wh']

            if (used_compute + task_compute <= compute_budget and
                    used_energy + task_energy <= battery_energy):
                executed.append(task)
                used_compute += task_compute
                used_energy  += task_energy
            else:
                # Budget exhausted — put remaining back in queue and stop
                rejected.append(task)
                budget_hit = True
                break

        # Anything not considered yet (budget_hit interrupted the loop)
        if budget_hit:
            # All tasks after the budget-hit one are also not admitted
            executed_ids = {id(t) for t in executed}
            rejected_ids = {id(t) for t in rejected}
            for task in ranked:
                if id(task) not in executed_ids and id(task) not in rejected_ids:
                    rejected.append(task)

        # Retain rejected images for next cycle (not dropped — just not admitted)
        self.task_queue = rejected

        # --- Virtual queue update ---
        # Q(t+1) = max(Q(t) + consumed_Wh - solar_Wh, 0)
        solar_Wh    = solar_power_w * dt / 3600.0
        consumed_Wh = sum(t['total_energy_wh'] for t in executed)
        self.Q = max(0.0, self.Q + consumed_Wh - solar_Wh)

        return {
            'executed': executed,
            'dropped':  ttl_expired,
            'reason':   None,
            'Q':        self.Q,
        }
