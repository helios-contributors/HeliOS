"""
Phoenix: Sunlight-aware offloading baseline.

Simplified from:
    Liu et al., "Phoenix: Efficient Satellite Edge Computing with Solar Energy",
    IEEE INFOCOM 2024.

Phoenix uses the satellite's eclipse state as an energy-availability signal:

    - Sunlit  AND SoC > safe_battery → process locally (FIFO, like Static)
    - Eclipse OR  SoC < safe_battery → route to a sunlit ISL neighbor
                                       (ISL offload, billed as executed)
    - No sunlit neighbor available   → drop the image

The key difference from Nexus's ISL arbitrage:
    Nexus routes based on continuous price gradients (f_batt differential).
    Phoenix routes based on a binary eclipse flag — simpler but less precise,
    especially under persistent geographic load asymmetry where an overloaded
    sunlit satellite still receives more images than its compute budget allows.
"""

TASK_TTL_SECONDS = 300


class PhoenixSystem:
    """
    Eclipse-aware scheduler with binary ISL offloading.

    External interface matches StaticQuerySystem:
      add_image(image_event, task_agents)
      execute_tasks(battery_soc, compute_budget, battery_energy,
                    in_eclipse=False, neighbor_eclipses=None,
                    current_time=None)

    execute_tasks returns the standard dict plus extra ISL accounting keys.
    """

    def __init__(self, critical_battery=0.15, safe_battery=0.30):
        """
        Args:
            critical_battery: Hard SoC cutoff — drop all tasks immediately.
            safe_battery:     Threshold below which local processing is suspended
                              even if in sunlight (SoC too low to risk inference).
        """
        self.critical_battery = critical_battery
        self.safe_battery     = safe_battery
        self.task_queue       = []  # Pending images (FIFO)

    # ------------------------------------------------------------------
    # Image admission
    # ------------------------------------------------------------------

    def add_image(self, image_event, task_agents):
        """
        Queue image as a combined backbone inference task.

        Identical to StaticQuerySystem.add_image: all agents share one
        backbone pass; compute = max, energy = sum.

        Args:
            image_event: Image event dict (includes 'content')
            task_agents:  List of TaskAgent objects
        """
        agent_specs = []
        for agent in task_agents:
            model_tier, ev, model_spec = agent.choose_best_model_baseline()
            agent_specs.append({
                'task_id':    agent.task_id,
                'model_tier': model_tier,
                'model_spec': model_spec,
                'expected_value': ev,
            })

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
            'image_id':                image_event['image_id'],
            'timestamp':               image_event['time'],
            'arrival_time':            image_event['time'],
            'image_content':           image_event.get('content', {}),
            'category':                image_event.get('category', ''),
            'agent_specs':             agent_specs,
            'backbone_compute_gflops': backbone_compute_gflops,
            'total_energy_wh':         total_energy_wh,
            'total_power_w':           total_power_w,
        })

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute_tasks(self, battery_soc, compute_budget, battery_energy,
                      in_eclipse=False, neighbor_eclipses=None,
                      current_time=None):
        """
        Execute images locally or offload to a sunlit ISL neighbor.

        Decision rule (per image, in FIFO order):
          1. If NOT in eclipse AND SoC >= safe_battery:
               process locally until compute budget exhausted.
          2. Else (in eclipse OR low SoC):
               pick the first sunlit neighbor (arbitrary; no distance ranking
               — Phoenix doesn't use price signals) and mark as ISL offload.
               If no sunlit neighbor: drop.

        Args:
            battery_soc:       Current SoC [0, 1]
            compute_budget:    Available compute in FLOPs
            battery_energy:    Available battery energy in Wh
            in_eclipse:        True if this satellite is currently in eclipse
            neighbor_eclipses: {neighbor_id: bool(in_eclipse)} for ISL candidates.
                               None or {} → no ISL neighbors available.
            current_time:      datetime for TTL expiry (optional)

        Returns:
            dict:
              'executed'     – locally processed tasks
              'isl_offloaded'– tasks sent to a sunlit neighbor (treated as executed
                               for reward accounting; no local compute charged)
              'dropped'      – tasks that could not be placed (no sunlit neighbor,
                               budget exhausted, or battery critical)
              'reason'       – human-readable drop cause or None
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

        # --- Hard battery floor ---
        if battery_soc < self.critical_battery:
            battery_dropped = len(self.task_queue)
            self.task_queue = []
            return {
                'executed':      [],
                'isl_offloaded': [],
                'dropped':       ttl_expired + battery_dropped,
                'reason':        'battery_critical',
            }

        # --- Determine routing mode ---
        process_locally = (not in_eclipse) and (battery_soc >= self.safe_battery)

        # Sunlit neighbors: those NOT in eclipse (available to receive offloads)
        neighbor_eclipses = neighbor_eclipses or {}
        sunlit_neighbors  = [
            nid for nid, ecl in neighbor_eclipses.items() if not ecl
        ]
        has_sunlit_neighbor = len(sunlit_neighbors) > 0

        executed      = []
        isl_offloaded = []
        dropped       = 0
        used_compute  = 0.0
        used_energy   = 0.0

        for i, task in enumerate(self.task_queue):
            if process_locally:
                task_compute = task['backbone_compute_gflops'] * 1e9
                task_energy  = task['total_energy_wh']

                if (used_compute + task_compute <= compute_budget and
                        used_energy + task_energy <= battery_energy):
                    executed.append(task)
                    used_compute += task_compute
                    used_energy  += task_energy
                else:
                    # Local budget exhausted — switch to offload for remainder
                    # (satellite is sunlit so neighbors may be eclipsed; just drop
                    #  to stay faithful to Phoenix's "route when in eclipse" rule)
                    self.task_queue = self.task_queue[i:]
                    dropped += len(self.task_queue)
                    self.task_queue = []
                    break
            else:
                # In eclipse or low SoC: try to offload
                if has_sunlit_neighbor:
                    isl_offloaded.append(task)
                else:
                    dropped += 1

        else:
            # All tasks consumed (no early break)
            self.task_queue = []

        return {
            'executed':      executed,
            'isl_offloaded': isl_offloaded,
            'dropped':       ttl_expired + dropped,
            'reason':        None,
        }
