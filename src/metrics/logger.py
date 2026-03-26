"""
Simulation event logging and metrics collection.

Memory design: all time-series data is stored as dict-of-lists (one flat Python list
per field) rather than list-of-dicts.  This eliminates ~37M Python dict objects and
~7×37M Python list-header objects from the auction metrics, reducing peak RSS by
~40–50 GB for a 72-hour AGX Orin nexus run.
"""

import threading
import h5py
import numpy as np
from collections import defaultdict
from src.metrics.arbitrage_logger import ArbitrageMetrics

# Auction outcome codes
OUTCOME_EMPTY = 0           # No events arrived — nothing to bid on
OUTCOME_PRICED_OUT = 1      # Events arrived but no agent's WTP > spot price
OUTCOME_RESOURCE_LIMITED = 2  # Bids placed but none cleared (compute/energy)
OUTCOME_SUCCESSFUL = 3       # At least one winner

# Nexus-family system names that get economic/auction logging
_NEXUS_SYSTEMS = frozenset(
    ('nexus', 'flat', 'nexus_entropy', 'nexus_no_arb', 'nexus_noisy_priors', 'nexus_blind')
)


def _dol():
    """Return a defaultdict(list) factory — used for dict-of-lists accumulators."""
    return defaultdict(list)


class SimulationLogger:
    """Logs all simulation events for post-processing."""

    # Sample 1-in-N winning images for the execution trace (keeps file small).
    # At 36.6M nexus images / 20 = ~1.83M trace records — manageable for Jetson replay.
    _TRACE_SAMPLE_N = 20

    def __init__(self):
        self._lock = threading.Lock()

        # --- executions: dict-of-lists, one entry per (sat, step) ---
        # Keys: sat_id, timestamp, executed, dropped, reward
        self.executions: dict[str, dict[str, list]] = defaultdict(_dol)

        # --- states: list of dicts (tiny: 4320 entries) ---
        self.states: list = []

        # --- economic_metrics: dict-of-lists ---
        # Keys: sat_id, revenue, spot_price, num_winners, num_losers, reward
        self.economic_metrics: dict[str, dict[str, list]] = defaultdict(_dol)

        # --- auction_metrics (scalars): dict-of-lists ---
        # Keys: sat_id, timestamp, num_bids, auction_success, auction_outcome,
        #       num_events, spot_price, battery_soc, temp_c, offloaded, reward,
        #       deferred_queue_size, total_deferred, total_requeued,
        #       expired_this_cycle, total_expired,
        #       f_batt, f_thermal, f_queue,
        #       deferred_age_mean, deferred_age_max, deferred_age_p95
        self.auction_scalars: dict[str, dict[str, list]] = defaultdict(_dol)

        # --- auction variable-length fields: flat per-system lists ---
        # Each field is accumulated via .extend() — no nested lists.
        self._vlen: dict[str, dict[str, list]] = defaultdict(_dol)
        # Fields: winner_wtps, loser_wtps,
        #         entropy_winners, entropy_losers, entropy_no_bid,
        #         retry_ages, expiry_ages

        self.arbitrage_metrics = ArbitrageMetrics()

        # --- SoC-bucketed agent wins (validates staggered dropout) ---
        # Shape: _soc_wins[system] = int64 array of shape (N_AGENTS, N_SOC_BUCKETS)
        # SoC buckets: [<0.22, 0.22-0.35, 0.35-0.50, 0.50+]  (4 buckets, threshold at critical zone)
        # Agent IDs: 0=fire, 1=flood, 2=ship, 3=monitor
        _N_AGENTS = 4
        _N_BUCKETS = 4
        self._soc_wins: dict[str, np.ndarray] = {}
        self._N_AGENTS = _N_AGENTS
        self._N_BUCKETS = _N_BUCKETS
        # Bucket boundaries: SoC < 0.22, 0.22-0.35, 0.35-0.50, 0.50+
        self._soc_bucket_edges = np.array([0.22, 0.35, 0.50])

        # --- agent_profit_history: dict-of-lists, per task_id ---
        self.agent_profit_history: dict[str, dict[str, list]] = defaultdict(_dol)

        # --- execution traces (sampled) ---
        self.execution_traces: dict[str, list] = defaultdict(list)
        self._trace_counter: dict[str, int] = defaultdict(int)

    # ------------------------------------------------------------------
    # Public logging methods
    # ------------------------------------------------------------------

    def record_execution_trace(self, sat_id, system, image_id, model_tier,
                               category, sim_time, arrival_time=None):
        """Record a winning image for Jetson replay (sampled 1-in-N, thread-safe)."""
        with self._lock:
            self._trace_counter[system] += 1
            if self._trace_counter[system] % self._TRACE_SAMPLE_N == 0:
                latency_s = float(sim_time - arrival_time) if arrival_time is not None else 0.0
                self.execution_traces[system].append((
                    sat_id,
                    image_id or '',
                    model_tier or 'heavy',
                    category or '',
                    float(sim_time),
                    latency_s,
                ))

    def log_execution(self, sat_id, system, results):
        """Log task execution results (thread-safe)."""
        with self._lock:
            self._log_execution_impl(sat_id, system, results)

    def _log_execution_impl(self, sat_id, system, results):
        """Internal implementation — caller must hold self._lock."""
        ex = self.executions[system]
        ex['sat_id'].append(sat_id)
        ex['timestamp'].append(results.get('timestamp'))
        ex['executed'].append(len(results.get('executed', [])))
        ex['dropped'].append(results.get('dropped', 0))
        ex['reward'].append(results.get('reward', 0))

        if system not in _NEXUS_SYSTEMS:
            return

        # Economic metrics
        em = self.economic_metrics[system]
        em['sat_id'].append(sat_id)
        em['revenue'].append(results.get('revenue', 0))
        em['spot_price'].append(results.get('spot_price', 0))
        num_winners = len(results.get('executed', []))
        em['num_winners'].append(num_winners)
        em['num_losers'].append(results.get('dropped', 0))
        em['reward'].append(results.get('reward', 0))

        # Auction outcome code
        num_events = results.get('num_events', 0)
        num_bids   = results.get('num_bids', 0)
        if num_events == 0:
            outcome = OUTCOME_EMPTY
        elif num_bids == 0:
            outcome = OUTCOME_PRICED_OUT
        elif num_winners == 0:
            outcome = OUTCOME_RESOURCE_LIMITED
        else:
            outcome = OUTCOME_SUCCESSFUL

        # Auction scalar fields
        sc = self.auction_scalars[system]
        sc['sat_id'].append(sat_id)
        sc['timestamp'].append(results.get('timestamp'))
        sc['num_bids'].append(num_bids)
        sc['auction_success'].append(1 if num_winners > 0 else 0)
        sc['auction_outcome'].append(outcome)
        sc['num_events'].append(num_events)
        sc['spot_price'].append(results.get('spot_price', 0))
        sc['battery_soc'].append(results.get('battery_soc', 0))
        sc['temp_c'].append(results.get('temp_c', 0))
        sc['offloaded'].append(results.get('offloaded', 0))
        sc['reward'].append(results.get('reward', 0))
        sc['deferred_queue_size'].append(results.get('deferred_queue_size', 0))
        sc['total_deferred'].append(results.get('total_deferred', 0))
        sc['total_requeued'].append(results.get('total_requeued', 0))
        sc['expired_this_cycle'].append(results.get('expired_this_cycle', 0))
        sc['total_expired'].append(results.get('total_expired', 0))
        sc['f_batt'].append(results.get('f_batt', 1.0))
        sc['f_thermal'].append(results.get('f_thermal', 1.0))
        sc['f_queue'].append(results.get('f_queue', 1.0))
        sc['deferred_age_mean'].append(results.get('deferred_age_mean', 0.0))
        sc['deferred_age_max'].append(results.get('deferred_age_max', 0.0))
        sc['deferred_age_p95'].append(results.get('deferred_age_p95', 0.0))

        # Variable-length fields — flat extend, no nested lists
        vl = self._vlen[system]
        vl['winner_wtps'].extend(results.get('winner_wtps', []))
        vl['loser_wtps'].extend(results.get('loser_wtps', []))
        vl['entropy_winners'].extend(results.get('entropy_winners', []))
        vl['entropy_losers'].extend(results.get('entropy_losers', []))
        vl['entropy_no_bid'].extend(results.get('entropy_no_bid', []))
        vl['retry_ages'].extend(results.get('retry_ages', []))
        vl['expiry_ages'].extend(results.get('expiry_ages', []))

        # SoC-bucketed agent wins (staggered dropout validation)
        winner_task_ids = results.get('winner_task_ids', [])
        if winner_task_ids:
            soc = results.get('battery_soc', 0.5)
            bucket = int(np.searchsorted(self._soc_bucket_edges, soc))  # 0–3
            if system not in self._soc_wins:
                self._soc_wins[system] = np.zeros(
                    (self._N_AGENTS, self._N_BUCKETS), dtype=np.int64)
            for tid in winner_task_ids:
                if 0 <= tid < self._N_AGENTS:
                    self._soc_wins[system][tid, bucket] += 1

        # Arbitrage tracking
        self.arbitrage_metrics.record_arrivals(num_events)
        for decision in results.get('offload_decisions', []):
            decision['sat_id'] = sat_id
            self.arbitrage_metrics.log_offload_decision(decision)

    def log_agent_profits(self, agents):
        """Log per-agent profit, starvation, and model tier snapshot (thread-safe)."""
        with self._lock:
            for agent in agents:
                ap = self.agent_profit_history[agent.task_id]
                ap['total_reward'].append(agent.total_reward)
                ap['total_cost'].append(agent.total_cost)
                ap['net_profit'].append(agent.net_profit)
                ap['images_won'].append(agent.images_won)
                ap['images_hit'].append(agent.images_hit)
                ap['rejection_count'].append(agent.rejection_count)
                ap['total_wait_time'].append(agent.total_wait_time_s)
                ap['max_wait_time'].append(agent.max_wait_time_s)
                ap['tier_light'].append(agent.tier_counts.get('light', 0))
                ap['tier_standard'].append(agent.tier_counts.get('standard', 0))
                ap['tier_heavy'].append(agent.tier_counts.get('heavy', 0))

    def log_state(self, state):
        """Log constellation state snapshot (thread-safe)."""
        with self._lock:
            self.states.append(state)

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save(self, filepath, system='unknown'):
        """Save all logs to HDF5 file."""
        arb_path = filepath.replace('.h5', '_arbitrage.h5')
        self.arbitrage_metrics.save_to_hdf5(arb_path, system=system)

        with h5py.File(filepath, 'w') as f:

            # Executions
            for sys_name, d in self.executions.items():
                grp = f.create_group(f'executions/{sys_name}')
                grp.create_dataset('sat_ids', data=np.array(d['sat_id'], dtype=np.int32))
                grp.create_dataset('executed', data=np.array(d['executed'], dtype=np.int32))
                grp.create_dataset('dropped',  data=np.array(d['dropped'],  dtype=np.int32))
                grp.create_dataset('reward',   data=np.array(d['reward'],   dtype=np.float32))

            # States
            if self.states:
                grp = f.create_group('states')
                grp.create_dataset('times',     data=np.array([s['time'].timestamp() for s in self.states], dtype=np.float64))
                grp.create_dataset('mean_soc',  data=np.array([s['mean_soc']          for s in self.states], dtype=np.float32))
                grp.create_dataset('std_soc',   data=np.array([s['std_soc']           for s in self.states], dtype=np.float32))
                grp.create_dataset('min_soc',   data=np.array([s.get('min_soc', 0)    for s in self.states], dtype=np.float32))
                grp.create_dataset('mean_temp', data=np.array([s.get('mean_temp', 0)  for s in self.states], dtype=np.float32))
                grp.create_dataset('max_temp',  data=np.array([s.get('max_temp', 0)   for s in self.states], dtype=np.float32))

            # Economic metrics
            for sys_name, d in self.economic_metrics.items():
                grp = f.create_group(f'economics/{sys_name}')
                grp.create_dataset('revenue',     data=np.array(d['revenue'],     dtype=np.float32))
                grp.create_dataset('spot_price',  data=np.array(d['spot_price'],  dtype=np.float32))
                grp.create_dataset('num_winners', data=np.array(d['num_winners'], dtype=np.int32))
                grp.create_dataset('num_losers',  data=np.array(d['num_losers'],  dtype=np.int32))
                grp.create_dataset('reward',      data=np.array(d['reward'],      dtype=np.float32))

            # Auction scalar fields
            for sys_name, sc in self.auction_scalars.items():
                grp = f.create_group(f'auctions/{sys_name}')
                grp.create_dataset('num_bids',          data=np.array(sc['num_bids'],          dtype=np.int32))
                grp.create_dataset('auction_success',   data=np.array(sc['auction_success'],   dtype=np.int8))
                grp.create_dataset('auction_outcome',   data=np.array(sc['auction_outcome'],   dtype=np.int8))
                grp.create_dataset('num_events',        data=np.array(sc['num_events'],        dtype=np.int32))
                grp.create_dataset('spot_price',        data=np.array(sc['spot_price'],        dtype=np.float32))
                grp.create_dataset('battery_soc',       data=np.array(sc['battery_soc'],       dtype=np.float32))
                grp.create_dataset('temp_c',            data=np.array(sc['temp_c'],            dtype=np.float32))
                grp.create_dataset('offloaded',         data=np.array(sc['offloaded'],         dtype=np.int32))
                grp.create_dataset('reward',            data=np.array(sc['reward'],            dtype=np.float32))
                grp.create_dataset('deferred_queue_size', data=np.array(sc['deferred_queue_size'], dtype=np.int32))
                grp.create_dataset('total_deferred',    data=np.array(sc['total_deferred'],    dtype=np.int32))
                grp.create_dataset('total_requeued',    data=np.array(sc['total_requeued'],    dtype=np.int32))
                grp.create_dataset('expired_per_cycle', data=np.array(sc['expired_this_cycle'], dtype=np.int32))
                grp.create_dataset('total_expired',     data=np.array(sc['total_expired'],     dtype=np.int32))
                grp.create_dataset('f_batt',            data=np.array(sc['f_batt'],            dtype=np.float32))
                grp.create_dataset('f_thermal',         data=np.array(sc['f_thermal'],         dtype=np.float32))
                grp.create_dataset('f_queue',           data=np.array(sc['f_queue'],           dtype=np.float32))
                grp.create_dataset('deferred_age_mean', data=np.array(sc['deferred_age_mean'], dtype=np.float32))
                grp.create_dataset('deferred_age_max',  data=np.array(sc['deferred_age_max'],  dtype=np.float32))
                grp.create_dataset('deferred_age_p95',  data=np.array(sc['deferred_age_p95'],  dtype=np.float32))

                # Variable-length (flat) distributions
                vl = self._vlen.get(sys_name, {})
                for field in ('winner_wtps', 'loser_wtps',
                              'entropy_winners', 'entropy_losers', 'entropy_no_bid',
                              'retry_ages', 'expiry_ages'):
                    data = vl.get(field, [])
                    if data:
                        grp.create_dataset(field, data=np.array(data, dtype=np.float32))

            # Execution traces
            if self.execution_traces:
                trace_grp = f.create_group('execution_traces')
                for sys_name, records in self.execution_traces.items():
                    if not records:
                        continue
                    sg = trace_grp.create_group(sys_name)
                    sg.create_dataset('sat_id',     data=np.array([r[0] for r in records], dtype=np.int16))
                    sg.create_dataset('image_id',   data=np.array([r[1] for r in records], dtype=h5py.string_dtype()))
                    sg.create_dataset('model_tier', data=np.array([r[2] for r in records], dtype=h5py.string_dtype()))
                    sg.create_dataset('category',   data=np.array([r[3] for r in records], dtype=h5py.string_dtype()))
                    sg.create_dataset('sim_time',   data=np.array([r[4] for r in records], dtype=np.float32))
                    sg.create_dataset('latency_s',  data=np.array([r[5] if len(r) > 5 else 0.0 for r in records], dtype=np.float32))
                    sg.attrs['total_images'] = self._trace_counter[sys_name]
                    sg.attrs['sample_n']     = self._TRACE_SAMPLE_N

            # SoC-bucketed agent wins (staggered dropout validation)
            if self._soc_wins:
                sw_grp = f.create_group('soc_analysis')
                for sys_name, arr in self._soc_wins.items():
                    sg = sw_grp.create_group(sys_name)
                    sg.create_dataset('wins', data=arr)
                    sg.attrs['bucket_edges'] = [0.22, 0.35, 0.50]
                    sg.attrs['agent_ids'] = 'fire,flood,ship,monitor'

            # Agent profit and starvation history
            if self.agent_profit_history:
                agents_grp = f.create_group('agents')
                for task_id, ap in self.agent_profit_history.items():
                    ag = agents_grp.create_group(f'agent_{task_id}')
                    ag.create_dataset('total_reward',   data=np.array(ap['total_reward'],   dtype=np.float32))
                    ag.create_dataset('total_cost',     data=np.array(ap['total_cost'],     dtype=np.float32))
                    ag.create_dataset('net_profit',     data=np.array(ap['net_profit'],     dtype=np.float32))
                    ag.create_dataset('images_won',     data=np.array(ap['images_won'],     dtype=np.int32))
                    ag.create_dataset('images_hit',     data=np.array(ap['images_hit'],     dtype=np.int32))
                    ag.create_dataset('rejection_count',  data=np.array(ap['rejection_count'],  dtype=np.int32))
                    ag.create_dataset('total_wait_time',  data=np.array(ap['total_wait_time'],  dtype=np.float32))
                    ag.create_dataset('max_wait_time',    data=np.array(ap['max_wait_time'],    dtype=np.float32))
                    ag.create_dataset('tier_light',    data=np.array(ap['tier_light'],    dtype=np.int32))
                    ag.create_dataset('tier_standard', data=np.array(ap['tier_standard'], dtype=np.int32))
                    ag.create_dataset('tier_heavy',    data=np.array(ap['tier_heavy'],    dtype=np.int32))
