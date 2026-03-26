#!/usr/bin/env python3
"""
Main simulation driver for Nexus evaluation.
"""

import argparse
import yaml
import numpy as np
import h5py
from datetime import datetime, timedelta
from pathlib import Path
from tqdm import tqdm
import sys
import os
import random
random.seed(42)

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.orbital.propagator import OrbitPropagator
from src.orbital.eclipse import EclipseDetector
from src.orbital.isl import ISLTopology
from src.hardware.battery import BatteryModel
from src.hardware.solar import SolarPanelModel
from src.hardware.thermal import ThermalModel
from src.hardware.compute import ComputeModel
from src.workload.generator import WorkloadGenerator
from src.economics.bidding import TaskAgent
from src.systems.nexus import NexusRuntime
from src.systems.flat_price import FlatPriceSystem
from src.systems.nexus_entropy import NexusEntropyRuntime
from src.systems.static_query import StaticQuerySystem
from src.systems.priority_queue import PriorityQueueSystem
from src.systems.esa import ESASystem
from src.systems.phoenix import PhoenixSystem
from src.metrics.logger import SimulationLogger
from src.economics.auction import TASK_POWER_W

# --- CONFIGURATION ---
DATA_ROOT = Path(os.getenv(
    "NEXUS_DATA_ROOT",
    "/storage/scratch1/6/aerol3/nexus/data",
))
IMAGE_DIR = DATA_ROOT / "raw/fmow"
EMB_FILE_PATH = DATA_ROOT / "processed/embeddings/fmow_embeddings.h5"
METADATA_ROOT = DATA_ROOT / "processed/metadata"

# Compute throughput rate (sustained, scales with dt).
# Default is AGX Orin-calibrated; overridden from hardware config when --hardware is set.
# 2 GFLOPs/sec → 1.5 arrivals × 1.8 GFLOPs/image = 2.7G demand vs 2.0G budget → 33% oversubscription.
COMPUTE_RATE_GFLOPS_PER_SEC = 2.0


class Simulator:
    """Main simulation orchestrator."""

    def __init__(self, config_path='config/', mode=None,
                 embeddings_path=None, hardware=None, geo_enabled=False,
                 workload_file=None, market_file=None, isl_failure_rate=0.0):
        """Load configuration and initialize components.

        Args:
            config_path: Directory containing YAML config files.
            mode: Workload mode override ('synthetic' or 'fmow').
                  If None, uses value from workload.yaml.
            embeddings_path: Override path to embeddings HDF5.
            geo_enabled: Override geo_enabled in workload.yaml when True.
            market_file: Override path to market YAML config.
            isl_failure_rate: Probability of dropping each ISL link per step (0.0-1.0).
        """
        self._isl_failure_rate = isl_failure_rate
        self._geo_override = geo_enabled  # CLI --geo flag

        # Load configs
        with open(f'{config_path}/constellation.yaml') as f:
            self.const_cfg = yaml.safe_load(f)['constellation']

        # Hardware profile: 'agx_orin' | 'orin_nano' | None (defaults to hardware.yaml)
        hw_file = (f'{config_path}/hardware_{hardware}.yaml'
                   if hardware else f'{config_path}/hardware.yaml')
        with open(hw_file) as f:
            self.hw_cfg = yaml.safe_load(f)['hardware']

        # Pull compute_rate from hardware config if present; else use module default.
        global COMPUTE_RATE_GFLOPS_PER_SEC
        if 'compute_rate_gflops_per_sec' in self.hw_cfg:
            COMPUTE_RATE_GFLOPS_PER_SEC = self.hw_cfg['compute_rate_gflops_per_sec']
            print(f"[hardware={hardware or 'default'}] "
                  f"compute_rate={COMPUTE_RATE_GFLOPS_PER_SEC} GFLOPs/s")

        # Models config: hardware-specific file if present, else default models.yaml
        models_file = (f'{config_path}/models_{hardware}.yaml'
                       if hardware and Path(f'{config_path}/models_{hardware}.yaml').exists()
                       else f'{config_path}/models.yaml')
        print(f"[hardware={hardware or 'default'}] models={models_file}")

        wl_path = workload_file if workload_file else f'{config_path}/workload.yaml'
        with open(wl_path) as f:
            self.wl_cfg = yaml.safe_load(f)['workload']
        if workload_file:
            print(f"[workload] using custom file: {workload_file}")

        mkt_file = market_file if market_file else f'{config_path}/market.yaml'
        with open(mkt_file) as f:
            self.mkt_cfg = yaml.safe_load(f)['market']
        if market_file:
            print(f"[market] using custom file: {market_file}")

        with open(models_file) as f:
            self.models_cfg = yaml.safe_load(f)['models']

        with open(f'{config_path}/fmow_category_map.yaml') as f:
            self.fmow_map = yaml.safe_load(f).get('categories', {})

        # Initialize orbital mechanics
        self.propagator = OrbitPropagator()
        self.eclipse_detector = EclipseDetector()
        self.isl_topology = ISLTopology(
            max_range_km=self.const_cfg['isl_max_range_km'],
            max_neighbors=self.const_cfg['isl_max_neighbors']
        )

        # Initialize satellites
        self.n_sats = self.const_cfg['num_satellites']
        self.satellites = self._initialize_satellites()

        # Initialize workload generator (mode-dependent)
        self.workload_mode = mode or self.wl_cfg.get('mode', 'synthetic')
        self.workload_gen = self._create_workload_generator(
            embeddings_path=embeddings_path
        )

        # Task agents will be created per-system (system-specific alpha_entropy)
        self.task_agents = None

        # Metrics logger
        self.logger = SimulationLogger()

        # Per-satellite RNGs for sun angle (thread-safe)
        self._sun_angle_rngs = {
            sat_id: np.random.default_rng(seed=1000 + sat_id)
            for sat_id in range(self.n_sats)
        }

    def _initialize_satellites(self):
        """Create hardware models for all satellites."""
        satellites = []

        for sat_id in range(self.n_sats):
            sat = {
                'id': sat_id,
                'battery': BatteryModel(**self.hw_cfg['battery']),
                'solar': SolarPanelModel(**self.hw_cfg['solar']),
                'thermal': ThermalModel(**self.hw_cfg['thermal']),
                'compute': ComputeModel(**self.hw_cfg['compute']),

                # System runtimes (one per baseline)
                'nexus': NexusRuntime(
                    sat_id=sat_id,
                    pricing_config=self.mkt_cfg['pricing'],
                    arbitrage_config=self.mkt_cfg['arbitrage'],
                    deferred_boost_factor=self.mkt_cfg.get('deferred', {}).get('boost_factor', 2.0)
                ),
                'nexus_entropy': NexusEntropyRuntime(
                    sat_id=sat_id,
                    pricing_config=self.mkt_cfg['pricing'],
                    arbitrage_config=self.mkt_cfg['arbitrage'],
                    deferred_boost_factor=self.mkt_cfg.get('deferred', {}).get('boost_factor', 2.0)
                ),
                'nexus_no_arb': NexusRuntime(
                    sat_id=sat_id,
                    pricing_config=self.mkt_cfg['pricing'],
                    arbitrage_config=self.mkt_cfg['arbitrage'],
                    deferred_boost_factor=self.mkt_cfg.get('deferred', {}).get('boost_factor', 2.0)
                ),
                'nexus_noisy_priors': NexusRuntime(
                    sat_id=sat_id,
                    pricing_config=self.mkt_cfg['pricing'],
                    arbitrage_config=self.mkt_cfg['arbitrage'],
                    deferred_boost_factor=self.mkt_cfg.get('deferred', {}).get('boost_factor', 2.0)
                ),
                'nexus_blind': NexusRuntime(
                    sat_id=sat_id,
                    pricing_config=self.mkt_cfg['pricing'],
                    arbitrage_config=self.mkt_cfg['arbitrage'],
                    deferred_boost_factor=self.mkt_cfg.get('deferred', {}).get('boost_factor', 2.0)
                ),
                'flat': FlatPriceSystem(
                    sat_id=sat_id,
                    flat_price=self.mkt_cfg.get('flat_price', {}).get('base_price', 2.0),
                    arbitrage_config=self.mkt_cfg['arbitrage'],
                    deferred_boost_factor=self.mkt_cfg.get('deferred', {}).get('boost_factor', 2.0)
                ),
                'static': StaticQuerySystem(),
                'priority': PriorityQueueSystem(),
                'esa': ESASystem(
                    V=self.mkt_cfg.get('esa', {}).get('V', 2.0),
                ),
                'phoenix': PhoenixSystem()
            }

            satellites.append(sat)

        return satellites

    def _create_workload_generator(self, embeddings_path=None):
        """Create the appropriate workload generator based on mode.

        Args:
            embeddings_path: Override path to embeddings HDF5.

        Returns:
            WorkloadGenerator or FmowWorkloadGenerator instance.
        """
        if self.workload_mode == 'fmow':
            from src.workload.fmow_generator import FmowWorkloadGenerator

            fmow_cfg = self.wl_cfg.get('fmow', {})
            emb_path = (embeddings_path
                        or fmow_cfg.get('embeddings_path',
                           'data/processed/embeddings/fmow_embeddings.h5'))

            geo_enabled = self._geo_override or fmow_cfg.get('geo_enabled', False)
            print(f"Workload mode: fmow (embeddings: {emb_path}, geo={geo_enabled})")
            return FmowWorkloadGenerator(
                embeddings_path=emb_path,
                event_rate=self.wl_cfg['event_rate'],
                n_sats=self.n_sats,
                category_map_path=fmow_cfg.get('category_map_path',
                                               'config/fmow_category_map.yaml'),
                content_probabilities=self.wl_cfg.get('content_probabilities'),
                # Only load geographic metadata when geo sampling is actually enabled
                metadata_path=METADATA_ROOT / "fmow_metadata.h5" if geo_enabled else None,
                geo_enabled=geo_enabled,
                geo_resolution_deg=fmow_cfg.get('geo_resolution_deg', 5.0),
            )
        else:
            emb_path = (embeddings_path
                        or 'data/processed/embeddings/fmow_embeddings.h5')
            return WorkloadGenerator(
                embeddings_path=emb_path,
                event_rate=self.wl_cfg['event_rate'],
                anomaly_fraction=self.wl_cfg['anomaly_fraction'],
                n_sats=self.n_sats,
                content_probabilities=self.wl_cfg.get('content_probabilities')
            )

    def _create_task_agents(self, system='nexus'):
        """Create profit-maximizing task agents from config.

        Args:
            system: System type to create agents for (determines alpha_entropy and category-awareness)

        Returns:
            List of TaskAgent instances
        """
        # Determine alpha_entropy based on system
        if system == 'nexus_entropy':
            alpha_entropy = self.mkt_cfg.get('entropy', {}).get('alpha_entropy', 0.1)
        else:
            alpha_entropy = 0.0  # No entropy modulation for other systems

        # Priority and most Nexus variants use category-aware EVs.
        # nexus_blind and static use synthetic priors only (no category lookup).
        use_category = system in ['nexus', 'nexus_entropy', 'nexus_no_arb', 'nexus_noisy_priors', 'priority']

        # nexus_noisy_priors agents have access to category priors but with log-normal noise
        # (σ=0.25) to model distribution shift uncertainty.
        hint_noise_sigma = 0.25 if system == 'nexus_noisy_priors' else 0.0

        agents = []
        for i, task_cfg in enumerate(self.wl_cfg['task_types']):
            task_name = task_cfg['name']

            # Load multi-model configuration for this task type.
            # Variant task names (e.g., 'ship_hi', 'fire_t4') map back to
            # base model keys ('ship', 'fire') defined in models.yaml.
            models_config = self.models_cfg.get(task_name, None)
            if models_config is None:
                base_event = task_cfg.get('target_event', '')
                # Map target_event to model key: 'other_anomaly' -> 'monitor'
                model_key = 'monitor' if base_event == 'other_anomaly' else base_event
                models_config = self.models_cfg.get(model_key, None)

            # Load category probabilities only for Nexus systems (baselines use synthetic priors)
            category_probs = self.fmow_map.get(task_name, {}) if use_category else {}
            if not category_probs and use_category:
                # Fall back to base event category probs for variant task names
                base_event = task_cfg.get('target_event', '')
                model_key = 'monitor' if base_event == 'other_anomaly' else base_event
                category_probs = self.fmow_map.get(model_key, {})

            agents.append(TaskAgent(
                task_id=i,
                name=task_name,
                base_value=task_cfg['base_value'],
                target_event=task_cfg['target_event'],
                reward_value=task_cfg['reward'],
                models_config=models_config,
                category_probs=category_probs,
                alpha_entropy=alpha_entropy,
                hint_noise_sigma=hint_noise_sigma,
            ))
        return agents

    def run(self, duration_hours=24, dt_seconds=1.0, system='nexus'):
        """
        Run simulation.

        Args:
            duration_hours: Simulation duration
            dt_seconds: Time step in seconds
            system: Which system to simulate ('nexus', 'static', 'priority')
        """
        print(f"Running {system} simulation for {duration_hours} hours...")

        start_time = datetime(2024, 1, 1, 0, 0, 0)
        n_steps = int(duration_hours * 3600 / dt_seconds)

        for step in tqdm(range(n_steps), desc=f"{system.capitalize()} simulation"):
            current_time = start_time + timedelta(seconds=step * dt_seconds)

            # 1. Batch-propagate all orbits (single SatrecArray call)
            positions = self.propagator.get_all_positions(current_time)

            # 2. Compute ISL topology (vectorized cdist)
            isl_graph = self.isl_topology.compute_topology(
                positions, link_failure_rate=self._isl_failure_rate
            )

            # 3. Batch eclipse detection + sun angles
            eclipse_status, sun_angles = self._precompute_satellite_inputs(
                positions, current_time
            )

            # Pre-compute neighbor price snapshots for economic systems
            price_snapshots = None
            if system in ('nexus', 'nexus_entropy', 'nexus_no_arb', 'nexus_noisy_priors', 'nexus_blind', 'flat'):
                price_snapshots = self._precompute_neighbor_prices(isl_graph, system)

            # Pre-compute neighbor eclipse states for Phoenix
            eclipse_snapshots = None
            if system == 'phoenix':
                eclipse_snapshots = self._precompute_neighbor_eclipses(
                    isl_graph, eclipse_status
                )

            # 4. Update each satellite
            for sat_id in range(self.n_sats):
                self._update_satellite(
                    sat=self.satellites[sat_id],
                    sat_id=sat_id,
                    position=positions[sat_id],
                    current_time=current_time,
                    dt=dt_seconds,
                    system=system,
                    in_eclipse=eclipse_status[sat_id],
                    sun_angle=sun_angles[sat_id],
                    price_snapshot=(
                        price_snapshots[sat_id] if price_snapshots else None
                    ),
                    eclipse_snapshot=(
                        eclipse_snapshots[sat_id] if eclipse_snapshots else None
                    ),
                )

            # 5. Log metrics every 60 seconds
            if step % 60 == 0:
                self._log_metrics(current_time, system)
                if system in ('nexus', 'nexus_entropy', 'nexus_no_arb', 'nexus_noisy_priors',
                               'nexus_blind', 'flat', 'static', 'priority',
                               'esa', 'phoenix'):
                    self.logger.log_agent_profits(self.task_agents)

        print(f"\n{system.capitalize()} simulation complete!")
        self._print_reward_summary(system)

    def _precompute_satellite_inputs(self, positions, current_time):
        """Pre-compute eclipse status and sun angles for all satellites."""
        pos_matrix = np.array([positions[i]['position'] for i in range(self.n_sats)])
        eclipse_array = self.eclipse_detector.compute_all_eclipses(
            pos_matrix, current_time
        )

        eclipse_status = {}
        sun_angles = {}

        for sat_id in range(self.n_sats):
            in_eclipse = bool(eclipse_array[sat_id])
            eclipse_status[sat_id] = in_eclipse

            if in_eclipse:
                sun_angles[sat_id] = 0
            else:
                sun_angles[sat_id] = self._sun_angle_rngs[sat_id].uniform(20, 60)

        return eclipse_status, sun_angles

    def _precompute_neighbor_prices(self, isl_graph, system):
        """Snapshot all neighbor prices before satellite updates.

        Args:
            isl_graph: ISL topology graph
            system: System type ('nexus', 'nexus_entropy', or 'flat')

        Returns:
            dict: Mapping of sat_id to neighbor_prices dict
        """
        price_snapshots = {}
        for sat_id in range(self.n_sats):
            neighbors = self.isl_topology.get_neighbors(isl_graph, sat_id)
            neighbor_prices = {}
            for neighbor_id in neighbors:
                neighbor_prices[neighbor_id] = (
                    self.satellites[neighbor_id][system].get_spot_price()
                )
            price_snapshots[sat_id] = neighbor_prices
        return price_snapshots

    def _update_satellite(self, sat, sat_id, position,
                         current_time, dt, system,
                         in_eclipse=None, sun_angle=None,
                         price_snapshot=None, eclipse_snapshot=None):
        """Update single satellite for one time step."""

        # Solar power generation (uses pre-computed eclipse/angle)
        eclipse_fraction = 1.0 if in_eclipse else 0.0
        solar_power = sat['solar'].get_power(sun_angle, eclipse_fraction)

        idle_power = sat['compute'].get_idle_power()

        # Generate workload (uses per-satellite RNG)
        events = self.workload_gen.generate_workload(
            sat_id=sat_id,
            time=current_time,
            positions=[position],
            duration_seconds=dt
        )

        # Process images based on system type
        runtime = sat[system]

        if system == 'nexus':
            task_power = self._run_nexus_cycle(
                sat, runtime, events, sat_id, current_time, dt,
                price_snapshot=price_snapshot
            )
        elif system == 'nexus_entropy':
            task_power = self._run_nexus_entropy_cycle(
                sat, runtime, events, sat_id, current_time, dt,
                price_snapshot=price_snapshot
            )
        elif system == 'nexus_no_arb':
            task_power = self._run_nexus_cycle(
                sat, runtime, events, sat_id, current_time, dt,
                price_snapshot=price_snapshot,
                system_name='nexus_no_arb', enable_isl=False
            )
        elif system == 'nexus_noisy_priors':
            task_power = self._run_nexus_cycle(
                sat, runtime, events, sat_id, current_time, dt,
                price_snapshot=price_snapshot,
                system_name='nexus_noisy_priors', enable_isl=True
            )
        elif system == 'nexus_blind':
            task_power = self._run_nexus_cycle(
                sat, runtime, events, sat_id, current_time, dt,
                price_snapshot=price_snapshot,
                system_name='nexus_blind', enable_isl=True
            )
        elif system == 'flat':
            task_power = self._run_flat_cycle(
                sat, runtime, events, sat_id, current_time, dt,
                price_snapshot=price_snapshot
            )
        elif system == 'static':
            task_power = self._run_static_cycle(sat, runtime, dt, events, current_time)
        elif system == 'priority':
            task_power = self._run_priority_cycle(sat, runtime, dt, events, current_time)
        elif system == 'esa':
            task_power = self._run_esa_cycle(sat, runtime, dt, events, current_time,
                                             solar_power=solar_power)
        elif system == 'phoenix':
            task_power = self._run_phoenix_cycle(
                sat, runtime, dt, events, current_time,
                in_eclipse=in_eclipse,
                neighbor_eclipses=eclipse_snapshot,
            )

        # Total power = idle baseline + task execution power
        total_power = idle_power + task_power

        # Battery: charge/discharge based on net power balance
        net_power = solar_power - total_power
        if net_power > 0:
            sat['battery'].charge(net_power, dt)
        else:
            sat['battery'].discharge(-net_power, dt)

        # Thermal model uses actual total power dissipation
        sat['thermal'].update(total_power, dt)

    def _run_nexus_cycle(self, sat, runtime, events, sat_id,
                         current_time, dt, price_snapshot=None,
                         system_name='nexus', enable_isl=True):
        """Execute Nexus economic runtime cycle. Returns task power (W).

        Args:
            system_name: Logger key for this cycle ('nexus', 'nexus_no_arb', 'nexus_noisy_priors').
            enable_isl: If False, skip ISL arbitrage (used by nexus_no_arb).
        """

        # Apply pre-computed neighbor price snapshot
        if price_snapshot is not None:
            for neighbor_id, price in price_snapshot.items():
                runtime.update_neighbor_prices(neighbor_id, price)

        # Compute elapsed simulation time for deferred queue TTL
        current_time_s = (current_time - datetime(2024, 1, 1, 0, 0, 0)).total_seconds()

        # Track entropy partitioning by bid outcome
        entropy_no_bid = []

        # Build map of fresh events this timestep (for re-queuing compute-limited losers)
        event_map = {event['image_id']: event for event in events}

        # Step 1: Process fresh events first so their bids enter the market at low queue depth.
        # Fresh events see queue_depth based only on prior fresh bids — not deferred bids —
        # preventing artificial price inflation from deferred queue bids.
        # queue_depth = IMAGE count (not bid count): multi-agent bids per image would inflate
        # queue_depth 4× causing monitor ($1.50 WTP) to be priced out at nominal SoC.
        for event in events:
            _pending = runtime.market.pending_bids
            queue_depth = len(set(b['image_id'] for b in _pending)) if _pending else 0

            result = runtime.process_image(
                image_event=event,
                task_agents=self.task_agents,
                battery_soc=sat['battery'].get_soc(),
                temp_c=sat['thermal'].get_temp(),
                queue_depth=queue_depth,
                current_time_s=current_time_s,
            )

            # If no agent bid, defer the image for retry next timestep
            if not result['any_bids']:
                runtime.add_to_deferred(event, current_time_s)
                entropy_no_bid.append(event.get('entropy', 0.0))

        # Step 2: Retry deferred images in EVERY cycle (not just zero-event cycles).
        # Deferred images join the same auction pool as fresh events.
        # Calling AFTER fresh events avoids price inflation from accumulated deferred bids.
        # At steady state, deferred queue holds ~50 images; every cycle each gets a chance
        # to win, dramatically reducing TTL expiry vs zero-event-only retry.
        _pending = runtime.market.pending_bids
        expired_this_cycle = runtime.retry_deferred(
            task_agents=self.task_agents,
            battery_soc=sat['battery'].get_soc(),
            temp_c=sat['thermal'].get_temp(),
            queue_depth=len(set(b['image_id'] for b in _pending)) if _pending else 0,
            current_time_s=current_time_s
        )

        # Execute market cycle (with variable-duration task management)
        # Compute budget: 2 GFLOPs per cycle (realistic allocation from 275 TOPS total hardware)
        auction_results = runtime.execute_cycle(
            compute_budget=COMPUTE_RATE_GFLOPS_PER_SEC * 1e9 * dt,  # Scales with timestep
            battery_energy=sat['battery'].get_available_energy(),
            current_time=current_time_s
        )

        # Extract winners/losers and partition entropy
        winners = auction_results.get('winners', [])
        losers = auction_results.get('losers', [])
        winner_wtps = [w['wtp'] for w in winners]
        loser_wtps = [l['wtp'] for l in losers]

        entropy_winners = [w.get('entropy', 0.0) for w in winners]
        entropy_losers = [l.get('entropy', 0.0) for l in losers]

        # Remove deferred images that won the auction from the deferred queue
        winning_image_ids = {w['image_id'] for w in winners}
        runtime.remove_from_deferred(winning_image_ids)

        # Get pricing factor decomposition (queue cleared, depth=0 post-auction)
        spot_price, factors = runtime.pricing_engine.calculate_spot_price(
            battery_soc=sat['battery'].get_soc(),
            temp_c=sat['thermal'].get_temp(),
            queue_depth=0,
            return_factors=True
        )

        # Record outcomes for ALL agents on each backbone-processed image (shared backbone).
        # Bidding agents pay spot_price; non-bidding agents get the detection result for free
        # (backbone ran once anyway, all detection heads execute in parallel).
        spot_price = runtime.get_spot_price()
        cycle_reward = 0.0
        bidding_agents_per_image = {}
        image_content_per_image = {}
        image_trace_meta = {}  # image_id -> (model_tier, category) for trace
        image_arrival_times = {}  # image_id -> arrival_time_s for latency
        for winner in winners:
            image_id = winner['image_id']
            if image_id not in bidding_agents_per_image:
                bidding_agents_per_image[image_id] = set()
                image_content_per_image[image_id] = winner.get('image_content', {})
                image_trace_meta[image_id] = (
                    winner.get('model_tier', 'heavy'),
                    winner.get('category', ''),
                )
                image_arrival_times[image_id] = winner.get('arrival_time_s', current_time_s)
            bidding_agents_per_image[image_id].add(winner['task_id'])

        # Lightweight execution trace (sampled): one record per unique winning image.
        for image_id, (tier, cat) in image_trace_meta.items():
            self.logger.record_execution_trace(
                sat_id=sat_id,
                system=system_name,
                image_id=image_id,
                model_tier=tier,
                category=cat,
                sim_time=current_time_s,
                arrival_time=image_arrival_times.get(image_id, current_time_s),
            )

        # Build task_id → model_tier and effective_price maps for winning bids.
        # effective_price = spot_price × compute_gflops / max_compute (set in place_bid()).
        winner_tier_by_task = {w['task_id']: w.get('model_tier') for w in winners}
        winner_price_by_task = {
            w['task_id']: w.get('effective_price', spot_price) for w in winners
        }

        for image_id, bidding_task_ids in bidding_agents_per_image.items():
            image_content = image_content_per_image[image_id]
            for agent in self.task_agents:
                if agent.task_id in bidding_task_ids:
                    # Agent pays their tier's effective_price (proportional to compute used)
                    cost = winner_price_by_task.get(agent.task_id, spot_price)
                    reward = agent.record_outcome(image_content, cost)
                    tier = winner_tier_by_task.get(agent.task_id)
                    if tier:
                        agent.record_tier(tier)
                else:
                    reward = agent.record_outcome(image_content, 0.0)  # Free via shared backbone
                cycle_reward += reward

        # Task power from executing queue (variable-duration, multi-model)
        task_power = auction_results.get('task_power', 0)

        # Update spot price to physical (queue-cleared) for ISL routing and neighbor snapshots.
        # retry_deferred() set current_spot_price with full queue depth (queue-inflated) — correct
        # for auction settlement. But ISL routing must compare physical marginal costs, not transient
        # queue noise from Poisson arrival variance. Updating here ensures:
        #   1. check_arbitrage() uses physical local price (no spurious queue-driven ISL)
        #   2. next step's _precompute_neighbor_prices() snapshots physical price (correct for neighbors)
        # ISL now fires only on real f_batt/f_thermal differentials (eclipse-induced stress).
        runtime.current_spot_price = runtime.pricing_engine.calculate_spot_price(
            battery_soc=sat['battery'].get_soc(),
            temp_c=sat['thermal'].get_temp(),
            queue_depth=0)

        offloaded_count = 0
        offload_decisions = []
        seen_offload_images = set()
        isl_executed_images = {}  # image_id -> (image_content, neighbor_price)

        if enable_isl:
            # Check arbitrage for losing bids — deduplicate per image.
            # ISL EXECUTION: when a neighbor has lower price (eclipse-induced stress creates
            # price differentials), credit originating agents immediately. The neighbor satellite
            # processes the image on our behalf; we earn reward at zero local energy cost.
            # ISL fires only when physical local price > cost_remote (link_cost_factor=0.05,
            # latency_penalty=0.10), which requires real SoC/thermal scarcity differentials.
            for bid in losers:
                image_id = bid['image_id']
                if image_id in seen_offload_images:
                    continue  # Already decided for this image
                # ISL only for fresh-event losers (not deferred-queue retries).
                # Deferred images are committed to local retry; allowing them through ISL
                # creates a multiplier (50-300 deferred bids/step × ISL success rate)
                # that saturates ISL bandwidth and eliminates all auction scarcity.
                if image_id not in event_map:
                    continue
                neighbor_id = runtime.check_arbitrage(bid, bid['wtp'])

                if neighbor_id is not None:
                    offloaded_count += 1
                    seen_offload_images.add(image_id)
                    neighbor_price = runtime.neighbor_prices.get(neighbor_id, 0)
                    offload_decisions.append({
                        'task_id': bid['task_id'],
                        'image_id': image_id,
                        'wtp': bid['wtp'],
                        'local_price': runtime.get_spot_price(),
                        'neighbor_id': neighbor_id,
                        'neighbor_price': neighbor_price,
                        'timestamp': current_time
                    })
                    # ISL execution: neighbor processes this image; credit originating agents.
                    # Store (image_content, neighbor_price) so agents pay the actual ISL cost.
                    if image_id not in isl_executed_images:
                        isl_executed_images[image_id] = (bid.get('image_content', {}), neighbor_price)

            # Record outcomes for ISL-executed images.
            # Agents pay the neighbor satellite's spot price (genuine arbitrage cost).
            for image_id, (image_content, neighbor_price) in isl_executed_images.items():
                for agent in self.task_agents:
                    isl_reward = agent.record_outcome(image_content, neighbor_price)
                    cycle_reward += isl_reward

            # Remove ISL-credited images from deferred queue to prevent double-counting.
            runtime.remove_from_deferred(seen_offload_images)

        # Re-queue compute-limited losers that were NOT offloaded via ISL.
        # In zero-event cycles there are no fresh events so this is a no-op.
        seen_requeue = set()
        for bid in losers:
            image_id = bid['image_id']
            if image_id in seen_offload_images or image_id in seen_requeue:
                continue
            if image_id in event_map:  # Fresh event this cycle (not a deferred retry)
                runtime.add_to_deferred(event_map[image_id], current_time_s)
                seen_requeue.add(image_id)

        # Deferred queue stats
        deferred_stats = runtime.get_deferred_stats()
        deferred_age_stats = runtime.get_deferred_age_stats(current_time_s)

        # Transform auction results to logger format.
        # executed = locally won + ISL-offloaded (both generate reward).
        # dropped  = TTL-expired images from deferred (permanently lost).
        results = {
            'executed': list(bidding_agents_per_image.keys()) + list(isl_executed_images.keys()),
            'dropped': expired_this_cycle,
            'revenue': auction_results.get('revenue', 0),
            'spot_price': runtime.get_spot_price(),
            'num_bids': len(winners) + len(losers),
            'winner_wtps': winner_wtps,
            'winner_task_ids': [w['task_id'] for w in winners],
            'loser_wtps': loser_wtps,
            'battery_soc': sat['battery'].get_soc(),
            'temp_c': sat['thermal'].get_temp(),
            'offloaded': offloaded_count,
            'offload_decisions': offload_decisions,
            'num_events': len(events),
            'reward': cycle_reward,
            'deferred_queue_size': deferred_stats['deferred_queue_size'],
            'total_deferred': deferred_stats['total_deferred'],
            'total_requeued': deferred_stats['total_requeued'],
            'expired_this_cycle': expired_this_cycle,
            'total_expired': deferred_stats['total_expired'],
            # Entropy tracking
            'entropy_winners': entropy_winners,
            'entropy_losers': entropy_losers,
            'entropy_no_bid': entropy_no_bid,
            # Pricing factor decomposition
            'f_batt': factors['f_batt'],
            'f_thermal': factors['f_thermal'],
            'f_queue': factors['f_queue'],
            # Deferred queue age stats
            'deferred_age_mean': deferred_age_stats['mean'],
            'deferred_age_max': deferred_age_stats['max'],
            'deferred_age_p95': deferred_age_stats['p95'],
            'retry_ages': runtime.retry_ages.copy(),
            'expiry_ages': runtime.expiry_ages.copy(),
        }

        # Log results under the caller-specified system name
        self.logger.log_execution(sat_id, system_name, results)

        return task_power

    def _run_nexus_entropy_cycle(self, sat, runtime, events, sat_id,
                                  current_time, dt, price_snapshot=None):
        """Execute Nexus-Entropy runtime cycle (entropy-modulated WTP). Returns task power (W)."""

        # Apply pre-computed neighbor price snapshot
        if price_snapshot is not None:
            for neighbor_id, price in price_snapshot.items():
                runtime.update_neighbor_prices(neighbor_id, price)

        # Compute elapsed simulation time for deferred queue TTL
        current_time_s = (current_time - datetime(2024, 1, 1, 0, 0, 0)).total_seconds()

        # Track entropy partitioning by bid outcome
        entropy_no_bid = []

        # Build map of fresh events this timestep (for re-queuing compute-limited losers)
        event_map = {event['image_id']: event for event in events}

        # Step 1: Process fresh events first so their bids enter the market at low queue depth.
        # queue_depth = IMAGE count (not bid count) to avoid 4× inflation from multi-agent bids.
        for event in events:
            _pending = runtime.market.pending_bids
            queue_depth = len(set(b['image_id'] for b in _pending)) if _pending else 0

            result = runtime.process_image(
                image_event=event,
                task_agents=self.task_agents,
                battery_soc=sat['battery'].get_soc(),
                temp_c=sat['thermal'].get_temp(),
                queue_depth=queue_depth,
                current_time_s=current_time_s,
            )

            # If no agent bid, defer the image for retry next timestep
            if not result['any_bids']:
                runtime.add_to_deferred(event, current_time_s)
                entropy_no_bid.append(event.get('entropy', 0.0))

        # Step 2: Retry deferred images in EVERY cycle (not just zero-event cycles).
        # Deferred images join the same auction pool as fresh events.
        # Calling AFTER fresh events avoids price inflation from accumulated deferred bids.
        _pending = runtime.market.pending_bids
        expired_this_cycle = runtime.retry_deferred(
            task_agents=self.task_agents,
            battery_soc=sat['battery'].get_soc(),
            temp_c=sat['thermal'].get_temp(),
            queue_depth=len(set(b['image_id'] for b in _pending)) if _pending else 0,
            current_time_s=current_time_s
        )

        # Execute market cycle (with variable-duration task management)
        # Compute budget: 2 GFLOPs per cycle (realistic allocation from 275 TOPS total hardware)
        auction_results = runtime.execute_cycle(
            compute_budget=COMPUTE_RATE_GFLOPS_PER_SEC * 1e9 * dt,  # Scales with timestep
            battery_energy=sat['battery'].get_available_energy(),
            current_time=current_time_s
        )

        # Extract winners/losers and partition entropy
        winners = auction_results.get('winners', [])
        losers = auction_results.get('losers', [])
        winner_wtps = [w['wtp'] for w in winners]
        loser_wtps = [l['wtp'] for l in losers]

        entropy_winners = [w.get('entropy', 0.0) for w in winners]
        entropy_losers = [l.get('entropy', 0.0) for l in losers]

        # Remove deferred images that won the auction from the deferred queue
        winning_image_ids = {w['image_id'] for w in winners}
        runtime.remove_from_deferred(winning_image_ids)

        # Get pricing factor decomposition (queue cleared, depth=0 post-auction)
        spot_price, factors = runtime.pricing_engine.calculate_spot_price(
            battery_soc=sat['battery'].get_soc(),
            temp_c=sat['thermal'].get_temp(),
            queue_depth=0,
            return_factors=True
        )

        # Record outcomes for ALL agents on each backbone-processed image (shared backbone).
        # Bidding agents pay spot_price; non-bidding agents get the detection result for free
        # (backbone ran once anyway, all detection heads execute in parallel).
        spot_price = runtime.get_spot_price()
        cycle_reward = 0.0
        bidding_agents_per_image = {}
        image_content_per_image = {}
        image_trace_meta_e = {}  # image_id -> (model_tier, category) for trace
        image_arrival_times_e = {}  # image_id -> arrival_time_s for latency
        for winner in winners:
            image_id = winner['image_id']
            if image_id not in bidding_agents_per_image:
                bidding_agents_per_image[image_id] = set()
                image_content_per_image[image_id] = winner.get('image_content', {})
                image_trace_meta_e[image_id] = (
                    winner.get('model_tier', 'heavy'),
                    winner.get('category', ''),
                )
                image_arrival_times_e[image_id] = winner.get('arrival_time_s', current_time_s)
            bidding_agents_per_image[image_id].add(winner['task_id'])

        # Lightweight execution trace (sampled): one record per unique winning image.
        for image_id, (tier, cat) in image_trace_meta_e.items():
            self.logger.record_execution_trace(
                sat_id=sat_id,
                system=system_name,
                image_id=image_id,
                model_tier=tier,
                category=cat,
                sim_time=current_time_s,
                arrival_time=image_arrival_times_e.get(image_id, current_time_s),
            )

        # Build task_id → model_tier and effective_price maps for winning bids.
        winner_tier_by_task_e = {w['task_id']: w.get('model_tier') for w in winners}
        winner_price_by_task_e = {
            w['task_id']: w.get('effective_price', spot_price) for w in winners
        }

        for image_id, bidding_task_ids in bidding_agents_per_image.items():
            image_content = image_content_per_image[image_id]
            for agent in self.task_agents:
                if agent.task_id in bidding_task_ids:
                    cost = winner_price_by_task_e.get(agent.task_id, spot_price)
                    reward = agent.record_outcome(image_content, cost)
                    tier = winner_tier_by_task_e.get(agent.task_id)
                    if tier:
                        agent.record_tier(tier)
                else:
                    reward = agent.record_outcome(image_content, 0.0)  # Free via shared backbone
                cycle_reward += reward

        # Task power from executing queue (variable-duration, multi-model)
        task_power = auction_results.get('task_power', 0)

        # Update spot price to physical (queue-cleared) for ISL routing and neighbor snapshots.
        # Same as nexus cycle: prevents spurious queue-noise ISL, ensures next step's neighbor
        # snapshot reflects physical marginal cost not transient queue premium.
        runtime.current_spot_price = runtime.pricing_engine.calculate_spot_price(
            battery_soc=sat['battery'].get_soc(),
            temp_c=sat['thermal'].get_temp(),
            queue_depth=0)

        # Check arbitrage for losing bids — deduplicate per image.
        # ISL EXECUTION: credit originating agents when neighbor processes image.
        offloaded_count = 0
        offload_decisions = []
        seen_offload_images = set()
        isl_executed_images = {}  # image_id -> image_content

        for bid in losers:
            image_id = bid['image_id']
            if image_id in seen_offload_images:
                continue
            # ISL only for fresh-event losers (not deferred-queue retries).
            # Same constraint as nexus cycle: prevents deferred multiplier saturating ISL.
            if image_id not in event_map:
                continue
            neighbor_id = runtime.check_arbitrage(bid, bid['wtp'])

            if neighbor_id is not None:
                offloaded_count += 1
                seen_offload_images.add(image_id)
                neighbor_price = runtime.neighbor_prices.get(neighbor_id, 0)
                offload_decisions.append({
                    'task_id': bid['task_id'],
                    'image_id': image_id,
                    'wtp': bid['wtp'],
                    'local_price': runtime.get_spot_price(),
                    'neighbor_id': neighbor_id,
                    'neighbor_price': neighbor_price,
                    'timestamp': current_time
                })
                if image_id not in isl_executed_images:
                    isl_executed_images[image_id] = (bid.get('image_content', {}), neighbor_price)

        # Record outcomes for ISL-executed images — agents pay the neighbor's spot price.
        for image_id, (image_content, neighbor_price) in isl_executed_images.items():
            for agent in self.task_agents:
                isl_reward = agent.record_outcome(image_content, neighbor_price)
                cycle_reward += isl_reward

        # Remove ISL-credited images from deferred queue to prevent double-counting.
        runtime.remove_from_deferred(seen_offload_images)

        # Re-queue compute-limited losers not offloaded via ISL.
        seen_requeue = set()
        for bid in losers:
            image_id = bid['image_id']
            if image_id in seen_offload_images or image_id in seen_requeue:
                continue
            if image_id in event_map:
                runtime.add_to_deferred(event_map[image_id], current_time_s)
                seen_requeue.add(image_id)

        # Deferred queue stats
        deferred_stats = runtime.get_deferred_stats()
        deferred_age_stats = runtime.get_deferred_age_stats(current_time_s)

        # Transform auction results to logger format.
        # executed = locally won + ISL-offloaded (both generate reward).
        results = {
            'executed': list(bidding_agents_per_image.keys()) + list(isl_executed_images.keys()),
            'dropped': expired_this_cycle,
            'revenue': auction_results.get('revenue', 0),
            'spot_price': runtime.get_spot_price(),
            'num_bids': len(winners) + len(losers),
            'winner_wtps': winner_wtps,
            'winner_task_ids': [w['task_id'] for w in winners],
            'loser_wtps': loser_wtps,
            'battery_soc': sat['battery'].get_soc(),
            'temp_c': sat['thermal'].get_temp(),
            'offloaded': offloaded_count,
            'offload_decisions': offload_decisions,
            'num_events': len(events),
            'reward': cycle_reward,
            'deferred_queue_size': deferred_stats['deferred_queue_size'],
            'total_deferred': deferred_stats['total_deferred'],
            'total_requeued': deferred_stats['total_requeued'],
            'expired_this_cycle': expired_this_cycle,
            'total_expired': deferred_stats['total_expired'],
            # Entropy tracking
            'entropy_winners': entropy_winners,
            'entropy_losers': entropy_losers,
            'entropy_no_bid': entropy_no_bid,
            # Pricing factor decomposition
            'f_batt': factors['f_batt'],
            'f_thermal': factors['f_thermal'],
            'f_queue': factors['f_queue'],
            # Deferred queue age stats
            'deferred_age_mean': deferred_age_stats['mean'],
            'deferred_age_max': deferred_age_stats['max'],
            'deferred_age_p95': deferred_age_stats['p95'],
            'retry_ages': runtime.retry_ages.copy(),
            'expiry_ages': runtime.expiry_ages.copy(),
        }

        # Log results
        self.logger.log_execution(sat_id, 'nexus_entropy', results)

        return task_power

    def _run_flat_cycle(self, sat, runtime, events, sat_id,
                        current_time, dt, price_snapshot=None):
        """Execute flat-price baseline cycle. Returns task power (W)."""

        # Apply pre-computed neighbor price snapshot
        if price_snapshot is not None:
            for neighbor_id, price in price_snapshot.items():
                runtime.update_neighbor_prices(neighbor_id, price)

        # Compute elapsed simulation time for deferred queue TTL
        current_time_s = (current_time - datetime(2024, 1, 1, 0, 0, 0)).total_seconds()

        # Retry deferred images from previous timesteps
        expired_this_cycle = runtime.retry_deferred(
            task_agents=self.task_agents,
            battery_soc=sat['battery'].get_soc(),
            temp_c=sat['thermal'].get_temp(),
            queue_depth=len(runtime.market.pending_bids),
            current_time_s=current_time_s
        )

        # Track entropy partitioning by bid outcome
        entropy_no_bid = []

        # Process incoming images
        for event in events:
            queue_depth = len(runtime.market.pending_bids)

            result = runtime.process_image(
                image_event=event,
                task_agents=self.task_agents,
                battery_soc=sat['battery'].get_soc(),
                temp_c=sat['thermal'].get_temp(),
                queue_depth=queue_depth,
                current_time_s=current_time_s,
            )

            # If no agent bid, defer the image for retry next timestep
            if not result['any_bids']:
                runtime.add_to_deferred(event, current_time_s)
                entropy_no_bid.append(event.get('entropy', 0.0))

        # Execute market cycle
        # Compute budget: 2 GFLOPs per cycle (realistic allocation from 275 TOPS total hardware)
        auction_results = runtime.execute_cycle(
            compute_budget=COMPUTE_RATE_GFLOPS_PER_SEC * 1e9 * dt,  # Scales with timestep
            battery_energy=sat['battery'].get_available_energy()
        )

        # Extract winners/losers and partition entropy
        winners = auction_results.get('winners', [])
        losers = auction_results.get('losers', [])
        winner_wtps = [w['wtp'] for w in winners]
        loser_wtps = [l['wtp'] for l in losers]

        entropy_winners = [w.get('entropy', 0.0) for w in winners]
        entropy_losers = [l.get('entropy', 0.0) for l in losers]

        # Record outcomes
        spot_price = runtime.get_spot_price()
        cycle_reward = 0.0
        for winner in winners:
            image_content = winner.get('image_content', {})
            for agent in self.task_agents:
                if agent.task_id == winner['task_id']:
                    reward = agent.record_outcome(image_content, spot_price)
                    cycle_reward += reward
                    break

        # Task power
        task_power = len(winners) * TASK_POWER_W

        # Check arbitrage for losing bids
        offloaded_count = 0
        offload_decisions = []

        for bid in losers:
            neighbor_id = runtime.check_arbitrage(bid, bid['wtp'])

            if neighbor_id is not None:
                offloaded_count += 1
                offload_decisions.append({
                    'task_id': bid['task_id'],
                    'image_id': bid['image_id'],
                    'wtp': bid['wtp'],
                    'local_price': runtime.get_spot_price(),
                    'neighbor_id': neighbor_id,
                    'neighbor_price': runtime.neighbor_prices.get(neighbor_id, 0),
                    'timestamp': current_time
                })

        # Deferred queue stats
        deferred_stats = runtime.get_deferred_stats()
        deferred_age_stats = runtime.get_deferred_age_stats(current_time_s)

        # Transform results to logger format
        results = {
            'executed': winners,
            'dropped': len(losers) - offloaded_count,
            'revenue': auction_results.get('revenue', 0),
            'spot_price': runtime.get_spot_price(),
            'num_bids': len(winners) + len(losers),
            'winner_wtps': winner_wtps,
            'winner_task_ids': [w['task_id'] for w in winners],
            'loser_wtps': loser_wtps,
            'battery_soc': sat['battery'].get_soc(),
            'temp_c': sat['thermal'].get_temp(),
            'offloaded': offloaded_count,
            'offload_decisions': offload_decisions,
            'num_events': len(events),
            'reward': cycle_reward,
            'deferred_queue_size': deferred_stats['deferred_queue_size'],
            'total_deferred': deferred_stats['total_deferred'],
            'total_requeued': deferred_stats['total_requeued'],
            'expired_this_cycle': expired_this_cycle,
            'total_expired': deferred_stats['total_expired'],
            # Entropy tracking (flat doesn't use entropy, but track for comparison)
            'entropy_winners': entropy_winners,
            'entropy_losers': entropy_losers,
            'entropy_no_bid': entropy_no_bid,
            # Flat-price has constant factors (all 1.0)
            'f_batt': 1.0,
            'f_thermal': 1.0,
            'f_queue': 1.0,
            # Deferred queue age stats
            'deferred_age_mean': deferred_age_stats['mean'],
            'deferred_age_max': deferred_age_stats['max'],
            'deferred_age_p95': deferred_age_stats['p95'],
            'retry_ages': runtime.retry_ages.copy(),
            'expiry_ages': runtime.expiry_ages.copy(),
        }

        # Log results
        self.logger.log_execution(sat_id, 'flat', results)

        return task_power

    def _run_static_cycle(self, sat, runtime, dt, events, current_time=None):
        """Execute static query baseline cycle. Returns task power (W).

        Uses shared backbone inference: each combined task delivers results
        to ALL agent types simultaneously (multi-task learning model).
        """
        for event in events:
            runtime.add_image(event, self.task_agents)

        # FLOP-based compute budget (backbone GFLOPs per image, scales with timestep)
        results = runtime.execute_tasks(
            battery_soc=sat['battery'].get_soc(),
            compute_budget=COMPUTE_RATE_GFLOPS_PER_SEC * 1e9 * dt,
            battery_energy=sat['battery'].get_available_energy(),
            current_time=current_time,
        )

        # Record outcomes and model tier usage for ALL agents in each combined inference task
        cycle_reward = 0.0
        agent_by_id = {agent.task_id: agent for agent in self.task_agents}
        for task in results.get('executed', []):
            image_content = task.get('image_content', {})
            # Execution trace (sampled): use first agent_spec's tier for this image
            first_spec = task.get('agent_specs', [{}])[0] if task.get('agent_specs') else {}
            _sim_t = (current_time - datetime(2024, 1, 1)).total_seconds() if current_time else 0.0
            self.logger.record_execution_trace(
                sat_id=sat['id'],
                system='static',
                image_id=task.get('image_id', ''),
                model_tier=first_spec.get('model_tier', 'heavy'),
                category=task.get('category', ''),
                sim_time=_sim_t,
                arrival_time=_sim_t - dt,
            )
            for spec in task.get('agent_specs', []):
                agent = agent_by_id.get(spec['task_id'])
                if agent is not None:
                    cycle_reward += agent.record_outcome(image_content, 0.0)
                    if spec.get('model_tier'):
                        agent.record_tier(spec['model_tier'])

        results['reward'] = cycle_reward

        # Task power scaled by task duration / dt so baselines use the same time-continuous
        # power accounting as Nexus (which uses ExecutingTaskQueue with overlapping tasks).
        # heavy model: duration_s=2.3, dt=1s → power = 40W × 2.3 = 92W total.
        # Without scaling: baselines draw only 40W vs Nexus's 120W → unfair battery comparison.
        task_power = sum(
            task.get('total_power_w', TASK_POWER_W) * (
                max(
                    (s['model_spec'].get('duration_s', 1.0) for s in task.get('agent_specs', [])),
                    default=1.0
                ) / dt
            )
            for task in results.get('executed', [])
        )

        self.logger.log_execution(sat['id'], 'static', results)
        return task_power

    def _run_priority_cycle(self, sat, runtime, dt, events, current_time=None):
        """Execute priority queue baseline cycle. Returns task power (W).

        Uses shared backbone inference: each combined task delivers results
        to ALL agent types simultaneously (multi-task learning model).
        Images are ordered by combined expected value (highest first).
        """
        for event in events:
            runtime.add_image(event, self.task_agents)

        # FLOP-based compute budget (backbone GFLOPs per image, scales with timestep)
        results = runtime.execute_tasks(
            battery_soc=sat['battery'].get_soc(),
            compute_budget=COMPUTE_RATE_GFLOPS_PER_SEC * 1e9 * dt,
            battery_energy=sat['battery'].get_available_energy(),
            current_time=current_time,
        )

        # Record outcomes and model tier usage for ALL agents in each combined inference task
        cycle_reward = 0.0
        agent_by_id = {agent.task_id: agent for agent in self.task_agents}
        for task in results.get('executed', []):
            image_content = task.get('image_content', {})
            # Execution trace (sampled): one record per executed image
            first_spec = task.get('agent_specs', [{}])[0] if task.get('agent_specs') else {}
            _sim_t = (current_time - datetime(2024, 1, 1)).total_seconds() if current_time else 0.0
            self.logger.record_execution_trace(
                sat_id=sat['id'],
                system='priority',
                image_id=task.get('image_id', ''),
                model_tier=first_spec.get('model_tier', 'heavy'),
                category=task.get('category', ''),
                sim_time=_sim_t,
                arrival_time=_sim_t - dt,
            )
            for spec in task.get('agent_specs', []):
                agent = agent_by_id.get(spec['task_id'])
                if agent is not None:
                    cycle_reward += agent.record_outcome(image_content, 0.0)
                    if spec.get('model_tier'):
                        agent.record_tier(spec['model_tier'])

        results['reward'] = cycle_reward

        # Task power scaled by task duration / dt (matches Nexus's time-continuous power model).
        task_power = sum(
            task.get('total_power_w', TASK_POWER_W) * (
                max(
                    (s['model_spec'].get('duration_s', 1.0) for s in task.get('agent_specs', [])),
                    default=1.0
                ) / dt
            )
            for task in results.get('executed', [])
        )

        self.logger.log_execution(sat['id'], 'priority', results)
        return task_power

    def _precompute_neighbor_eclipses(self, isl_graph, eclipse_status):
        """Snapshot eclipse state of each satellite's ISL neighbors.

        Used by Phoenix to find sunlit offload candidates before satellite
        updates mutate any state.

        Returns:
            dict: {sat_id: {neighbor_id: bool(in_eclipse)}}
        """
        snapshots = {}
        for sat_id in range(self.n_sats):
            neighbors = self.isl_topology.get_neighbors(isl_graph, sat_id)
            snapshots[sat_id] = {
                nid: eclipse_status[nid] for nid in neighbors
            }
        return snapshots

    def _run_esa_cycle(self, sat, runtime, dt, events, current_time=None,
                       solar_power=0.0):
        """Execute ESA (Lyapunov) cycle. Returns task power (W).

        Passes solar_power_w so the system can update its virtual energy queue Q.
        """
        for event in events:
            runtime.add_image(event, self.task_agents)

        results = runtime.execute_tasks(
            battery_soc=sat['battery'].get_soc(),
            compute_budget=COMPUTE_RATE_GFLOPS_PER_SEC * 1e9 * dt,
            battery_energy=sat['battery'].get_available_energy(),
            solar_power_w=solar_power,
            dt=dt,
            current_time=current_time,
        )

        cycle_reward = 0.0
        agent_by_id = {agent.task_id: agent for agent in self.task_agents}
        for task in results.get('executed', []):
            image_content = task.get('image_content', {})
            first_spec = task.get('agent_specs', [{}])[0] if task.get('agent_specs') else {}
            _sim_t = (current_time - datetime(2024, 1, 1)).total_seconds() if current_time else 0.0
            self.logger.record_execution_trace(
                sat_id=sat['id'],
                system='esa',
                image_id=task.get('image_id', ''),
                model_tier=first_spec.get('model_tier', 'heavy'),
                category=task.get('category', ''),
                sim_time=_sim_t,
                arrival_time=_sim_t - dt,
            )
            for spec in task.get('agent_specs', []):
                agent = agent_by_id.get(spec['task_id'])
                if agent is not None:
                    cycle_reward += agent.record_outcome(image_content, 0.0)
                    if spec.get('model_tier'):
                        agent.record_tier(spec['model_tier'])

        results['reward'] = cycle_reward

        task_power = sum(
            task.get('total_power_w', TASK_POWER_W) * (
                max(
                    (s['model_spec'].get('duration_s', 1.0) for s in task.get('agent_specs', [])),
                    default=1.0
                ) / dt
            )
            for task in results.get('executed', [])
        )

        self.logger.log_execution(sat['id'], 'esa', results)
        return task_power

    def _run_phoenix_cycle(self, sat, runtime, dt, events, current_time=None,
                           in_eclipse=False, neighbor_eclipses=None):
        """Execute Phoenix (sunlight-aware ISL offloading) cycle. Returns task power (W).

        ISL-offloaded images are counted as executed for reward purposes with
        zero local compute cost (remote satellite absorbs the inference work),
        matching how Nexus accounts for ISL arbitrage wins.
        """
        for event in events:
            runtime.add_image(event, self.task_agents)

        results = runtime.execute_tasks(
            battery_soc=sat['battery'].get_soc(),
            compute_budget=COMPUTE_RATE_GFLOPS_PER_SEC * 1e9 * dt,
            battery_energy=sat['battery'].get_available_energy(),
            in_eclipse=in_eclipse,
            neighbor_eclipses=neighbor_eclipses,
            current_time=current_time,
        )

        cycle_reward = 0.0
        agent_by_id = {agent.task_id: agent for agent in self.task_agents}
        _sim_t = (current_time - datetime(2024, 1, 1)).total_seconds() if current_time else 0.0

        # Locally executed images: full power charged
        for task in results.get('executed', []):
            image_content = task.get('image_content', {})
            first_spec = task.get('agent_specs', [{}])[0] if task.get('agent_specs') else {}
            self.logger.record_execution_trace(
                sat_id=sat['id'],
                system='phoenix',
                image_id=task.get('image_id', ''),
                model_tier=first_spec.get('model_tier', 'heavy'),
                category=task.get('category', ''),
                sim_time=_sim_t,
                arrival_time=_sim_t - dt,
            )
            for spec in task.get('agent_specs', []):
                agent = agent_by_id.get(spec['task_id'])
                if agent is not None:
                    cycle_reward += agent.record_outcome(image_content, 0.0)
                    if spec.get('model_tier'):
                        agent.record_tier(spec['model_tier'])

        # ISL-offloaded images: reward counted, no local power charged
        for task in results.get('isl_offloaded', []):
            image_content = task.get('image_content', {})
            first_spec = task.get('agent_specs', [{}])[0] if task.get('agent_specs') else {}
            self.logger.record_execution_trace(
                sat_id=sat['id'],
                system='phoenix',
                image_id=task.get('image_id', ''),
                model_tier=first_spec.get('model_tier', 'heavy'),
                category=task.get('category', ''),
                sim_time=_sim_t,
                arrival_time=_sim_t - dt,
            )
            for spec in task.get('agent_specs', []):
                agent = agent_by_id.get(spec['task_id'])
                if agent is not None:
                    cycle_reward += agent.record_outcome(image_content, 0.0)
                    if spec.get('model_tier'):
                        agent.record_tier(spec['model_tier'])

        results['reward'] = cycle_reward

        # Local power only (ISL-offloaded tasks draw no local inference power)
        local_executed = results.get('executed', [])
        task_power = sum(
            task.get('total_power_w', TASK_POWER_W) * (
                max(
                    (s['model_spec'].get('duration_s', 1.0) for s in task.get('agent_specs', [])),
                    default=1.0
                ) / dt
            )
            for task in local_executed
        )

        # Merge isl_offloaded into executed for the logger (same as Nexus ISL accounting)
        isl_offloaded = results.get('isl_offloaded', [])
        results['executed'] = local_executed + isl_offloaded
        results['isl_offload_count'] = len(isl_offloaded)

        self.logger.log_execution(sat['id'], 'phoenix', results)
        return task_power

    def _log_metrics(self, current_time, system):
        """Log constellation-wide metrics."""

        # Collect battery SoCs
        socs = [sat['battery'].get_soc() for sat in self.satellites]
        temps = [sat['thermal'].get_temp() for sat in self.satellites]

        self.logger.log_state({
            'time': current_time,
            'system': system,
            'mean_soc': np.mean(socs),
            'std_soc': np.std(socs),
            'min_soc': np.min(socs),
            'mean_temp': np.mean(temps),
            'max_temp': np.max(temps)
        })

    def _print_reward_summary(self, system):
        """Print agent reward summary after a run."""
        print(f"\n  Agent Reward Summary ({system}):")
        for agent in self.task_agents:
            hit_rate = agent.images_hit / agent.images_won * 100 if agent.images_won > 0 else 0
            print(f"    {agent.name:>8}: won={agent.images_won:,}  "
                  f"hits={agent.images_hit:,} ({hit_rate:.1f}%)  "
                  f"reward=${agent.total_reward:,.0f}  "
                  f"cost=${agent.total_cost:,.0f}  "
                  f"profit=${agent.net_profit:,.0f}")

    def _save_results(self, system, run_dir):
        """Save simulation results to disk.

        Args:
            system: System name
            run_dir: Run directory path (e.g., results/raw/run_20260216_143022)
        """
        output_path = run_dir / f"{system}_results.h5"
        run_dir.mkdir(parents=True, exist_ok=True)

        self.logger.save(str(output_path), system=system)
        print(f"Results saved to {output_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Nexus Satellite Simulation')
    parser.add_argument('--dt', type=float, default=1.0,
                        help='Timestep in seconds (default: 1.0)')
    parser.add_argument('--duration', type=float, default=6.0,
                        help='Duration in hours (default: 6.0)')
    parser.add_argument('--systems', type=str, default='static,priority,nexus,nexus_entropy',
                        help='Comma-separated systems to run (options: static, priority, nexus, nexus_entropy, flat; default: static,priority,nexus,nexus_entropy)')
    parser.add_argument('--mode', type=str, default=None,
                        choices=['synthetic', 'fmow'],
                        help='Workload mode (default: from config)')
    parser.add_argument('--embeddings', type=str, default=EMB_FILE_PATH,
                        help='Override path to embeddings HDF5 file')
    parser.add_argument('--run-name', type=str, default=None,
                        help='Optional run name (default: timestamped run_YYYYMMDD_HHMMSS)')
    parser.add_argument('--run-id', type=str, default=None,
                        help='Pre-created run ID from parallel launcher (skips dir creation and metadata writing)')
    parser.add_argument('--hardware', type=str, default=None,
                        choices=['agx_orin', 'orin_nano', 'orin_nano_small'],
                        help='Hardware profile (default: hardware.yaml; agx_orin, orin_nano, or orin_nano_small)')
    parser.add_argument('--geo', action='store_true', default=False,
                        help='Enable geographic image-to-satellite matching (requires populated fmow_metadata.h5)')
    parser.add_argument('--workload', type=str, default=None,
                        help='Path to custom workload YAML file (overrides config/workload.yaml)')
    parser.add_argument('--market', type=str, default=None,
                        help='Path to custom market YAML file (overrides config/market.yaml)')
    parser.add_argument('--isl-failure', type=float, default=0.0,
                        help='ISL link failure probability per step (0.0-1.0, default: 0.0)')
    args = parser.parse_args()

    systems = [s.strip() for s in args.systems.split(',')]

    if args.run_id:
        # Parallel mode: launcher pre-created the directory and wrote metadata
        run_id = args.run_id
        run_dir = Path("results/raw") / run_id
    else:
        # Standalone mode: create versioned run directory
        import json
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        if args.run_name:
            run_id = f"{args.run_name}_{timestamp}"
        else:
            run_id = f"run_{timestamp}"

        run_dir = Path("results/raw") / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        metadata = {
            'run_id': run_id,
            'timestamp': timestamp,
            'systems': systems,
            'duration_hours': args.duration,
            'dt_seconds': args.dt,
            'mode': args.mode or 'from_config',
            'embeddings': str(args.embeddings) if args.embeddings else None,
            'run_name': args.run_name,
            'hardware': args.hardware or 'default',
        }
        with open(run_dir / 'run_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Starting simulation run: {run_id}")
    print(f"Results directory: {run_dir}")
    print(f"{'='*60}\n")

    sim = Simulator(mode=args.mode, embeddings_path=args.embeddings,
                    hardware=args.hardware, geo_enabled=args.geo,
                    workload_file=args.workload, market_file=args.market,
                    isl_failure_rate=args.isl_failure)

    for system in systems:
        print("Running system:")
        # Fresh logger, hardware, and agents for each system (prevents state carry-over)
        sim.logger = SimulationLogger()
        sim.satellites = sim._initialize_satellites()
        sim.task_agents = sim._create_task_agents(system=system)

        sim.run(duration_hours=args.duration, dt_seconds=args.dt, system=system)
        sim._save_results(system, run_dir)

    print(f"\n{'='*60}")
    print(f"Simulation complete! Results saved to:")
    print(f"  {run_dir}")
    print(f"\nTo analyze this run:")
    print(f"  python scripts/analyze.py --run {run_id}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
