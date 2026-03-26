"""
Nexus: Full economic runtime implementation.
"""

import numpy as np
from src.economics.pricing import PricingEngine
from src.economics.auction import LocalMarket
from src.economics.arbitrage import ArbitrageRouter
from src.systems.task_queue import ExecutingTaskQueue

# Base deferred TTL (adaptive TTL = BASE_TTL + 3 * avg_task_duration)
# 300s = 5-minute satellite pass window — consistent with TASK_TTL_SECONDS in baselines
BASE_DEFERRED_TTL_S = 300

# Max deferred images that submit bids per cycle. The full deferred list is still scanned
# for TTL expiry (O(N) arithmetic), but place_bid() is called for only the first
# DEFERRED_BATCH_SIZE non-expired items (oldest-first = highest TTL urgency).
# Rationale: compute budget = ~1 image/step; having 150 items compete for 1 slot adds
# 150×4 = 600 extra place_bid() calls/step/sat for no throughput gain. A small batch
# gives each image ~10 retry attempts over its 300s TTL with near-identical win probability.
DEFERRED_BATCH_SIZE = 5

class NexusRuntime:
    """Nexus economic runtime for autonomous satellite scheduling."""

    def __init__(self, sat_id, pricing_config, arbitrage_config, deferred_boost_factor=2.0):
        """
        Args:
            sat_id: Satellite identifier
            pricing_config: Pricing engine parameters
            arbitrage_config: Arbitrage router parameters
            deferred_boost_factor: Age-based priority boost (default 2.0 = 2x at TTL)
        """
        self.sat_id = sat_id

        # Economic components
        self.pricing_engine = PricingEngine(**pricing_config)
        self.market = LocalMarket()
        self.arbitrage_router = ArbitrageRouter(**arbitrage_config)

        # Variable-duration task execution (multi-model framework)
        self.executing_tasks = ExecutingTaskQueue()
        self.avg_task_duration = 1.3  # Initialize to standard model duration

        # State tracking
        self.current_spot_price = 1.0
        self.neighbor_prices = {}
        self.current_time = 0.0  # Track simulation time for task completion

        # Deferred image queue: images waiting for lower prices
        self.deferred_images = []
        self.deferred_count = 0
        self.requeued_count = 0
        self.expired_count = 0
        self.deferred_boost_factor = deferred_boost_factor

        # Per-cycle age tracking for metrics
        self.retry_ages = []  # Ages of successfully requeued images
        self.expiry_ages = []  # Ages of expired images

    def process_image(self, image_event, task_agents, battery_soc,
                     temp_c, queue_depth, current_time_s=None):
        """
        Process incoming image using economic mechanism.

        Args:
            image_event:    Image event dict with entropy, content, and optional category
            task_agents:    List of task agents
            battery_soc:    Current battery state
            temp_c:         Processor temperature
            queue_depth:    Current queue depth
            current_time_s: Current simulation time (seconds) for latency tracking

        Returns:
            dict: {'bids': list, 'any_bids': bool}
        """
        # Calculate current spot price
        self.current_spot_price = self.pricing_engine.calculate_spot_price(
            battery_soc=battery_soc,
            temp_c=temp_c,
            queue_depth=queue_depth
        )

        # Extract category for category-aware bidding (fMoW mode)
        category = image_event.get('category', None)

        # Each agent decides whether to bid
        bids = []
        for agent in task_agents:
            bid = agent.place_bid(
                image_id=image_event['image_id'],
                entropy=image_event['entropy'],
                spot_price=self.current_spot_price,
                image_category=category  # NEW: Category-aware WTP
            )

            if bid is not None:
                # Attach image content so record_outcome can be called post-clearing
                bid['image_content'] = image_event.get('content', {})
                # Arrival time for latency tracking (fresh event = current timestep)
                if current_time_s is not None:
                    bid['arrival_time_s'] = current_time_s
                self.market.submit_bid(bid)
                bids.append(bid)

        return {'bids': bids, 'any_bids': len(bids) > 0}

    def add_to_deferred(self, image_event, current_time_s):
        """Add image to deferred queue with TTL."""
        self.deferred_images.append({
            'event': image_event,
            'arrival_time_s': current_time_s,
        })
        self.deferred_count += 1

    def retry_deferred(self, task_agents, battery_soc, temp_c, queue_depth,
                       current_time_s):
        """
        Retry deferred images at current prices with age-based priority boost.

        Older images get effective price discount: effective_spot = spot / (1 + age_fraction * boost_factor)
        TTL is adaptive based on average task duration: TTL = BASE_TTL + 3 * avg_duration

        Returns:
            int: Number of images that expired this cycle.
        """
        still_deferred = []
        expired_this_cycle = 0
        self.retry_ages = []  # Reset per cycle
        self.expiry_ages = []

        # Adaptive TTL based on recent task durations
        effective_ttl = BASE_DEFERRED_TTL_S + 3.0 * self.avg_task_duration

        # Compute current spot price once — use image count (not bid count) to avoid
        # 4× inflation from multi-agent bids on the same image.
        _pending = self.market.pending_bids
        _queue_depth = len(set(b['image_id'] for b in _pending)) if _pending else 0
        self.current_spot_price = self.pricing_engine.calculate_spot_price(
            battery_soc=battery_soc,
            temp_c=temp_c,
            queue_depth=_queue_depth
        )

        bid_submissions = 0  # Count of images that submitted bids this cycle

        for item in self.deferred_images:
            age_s = current_time_s - item['arrival_time_s']

            if age_s >= effective_ttl:
                expired_this_cycle += 1
                self.expired_count += 1
                self.expiry_ages.append(age_s)
                continue

            # Always keep non-expired items in queue regardless of whether they bid.
            # remove_from_deferred() is called by the sim cycle after clearing.
            still_deferred.append(item)

            # Cap bid submissions per cycle: only the first DEFERRED_BATCH_SIZE non-expired
            # images (oldest-first = highest TTL urgency) submit bids. The rest wait for
            # the next cycle. This bounds auction size to O(BATCH + fresh_events) regardless
            # of deferred queue depth, keeping per-step cost constant.
            if bid_submissions >= DEFERRED_BATCH_SIZE:
                continue

            # Age-based boost: older images see lower effective price
            age_fraction = age_s / effective_ttl
            boost = 1 + age_fraction * self.deferred_boost_factor
            effective_spot = self.current_spot_price / boost

            # Extract category for category-aware bidding
            category = item['event'].get('category', None)

            # Manual bid loop using effective (boosted) spot price
            bids = []
            for agent in task_agents:
                bid = agent.place_bid(
                    image_id=item['event']['image_id'],
                    entropy=item['event']['entropy'],
                    spot_price=effective_spot,
                    image_category=category
                )
                if bid is not None:
                    bid['image_content'] = item['event'].get('content', {})
                    bid['arrival_time_s'] = item['arrival_time_s']
                    self.market.submit_bid(bid)
                    bids.append(bid)

            if len(bids) > 0:
                self.requeued_count += 1
                self.retry_ages.append(age_s)
            bid_submissions += 1

        self.deferred_images = still_deferred
        return expired_this_cycle

    def remove_from_deferred(self, winning_image_ids):
        """Remove images that won the auction from the deferred queue.

        Called by the simulation cycle after each market clearing so that
        images that were deferred and then won the auction are not retried.

        Args:
            winning_image_ids: Set (or iterable) of image_ids that won.
        """
        winning_set = set(winning_image_ids)
        self.deferred_images = [
            item for item in self.deferred_images
            if item['event']['image_id'] not in winning_set
        ]

    def get_deferred_stats(self):
        """Return deferred queue statistics."""
        return {
            'deferred_queue_size': len(self.deferred_images),
            'total_deferred': self.deferred_count,
            'total_requeued': self.requeued_count,
            'total_expired': self.expired_count,
        }

    def get_deferred_age_stats(self, current_time_s):
        """
        Return current deferred queue age distribution.

        Args:
            current_time_s: Current simulation time

        Returns:
            dict: {'mean': float, 'max': float, 'p95': float}
        """
        if not self.deferred_images:
            return {'mean': 0, 'max': 0, 'p95': 0}

        ages = [current_time_s - item['arrival_time_s'] for item in self.deferred_images]
        return {
            'mean': float(np.mean(ages)),
            'max': float(np.max(ages)),
            'p95': float(np.percentile(ages, 95)),
        }

    def execute_cycle(self, compute_budget, battery_energy, current_time=None):
        """
        Execute one market cycle with variable-duration task management.

        Args:
            compute_budget: Available compute budget (FLOPS)
            battery_energy: Available battery energy (Wh)
            current_time: Current simulation time (seconds)

        Returns:
            dict: Execution results with task_power for battery/thermal update
        """
        # Update simulation time if provided
        if current_time is not None:
            self.current_time = current_time

        # Remove completed tasks from previous cycles
        completed = self.executing_tasks.remove_completed(self.current_time)

        # Update adaptive TTL based on completed task durations (EMA)
        if completed:
            avg_duration = np.mean([t['end_time'] - t['start_time'] for t in completed])
            self.avg_task_duration = 0.9 * self.avg_task_duration + 0.1 * avg_duration

        # Clear market
        results = self.market.clear_market(
            spot_price=self.current_spot_price,
            compute_budget=compute_budget,
            battery_energy=battery_energy
        )

        # Add winners to executing queue
        for winner in results['winners']:
            model_spec = winner.get('model_spec')
            if model_spec:
                self.executing_tasks.add_task(
                    task_id=winner['task_id'],
                    image_id=winner['image_id'],
                    current_time=self.current_time,
                    duration_s=model_spec['duration_s'],
                    power_w=model_spec['power_w'],
                    model_tier=winner.get('model_tier')
                )

        # Return active power for battery/thermal update
        task_power = self.executing_tasks.get_active_power(self.current_time)
        results['task_power'] = task_power
        results['executing_queue_length'] = self.executing_tasks.get_queue_length()

        return results

    def update_neighbor_prices(self, neighbor_id, price):
        """Update ISL neighbor price information."""
        self.neighbor_prices[neighbor_id] = price

    def check_arbitrage(self, task, task_wtp):
        """
        Check if task should be offloaded to neighbor.

        Returns:
            int or None: Neighbor ID for offload, or None for local
        """
        return self.arbitrage_router.should_offload(
            local_price=self.current_spot_price,
            neighbor_prices=self.neighbor_prices,
            task_wtp=task_wtp
        )

    def get_spot_price(self):
        """Get current spot price for broadcasting to neighbors."""
        return self.current_spot_price
