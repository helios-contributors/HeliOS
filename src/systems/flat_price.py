"""
Flat-price baseline: Market mechanism with constant spot price.

Same bidding/clearing/arbitrage as Nexus but no resource-aware pricing.
Shows impact of removing battery/thermal/queue scaling from spot price.
"""

import numpy as np
from src.economics.auction import LocalMarket
from src.economics.arbitrage import ArbitrageRouter

# Deferred images expire after this many simulation seconds
DEFERRED_TTL_S = 30


class FlatPriceSystem:
    """Flat-price economic runtime with constant spot price."""

    def __init__(self, sat_id, flat_price=2.0, arbitrage_config=None, deferred_boost_factor=2.0):
        """
        Args:
            sat_id: Satellite identifier
            flat_price: Constant spot price (no resource scaling)
            arbitrage_config: Arbitrage router parameters
            deferred_boost_factor: Age-based priority boost (default 2.0)
        """
        self.sat_id = sat_id
        self.flat_price = flat_price

        # Economic components (no PricingEngine)
        self.market = LocalMarket()
        self.arbitrage_router = ArbitrageRouter(**arbitrage_config) if arbitrage_config else None

        # State tracking
        self.current_spot_price = flat_price  # Always constant
        self.neighbor_prices = {}

        # Deferred image queue: images waiting for lower prices
        self.deferred_images = []
        self.deferred_count = 0
        self.requeued_count = 0
        self.expired_count = 0
        self.deferred_boost_factor = deferred_boost_factor

        # Per-cycle age tracking for metrics
        self.retry_ages = []
        self.expiry_ages = []

    def process_image(self, image_event, task_agents, battery_soc, temp_c, queue_depth):
        """
        Process incoming image using flat-price mechanism.

        Args:
            image_event: Image event dict with entropy and content
            task_agents: List of task agents
            battery_soc: Current battery state (unused - no price scaling)
            temp_c: Processor temperature (unused - no price scaling)
            queue_depth: Current queue depth (unused - no price scaling)

        Returns:
            dict: {'bids': list, 'any_bids': bool}
        """
        # Spot price is always constant (no resource scaling)
        self.current_spot_price = self.flat_price

        # Each agent decides whether to bid
        bids = []
        for agent in task_agents:
            bid = agent.place_bid(
                image_id=image_event['image_id'],
                entropy=image_event['entropy'],
                spot_price=self.current_spot_price
            )

            if bid is not None:
                bid['image_content'] = image_event.get('content', {})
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

    def retry_deferred(self, task_agents, battery_soc, temp_c, queue_depth, current_time_s):
        """
        Retry deferred images with age-based priority boost.

        Args:
            task_agents: List of task agents
            battery_soc: Battery state (unused)
            temp_c: Temperature (unused)
            queue_depth: Queue depth (unused)
            current_time_s: Current simulation time

        Returns:
            int: Number of images that expired this cycle
        """
        still_deferred = []
        expired_this_cycle = 0
        self.retry_ages = []
        self.expiry_ages = []

        # Spot price remains constant
        self.current_spot_price = self.flat_price

        for item in self.deferred_images:
            age_s = current_time_s - item['arrival_time_s']

            if age_s >= DEFERRED_TTL_S:
                expired_this_cycle += 1
                self.expired_count += 1
                self.expiry_ages.append(age_s)
                continue

            # Age-based boost (same logic as Nexus)
            age_fraction = age_s / DEFERRED_TTL_S
            boost = 1 + age_fraction * self.deferred_boost_factor
            effective_spot = self.current_spot_price / boost

            # Manual bid loop using effective (boosted) spot price
            bids = []
            for agent in task_agents:
                bid = agent.place_bid(
                    image_id=item['event']['image_id'],
                    entropy=item['event']['entropy'],
                    spot_price=effective_spot
                )
                if bid is not None:
                    bid['image_content'] = item['event'].get('content', {})
                    self.market.submit_bid(bid)
                    bids.append(bid)

            if len(bids) > 0:
                self.requeued_count += 1
                self.retry_ages.append(age_s)
            else:
                still_deferred.append(item)

        self.deferred_images = still_deferred
        return expired_this_cycle

    def get_deferred_stats(self):
        """Return deferred queue statistics."""
        return {
            'deferred_queue_size': len(self.deferred_images),
            'total_deferred': self.deferred_count,
            'total_requeued': self.requeued_count,
            'total_expired': self.expired_count,
        }

    def get_deferred_age_stats(self, current_time_s):
        """Return current deferred queue age distribution."""
        if not self.deferred_images:
            return {'mean': 0, 'max': 0, 'p95': 0}

        ages = [current_time_s - item['arrival_time_s'] for item in self.deferred_images]
        return {
            'mean': float(np.mean(ages)),
            'max': float(np.max(ages)),
            'p95': float(np.percentile(ages, 95)),
        }

    def execute_cycle(self, compute_budget, battery_energy):
        """Execute one market cycle (same as Nexus)."""
        results = self.market.clear_market(
            spot_price=self.current_spot_price,
            compute_budget=compute_budget,
            battery_energy=battery_energy
        )
        return results

    def update_neighbor_prices(self, neighbor_id, price):
        """Update ISL neighbor price information."""
        self.neighbor_prices[neighbor_id] = price

    def check_arbitrage(self, task, task_wtp):
        """Check if task should be offloaded to neighbor."""
        if self.arbitrage_router is None:
            return None
        return self.arbitrage_router.should_offload(
            local_price=self.current_spot_price,
            neighbor_prices=self.neighbor_prices,
            task_wtp=task_wtp
        )

    def get_spot_price(self):
        """Get current spot price (always constant)."""
        return self.current_spot_price
