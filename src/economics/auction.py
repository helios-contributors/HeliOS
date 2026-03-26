"""
Local market clearing mechanism.
"""

import numpy as np
from collections import defaultdict
from src.utils.debug import get_tracer

# Power consumed per winning task per timestep (Watts)
# High enough to create battery/thermal pressure under load
TASK_POWER_W = 50.0

# Backbone compute cost per image (GFLOPs). The shared backbone always runs the
# heavy-tier feature extractor regardless of which detection head agents select.
# This is the physically correct budget constraint: 1.8G backbone × 1.5 arrivals/s
# = 2.7G demand vs 2.0G budget → 33% oversubscription → meaningful compute scarcity.
# Proportional pricing (effective_price = spot × c_m / c_max) is preserved for
# settlement; only the BUDGET CONSTRAINT uses this fixed constant.
BACKBONE_COMPUTE_GFLOPS = 1.8

class LocalMarket:
    """Manages local auction for single satellite."""

    def __init__(self):
        self.pending_bids = []
        self.debug = get_tracer()

    def submit_bid(self, bid):
        """Add a bid to the auction."""
        self.pending_bids.append(bid)
        self.debug.log_auction_bid(bid)

    def clear_market(self, spot_price, compute_budget, battery_energy):
        """
        Clear market by selecting winning images (shared backbone inference).

        Groups bids by image_id: all profitable agents share one backbone pass.
        Backbone compute cost = max(model_computes); energy = sum(energy_wh).
        Ranks images by combined_wtp / backbone_compute and greedily selects.

        Args:
            spot_price: Current spot price
            compute_budget: Available compute operations (FLOPS)
            battery_energy: Available battery energy (Wh)

        Returns:
            dict: {
                'winners': list of winning bids (all profitable agents for selected images),
                'losers': list of losing bids (all bids for unselected images),
                'revenue': total revenue collected
            }
        """
        if not self.pending_bids:
            return {'winners': [], 'losers': [], 'revenue': 0}

        # --- Group bids by image_id (shared backbone) ---
        image_groups = {}
        for bid in self.pending_bids:
            img_id = bid['image_id']
            if img_id not in image_groups:
                image_groups[img_id] = []
            image_groups[img_id].append(bid)

        # --- Compute per-image cost and combined value ---
        ranked_groups = []
        for img_id, bids in image_groups.items():
            combined_wtp = sum(b['wtp'] for b in bids)

            # Backbone compute = fixed heavy-tier cost (shared inference).
            # All images require the same backbone pass regardless of which
            # detection head tier agents selected. This preserves compute
            # scarcity: 1.8G × 1.5 arrivals/s > 2.0G budget → ~33% drop rate.
            backbone_compute = BACKBONE_COMPUTE_GFLOPS * 1e9
            # Each detection head runs independently: energy sums
            total_energy = sum(
                (b['model_spec']['energy_wh']
                 if b.get('model_spec') else 0.05)
                for b in bids
            )

            value_per_flop = combined_wtp / backbone_compute
            ranked_groups.append(
                (value_per_flop, combined_wtp, backbone_compute,
                 total_energy, img_id, bids)
            )

        # Sort image groups by value-per-FLOP (descending)
        ranked_groups.sort(key=lambda x: x[0], reverse=True)

        winners = []
        losers = []
        revenue = 0
        used_compute = 0
        used_energy = 0

        for (value_per_flop, combined_wtp, backbone_compute,
             total_energy, img_id, bids) in ranked_groups:

            if (used_compute + backbone_compute <= compute_budget and
                    used_energy + total_energy <= battery_energy):
                # Whole image wins: every profitable agent gets results.
                # Revenue = sum of each agent's effective_price (proportional
                # to their model's compute, not a flat spot_price per agent).
                winners.extend(bids)
                revenue += sum(
                    b.get('effective_price', spot_price) for b in bids
                )
                used_compute += backbone_compute
                used_energy += total_energy
            else:
                # Whole image loses
                losers.extend(bids)

        # Clear pending bids
        self.pending_bids = []

        # Debug logging
        self.debug.log_auction_clearing(
            len(winners), len(losers), revenue, spot_price
        )

        if self.debug.is_enabled('auction', 'log_winners'):
            for winner in winners:
                self.debug.log('auction',
                               f"  WINNER: Task {winner['task_id']}, "
                               f"WTP: ${winner['wtp']:.2f}",
                               'log_winners')

        if self.debug.is_enabled('auction', 'log_losers'):
            for loser in losers:
                self.debug.log('auction',
                               f"  LOSER: Task {loser['task_id']}, "
                               f"WTP: ${loser['wtp']:.2f}",
                               'log_losers')

        return {
            'winners': winners,
            'losers': losers,
            'revenue': revenue
        }