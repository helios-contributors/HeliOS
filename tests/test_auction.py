"""
Unit tests for auction and market clearing mechanisms.
"""

import pytest
import numpy as np
from src.economics.auction import LocalMarket
from src.economics.bidding import TaskAgent


class TestLocalMarket:
    """Test suite for LocalMarket auction clearing."""

    def test_empty_market(self):
        """Test market clearing with no bids."""
        market = LocalMarket()
        results = market.clear_market(
            spot_price=1.0,
            compute_budget=1e12,
            battery_energy=100.0
        )

        assert len(results['winners']) == 0
        assert len(results['losers']) == 0
        assert results['revenue'] == 0

    def test_single_bid_accepted(self):
        """Test market with single bid that fits budget."""
        market = LocalMarket()

        bid = {
            'task_id': 0,
            'image_id': 'img_001',
            'wtp': 2.0,
            'entropy': 0.8
        }

        market.submit_bid(bid)

        results = market.clear_market(
            spot_price=1.0,
            compute_budget=1e12,
            battery_energy=100.0
        )

        assert len(results['winners']) == 1
        assert len(results['losers']) == 0
        assert results['revenue'] == 1.0  # Pays spot price
        assert results['winners'][0]['task_id'] == 0

    def test_single_bid_rejected(self):
        """Test bid rejection due to insufficient resources."""
        market = LocalMarket()

        bid = {
            'task_id': 0,
            'image_id': 'img_001',
            'wtp': 2.0,
            'entropy': 0.8
        }

        market.submit_bid(bid)

        # Insufficient battery energy
        results = market.clear_market(
            spot_price=1.0,
            compute_budget=1e12,
            battery_energy=0.01  # Less than TASK_ENERGY (0.05 Wh)
        )

        assert len(results['winners']) == 0
        assert len(results['losers']) == 1
        assert results['revenue'] == 0

    def test_value_per_cost_ranking(self):
        """Test that bids are ranked by value-per-cost ratio."""
        market = LocalMarket()

        # Submit bids with different WTP values (each on a separate image)
        bids = [
            {'task_id': 0, 'image_id': 'img_001', 'wtp': 1.0, 'entropy': 0.5},
            {'task_id': 1, 'image_id': 'img_002', 'wtp': 3.0, 'entropy': 0.9},
            {'task_id': 2, 'image_id': 'img_003', 'wtp': 2.0, 'entropy': 0.7}
        ]

        for bid in bids:
            market.submit_bid(bid)

        # Backbone = 1.8 GFLOPs = 1.8e9 FLOPs per image; budget for exactly 2 images
        results = market.clear_market(
            spot_price=1.0,
            compute_budget=2 * 1.8e9,
            battery_energy=100.0
        )

        assert len(results['winners']) == 2
        assert len(results['losers']) == 1

        # Winners should be highest WTP (task 1 and 2)
        winner_ids = {w['task_id'] for w in results['winners']}
        assert 1 in winner_ids  # Highest WTP (3.0)
        assert 2 in winner_ids  # Second highest (2.0)
        assert results['losers'][0]['task_id'] == 0  # Lowest WTP (1.0)

    def test_compute_budget_constraint(self):
        """Test that compute budget limits task execution."""
        market = LocalMarket()

        # Submit 5 bids (each on a separate image)
        for i in range(5):
            market.submit_bid({
                'task_id': i,
                'image_id': f'img_{i:03d}',
                'wtp': 2.0,
                'entropy': 0.8
            })

        # Backbone = 1.8 GFLOPs = 1.8e9 FLOPs per image; budget for exactly 3 images
        results = market.clear_market(
            spot_price=1.0,
            compute_budget=3 * 1.8e9,
            battery_energy=100.0
        )

        assert len(results['winners']) == 3
        assert len(results['losers']) == 2
        assert results['revenue'] == 3.0  # 3 images * $1 spot price

    def test_battery_energy_constraint(self):
        """Test that battery energy limits task execution."""
        market = LocalMarket()

        # Submit 5 bids
        for i in range(5):
            market.submit_bid({
                'task_id': i,
                'image_id': f'img_{i:03d}',
                'wtp': 2.0,
                'entropy': 0.8
            })

        # Battery energy for exactly 2 tasks (TASK_ENERGY = 0.05 Wh)
        results = market.clear_market(
            spot_price=1.0,
            compute_budget=1e12,
            battery_energy=0.10  # 2 * 0.05
        )

        assert len(results['winners']) == 2
        assert len(results['losers']) == 3

    def test_multiple_clearing_cycles(self):
        """Test that pending bids are cleared after each cycle."""
        market = LocalMarket()

        # First cycle
        market.submit_bid({
            'task_id': 0,
            'image_id': 'img_001',
            'wtp': 2.0,
            'entropy': 0.8
        })

        results1 = market.clear_market(
            spot_price=1.0,
            compute_budget=1e12,
            battery_energy=100.0
        )

        assert len(results1['winners']) == 1

        # Second cycle - should start fresh
        results2 = market.clear_market(
            spot_price=1.0,
            compute_budget=1e12,
            battery_energy=100.0
        )

        assert len(results2['winners']) == 0  # No new bids

    def test_winner_loser_partitioning(self):
        """Test that all bids are either winners or losers (no duplicates)."""
        market = LocalMarket()

        # Submit 10 bids with varying WTP
        for i in range(10):
            market.submit_bid({
                'task_id': i,
                'image_id': f'img_{i:03d}',
                'wtp': np.random.uniform(0.5, 3.0),
                'entropy': np.random.uniform(0.3, 0.9)
            })

        results = market.clear_market(
            spot_price=1.0,
            compute_budget=5e11,  # Enough for 5 tasks
            battery_energy=100.0
        )

        # Check partitioning
        total_bids = len(results['winners']) + len(results['losers'])
        assert total_bids == 10

        # Check no duplicates
        winner_ids = {(w['task_id'], w['image_id']) for w in results['winners']}
        loser_ids = {(l['task_id'], l['image_id']) for l in results['losers']}
        assert len(winner_ids & loser_ids) == 0  # No overlap


class TestTaskAgent:
    """Test suite for TaskAgent bidding behavior."""

    def test_agent_initialization(self):
        """Test agent creation with valid parameters."""
        agent = TaskAgent(
            task_id=0,
            name='fire',
            base_value=10.0,
            target_event='fire',
            reward_value=200.0
        )

        assert agent.task_id == 0
        assert agent.name == 'fire'
        assert agent.V_base == 10.0
        assert agent.target_event == 'fire'
        assert agent.reward_value == 200.0
        assert agent.total_reward == 0.0
        assert agent.total_cost == 0.0

    def test_bid_when_wtp_above_spot(self):
        """Test that agent bids when WTP > spot_price."""
        agent = TaskAgent(
            task_id=0, name='fire', base_value=10.0,
            target_event='fire', reward_value=200.0
        )

        bid = agent.place_bid(
            image_id='img_001',
            entropy=0.0,
            spot_price=5.0
        )

        assert bid is not None
        assert bid['wtp'] == 10.0
        assert bid['task_id'] == 0

    def test_no_bid_when_wtp_below_spot(self):
        """Test that agent does NOT bid when WTP < spot_price."""
        agent = TaskAgent(
            task_id=0, name='monitor', base_value=2.0,
            target_event='other_anomaly', reward_value=20.0
        )

        bid = agent.place_bid(
            image_id='img_001',
            entropy=0.0,
            spot_price=5.0  # Above WTP of $2
        )

        assert bid is None

    def test_constant_wtp(self):
        """Test that WTP is constant (no entropy effect)."""
        agent = TaskAgent(
            task_id=0, name='fire', base_value=10.0,
            target_event='fire', reward_value=200.0
        )

        # WTP should be constant regardless of entropy
        bid_low = agent.place_bid(image_id='img_001', entropy=0.1, spot_price=1.0)
        bid_high = agent.place_bid(image_id='img_002', entropy=0.9, spot_price=1.0)

        assert bid_low['wtp'] == bid_high['wtp'] == 10.0


class TestIntegratedAuction:
    """Integration tests for auction with multiple agents."""

    def test_multi_agent_auction(self):
        """Test auction with shared backbone inference.

        All agents bidding on the same image share one backbone pass,
        so they all win together as long as the backbone fits the budget.
        Budget limits apply per-image (not per-bid).
        """
        market = LocalMarket()

        agents = [
            TaskAgent(0, name='fire', base_value=10.0, target_event='fire', reward_value=200.0),
            TaskAgent(1, name='flood', base_value=8.0, target_event='flood', reward_value=100.0),
            TaskAgent(2, name='ship', base_value=6.0, target_event='ship', reward_value=50.0)
        ]

        # All agents bid on img_001; second image img_002 only has fire
        for agent in agents:
            bid = agent.place_bid('img_001', 0.0, spot_price=1.0)
            if bid is not None:
                market.submit_bid(bid)

        fire_bid = agents[0].place_bid('img_002', 0.0, spot_price=1.0)
        market.submit_bid(fire_bid)

        # Backbone = 1.8e9 FLOPs per image; budget for one image only.
        # img_001 has higher combined_wtp ($24) vs img_002 ($10),
        # so img_001 wins and all 3 agents get results.
        results = market.clear_market(
            spot_price=1.0,
            compute_budget=1.8e9,
            battery_energy=100.0
        )

        # img_001 wins: all 3 agents are winners; img_002 loses (budget full)
        assert len(results['winners']) == 3
        assert len(results['losers']) == 1

        winner_image_ids = {w['image_id'] for w in results['winners']}
        assert winner_image_ids == {'img_001'}

        winner_names = {agents[w['task_id']].name for w in results['winners']}
        assert 'fire' in winner_names
        assert 'flood' in winner_names
        assert 'ship' in winner_names

    def test_spot_price_filters_agents(self):
        """Test that higher spot price causes lower-value agents to drop out."""
        agents = [
            TaskAgent(0, name='fire', base_value=10.0, target_event='fire', reward_value=200.0),
            TaskAgent(1, name='flood', base_value=8.0, target_event='flood', reward_value=100.0),
            TaskAgent(2, name='ship', base_value=6.0, target_event='ship', reward_value=50.0),
            TaskAgent(3, name='monitor', base_value=2.0, target_event='other_anomaly', reward_value=20.0)
        ]

        # Low spot price - all agents bid
        low_bids = [a.place_bid('img_001', 0.0, spot_price=1.0) for a in agents]
        assert all(b is not None for b in low_bids)

        # High spot price ($7) - only fire and flood bid
        high_bids = [a.place_bid('img_002', 0.0, spot_price=7.0) for a in agents]
        assert high_bids[0] is not None   # fire (WTP=10)
        assert high_bids[1] is not None   # flood (WTP=8)
        assert high_bids[2] is None       # ship (WTP=6)
        assert high_bids[3] is None       # monitor (WTP=2)
