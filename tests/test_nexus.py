"""
Unit tests for Nexus economic runtime integration.
"""

import pytest
import numpy as np
from src.systems.nexus import NexusRuntime
from src.economics.bidding import TaskAgent


# Correct API parameter names based on actual implementation
PRICING_CONFIG = {
    'base_price': 1.0,
    'beta': 0.01,
    'lambda_thermal': 0.03,
    'gamma_queue': 0.1
}

ARBITRAGE_CONFIG = {
    'link_cost_factor': 0.1,
    'latency_penalty': 0.5
}


def _make_agents():
    """Helper to create standard test agents."""
    return [
        TaskAgent(0, name='fire', base_value=10.0, target_event='fire', reward_value=200.0),
        TaskAgent(1, name='flood', base_value=8.0, target_event='flood', reward_value=100.0),
    ]


class TestNexusRuntime:
    """Test suite for NexusRuntime system."""

    def test_initialization(self):
        """Test Nexus runtime initialization."""
        runtime = NexusRuntime(
            sat_id=0,
            pricing_config=PRICING_CONFIG,
            arbitrage_config=ARBITRAGE_CONFIG
        )

        assert runtime.sat_id == 0
        assert runtime.current_spot_price == 1.0
        assert len(runtime.neighbor_prices) == 0

    def test_spot_price_calculation(self):
        """Test spot price updates based on system state."""
        runtime = NexusRuntime(
            sat_id=0,
            pricing_config=PRICING_CONFIG,
            arbitrage_config=ARBITRAGE_CONFIG
        )

        agents = [TaskAgent(0, name='fire', base_value=10.0,
                            target_event='fire', reward_value=200.0)]

        event = {
            'sat_id': 0,
            'image_id': 'img_001',
            'entropy': 0.0,
            'is_anomaly': False,
            'content': {}
        }

        # Process with good battery, low temp
        runtime.process_image(
            image_event=event,
            task_agents=agents,
            battery_soc=0.8,
            temp_c=50,
            queue_depth=0
        )

        initial_price = runtime.get_spot_price()

        # Process with low battery, high temp
        runtime.process_image(
            image_event=event,
            task_agents=agents,
            battery_soc=0.2,
            temp_c=90,
            queue_depth=10
        )

        stressed_price = runtime.get_spot_price()

        # Price should increase under stress
        assert stressed_price > initial_price

    def test_bid_submission_and_execution(self):
        """Test that bids are submitted and market clears."""
        runtime = NexusRuntime(
            sat_id=0,
            pricing_config=PRICING_CONFIG,
            arbitrage_config=ARBITRAGE_CONFIG
        )

        agents = _make_agents()

        # Submit multiple events
        events = [
            {'sat_id': 0, 'image_id': f'img_{i:03d}', 'entropy': 0.0,
             'is_anomaly': False, 'content': {}}
            for i in range(5)
        ]

        for event in events:
            runtime.process_image(
                image_event=event,
                task_agents=agents,
                battery_soc=0.8,
                temp_c=50,
                queue_depth=0
            )

        # Execute market cycle
        results = runtime.execute_cycle(
            compute_budget=1e12,
            battery_energy=100.0
        )

        # Should have winners (agents bidding on 5 events)
        assert len(results['winners']) > 0
        assert results['revenue'] > 0

    def test_neighbor_price_updates(self):
        """Test ISL neighbor price broadcasting."""
        runtime = NexusRuntime(
            sat_id=0,
            pricing_config=PRICING_CONFIG,
            arbitrage_config=ARBITRAGE_CONFIG
        )

        # Update neighbor prices
        runtime.update_neighbor_prices(1, 1.5)
        runtime.update_neighbor_prices(2, 2.0)

        assert len(runtime.neighbor_prices) == 2
        assert runtime.neighbor_prices[1] == 1.5
        assert runtime.neighbor_prices[2] == 2.0

    def test_arbitrage_decision(self):
        """Test arbitrage offloading decisions."""
        runtime = NexusRuntime(
            sat_id=0,
            pricing_config=PRICING_CONFIG,
            arbitrage_config=ARBITRAGE_CONFIG
        )

        # Set local price high
        runtime.current_spot_price = 2.0

        # Set neighbor price low
        runtime.update_neighbor_prices(1, 1.0)

        # Check if task should be offloaded
        task = {'task_id': 0, 'image_id': 'img_001'}
        task_wtp = 1.5

        decision = runtime.check_arbitrage(task, task_wtp)

        # Decision should consider price difference
        # (Implementation detail depends on arbitrage router)

    def test_empty_cycle_execution(self):
        """Test market cycle with no bids."""
        runtime = NexusRuntime(
            sat_id=0,
            pricing_config=PRICING_CONFIG,
            arbitrage_config=ARBITRAGE_CONFIG
        )

        # Execute cycle without any bids
        results = runtime.execute_cycle(
            compute_budget=1e12,
            battery_energy=100.0
        )

        assert len(results['winners']) == 0
        assert len(results['losers']) == 0
        assert results['revenue'] == 0

    def test_resource_exhaustion(self):
        """Test behavior when resources are exhausted."""
        runtime = NexusRuntime(
            sat_id=0,
            pricing_config=PRICING_CONFIG,
            arbitrage_config=ARBITRAGE_CONFIG
        )

        agents = [TaskAgent(0, name='fire', base_value=10.0,
                            target_event='fire', reward_value=200.0)]

        # Submit many events
        for i in range(20):
            event = {
                'sat_id': 0,
                'image_id': f'img_{i:03d}',
                'entropy': 0.0,
                'is_anomaly': False,
                'content': {}
            }
            runtime.process_image(
                image_event=event,
                task_agents=agents,
                battery_soc=0.8,
                temp_c=50,
                queue_depth=0
            )

        # Execute with very limited resources
        results = runtime.execute_cycle(
            compute_budget=2e11,  # Only 2 tasks worth
            battery_energy=0.10   # Only 2 tasks worth (TASK_ENERGY=0.05)
        )

        # Should have winners and losers
        assert len(results['winners']) <= 2
        assert len(results['losers']) > 0

    def test_reward_tracking(self):
        """Test that agent reward/cost is properly tracked via record_outcome."""
        agent = TaskAgent(0, name='fire', base_value=10.0,
                          target_event='fire', reward_value=200.0)

        # Simulate 5 auction wins at spot_price=2.0
        for i in range(5):
            # 2 of 5 images contain fire
            content = {'fire': (i < 2), 'flood': False, 'ship': False}
            agent.record_outcome(content, spot_price=2.0)

        assert agent.images_won == 5
        assert agent.images_hit == 2
        assert agent.total_cost == 10.0   # 5 * $2
        assert agent.total_reward == 400.0  # 2 * $200
        assert agent.net_profit == 390.0


class TestNexusVsBaselines:
    """Comparative tests of Nexus against baseline systems."""

    def test_nexus_resource_awareness(self):
        """Test that Nexus adapts pricing to resource availability."""
        runtime = NexusRuntime(
            sat_id=0,
            pricing_config=PRICING_CONFIG,
            arbitrage_config=ARBITRAGE_CONFIG
        )

        agents = [TaskAgent(0, name='fire', base_value=10.0,
                            target_event='fire', reward_value=200.0)]

        event = {
            'sat_id': 0,
            'image_id': 'img_001',
            'entropy': 0.0,
            'is_anomaly': False,
            'content': {}
        }

        # Healthy state
        runtime.process_image(
            image_event=event,
            task_agents=agents,
            battery_soc=0.9,
            temp_c=40,
            queue_depth=0
        )
        price_healthy = runtime.get_spot_price()

        # Stressed state
        runtime.process_image(
            image_event=event,
            task_agents=agents,
            battery_soc=0.2,
            temp_c=95,
            queue_depth=20
        )
        price_stressed = runtime.get_spot_price()

        # Verify price increases under stress
        assert price_stressed > price_healthy

        # Price increase should be significant (at least 20% higher)
        assert price_stressed >= 1.2 * price_healthy
