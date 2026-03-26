"""
Integration tests for end-to-end scenarios.
"""

import pytest
import numpy as np
import h5py
import tempfile
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.hardware.battery import BatteryModel
from src.economics.pricing import PricingEngine
from src.economics.bidding import TaskAgent
from src.systems.nexus import NexusRuntime

def test_nexus_basic_cycle():
    """Test basic Nexus runtime cycle."""
    # Initialize Nexus runtime
    runtime = NexusRuntime(
        sat_id=0,
        pricing_config={'base_price': 1.0, 'beta': 0.01, 'lambda_thermal': 0.03, 'gamma_queue': 0.1},
        arbitrage_config={'link_cost_factor': 0.1, 'latency_penalty': 0.5}
    )

    # Create task agents
    agents = [
        TaskAgent(0, 'fire', base_value=10.0, target_event='fire', reward_value=200.0),
        TaskAgent(1, 'flood', base_value=8.0, target_event='flood', reward_value=100.0)
    ]

    # Simulate image event
    image_event = {
        'image_id': 'test_001',
        'entropy': 0.0,
        'time': None,
        'content': {'fire': True, 'flood': False}
    }

    # Process image
    result = runtime.process_image(
        image_event=image_event,
        task_agents=agents,
        battery_soc=0.80,
        temp_c=60,
        queue_depth=0
    )

    # Should have bids from both agents
    assert result['any_bids']
    assert len(result['bids']) > 0

    # Execute market cycle
    results = runtime.execute_cycle(
        compute_budget=1e12,
        battery_energy=50.0
    )

    # Should have winners
    assert 'winners' in results

def test_battery_solar_integration():
    """Test battery and solar panel integration."""
    battery = BatteryModel(capacity_wh=100, initial_soc=0.5)

    initial_soc = battery.get_soc()

    # Simulate charging from solar
    for _ in range(10):
        # Solar generates 50W, idle consumes 10W, net charge is 40W
        battery.charge(power_w=40, dt_seconds=60)

    # Battery should have charged
    assert battery.get_soc() > initial_soc

def test_pricing_battery_integration():
    """Test pricing engine with battery model."""
    battery = BatteryModel(capacity_wh=100, initial_soc=0.80)
    pricing = PricingEngine(base_price=1.0, beta=0.01)

    # Get initial price
    price_high = pricing.calculate_spot_price(
        battery_soc=battery.get_soc(),
        temp_c=60,
        queue_depth=0
    )

    # Discharge battery enough to drop below safe_soc (0.40)
    for _ in range(300):
        battery.discharge(power_w=10, dt_seconds=60)

    # Get new price
    price_low = pricing.calculate_spot_price(
        battery_soc=battery.get_soc(),
        temp_c=60,
        queue_depth=0
    )

    # Price should increase as battery depletes
    assert price_low > price_high

def test_task_agent_market_integration():
    """Test task agent bidding and reward tracking in market."""
    agent = TaskAgent(0, 'fire', base_value=10.0, target_event='fire', reward_value=200.0)

    # Multiple bidding rounds
    bids_placed = 0
    for i in range(5):
        bid = agent.place_bid(
            image_id=f'img_{i}',
            entropy=0.0,
            spot_price=2.0
        )

        if bid:
            bids_placed += 1
            # Simulate winning the auction and checking content
            content = {'fire': (i % 3 == 0)}  # Fire in images 0 and 3
            agent.record_outcome(content, spot_price=2.0)

    # All 5 bids should be placed (WTP=10 > spot=2)
    assert bids_placed == 5
    assert agent.images_won == 5
    assert agent.total_cost == 10.0  # 5 * $2
    assert agent.images_hit == 2     # Images 0 and 3
    assert agent.total_reward == 400.0  # 2 * $200
    assert agent.net_profit == 390.0

if __name__ == "__main__":
    pytest.main([__file__, '-v'])
