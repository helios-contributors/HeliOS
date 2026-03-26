"""
Unit tests for economic runtime components.
"""

import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.economics.pricing import PricingEngine
from src.economics.bidding import TaskAgent
from src.economics.auction import LocalMarket
from src.economics.arbitrage import ArbitrageRouter

def test_pricing_battery_barrier():
    """Test battery barrier function in pricing."""
    pricing = PricingEngine(base_price=1.0, beta=0.01, safe_soc=0.40, nominal_temp=60)

    # High battery - should be near base price
    price_high = pricing.calculate_spot_price(
        battery_soc=0.80, temp_c=60, queue_depth=0
    )
    assert abs(price_high - 1.0) < 0.1

    # Low battery (but above critical) - should be higher
    price_low = pricing.calculate_spot_price(
        battery_soc=0.20, temp_c=60, queue_depth=0,
        critical_soc=0.15
    )
    assert price_low > 2.0  # Should be significantly higher

    # Critical battery - should be infinite
    price_critical = pricing.calculate_spot_price(
        battery_soc=0.10, temp_c=60, queue_depth=0,
        critical_soc=0.15
    )
    assert price_critical == np.inf

def test_pricing_thermal_factor():
    """Test thermal pricing factor."""
    pricing = PricingEngine(base_price=1.0, lambda_thermal=0.03, nominal_temp=60)

    # Normal temperature
    price_normal = pricing.calculate_spot_price(
        battery_soc=0.80, temp_c=60, queue_depth=0
    )

    # High temperature
    price_hot = pricing.calculate_spot_price(
        battery_soc=0.80, temp_c=80, queue_depth=0
    )

    assert price_hot > price_normal

def test_task_agent_wtp():
    """Test task agent WTP is constant (= base_value)."""
    agent = TaskAgent(0, 'fire', base_value=10.0, target_event='fire', reward_value=200)

    wtp = agent.calculate_wtp()
    assert wtp == 10.0

def test_task_agent_bidding():
    """Test task agent bid placement (profit-maximizing)."""
    agent = TaskAgent(0, 'fire', base_value=10.0, target_event='fire', reward_value=200)

    # Should bid when WTP ($10) > spot price ($5)
    bid = agent.place_bid(
        image_id='img_001',
        entropy=0.0,
        spot_price=5.0,
    )
    assert bid is not None
    assert bid['wtp'] == 10.0

    # Should not bid when spot price ($15) > WTP ($10)
    bid_none = agent.place_bid(
        image_id='img_002',
        entropy=0.0,
        spot_price=15.0,
    )
    assert bid_none is None

def test_task_agent_record_outcome_hit():
    """Test reward when target event is found in image."""
    agent = TaskAgent(0, 'fire', base_value=10.0, target_event='fire', reward_value=200)

    content = {'fire': True, 'flood': False, 'ship': False, 'other_anomaly': False}
    reward = agent.record_outcome(content, spot_price=1.5)

    assert reward == 200.0
    assert agent.total_reward == 200.0
    assert agent.total_cost == 1.5
    assert agent.images_won == 1
    assert agent.images_hit == 1
    assert agent.net_profit == 198.5

def test_task_agent_record_outcome_miss():
    """Test no reward when target event is absent."""
    agent = TaskAgent(0, 'fire', base_value=10.0, target_event='fire', reward_value=200)

    content = {'fire': False, 'flood': True, 'ship': False, 'other_anomaly': False}
    reward = agent.record_outcome(content, spot_price=1.5)

    assert reward == 0.0
    assert agent.total_reward == 0.0
    assert agent.total_cost == 1.5
    assert agent.images_won == 1
    assert agent.images_hit == 0
    assert agent.net_profit == -1.5

def test_task_agent_reset():
    """Test agent profit tracking reset."""
    agent = TaskAgent(0, 'fire', base_value=10.0, target_event='fire', reward_value=200)

    content = {'fire': True}
    agent.record_outcome(content, spot_price=1.5)
    assert agent.images_won == 1

    agent.reset()
    assert agent.total_reward == 0.0
    assert agent.total_cost == 0.0
    assert agent.images_won == 0
    assert agent.images_hit == 0

def test_staggered_dropout():
    """Test that agents drop out in correct order as price rises."""
    agents = [
        TaskAgent(0, 'fire', base_value=10.0, target_event='fire', reward_value=200),
        TaskAgent(1, 'flood', base_value=8.0, target_event='flood', reward_value=100),
        TaskAgent(2, 'ship', base_value=6.0, target_event='ship', reward_value=50),
        TaskAgent(3, 'monitor', base_value=2.0, target_event='other_anomaly', reward_value=20),
    ]

    # At price $1.50, all agents bid
    for agent in agents:
        assert agent.place_bid('img', 0.0, 1.50) is not None

    # At price $3, monitor drops out
    active_at_3 = [a.name for a in agents if a.place_bid('img', 0.0, 3.0) is not None]
    assert 'monitor' not in active_at_3
    assert 'fire' in active_at_3

    # At price $7, ship and monitor out
    active_at_7 = [a.name for a in agents if a.place_bid('img', 0.0, 7.0) is not None]
    assert 'ship' not in active_at_7
    assert 'monitor' not in active_at_7
    assert 'fire' in active_at_7
    assert 'flood' in active_at_7

    # At price $9, only fire bids
    active_at_9 = [a.name for a in agents if a.place_bid('img', 0.0, 9.0) is not None]
    assert active_at_9 == ['fire']

    # At price $11, nobody bids
    active_at_11 = [a.name for a in agents if a.place_bid('img', 0.0, 11.0) is not None]
    assert active_at_11 == []

def test_market_clearing():
    """Test local market clearing."""
    market = LocalMarket()

    # Submit multiple bids
    market.submit_bid({
        'task_id': 0,
        'image_id': 'img_001',
        'wtp': 1000,
        'entropy': 0.0
    })
    market.submit_bid({
        'task_id': 1,
        'image_id': 'img_002',
        'wtp': 500,
        'entropy': 0.0
    })
    market.submit_bid({
        'task_id': 2,
        'image_id': 'img_003',
        'wtp': 2000,
        'entropy': 0.0
    })

    # Clear market with limited resources
    # Backbone = 1.8 GFLOPs = 1.8e9 FLOPs per image; budget for exactly 2 images
    results = market.clear_market(
        spot_price=100,
        compute_budget=2 * 1.8e9,
        battery_energy=1.0
    )

    # Should select highest value bids (2 of 3 images)
    assert len(results['winners']) == 2
    assert results['revenue'] > 0

def test_arbitrage_local_best():
    """Test arbitrage router when local execution is best."""
    router = ArbitrageRouter(link_cost_factor=0.1, latency_penalty=0.5)

    # Local price is best
    neighbor = router.should_offload(
        local_price=1.0,
        neighbor_prices={1: 5.0, 2: 10.0},
        task_wtp=2.0
    )

    assert neighbor is None  # Should execute locally

def test_arbitrage_remote_best():
    """Test arbitrage router when remote execution is best."""
    router = ArbitrageRouter(link_cost_factor=0.1, latency_penalty=0.5)

    # Neighbor has much better price
    neighbor = router.should_offload(
        local_price=10.0,
        neighbor_prices={1: 1.0, 2: 5.0},
        task_wtp=5.0
    )

    assert neighbor == 1  # Should offload to neighbor 1

if __name__ == "__main__":
    pytest.main([__file__, '-v'])
