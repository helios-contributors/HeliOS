"""
Tests for flat-price baseline system.
"""

import pytest
from src.systems.flat_price import FlatPriceSystem
from src.economics.bidding import TaskAgent


@pytest.fixture
def flat_system():
    """Create FlatPriceSystem instance for testing."""
    arbitrage_config = {
        'link_cost_factor': 0.1,
        'latency_penalty': 0.5
    }
    return FlatPriceSystem(
        sat_id=0,
        flat_price=2.0,
        arbitrage_config=arbitrage_config,
        deferred_boost_factor=2.0
    )


@pytest.fixture
def task_agents():
    """Create test task agents."""
    return [
        TaskAgent(0, 'fire', 10.0, 'fire', 200.0),
        TaskAgent(1, 'flood', 8.0, 'flood', 100.0),
        TaskAgent(2, 'ship', 6.0, 'ship', 50.0),
        TaskAgent(3, 'monitor', 2.0, 'monitor', 20.0),
    ]


def test_flat_price_constant(flat_system, task_agents):
    """Test that spot price remains constant regardless of resource state."""
    image = {
        'image_id': 'img_0',
        'entropy': 0.5,
        'content': {'fire': True}
    }

    # Process at different battery/temp/queue states
    result1 = flat_system.process_image(
        image_event=image,
        task_agents=task_agents,
        battery_soc=0.9,  # High battery
        temp_c=30,        # Low temp
        queue_depth=0     # Empty queue
    )

    price1 = flat_system.get_spot_price()

    result2 = flat_system.process_image(
        image_event=image,
        task_agents=task_agents,
        battery_soc=0.2,  # Low battery
        temp_c=90,        # High temp
        queue_depth=50    # Full queue
    )

    price2 = flat_system.get_spot_price()

    # Price should be constant
    assert price1 == pytest.approx(2.0)
    assert price2 == pytest.approx(2.0)
    assert price1 == price2


def test_flat_same_auction_logic_as_nexus(flat_system, task_agents):
    """Test that auction clearing logic matches Nexus (same bidding/clearing)."""
    image = {
        'image_id': 'img_0',
        'entropy': 0.5,
        'content': {'fire': True, 'ship': True}
    }

    # Process image (fire WTP=10, ship WTP=6, flood WTP=8 all > flat_price=2)
    result = flat_system.process_image(
        image_event=image,
        task_agents=task_agents,
        battery_soc=0.5,
        temp_c=50,
        queue_depth=0
    )

    # All agents with WTP > 2 should bid
    assert result['any_bids']
    assert len(result['bids']) == 3  # fire, flood, ship (monitor WTP=2 is not > 2)

    # Execute cycle with sufficient resources
    results = flat_system.execute_cycle(
        compute_budget=1e12,
        battery_energy=1.0
    )

    # All bids should win (no resource constraints)
    assert len(results['winners']) == 3
    assert len(results['losers']) == 0


def test_flat_deferred_boost(flat_system, task_agents):
    """Test that anti-starvation (age-based boost) works in flat-price."""
    # Use only monitor agent (lowest WTP=$2) for clear test
    monitor_agent = [task_agents[3]]  # monitor only

    # Add low-value image to deferred queue
    low_value_image = {
        'image_id': 'img_low',
        'entropy': 0.0,
        'content': {'monitor': True}
    }

    flat_system.add_to_deferred(low_value_image, current_time_s=0)

    # Set flat price slightly above monitor WTP
    flat_system.flat_price = 2.5  # monitor WTP=2 < 2.5
    flat_system.current_spot_price = 2.5

    # Initially, monitor can't bid
    result = flat_system.process_image(
        image_event=low_value_image,
        task_agents=monitor_agent,
        battery_soc=0.5,
        temp_c=50,
        queue_depth=0
    )
    assert not result['any_bids']  # monitor WTP=2 < spot=2.5

    # Retry at t=20 (age=20, age_fraction=20/30=0.67)
    # boost = 1 + 0.67*2 = 2.33
    # effective_spot = 2.5/2.33 = 1.07
    # monitor WTP=2 > 1.07 → should bid now
    flat_system.retry_deferred(
        task_agents=monitor_agent,
        battery_soc=0.5,
        temp_c=50,
        queue_depth=0,
        current_time_s=20
    )

    # Image should be requeued (bid placed)
    assert flat_system.requeued_count >= 1
    assert len(flat_system.retry_ages) > 0


def test_flat_deferred_stats(flat_system, task_agents):
    """Test that deferred queue statistics are tracked."""
    # Set high flat price to prevent bidding
    flat_system.flat_price = 100.0
    flat_system.current_spot_price = 100.0

    # Add some images
    flat_system.add_to_deferred({'image_id': 'img_0', 'entropy': 0.5, 'content': {}}, 0)
    flat_system.add_to_deferred({'image_id': 'img_1', 'entropy': 0.5, 'content': {}}, 10)

    stats = flat_system.get_deferred_stats()
    assert stats['deferred_queue_size'] == 2
    assert stats['total_deferred'] == 2

    # Expire first one only (age=35 >= TTL, second has age=25 < TTL)
    flat_system.retry_deferred(
        task_agents=task_agents,
        battery_soc=0.5,
        temp_c=50,
        queue_depth=0,
        current_time_s=35  # First image age=35 >= 30, second age=25 < 30
    )

    stats = flat_system.get_deferred_stats()
    assert stats['deferred_queue_size'] == 1  # Second image still queued
    assert stats['total_expired'] == 1  # First image expired


def test_flat_agent_outcomes(flat_system, task_agents):
    """Test that agents receive correct rewards in flat-price system."""
    image = {
        'image_id': 'img_0',
        'entropy': 0.5,
        'content': {'fire': True}  # Fire agent should earn reward
    }

    # Process and execute
    flat_system.process_image(
        image_event=image,
        task_agents=task_agents,
        battery_soc=0.5,
        temp_c=50,
        queue_depth=0
    )

    results = flat_system.execute_cycle(
        compute_budget=1e12,
        battery_energy=1.0
    )

    # Fire agent should win
    fire_agent = task_agents[0]
    initial_reward = fire_agent.total_reward
    initial_cost = fire_agent.total_cost

    # Record outcome
    for winner in results['winners']:
        if winner['task_id'] == 0:  # fire
            fire_agent.record_outcome(winner['image_content'], flat_system.flat_price)

    # Fire agent should earn $200, pay $2
    assert fire_agent.total_reward > initial_reward
    assert fire_agent.total_cost == initial_cost + 2.0
    assert fire_agent.net_profit > 0


def test_flat_no_resource_scaling(flat_system, task_agents):
    """Test that flat-price doesn't scale with battery/thermal/queue like Nexus."""
    # Create multiple images at different resource states
    image = {'image_id': 'img', 'entropy': 0.5, 'content': {'fire': True}}

    prices = []
    for battery_soc in [0.2, 0.5, 0.8]:
        for temp_c in [30, 60, 90]:
            for queue_depth in [0, 10, 50]:
                flat_system.process_image(
                    image_event=image,
                    task_agents=task_agents,
                    battery_soc=battery_soc,
                    temp_c=temp_c,
                    queue_depth=queue_depth
                )
                prices.append(flat_system.get_spot_price())

    # All prices should be identical (flat)
    assert all(p == pytest.approx(2.0) for p in prices)
    assert len(set(prices)) == 1  # Only one unique price
