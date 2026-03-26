"""
Tests for anti-starvation mechanisms and starvation tracking.
"""

import pytest
import numpy as np
from src.systems.nexus import NexusRuntime, BASE_DEFERRED_TTL_S
from src.economics.bidding import TaskAgent
from src.economics.pricing import PricingEngine


@pytest.fixture
def nexus_runtime():
    """Create NexusRuntime instance for testing."""
    pricing_config = {
        'base_price': 1.5,
        'beta': 0.005,
        'lambda_thermal': 0.02,
        'gamma_queue': 0.15,
        'safe_soc': 0.50,
        'nominal_temp': 50,
        'max_price': 1000.0
    }
    arbitrage_config = {
        'link_cost_factor': 0.1,
        'latency_penalty': 0.5
    }
    return NexusRuntime(
        sat_id=0,
        pricing_config=pricing_config,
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


def test_age_based_boost_calculation():
    """Test that age-based effective price discount works correctly."""
    spot_price = 5.0
    boost_factor = 2.0

    # At 0% age: boost = 1.0, effective = 5.0
    age_fraction = 0.0
    boost = 1 + age_fraction * boost_factor
    effective_spot = spot_price / boost
    assert effective_spot == pytest.approx(5.0)

    # At 50% age: boost = 2.0, effective = 2.5
    age_fraction = 0.5
    boost = 1 + age_fraction * boost_factor
    effective_spot = spot_price / boost
    assert effective_spot == pytest.approx(2.5)

    # At 100% age (TTL): boost = 3.0, effective = 1.67
    age_fraction = 1.0
    boost = 1 + age_fraction * boost_factor
    effective_spot = spot_price / boost
    assert effective_spot == pytest.approx(5.0 / 3.0)


def test_deferred_image_expires_at_ttl(nexus_runtime, task_agents):
    """Test that deferred images expire after TTL."""
    # Set very high spot price to prevent any bidding
    nexus_runtime.pricing_engine.calculate_spot_price = lambda **kwargs: 1000.0

    # Add image at t=0
    image = {
        'image_id': 'img_0',
        'entropy': 0.5,
        'content': {}
    }
    nexus_runtime.add_to_deferred(image, current_time_s=0)

    assert len(nexus_runtime.deferred_images) == 1

    # Adaptive TTL: BASE_DEFERRED_TTL_S (300) + 3 * avg_task_duration (1.3) = 303.9s
    effective_ttl = BASE_DEFERRED_TTL_S + 3.0 * nexus_runtime.avg_task_duration

    # Retry at t=(effective_ttl - 1) - should still be deferred
    expired = nexus_runtime.retry_deferred(
        task_agents=task_agents,
        battery_soc=0.5,
        temp_c=50,
        queue_depth=0,
        current_time_s=effective_ttl - 1
    )
    assert expired == 0  # Not expired yet
    assert len(nexus_runtime.deferred_images) == 1  # Still deferred

    # Retry at t=effective_ttl - should expire
    expired = nexus_runtime.retry_deferred(
        task_agents=task_agents,
        battery_soc=0.5,
        temp_c=50,
        queue_depth=0,
        current_time_s=effective_ttl
    )
    assert expired == 1
    assert len(nexus_runtime.deferred_images) == 0


def test_old_images_win_over_new_with_boost(nexus_runtime, task_agents):
    """Test that old deferred images can outbid newer ones due to age boost."""
    # Use only monitor agent for clarity
    monitor_agent = [task_agents[3]]

    # Add old image at t=0 with low intrinsic WTP
    old_image = {
        'image_id': 'old_img',
        'entropy': 0.0,
        'content': {'monitor': True}  # monitor WTP = $2
    }
    nexus_runtime.add_to_deferred(old_image, current_time_s=0)

    # Set high spot price that monitor can't normally afford
    # Monitor WTP = $2, spot_price = $4 → no bid normally
    # But with age boost at t=250 (83% of new 300s TTL):
    #   age_fraction = 250/300 = 0.833
    #   boost = 1 + 0.833*2 = 2.67
    #   effective_spot = 4/2.67 = 1.5
    #   Monitor can now bid (WTP=2 > effective=1.5)

    # Process new image at t=25
    new_image = {
        'image_id': 'new_img',
        'entropy': 0.0,
        'content': {'monitor': True}
    }

    # Manually set spot price high
    nexus_runtime.pricing_engine.calculate_spot_price = lambda **kwargs: 4.0

    # Try to process new image (should be deferred - no bid at $4)
    result = nexus_runtime.process_image(
        image_event=new_image,
        task_agents=monitor_agent,
        battery_soc=0.5,
        temp_c=50,
        queue_depth=0
    )
    assert not result['any_bids']

    # Retry old image at t=250 (83% of 300s TTL; should succeed with age boost)
    nexus_runtime.retry_deferred(
        task_agents=monitor_agent,
        battery_soc=0.5,
        temp_c=50,
        queue_depth=0,
        current_time_s=250
    )

    # Old image should have been requeued (bid placed)
    assert nexus_runtime.requeued_count >= 1


def test_rejection_tracking(task_agents):
    """Test that agents track rejections when WTP < spot_price."""
    agent = task_agents[3]  # monitor with WTP=$2

    initial_rejections = agent.rejection_count

    # Bid fails when spot > WTP
    bid = agent.place_bid('img_0', entropy=0.0, spot_price=5.0)
    assert bid is None
    assert agent.rejection_count == initial_rejections + 1

    # Bid succeeds when WTP > spot
    bid = agent.place_bid('img_1', entropy=0.0, spot_price=1.0)
    assert bid is not None
    assert agent.rejection_count == initial_rejections + 1  # No change


def test_wait_time_recording(task_agents):
    """Test that agents record wait times in deferred queue."""
    agent = task_agents[0]

    initial_wait = agent.total_wait_time_s

    agent.record_wait_time(10.0)
    assert agent.total_wait_time_s == initial_wait + 10.0
    assert agent.max_wait_time_s == 10.0

    agent.record_wait_time(5.0)
    assert agent.total_wait_time_s == initial_wait + 15.0
    assert agent.max_wait_time_s == 10.0  # Max unchanged

    agent.record_wait_time(20.0)
    assert agent.total_wait_time_s == initial_wait + 35.0
    assert agent.max_wait_time_s == 20.0  # New max


def test_pricing_factor_decomposition():
    """Test that pricing engine returns factor decomposition."""
    engine = PricingEngine(
        base_price=1.5,
        beta=0.005,
        lambda_thermal=0.02,
        gamma_queue=0.15,
        safe_soc=0.50,
        nominal_temp=50,
        max_price=1000.0
    )

    # Normal conditions
    price, factors = engine.calculate_spot_price(
        battery_soc=0.5,
        temp_c=50,
        queue_depth=5,
        return_factors=True
    )

    assert 'f_batt' in factors
    assert 'f_thermal' in factors
    assert 'f_queue' in factors

    # Verify factors multiply to give price
    expected_price = 1.5 * factors['f_batt'] * factors['f_thermal'] * factors['f_queue']
    assert price == pytest.approx(min(expected_price, 1000.0))

    # Low battery should increase f_batt
    _, factors_low_batt = engine.calculate_spot_price(
        battery_soc=0.2,
        temp_c=50,
        queue_depth=5,
        return_factors=True
    )
    assert factors_low_batt['f_batt'] > factors['f_batt']

    # High temp should increase f_thermal
    _, factors_high_temp = engine.calculate_spot_price(
        battery_soc=0.5,
        temp_c=80,
        queue_depth=5,
        return_factors=True
    )
    assert factors_high_temp['f_thermal'] > factors['f_thermal']


def test_deferred_age_stats(nexus_runtime, task_agents):
    """Test that deferred queue age statistics are computed correctly."""
    # Add images at different times
    nexus_runtime.add_to_deferred({'image_id': 'img_0', 'entropy': 0.5, 'content': {}}, 0)
    nexus_runtime.add_to_deferred({'image_id': 'img_1', 'entropy': 0.5, 'content': {}}, 5)
    nexus_runtime.add_to_deferred({'image_id': 'img_2', 'entropy': 0.5, 'content': {}}, 10)

    # At t=15: ages are 15, 10, 5
    stats = nexus_runtime.get_deferred_age_stats(current_time_s=15)

    assert stats['mean'] == pytest.approx(10.0)
    assert stats['max'] == pytest.approx(15.0)
    # p95 should be between 10 and 15
    assert 10.0 <= stats['p95'] <= 15.0


def test_retry_and_expiry_age_tracking(nexus_runtime, task_agents):
    """Test that retry and expiry ages are tracked."""
    # Set low price initially so fire agent can bid (WTP=10)
    nexus_runtime.pricing_engine.calculate_spot_price = lambda **kwargs: 1.0

    # Add image at t=0 that fire agent will bid on when retried
    nexus_runtime.add_to_deferred(
        {'image_id': 'img_retry', 'entropy': 0.5, 'content': {'fire': True}},
        current_time_s=0
    )

    # Retry at t=15 (image age=15, should succeed with low price)
    nexus_runtime.retry_deferred(
        task_agents=task_agents,
        battery_soc=0.5,
        temp_c=50,
        queue_depth=0,
        current_time_s=15
    )

    # Check retry_ages contains age of requeued image
    assert len(nexus_runtime.retry_ages) > 0
    assert nexus_runtime.requeued_count == 1

    # Now add a second image that will expire
    # Set very high price to prevent any bidding
    nexus_runtime.pricing_engine.calculate_spot_price = lambda **kwargs: 1000.0

    nexus_runtime.add_to_deferred(
        {'image_id': 'img_expire', 'entropy': 0.5, 'content': {}},
        current_time_s=1
    )

    # Let image expire at effective_ttl (adaptive TTL)
    effective_ttl = BASE_DEFERRED_TTL_S + 3.0 * nexus_runtime.avg_task_duration
    expired = nexus_runtime.retry_deferred(
        task_agents=task_agents,
        battery_soc=0.5,
        temp_c=50,
        queue_depth=0,
        current_time_s=1 + effective_ttl
    )

    assert expired >= 1
    assert len(nexus_runtime.expiry_ages) >= 1
