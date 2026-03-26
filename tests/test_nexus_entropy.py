"""
Tests for Nexus-Entropy system (entropy-modulated WTP).
"""

import pytest
from src.systems.nexus_entropy import NexusEntropyRuntime
from src.economics.bidding import TaskAgent


@pytest.fixture
def nexus_entropy_runtime():
    """Create NexusEntropyRuntime instance for testing."""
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
    return NexusEntropyRuntime(
        sat_id=0,
        pricing_config=pricing_config,
        arbitrage_config=arbitrage_config,
        deferred_boost_factor=2.0
    )


@pytest.fixture
def entropy_agents():
    """Create task agents with entropy modulation enabled."""
    return [
        TaskAgent(0, 'fire', 10.0, 'fire', 200.0, alpha_entropy=0.1),
        TaskAgent(1, 'flood', 8.0, 'flood', 100.0, alpha_entropy=0.1),
        TaskAgent(2, 'ship', 6.0, 'ship', 50.0, alpha_entropy=0.1),
        TaskAgent(3, 'monitor', 2.0, 'monitor', 20.0, alpha_entropy=0.1),
    ]


@pytest.fixture
def baseline_agents():
    """Create task agents with no entropy modulation (alpha=0)."""
    return [
        TaskAgent(0, 'fire', 10.0, 'fire', 200.0, alpha_entropy=0.0),
        TaskAgent(1, 'flood', 8.0, 'flood', 100.0, alpha_entropy=0.0),
        TaskAgent(2, 'ship', 6.0, 'ship', 50.0, alpha_entropy=0.0),
        TaskAgent(3, 'monitor', 2.0, 'monitor', 20.0, alpha_entropy=0.0),
    ]


def test_entropy_modulates_wtp(entropy_agents):
    """Test that WTP increases with entropy when alpha_entropy > 0."""
    agent = entropy_agents[0]  # fire agent, base_value=10

    # Low entropy
    wtp_low = agent.calculate_wtp(entropy=0.0)
    assert wtp_low == pytest.approx(10.0)  # V_base * (1 + 0.1*0) = 10

    # Medium entropy
    wtp_mid = agent.calculate_wtp(entropy=0.5)
    assert wtp_mid == pytest.approx(10.5)  # V_base * (1 + 0.1*0.5) = 10.5

    # High entropy
    wtp_high = agent.calculate_wtp(entropy=1.0)
    assert wtp_high == pytest.approx(11.0)  # V_base * (1 + 0.1*1.0) = 11

    # WTP should increase monotonically with entropy
    assert wtp_low < wtp_mid < wtp_high


def test_high_entropy_wins_more(nexus_entropy_runtime, entropy_agents):
    """Test that high-entropy images are more likely to win auctions."""
    # Create two images: one low entropy, one high entropy
    low_entropy_image = {
        'image_id': 'img_low',
        'entropy': 0.0,
        'content': {'fire': True}
    }

    high_entropy_image = {
        'image_id': 'img_high',
        'entropy': 1.0,
        'content': {'fire': True}
    }

    # Set spot price between base WTP and boosted WTP
    # Fire base WTP = 10, boosted WTP = 11
    # If spot = 10.3, low entropy can't bid but high entropy can
    nexus_entropy_runtime.pricing_engine.calculate_spot_price = lambda **kwargs: 10.3

    # Low entropy image: WTP=10 < spot=10.3 → no bid
    result_low = nexus_entropy_runtime.process_image(
        image_event=low_entropy_image,
        task_agents=entropy_agents,
        battery_soc=0.5,
        temp_c=50,
        queue_depth=0
    )

    # High entropy image: WTP=11 > spot=10.3 → should bid
    result_high = nexus_entropy_runtime.process_image(
        image_event=high_entropy_image,
        task_agents=entropy_agents,
        battery_soc=0.5,
        temp_c=50,
        queue_depth=0
    )

    # High entropy should get more bids
    assert len(result_low['bids']) == 0  # Priced out
    assert len(result_high['bids']) > 0  # Can afford


def test_alpha_zero_equivalent_to_nexus(baseline_agents):
    """Test that alpha_entropy=0 behaves identically to regular Nexus."""
    agent = baseline_agents[0]  # alpha=0

    # WTP should be constant regardless of entropy
    wtp_0 = agent.calculate_wtp(entropy=0.0)
    wtp_5 = agent.calculate_wtp(entropy=0.5)
    wtp_1 = agent.calculate_wtp(entropy=1.0)

    assert wtp_0 == wtp_5 == wtp_1 == pytest.approx(10.0)


def test_entropy_boost_percentage():
    """Test that alpha_entropy=0.1 gives 10% boost at max entropy."""
    agent = TaskAgent(0, 'test', 100.0, 'event', 1000.0, alpha_entropy=0.1)

    base_wtp = agent.calculate_wtp(entropy=0.0)
    max_wtp = agent.calculate_wtp(entropy=1.0)

    boost_percentage = (max_wtp - base_wtp) / base_wtp * 100

    assert boost_percentage == pytest.approx(10.0)


def test_entropy_affects_all_agents_equally():
    """Test that entropy boost scales proportionally for all agents."""
    agents = [
        TaskAgent(0, 'fire', 10.0, 'fire', 200.0, alpha_entropy=0.1),
        TaskAgent(1, 'flood', 8.0, 'flood', 100.0, alpha_entropy=0.1),
        TaskAgent(2, 'ship', 6.0, 'ship', 50.0, alpha_entropy=0.1),
        TaskAgent(3, 'monitor', 2.0, 'monitor', 20.0, alpha_entropy=0.1),
    ]

    entropy = 0.5

    for agent in agents:
        base_wtp = agent.calculate_wtp(entropy=0.0)
        boosted_wtp = agent.calculate_wtp(entropy=entropy)

        # All agents should get same percentage boost
        boost = (boosted_wtp - base_wtp) / base_wtp
        assert boost == pytest.approx(0.05)  # 0.1 * 0.5 = 5%


def test_entropy_modulation_in_bidding(entropy_agents):
    """Test that entropy modulation works correctly in place_bid()."""
    agent = entropy_agents[0]  # fire, base=10, alpha=0.1

    spot_price = 10.3

    # Low entropy: WTP=10 < spot=10.3 → no bid
    bid_low = agent.place_bid('img_low', entropy=0.0, spot_price=spot_price)
    assert bid_low is None

    # High entropy: WTP=11 > spot=10.3 → should bid
    bid_high = agent.place_bid('img_high', entropy=1.0, spot_price=spot_price)
    assert bid_high is not None
    assert bid_high['wtp'] == pytest.approx(11.0)
    assert bid_high['entropy'] == 1.0


def test_different_alpha_values():
    """Test that different alpha_entropy values produce different boosts."""
    agent_low = TaskAgent(0, 'test', 10.0, 'event', 100.0, alpha_entropy=0.05)
    agent_high = TaskAgent(1, 'test', 10.0, 'event', 100.0, alpha_entropy=0.2)

    entropy = 1.0

    wtp_low = agent_low.calculate_wtp(entropy)
    wtp_high = agent_high.calculate_wtp(entropy)

    # alpha=0.05 → 5% boost → WTP=10.5
    # alpha=0.2 → 20% boost → WTP=12.0
    assert wtp_low == pytest.approx(10.5)
    assert wtp_high == pytest.approx(12.0)
    assert wtp_high > wtp_low


def test_entropy_does_not_affect_cost():
    """Test that entropy affects WTP but not cost paid."""
    agent = TaskAgent(0, 'fire', 10.0, 'fire', 200.0, alpha_entropy=0.1)

    # Agent wins with high-entropy image
    wtp_high = agent.calculate_wtp(entropy=1.0)
    assert wtp_high == pytest.approx(11.0)

    # But pays spot price, not WTP
    spot_price = 5.0
    initial_cost = agent.total_cost

    agent.record_outcome({'fire': True}, spot_price)

    # Cost should be spot_price, not WTP
    assert agent.total_cost == initial_cost + spot_price
    assert agent.total_cost != initial_cost + wtp_high


def test_nexus_entropy_runtime_identical_to_nexus():
    """Test that NexusEntropyRuntime has same interface as NexusRuntime."""
    from src.systems.nexus import NexusRuntime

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

    nexus = NexusRuntime(0, pricing_config, arbitrage_config)
    nexus_entropy = NexusEntropyRuntime(0, pricing_config, arbitrage_config)

    # Both should have same methods
    assert hasattr(nexus_entropy, 'process_image')
    assert hasattr(nexus_entropy, 'execute_cycle')
    assert hasattr(nexus_entropy, 'retry_deferred')
    assert hasattr(nexus_entropy, 'get_spot_price')
    assert hasattr(nexus_entropy, 'check_arbitrage')

    # Both should be the same class (entropy is just an alias)
    assert type(nexus) == type(nexus_entropy)
