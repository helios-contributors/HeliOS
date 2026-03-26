"""
Task bidding mechanism with profit-maximizing agents.
"""

import threading
import numpy as np


class TaskAgent:
    """Represents a persistent task agent (e.g., FireAgent, FloodAgent).

    Each agent targets a specific event type and bids on images when the
    expected profit (WTP - spot_price) is positive. No budget constraint;
    agents profit-maximize by comparing expected reward to cost.
    """

    def __init__(self, task_id, name, base_value, target_event, reward_value,
                 models_config=None, category_probs=None, alpha_entropy=0.0,
                 hint_noise_sigma=0.0):
        """
        Args:
            task_id: Unique task identifier
            name: Task name (e.g., 'fire')
            base_value: WTP = P(target_event) * reward_value (pre-computed, synthetic mode)
            target_event: Event type this agent detects (e.g., 'fire')
            reward_value: $ reward when target event is found in image
            models_config: dict {'light': {...}, 'standard': {...}, 'heavy': {...}}
            category_probs: dict {category_name: probability} for fMoW mode
            alpha_entropy: Entropy modulation factor (default 0.0 = no modulation)
            hint_noise_sigma: Std-dev of log-normal noise applied to p_event (0.0 = no noise).
                Simulates agents with access to category priors but with uncertainty about
                distribution shift. σ=0.25 → ±25% multiplicative uncertainty on probability.
        """
        self.task_id = task_id
        self.name = name
        self.V_base = base_value  # Legacy for backward compat
        self.target_event = target_event
        self.reward_value = reward_value
        self.alpha_entropy = alpha_entropy
        self.hint_noise_sigma = hint_noise_sigma

        # Multi-model framework
        self.models = models_config or self._default_single_model(base_value)
        self.category_probs = category_probs or {}
        self.p_event_default = base_value / reward_value  # Synthetic mode probability

        # Per-agent RNG for hint noise (deterministic, seeded per agent)
        if hint_noise_sigma > 0:
            self._hint_rng = np.random.default_rng(seed=task_id * 7 + 13)

        # Profit tracking
        self.total_reward = 0.0
        self.total_cost = 0.0
        self.images_won = 0
        self.images_hit = 0  # Images where target event was present

        # Starvation tracking
        self.rejection_count = 0  # Times WTP <= spot_price (no bid placed)
        self.total_wait_time_s = 0.0  # Cumulative time in deferred queue
        self.max_wait_time_s = 0.0  # Peak wait time

        # Model architecture tier usage (counts across all winning bids)
        self.tier_counts = {'light': 0, 'standard': 0, 'heavy': 0}

        self._lock = threading.Lock()

    def _default_single_model(self, base_value):
        """
        Fallback single-model configuration for backward compatibility.

        Returns a 'standard' model tier with legacy parameters:
        - 100 GFLOPS compute
        - 50W power
        - 0.05 Wh energy
        - Accuracy = 1.0 (oracle, perfect detection) for backward compat

        Legacy tests assume WTP = base_value directly, which requires accuracy=1.0
        in the formula: WTP = p_event * accuracy * reward = (base_value/reward) * 1.0 * reward = base_value
        """
        return {
            'light': {
                'compute_gflops': 100.0,  # 100 GFLOPS = 1e11 FLOPS (legacy TASK_COMPUTE)
                'accuracy': 1.0,  # Oracle accuracy for legacy tests
                'power_w': 50.0,
                'energy_wh': 0.05,
                'duration_s': 1.0,
                'architecture': 'legacy'
            },
            'standard': {
                'compute_gflops': 100.0,  # 100 GFLOPS = 1e11 FLOPS (legacy TASK_COMPUTE)
                'accuracy': 1.0,  # Oracle accuracy for legacy tests
                'power_w': 50.0,
                'energy_wh': 0.05,
                'duration_s': 1.0,
                'architecture': 'legacy'
            },
            'heavy': {
                'compute_gflops': 100.0,  # 100 GFLOPS = 1e11 FLOPS (legacy TASK_COMPUTE)
                'accuracy': 1.0,  # Oracle accuracy for legacy tests
                'power_w': 50.0,
                'energy_wh': 0.05,
                'duration_s': 1.0,
                'architecture': 'legacy'
            }
        }

    def choose_model(self, spot_price, image_category=None, entropy=0.0):
        """
        Select optimal model tier based on profitability.

        Considers all three model tiers (light/standard/heavy) and chooses the
        one with highest expected profit = WTP - spot_price, where:
        WTP = P(event | category) * model_accuracy * reward_value * (1 + alpha_entropy * entropy)

        Args:
            spot_price: Current market price
            image_category: fMoW category (e.g., 'port') or None for synthetic mode
            entropy: Image entropy for WTP boost (0-1)

        Returns:
            tuple: (model_tier_name, wtp, model_spec_dict) or (None, 0, None)
        """
        # Category-aware probability (user choice: YES)
        if image_category and image_category in self.category_probs:
            p_event = self.category_probs[image_category]
        else:
            p_event = self.p_event_default  # Fall back to synthetic prior

        # Hint noise: log-normal multiplicative noise models distribution-shift uncertainty.
        # Agent knows category prior but is uncertain whether imagery matches the prior.
        # σ=0.25 → ~±25% multiplicative uncertainty; median is the true probability.
        if self.hint_noise_sigma > 0:
            noise_factor = np.exp(self._hint_rng.normal(0, self.hint_noise_sigma))
            p_event = min(1.0, p_event * noise_factor)

        profits = []
        for tier in ['light', 'standard', 'heavy']:
            model = self.models[tier]
            # WTP = P(event | category) * accuracy * reward * (1 + alpha * entropy)
            wtp_base = p_event * model['accuracy'] * self.reward_value
            wtp = wtp_base * (1 + self.alpha_entropy * entropy)  # Apply entropy boost
            # All tiers pay full spot_price. Heavy has highest accuracy → highest WTP →
            # always chosen at typical spot prices. Lighter tiers only win if spot > WTP_heavy
            # (extreme scarcity). This keeps multi-tier logic intact while ensuring heavy
            # model task power (10W × 4 agents × 3-step overlap = 120W) creates the battery
            # pressure that drives ISL during eclipse.
            effective_price = spot_price
            profit = wtp - effective_price
            profits.append((profit, tier, wtp, model))

        # Choose highest-profit viable tier (profit > 0  ↔  WTP > effective_price)
        profits.sort(reverse=True, key=lambda x: x[0])
        for profit, tier, wtp, model in profits:
            if profit > 0:
                return tier, wtp, model

        return None, 0, None  # No profitable model

    def choose_best_model_baseline(self, image_category=None):
        """
        Select model with highest expected value for baseline systems.

        In fMoW mode, uses category-conditioned probability if the category is
        known (e.g., 'port' → high P(ship)), giving Priority a genuine
        selection advantage over Static's FIFO ordering.

        Args:
            image_category: fMoW category string, or None for synthetic mode.

        Returns:
            tuple: (model_tier_name, expected_value, model_spec_dict)
        """
        if image_category and image_category in self.category_probs:
            p_event = self.category_probs[image_category]
        else:
            p_event = self.p_event_default

        evs = []
        for tier in ['light', 'standard', 'heavy']:
            model = self.models[tier]
            ev = p_event * model['accuracy'] * self.reward_value
            evs.append((ev, tier, model))

        # Choose highest-EV model (typically heavy, best accuracy)
        evs.sort(reverse=True, key=lambda x: x[0])
        ev, tier, model = evs[0]
        return tier, ev, model

    def calculate_wtp(self, entropy=0.0):
        """
        LEGACY: Calculate willingness-to-pay for single-model mode.

        WTP = V_base * (1 + alpha_entropy * entropy)

        Args:
            entropy: Image entropy in [0, 1] (default 0.0)

        Returns:
            float: Willingness to pay
        """
        return self.V_base * (1 + self.alpha_entropy * entropy)

    def place_bid(self, image_id, entropy, spot_price, image_category=None, fidelity=1.0):
        """
        Decide whether to bid on an image using multi-model selection.

        Chooses the most profitable model tier and bids if WTP > spot_price.
        Entropy boost is applied INSIDE choose_model before profitability check.

        Args:
            image_id: Image identifier
            entropy: Embedding entropy (0-1)
            spot_price: Current market price
            image_category: fMoW category name or None for synthetic mode
            fidelity: Execution fidelity (unused -- kept for interface compat)

        Returns:
            dict or None: Bid details if bidding, None otherwise
        """
        with self._lock:
            model_tier, wtp, model_spec = self.choose_model(spot_price, image_category, entropy)

            if model_tier is None:
                self.rejection_count += 1  # Track starvation
                return None

            # WTP already includes entropy boost from choose_model.
            # All tiers pay full spot_price at settlement.
            effective_price = spot_price
            return {
                'task_id': self.task_id,
                'image_id': image_id,
                'wtp': wtp,
                'effective_price': effective_price,
                'model_tier': model_tier,
                'model_spec': model_spec,
                'category': image_category,
                'entropy': entropy,
                'fidelity': fidelity
            }

    def record_outcome(self, image_content, spot_price):
        """
        Record the outcome of winning an auction.

        Agent always pays spot_price. If the image contains the target
        event, agent earns reward_value.

        Args:
            image_content: dict {event_name: bool}
            spot_price: Price paid for this image

        Returns:
            float: Reward earned (0 or reward_value)
        """
        with self._lock:
            self.total_cost += spot_price
            self.images_won += 1

            reward = 0.0
            if image_content.get(self.target_event, False):
                reward = self.reward_value
                self.total_reward += reward
                self.images_hit += 1

            return reward

    def record_tier(self, tier):
        """Record model architecture tier used for a winning bid."""
        with self._lock:
            if tier in self.tier_counts:
                self.tier_counts[tier] += 1

    def record_wait_time(self, wait_time_s):
        """
        Record time spent in deferred queue.

        Called when image is requeued or expires from deferred queue.

        Args:
            wait_time_s: Time waited in seconds
        """
        with self._lock:
            self.total_wait_time_s += wait_time_s
            self.max_wait_time_s = max(self.max_wait_time_s, wait_time_s)

    @property
    def net_profit(self):
        return self.total_reward - self.total_cost

    def reset(self):
        """Reset profit and starvation tracking between simulation runs."""
        with self._lock:
            self.total_reward = 0.0
            self.total_cost = 0.0
            self.images_won = 0
            self.images_hit = 0
            self.rejection_count = 0
            self.total_wait_time_s = 0.0
            self.max_wait_time_s = 0.0
            self.tier_counts = {'light': 0, 'standard': 0, 'heavy': 0}
