"""
Lithium-ion battery model with state-of-charge tracking.
"""

import numpy as np

class BatteryModel:
    """Models satellite battery charge/discharge dynamics."""

    def __init__(self, capacity_wh=100, initial_soc=0.8,
                 critical_soc=0.15, safe_soc=0.40):
        """
        Args:
            capacity_wh: Battery capacity in watt-hours
            initial_soc: Initial state of charge (0-1)
            critical_soc: Minimum safe SoC
            safe_soc: SoC threshold for normal operations
        """
        self.capacity = capacity_wh
        self.soc = initial_soc  # State of charge (0-1)
        self.critical_soc = critical_soc
        self.safe_soc = safe_soc

        # Battery efficiency
        self.charge_efficiency = 0.95  # 95% efficient charging
        self.discharge_efficiency = 0.98  # 98% efficient discharging

        # Self-discharge rate
        self.self_discharge_rate = 0.0001  # 0.01% per hour

    def charge(self, power_w, dt_seconds):
        """
        Charge battery with given power for dt seconds.

        Args:
            power_w: Charging power in watts
            dt_seconds: Time step in seconds
        """
        energy_wh = (power_w * dt_seconds / 3600) * self.charge_efficiency
        self.soc = min(1.0, self.soc + energy_wh / self.capacity)

    def discharge(self, power_w, dt_seconds):
        """
        Discharge battery at given power for dt seconds.

        Returns:
            bool: True if discharge successful, False if battery depleted
        """
        energy_wh = power_w * dt_seconds / 3600 / self.discharge_efficiency
        required_soc = energy_wh / self.capacity

        if self.soc - required_soc < self.critical_soc:
            return False  # Cannot discharge below critical level

        self.soc -= required_soc
        return True

    def update_self_discharge(self, dt_seconds):
        """Apply self-discharge."""
        hours = dt_seconds / 3600
        self.soc *= (1 - self.self_discharge_rate) ** hours

    def get_available_energy(self):
        """Get available energy above critical level (Wh)."""
        available_soc = max(0, self.soc - self.critical_soc)
        return available_soc * self.capacity

    def get_soc(self):
        """Get current state of charge (0-1)."""
        return self.soc
