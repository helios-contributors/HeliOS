"""
Simplified thermal model for processor temperature.
"""

import numpy as np

class ThermalModel:
    """Models processor thermal dynamics."""

    def __init__(self, nominal_temp_c=60, max_temp_c=85,
                 ambient_temp_c=20, thermal_mass=50):
        """
        Args:
            nominal_temp_c: Nominal operating temperature
            max_temp_c: Throttling threshold
            ambient_temp_c: Space radiator temperature
            thermal_mass: Thermal time constant (seconds)
        """
        self.temp = nominal_temp_c
        self.nominal_temp = nominal_temp_c
        self.max_temp = max_temp_c
        self.ambient_temp = ambient_temp_c
        self.thermal_mass = thermal_mass

        # Thermal resistance (°C/W)
        self.thermal_resistance = 0.5

    def update(self, power_dissipation_w, dt_seconds):
        """
        Update temperature based on power dissipation.

        Uses first-order thermal RC model:
        dT/dt = (P*R - (T-T_amb)) / tau

        Args:
            power_dissipation_w: Power dissipated as heat
            dt_seconds: Time step
        """
        # Equilibrium temperature for this power level
        T_eq = self.ambient_temp + power_dissipation_w * self.thermal_resistance

        # Exponential relaxation toward equilibrium
        tau = self.thermal_mass
        alpha = np.exp(-dt_seconds / tau)

        self.temp = alpha * self.temp + (1 - alpha) * T_eq

    def get_temp(self):
        """Get current temperature in Celsius."""
        return self.temp

    def is_throttling(self):
        """Check if temperature is above throttling threshold."""
        return self.temp > self.max_temp
