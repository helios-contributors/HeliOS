"""
Solar panel power generation model.
"""

import numpy as np

class SolarPanelModel:
    """Models solar panel power generation."""

    def __init__(self, area_m2=0.6, efficiency=0.30, max_power_w=120):
        """
        Args:
            area_m2: Solar panel area in square meters
            efficiency: Conversion efficiency (0-1)
            max_power_w: Maximum power output in watts
        """
        self.area = area_m2
        self.efficiency = efficiency
        self.max_power = max_power_w

        # Solar constant at Earth orbit (W/m^2)
        self.solar_constant = 1361.0

    def get_power(self, sun_angle_deg, eclipse_fraction):
        """
        Calculate current power output.

        Args:
            sun_angle_deg: Angle between panel normal and sun (0-90)
            eclipse_fraction: Fraction in shadow (0=full sun, 1=full shadow)

        Returns:
            float: Power output in watts
        """
        if eclipse_fraction >= 1.0:
            return 0.0

        # Cosine law: power proportional to cos(angle)
        cos_angle = np.cos(np.radians(sun_angle_deg))

        # Only positive angles contribute
        if cos_angle < 0:
            return 0.0

        # Power = Solar constant * Area * Efficiency * cos(angle) * (1 - eclipse)
        power = (self.solar_constant * self.area * self.efficiency *
                cos_angle * (1 - eclipse_fraction))

        return min(power, self.max_power)
