"""
Resource pricing functions for economic coordination.
"""

import numpy as np

class PricingEngine:
    """Calculates spot prices based on resource state."""

    def __init__(self, base_price=1.0, beta=0.01, lambda_thermal=0.03,
                 gamma_queue=0.1, safe_soc=0.40, nominal_temp=60,
                 max_price=1000.0):
        """
        Args:
            base_price: Base price per unit computation
            beta: Battery barrier steepness
            lambda_thermal: Thermal sensitivity
            gamma_queue: Queue congestion factor
            safe_soc: Battery SoC above which no price penalty applied
            nominal_temp: Temperature above which thermal penalty applied
            max_price: Price cap to prevent numerical blowup near critical SoC
        """
        self.P_base = base_price
        self.beta = beta
        self.lambda_thermal = lambda_thermal
        self.gamma_queue = gamma_queue
        self.safe_soc = safe_soc
        self.nominal_temp = nominal_temp
        self.max_price = max_price

    def calculate_spot_price(self, battery_soc, temp_c, queue_depth,
                            critical_soc=0.15, return_factors=False):
        """
        Calculate current spot price.

        P_spot = P_base * f_batt * f_thermal * f_queue

        Args:
            battery_soc: Battery state of charge (0-1)
            temp_c: Processor temperature (Celsius)
            queue_depth: Number of pending tasks
            critical_soc: Critical battery threshold
            return_factors: If True, return (price, factors_dict) tuple

        Returns:
            float: Spot price (or np.inf if critically low battery)
            OR tuple: (price, {'f_batt': float, 'f_thermal': float, 'f_queue': float})
        """
        # Battery pricing factor
        if battery_soc <= critical_soc:
            if return_factors:
                return np.inf, {'f_batt': np.inf, 'f_thermal': 1.0, 'f_queue': 1.0}
            return np.inf  # Cannot execute
        elif battery_soc > self.safe_soc:
            f_batt = 1.0
        else:
            # Barrier function: 1 + beta / (E - E_crit)^2
            f_batt = 1.0 + self.beta / ((battery_soc - critical_soc) ** 2)

        # Thermal pricing factor: exp(lambda * max(0, T - T_nom))
        temp_excess = max(0, temp_c - self.nominal_temp)
        f_thermal = np.exp(self.lambda_thermal * temp_excess)

        # Queue congestion factor: 1 + gamma * Q
        f_queue = 1.0 + self.gamma_queue * queue_depth

        price = self.P_base * f_batt * f_thermal * f_queue
        price = min(price, self.max_price)

        if return_factors:
            return price, {
                'f_batt': f_batt,
                'f_thermal': f_thermal,
                'f_queue': f_queue,
            }
        return price
