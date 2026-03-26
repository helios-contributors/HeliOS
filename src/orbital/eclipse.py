"""
Eclipse detection for solar power availability.
"""

import numpy as np
from skyfield.api import load

class EclipseDetector:
    """Detects when satellites are in Earth's shadow."""

    def __init__(self):
        self.ts = load.timescale()
        self.planets = load('de421.bsp')  # JPL ephemeris
        self.earth = self.planets['earth']
        self.sun = self.planets['sun']

    def is_in_eclipse(self, sat_position_eci, time):
        """
        Check if satellite is in Earth's shadow.

        Uses cylindrical shadow model (conservative approximation).

        Args:
            sat_position_eci: [x, y, z] in km (ECI frame)
            time: datetime object

        Returns:
            bool: True if in eclipse
        """
        t = self.ts.utc(time.year, time.month, time.day,
                       time.hour, time.minute, time.second)

        # Get Sun position relative to Earth
        astrometric = self.earth.at(t).observe(self.sun)
        sun_pos = astrometric.position.km

        # Satellite position vector
        sat_pos = np.array(sat_position_eci)

        # Sun direction (unit vector)
        sun_dir = sun_pos / np.linalg.norm(sun_pos)

        # Project satellite onto sun direction
        projection = np.dot(sat_pos, sun_dir)

        # If satellite is on sun side of Earth, definitely not in eclipse
        if projection > 0:
            return False

        # Distance from Earth-Sun line
        perpendicular = sat_pos - projection * sun_dir
        dist_from_axis = np.linalg.norm(perpendicular)

        # Earth radius = 6371 km
        EARTH_RADIUS = 6371.0

        # If within Earth's shadow cylinder
        return dist_from_axis < EARTH_RADIUS

    def compute_all_eclipses(self, sat_positions, time):
        """
        Batch eclipse detection for all satellites.

        Computes the sun direction once, then checks all satellites
        with vectorized numpy operations.

        Args:
            sat_positions: (n_sats, 3) array of positions in km
            time: datetime object

        Returns:
            np.ndarray: boolean array of shape (n_sats,), True = in eclipse
        """
        t = self.ts.utc(time.year, time.month, time.day,
                       time.hour, time.minute, time.second)

        # Single Skyfield call for sun direction
        astrometric = self.earth.at(t).observe(self.sun)
        sun_pos = astrometric.position.km
        sun_dir = sun_pos / np.linalg.norm(sun_pos)

        pos = np.asarray(sat_positions)  # (n_sats, 3)

        # Project each satellite onto sun direction
        projections = pos @ sun_dir                              # (n_sats,)

        # Perpendicular distance from Earth-Sun axis
        perp = pos - np.outer(projections, sun_dir)              # (n_sats, 3)
        dist_from_axis = np.linalg.norm(perp, axis=1)           # (n_sats,)

        EARTH_RADIUS = 6371.0
        return (projections < 0) & (dist_from_axis < EARTH_RADIUS)

    def get_eclipse_fraction(self, sat_position_eci, time):
        """
        Get fraction of satellite area in shadow (0.0 to 1.0).

        For simplicity, returns binary 0 or 1. Could be extended
        to model penumbra for higher accuracy.
        """
        return 1.0 if self.is_in_eclipse(sat_position_eci, time) else 0.0
