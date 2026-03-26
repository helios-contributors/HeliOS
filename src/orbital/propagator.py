"""
Satellite position and velocity propagation using SGP4.
"""

from sgp4.api import Satrec, SatrecArray, jday
from skyfield.api import load, wgs84, EarthSatellite
import numpy as np
from datetime import datetime, timedelta

# WGS-84 constants for geodetic conversion
_WGS84_A = 6378.137            # Equatorial radius (km)
_WGS84_F = 1 / 298.257223563   # Flattening
_WGS84_B = _WGS84_A * (1 - _WGS84_F)
_WGS84_E2 = 1 - (_WGS84_B / _WGS84_A) ** 2


class OrbitPropagator:
    """Handles satellite orbit propagation."""

    def __init__(self, tle_path='data/tle/planetscope.txt'):
        """
        Initialize propagator with TLE data.

        Args:
            tle_path: Path to TLE file with satellite orbital elements
        """
        self.ts = load.timescale()
        self.satellites = self._load_tle(tle_path)

        # Build batch propagator from underlying sgp4 Satrec objects
        self._satrec_array = SatrecArray(
            [sat.model for sat in self.satellites]
        )

    def _load_tle(self, tle_path):
        """Load TLE data for constellation."""
        satellites = []

        with open(tle_path, 'r') as f:
            lines = f.readlines()

        # TLE format: name, line1, line2 (3 lines per satellite)
        for i in range(0, len(lines), 3):
            name = lines[i].strip()
            line1 = lines[i+1].strip()
            line2 = lines[i+2].strip()

            sat = EarthSatellite(line1, line2, name, self.ts)
            satellites.append(sat)

        return satellites

    def propagate(self, sat_id, time):
        """
        Get satellite position and velocity at given time.

        Args:
            sat_id: Satellite index (0 to N-1)
            time: datetime object

        Returns:
            dict: {
                'position': [x, y, z] in km (ECI frame),
                'velocity': [vx, vy, vz] in km/s,
                'lat': latitude in degrees,
                'lon': longitude in degrees,
                'alt': altitude in km
            }
        """
        sat = self.satellites[sat_id]
        t = self.ts.utc(time.year, time.month, time.day,
                       time.hour, time.minute, time.second)

        geocentric = sat.at(t)

        # Position and velocity in ECI frame
        position = geocentric.position.km
        velocity = geocentric.velocity.km_per_s

        # Lat/lon/alt
        subpoint = wgs84.subpoint(geocentric)

        return {
            'position': position,
            'velocity': velocity,
            'lat': subpoint.latitude.degrees,
            'lon': subpoint.longitude.degrees,
            'alt': subpoint.elevation.km
        }

    def get_all_positions(self, time):
        """Batch-propagate all satellites at given time.

        Uses sgp4 SatrecArray for a single C-level propagation call
        across all satellites, then vectorized TEME-to-geodetic conversion.
        Positions are returned in TEME frame (≈GCRS to within ~0.3 arcsec,
        negligible for ISL distances and eclipse geometry).
        """
        n_sats = len(self.satellites)

        # Single C-level SGP4 call for all satellites
        jd, fr = jday(time.year, time.month, time.day,
                      time.hour, time.minute, time.second)
        e, r, v = self._satrec_array.sgp4(
            np.array([jd]), np.array([fr])
        )
        # r: (n_sats, 1, 3), v: (n_sats, 1, 3)
        r = r[:, 0, :]   # (n_sats, 3) TEME km
        v = v[:, 0, :]   # (n_sats, 3) TEME km/s

        # TEME → ECEF: rotate by GMST around Z-axis
        t = self.ts.utc(time.year, time.month, time.day,
                       time.hour, time.minute, time.second)
        theta = np.radians(t.gmst * 15.0)  # GMST hours → radians
        cos_t, sin_t = np.cos(theta), np.sin(theta)

        x_ecef = cos_t * r[:, 0] + sin_t * r[:, 1]
        y_ecef = -sin_t * r[:, 0] + cos_t * r[:, 1]
        z_ecef = r[:, 2]

        # ECEF → geodetic (vectorized iterative conversion)
        lon = np.degrees(np.arctan2(y_ecef, x_ecef))
        p = np.sqrt(x_ecef ** 2 + y_ecef ** 2)
        lat = np.arctan2(z_ecef, p * (1 - _WGS84_E2))

        for _ in range(3):  # 3 iterations gives sub-meter accuracy
            sin_lat = np.sin(lat)
            N = _WGS84_A / np.sqrt(1 - _WGS84_E2 * sin_lat ** 2)
            lat = np.arctan2(z_ecef + _WGS84_E2 * N * sin_lat, p)

        sin_lat = np.sin(lat)
        cos_lat = np.cos(lat)
        N = _WGS84_A / np.sqrt(1 - _WGS84_E2 * sin_lat ** 2)

        # Altitude: use equatorial or polar formula based on latitude
        alt = np.where(
            np.abs(cos_lat) > 0.1,
            p / cos_lat - N,
            np.abs(z_ecef / sin_lat) - N * (1 - _WGS84_E2)
        )
        lat = np.degrees(lat)

        # Build position dicts (TEME positions used for eclipse/ISL)
        positions = []
        for i in range(n_sats):
            positions.append({
                'position': r[i],
                'velocity': v[i],
                'lat': float(lat[i]),
                'lon': float(lon[i]),
                'alt': float(alt[i])
            })
        return positions
