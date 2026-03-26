#!/usr/bin/env python3
"""
Generate synthetic Two-Line Element (TLE) data for PlanetScope-like constellation.

This script creates TLE data for 153 satellites in sun-synchronous orbit
matching the constellation parameters in the Nexus paper.
"""

from datetime import datetime
from sgp4.api import Satrec, WGS72
import numpy as np

def generate_constellation_tle(
    num_planes=13,
    sats_per_plane=11,
    altitude_km=500,
    inclination_deg=97.5,
    output_file='data/tle/planetscope.txt'
):
    """
    Generate TLE data for satellite constellation.
    
    Args:
        num_planes: Number of orbital planes
        sats_per_plane: Satellites per plane
        altitude_km: Orbital altitude (km)
        inclination_deg: Orbital inclination (degrees)
        output_file: Output file path
    """
    
    # Orbital parameters
    EARTH_RADIUS = 6378.137  # km (WGS84)
    
    # Semi-major axis
    a = EARTH_RADIUS + altitude_km
    
    # Mean motion (revs per day)
    # Using Kepler's third law: n = sqrt(GM/a^3)
    GM = 398600.4418  # km^3/s^2 (Earth's gravitational parameter)
    n_rad_per_sec = np.sqrt(GM / (a ** 3))
    n_rev_per_day = n_rad_per_sec * 86400 / (2 * np.pi)
    
    # Eccentricity (near-circular)
    eccentricity = 0.001
    
    # Argument of perigee (doesn't matter for circular orbits)
    arg_perigee_deg = 0.0
    
    # Reference epoch
    epoch = datetime(2024, 1, 1, 0, 0, 0)
    
    # Generate TLE for each satellite
    satellites = []
    sat_num = 40000  # Start satellite catalog number
    
    for plane_idx in range(num_planes):
        # RAAN (Right Ascension of Ascending Node) for this plane
        # Evenly space planes around Earth
        raan_deg = (360.0 / num_planes) * plane_idx
        
        for sat_idx in range(sats_per_plane):
            # Mean anomaly for this satellite
            # Evenly space satellites within plane
            mean_anomaly_deg = (360.0 / sats_per_plane) * sat_idx
            
            # Satellite name
            sat_name = f"NEXUS-{plane_idx:02d}-{sat_idx:02d}"
            
            # Create TLE
            # Note: We use a simplified approach here. For production,
            # you would use actual TLE format with checksums.
            
            # Line 1 format: 
            # 1 NNNNNC NNNNNAAA NNNNN.NNNNNNNN +.NNNNNNNN +NNNNN-N +NNNNN-N N NNNNN
            line1 = (
                f"1 {sat_num:5d}U 24001A   24001.00000000  .00000000  00000-0  00000-0 0  9999"
            )
            
            # Line 2 format:
            # 2 NNNNN NNN.NNNN NNN.NNNN NNNNNNN NNN.NNNN NNN.NNNN NN.NNNNNNNNNNNNNN
            line2 = (
                f"2 {sat_num:5d} {inclination_deg:8.4f} {raan_deg:8.4f} "
                f"{int(eccentricity * 1e7):07d} {arg_perigee_deg:8.4f} "
                f"{mean_anomaly_deg:8.4f} {n_rev_per_day:11.8f}    10"
            )
            
            satellites.append({
                'name': sat_name,
                'line1': line1,
                'line2': line2
            })
            
            sat_num += 1
    
    # Write to file
    with open(output_file, 'w') as f:
        for sat in satellites:
            f.write(sat['name'] + '\n')
            f.write(sat['line1'] + '\n')
            f.write(sat['line2'] + '\n')
    
    print(f"Generated TLE for {len(satellites)} satellites")
    print(f"Output: {output_file}")
    print(f"\nConstellation parameters:")
    print(f"  Planes: {num_planes}")
    print(f"  Sats/plane: {sats_per_plane}")
    print(f"  Altitude: {altitude_km} km")
    print(f"  Inclination: {inclination_deg}°")
    print(f"  Mean motion: {n_rev_per_day:.8f} rev/day")

if __name__ == "__main__":
    import os
    os.makedirs('data/tle', exist_ok=True)
    generate_constellation_tle()
