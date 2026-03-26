"""
Unit tests for hardware models.
"""

import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.hardware.battery import BatteryModel
from src.hardware.solar import SolarPanelModel
from src.hardware.thermal import ThermalModel
from src.hardware.compute import ComputeModel

def test_battery_charge():
    """Test battery charging."""
    battery = BatteryModel(capacity_wh=100, initial_soc=0.5)

    # Charge with 50W for 1 hour
    battery.charge(power_w=50, dt_seconds=3600)

    # Expected: 50Wh * 0.95 efficiency = 47.5Wh added
    # New SoC = 0.5 + 47.5/100 = 0.975
    assert abs(battery.get_soc() - 0.975) < 0.01

def test_battery_discharge_limit():
    """Test battery cannot discharge below critical level."""
    battery = BatteryModel(capacity_wh=100, initial_soc=0.20, critical_soc=0.15)

    # Try to discharge 10Wh (would go below 15%)
    success = battery.discharge(power_w=10, dt_seconds=3600)

    assert not success
    assert battery.get_soc() == 0.20  # Should not change

def test_battery_available_energy():
    """Test available energy calculation."""
    battery = BatteryModel(capacity_wh=100, initial_soc=0.50, critical_soc=0.15)

    available = battery.get_available_energy()

    # Available = (0.50 - 0.15) * 100 = 35 Wh
    assert abs(available - 35.0) < 0.1

def test_solar_eclipse():
    """Test solar panel in eclipse."""
    solar = SolarPanelModel(max_power_w=120)

    power = solar.get_power(sun_angle_deg=0, eclipse_fraction=1.0)

    assert power == 0.0

def test_solar_angle():
    """Test solar panel angle dependence."""
    # Use higher max_power to avoid clamping and test angle dependence
    solar = SolarPanelModel(area_m2=0.6, efficiency=0.30, max_power_w=300)

    # At 0° (perpendicular), should get maximum
    p0 = solar.get_power(sun_angle_deg=0, eclipse_fraction=0)

    # At 60°, should get ~50% (cos(60°) = 0.5)
    p60 = solar.get_power(sun_angle_deg=60, eclipse_fraction=0)

    assert p60 / p0 < 0.6  # Approximately halved
    assert p60 / p0 > 0.4

def test_solar_max_power():
    """Test solar panel maximum power clamping."""
    solar = SolarPanelModel(area_m2=0.6, efficiency=0.30, max_power_w=120)

    # At perfect angle, power should be clamped to max_power_w
    power = solar.get_power(sun_angle_deg=0, eclipse_fraction=0)

    assert power <= 120.0

def test_thermal_update():
    """Test thermal model temperature update."""
    thermal = ThermalModel(nominal_temp_c=60, ambient_temp_c=20)

    initial_temp = thermal.get_temp()

    # Apply high power dissipation (T_eq = 20 + 150*0.5 = 95°C > 60°C)
    thermal.update(power_dissipation_w=150, dt_seconds=10)

    # Temperature should increase
    assert thermal.get_temp() > initial_temp

def test_thermal_throttling():
    """Test thermal throttling detection."""
    thermal = ThermalModel(nominal_temp_c=60, max_temp_c=85)

    # Heat up the system with high power (T_eq = 20 + 200*0.5 = 120°C > 85°C)
    for _ in range(100):
        thermal.update(power_dissipation_w=200, dt_seconds=1)

    # Should eventually throttle
    assert thermal.is_throttling()

def test_compute_task_execution():
    """Test compute task execution."""
    compute = ComputeModel(max_tops=275, idle_power_w=7, max_power_w=40)

    # Execute a task
    result = compute.execute_task(ops_count=1e11, dt_seconds=1.0)

    assert result['completed'] is True
    assert result['power_w'] > 7  # Should be more than idle
    assert result['execution_time'] > 0

def test_compute_task_too_large():
    """Test compute task that's too large."""
    compute = ComputeModel(max_tops=275)

    # Task too large for time window
    result = compute.execute_task(ops_count=1e15, dt_seconds=1.0)

    assert result['completed'] is False

if __name__ == "__main__":
    pytest.main([__file__, '-v'])
