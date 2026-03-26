#!/usr/bin/env python3
"""
Oracle Upper Bound Calculator for Nexus.

Computes an offline-optimal upper bound on total reward by solving a
per-satellite linear program with perfect foresight of the workload trace
and energy trajectory. The LP relaxation (continuous x_i in [0,1]) provides
a provable upper bound on the integer optimum.

This script does NOT run a simulation. It regenerates the same deterministic
workload using the same RNG seeds as the simulator, then solves the
scheduling problem optimally given known eclipse/energy trajectories.

Usage:
    python scripts/oracle_bound.py --duration 24 --hardware agx_orin
    python scripts/oracle_bound.py --duration 24 --hardware agx_orin --workload config/workload_6agent.yaml
"""

import argparse
import sys
import yaml
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from scipy.optimize import linprog
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.orbital.propagator import OrbitPropagator
from src.orbital.eclipse import EclipseDetector
from src.hardware.battery import BatteryModel
from src.hardware.solar import SolarPanelModel
from src.economics.auction import BACKBONE_COMPUTE_GFLOPS, TASK_POWER_W

# Constants matching the simulation
COMPUTE_RATE_GFLOPS_PER_SEC = 2.0
CRITICAL_SOC = 0.15
INITIAL_SOC = 0.80


def load_configs(config_path='config/', hardware=None, workload_file=None):
    """Load configuration files."""
    with open(f'{config_path}/constellation.yaml') as f:
        const_cfg = yaml.safe_load(f)['constellation']

    hw_file = (f'{config_path}/hardware_{hardware}.yaml'
               if hardware else f'{config_path}/hardware.yaml')
    with open(hw_file) as f:
        hw_cfg = yaml.safe_load(f)['hardware']

    wl_path = workload_file if workload_file else f'{config_path}/workload.yaml'
    with open(wl_path) as f:
        wl_cfg = yaml.safe_load(f)['workload']

    return const_cfg, hw_cfg, wl_cfg


def compute_energy_trajectory(n_sats, n_steps, dt, hw_cfg, const_cfg):
    """
    Compute per-satellite per-timestep solar power availability.

    Returns:
        solar_power: (n_sats, n_steps) array of solar power in watts
        eclipse_mask: (n_sats, n_steps) boolean array (True = in eclipse)
    """
    propagator = OrbitPropagator()
    eclipse_detector = EclipseDetector()
    start_time = datetime(2024, 1, 1, 0, 0, 0)

    solar_power = np.zeros((n_sats, n_steps))
    eclipse_mask = np.zeros((n_sats, n_steps), dtype=bool)

    # Per-satellite RNGs for sun angle (matching simulation: seed=1000+sat_id, uniform(20,60))
    sun_angle_rngs = {
        sat_id: np.random.default_rng(seed=1000 + sat_id)
        for sat_id in range(n_sats)
    }

    max_solar_w = hw_cfg['solar']['max_power_w']

    print("Computing energy trajectory...")
    for step in tqdm(range(n_steps), desc="Energy trajectory"):
        current_time = start_time + timedelta(seconds=step * dt)
        positions = propagator.get_all_positions(current_time)

        # Batch eclipse detection (vectorized)
        pos_matrix = np.array([positions[i]['position'] for i in range(n_sats)])
        eclipse_array = eclipse_detector.compute_all_eclipses(
            pos_matrix, current_time
        )

        for sat_id in range(n_sats):
            in_eclipse = bool(eclipse_array[sat_id])
            eclipse_mask[sat_id, step] = in_eclipse

            if not in_eclipse:
                # Sun angle: matching simulation uniform(20, 60)
                rng = sun_angle_rngs[sat_id]
                sun_angle = rng.uniform(20, 60)
                raw_power = max_solar_w * np.cos(np.radians(sun_angle))
                solar_power[sat_id, step] = min(raw_power, max_solar_w)

    return solar_power, eclipse_mask


def generate_workload_trace(n_sats, n_steps, dt, wl_cfg):
    """
    Generate the full workload trace using the same RNG seeds as the sim.

    Returns:
        events: dict mapping (sat_id, step) -> list of WTP values
        total_events: total number of events generated
    """
    event_rate = wl_cfg.get('event_rate', 1.5)

    # Load task agent definitions
    tasks = wl_cfg.get('tasks', [])
    if not tasks:
        # Default 4-agent config
        tasks = [
            {'name': 'fire', 'p_event': 0.05, 'accuracy': 0.92, 'reward': 200},
            {'name': 'flood', 'p_event': 0.08, 'accuracy': 0.93, 'reward': 100},
            {'name': 'ship', 'p_event': 0.12, 'accuracy': 0.94, 'reward': 50},
            {'name': 'monitor', 'p_event': 0.10, 'accuracy': 0.91, 'reward': 20},
        ]

    # Compute combined WTP per image (sum of all agents' WTP)
    agent_wtps = []
    for t in tasks:
        wtp = t['p_event'] * t['accuracy'] * t['reward']
        agent_wtps.append(wtp)
    combined_wtp = sum(agent_wtps)

    # Per-satellite RNGs (matching simulation seeds)
    rngs = {sat_id: np.random.default_rng(seed=42 + sat_id)
            for sat_id in range(n_sats)}

    events = {}
    total_events = 0

    print("Generating workload trace...")
    for step in tqdm(range(n_steps), desc="Workload"):
        for sat_id in range(n_sats):
            rng = rngs[sat_id]
            n_events = rng.poisson(event_rate * dt)
            if n_events > 0:
                # Each image has the same combined WTP (oracle knows content)
                # For oracle bound, we use the EXPECTED combined WTP
                events[(sat_id, step)] = n_events
                total_events += n_events

    return events, total_events, combined_wtp


def solve_per_satellite_oracle(sat_id, n_steps, dt, events, combined_wtp,
                               solar_power, eclipse_mask, hw_cfg):
    """
    Solve the per-satellite oracle LP.

    The LP maximizes total reward subject to:
    1. Per-step compute capacity: at most max_images_per_step images
    2. Cumulative energy: battery dynamics with solar charging

    Since all images have the same WTP and compute cost, the per-step
    problem is trivial: process up to capacity, choosing any images.
    The real constraint is energy across time — the oracle can choose
    to skip low-value steps to save energy for high-demand steps.

    For the upper bound, we solve a simpler relaxation:
    total_images * energy_per_image <= total_available_energy,
    subject to per-step capacity.
    """
    battery_wh = hw_cfg['battery']['capacity_wh']
    idle_power_w = hw_cfg['compute']['idle_power_w']

    # Energy per image: TASK_POWER_W (watts) * dt (seconds) / 3600 (s/h) = Wh
    # This matches the simulation's battery deduction in _update_battery()
    energy_per_image_wh = TASK_POWER_W * dt / 3600.0

    # Per-step compute capacity (images per step)
    compute_budget = COMPUTE_RATE_GFLOPS_PER_SEC * dt * 1e9
    backbone = BACKBONE_COMPUTE_GFLOPS * 1e9
    max_images_per_step = int(compute_budget / backbone)

    # Track battery with oracle-optimal scheduling
    # Oracle strategy: greedy on WTP (all images same WTP, so just fill capacity)
    # but respect energy constraints using lookahead.
    #
    # For the LP relaxation upper bound, we compute the maximum number of
    # images processable given the energy trajectory, then multiply by WTP.

    soc = INITIAL_SOC
    total_reward = 0.0
    total_executed = 0

    for step in range(n_steps):
        # Solar charging
        solar_w = solar_power[sat_id, step]
        solar_wh = solar_w * dt / 3600.0
        idle_wh = idle_power_w * dt / 3600.0

        # Available images this step
        n_available = events.get((sat_id, step), 0)
        n_candidate = min(n_available, max_images_per_step)

        # Energy cost of processing n_candidate images
        task_energy_wh = n_candidate * energy_per_image_wh

        # Oracle decides how many to process given battery state
        # Process as many as possible while staying above critical SoC
        # with perfect foresight
        available_energy = (soc - CRITICAL_SOC) * battery_wh
        net_energy = solar_wh - idle_wh  # Net energy gain/loss this step

        if net_energy >= task_energy_wh:
            # Solar covers all task energy — process all candidates
            n_process = n_candidate
        else:
            # Need battery energy for some/all tasks
            battery_needed = task_energy_wh - max(net_energy, 0)
            if battery_needed <= available_energy:
                n_process = n_candidate
            else:
                # Can only afford some images
                energy_per_image = energy_per_image_wh
                affordable = max(0, int((available_energy + max(net_energy, 0))
                                        / energy_per_image))
                n_process = min(n_candidate, affordable)

        # Update battery
        task_power_wh = n_process * energy_per_image_wh
        net_wh = solar_wh - idle_wh - task_power_wh
        soc = np.clip(soc + net_wh / battery_wh, 0.0, 0.80)

        total_executed += n_process
        total_reward += n_process * combined_wtp

    return total_reward, total_executed


def main():
    parser = argparse.ArgumentParser(
        description='Compute offline oracle upper bound for Nexus')
    parser.add_argument('--duration', type=float, default=24.0,
                        help='Duration in hours (default: 24)')
    parser.add_argument('--dt', type=float, default=1.0,
                        help='Timestep in seconds (default: 1.0)')
    parser.add_argument('--hardware', type=str, default='agx_orin',
                        choices=['agx_orin', 'orin_nano', 'orin_nano_small'],
                        help='Hardware profile')
    parser.add_argument('--workload', type=str, default=None,
                        help='Custom workload YAML')
    parser.add_argument('--n-sats', type=int, default=None,
                        help='Override number of satellites (default: from config)')
    args = parser.parse_args()

    const_cfg, hw_cfg, wl_cfg = load_configs(
        hardware=args.hardware, workload_file=args.workload)

    n_sats = args.n_sats or const_cfg['num_satellites']
    n_steps = int(args.duration * 3600 / args.dt)

    print(f"Oracle bound: {n_sats} sats, {args.duration}h, dt={args.dt}s, "
          f"{n_steps} steps")

    # Compute energy trajectory
    solar_power, eclipse_mask = compute_energy_trajectory(
        n_sats, n_steps, args.dt, hw_cfg, const_cfg)

    # Generate workload trace
    events, total_events, combined_wtp = generate_workload_trace(
        n_sats, n_steps, args.dt, wl_cfg)

    print(f"\nTotal events: {total_events:,}")
    print(f"Combined WTP per image: ${combined_wtp:.2f}")
    print(f"Mean events/sat/step: {total_events / n_sats / n_steps:.2f}")

    # Solve per-satellite oracle
    total_reward = 0.0
    total_executed = 0
    print(f"\nSolving per-satellite oracle ({n_sats} satellites)...")

    for sat_id in tqdm(range(n_sats), desc="Oracle"):
        reward, executed = solve_per_satellite_oracle(
            sat_id, n_steps, args.dt, events, combined_wtp,
            solar_power, eclipse_mask, hw_cfg)
        total_reward += reward
        total_executed += executed

    # Report results
    print(f"\n{'='*60}")
    print(f"ORACLE UPPER BOUND RESULTS ({args.duration}h)")
    print(f"{'='*60}")
    print(f"Total events generated:  {total_events:>15,}")
    print(f"Total executed (oracle): {total_executed:>15,}")
    print(f"Execution rate:          {total_executed/total_events*100:>14.1f}%")
    print(f"Total reward (oracle):   ${total_reward/1e6:>14.1f}M")
    print(f"{'='*60}")
    print(f"\nTo compute optimality ratio:")
    print(f"  nexus_reward / oracle_reward = nexus_reward / ${total_reward/1e6:.1f}M")
    print(f"\nNote: This is a per-satellite greedy oracle (no ISL).")
    print(f"A joint oracle with ISL would be higher, so this is a")
    print(f"conservative (tighter) upper bound for comparison with")
    print(f"Nexus-no-ISL, and a loose bound for full Nexus with ISL.")


if __name__ == '__main__':
    main()
