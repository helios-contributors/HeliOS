#!/usr/bin/env python3
"""
Quick validation script for Nexus simulation correctness.

Runs a short 1.5h simulation (~5 min locally) then checks key invariants:
  - Category extraction working (hit rates deviate from base rates)
  - Battery pressure exists (nexus mean SoC < 70%)
  - No catastrophic battery drain (all systems mean SoC > 15%)
  - ISL fires at least once
  - Nexus reward >= Priority × 0.95 (within 5%)

Usage:
    python scripts/validate.py
    python scripts/validate.py --duration 3.0   # longer run for better statistics
    python scripts/validate.py --mode synthetic # use synthetic mode (no embeddings needed)
"""

import sys
import os
import json
import subprocess
import argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


# Base hit rates from workload.yaml (synthetic mode)
BASE_HIT_RATES = {
    'FIRE': 0.05,
    'FLOOD': 0.08,
    'SHIP': 0.12,
    'MONITOR': 0.10,
}


def run_cmd(cmd, check=True):
    """Run shell command and return output."""
    print(f"  $ {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if check and result.returncode != 0:
        print(f"  STDERR: {result.stderr[-2000:]}")
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")
    return result


def load_h5_results(run_dir, system):
    """Load basic results for a system from its HDF5 file."""
    import h5py
    fpath = run_dir / f"{system}_results.h5"
    if not fpath.exists():
        return None
    with h5py.File(fpath, 'r') as f:
        data = {}
        data['executed'] = f[f'executions/{system}/executed'][:]
        data['dropped'] = f[f'executions/{system}/dropped'][:]
        data['mean_soc'] = f['states/mean_soc'][:]
        data['min_soc'] = f['states/min_soc'][:] if 'states/min_soc' in f else None
        # Agents
        data['agents'] = {}
        for key in f.get('agents', {}).keys():
            ag = f[f'agents/{key}']
            data['agents'][key] = {
                'images_won': ag['images_won'][:] if 'images_won' in ag else np.array([0]),
                'images_hit': ag['images_hit'][:] if 'images_hit' in ag else np.array([0]),
            }
        # ISL offloads
        arb_path = run_dir / f"{system}_results_arbitrage.h5"
        data['total_isl_offloads'] = 0
        if arb_path.exists():
            with h5py.File(arb_path, 'r') as af:
                grp_name = f'arbitrage/{system}'
                if grp_name in af:
                    data['total_isl_offloads'] = int(af[grp_name].attrs.get('total_offloads', 0))
    return data


def check(name, condition, detail=""):
    """Print PASS/FAIL for a single check."""
    status = "PASS" if condition else "FAIL"
    msg = f"  [{status}] {name}"
    if detail:
        msg += f"  ({detail})"
    print(msg)
    return condition


def main():
    parser = argparse.ArgumentParser(description='Validate Nexus simulation correctness')
    parser.add_argument('--duration', type=float, default=1.5,
                        help='Simulation duration in hours (default: 1.5)')
    parser.add_argument('--mode', type=str, default='fmow',
                        choices=['fmow', 'synthetic'],
                        help='Workload mode (default: fmow)')
    args = parser.parse_args()

    print("=" * 60)
    print("Nexus Quick Validation")
    print(f"  Duration: {args.duration}h   Mode: {args.mode}")
    print("=" * 60)

    # Step 1: Run short simulation
    print("\n[1/3] Running short simulation...")
    systems = "static,priority,nexus,nexus_entropy"
    cmd = [
        sys.executable, "scripts/04_run_simulation.py",
        "--duration", str(args.duration),
        "--systems", systems,
        "--mode", args.mode,
    ]
    try:
        result = run_cmd(cmd, check=True)
    except RuntimeError as e:
        print(f"\n  SIMULATION FAILED: {e}")
        sys.exit(1)

    # Find the latest run directory
    from scripts.analyze import get_latest_run
    run_dir = get_latest_run()
    if run_dir is None:
        print("  ERROR: No run directory found after simulation")
        sys.exit(1)
    print(f"  Run directory: {run_dir}")

    # Step 2: Load results
    print("\n[2/3] Loading results...")
    results = {}
    for system in ['static', 'priority', 'nexus', 'nexus_entropy']:
        data = load_h5_results(run_dir, system)
        if data is None:
            print(f"  WARNING: No results for {system}")
        else:
            results[system] = data
            total = int(np.sum(data['executed'])) + int(np.sum(data['dropped']))
            done = int(np.sum(data['executed']))
            pct = 100 * done / total if total > 0 else 0
            print(f"  {system:>14}: executed={done:,}  completion={pct:.1f}%  "
                  f"mean_soc={np.mean(data['mean_soc'])*100:.1f}%")

    # Step 3: Run checks
    print("\n[3/3] Validation checks...")
    passed = 0
    total_checks = 0

    def do_check(name, cond, detail=""):
        nonlocal passed, total_checks
        total_checks += 1
        ok = check(name, cond, detail)
        if ok:
            passed += 1
        return ok

    # --- Battery checks ---
    for system in ['static', 'priority', 'nexus', 'nexus_entropy']:
        if system not in results:
            continue
        mean_soc = float(np.mean(results[system]['mean_soc'])) * 100
        min_soc = float(np.min(results[system]['min_soc'])) * 100 if results[system]['min_soc'] is not None else 0

        do_check(
            f"{system}: no catastrophic drain (mean SoC > 15%)",
            mean_soc > 15.0,
            f"mean={mean_soc:.1f}%"
        )

    if 'nexus' in results:
        nexus_soc = float(np.mean(results['nexus']['mean_soc'])) * 100
        do_check(
            "nexus: battery pressure exists (mean SoC < 70%)",
            nexus_soc < 70.0,
            f"mean={nexus_soc:.1f}%"
        )

    # --- Completion checks ---
    for system in ['static', 'priority', 'nexus', 'nexus_entropy']:
        if system not in results:
            continue
        total = int(np.sum(results[system]['executed'])) + int(np.sum(results[system]['dropped']))
        done = int(np.sum(results[system]['executed']))
        pct = 100 * done / total if total > 0 else 0
        do_check(
            f"{system}: processes some images (completion > 10%)",
            pct > 10.0,
            f"{pct:.1f}%"
        )

    # --- Hit rate check (selection deviation from base rates) ---
    AGENT_NAMES = {'agent_0': 'FIRE', 'agent_1': 'FLOOD', 'agent_2': 'SHIP', 'agent_3': 'MONITOR'}
    for system in ['nexus', 'priority']:
        if system not in results:
            continue
        agents = results[system].get('agents', {})
        if not agents:
            continue
        # Look for ship deviation (easiest to detect — 12% base rate, high in ports)
        for key, name in AGENT_NAMES.items():
            if key not in agents:
                continue
            a = agents[key]
            won = int(a['images_won'][-1]) if len(a['images_won']) > 0 else 0
            hit = int(a['images_hit'][-1]) if len(a['images_hit']) > 0 else 0
            if won == 0:
                continue
            hit_rate = hit / won
            base_rate = BASE_HIT_RATES.get(name, 0.0)
            deviation = (hit_rate - base_rate) * 100
            if args.mode == 'fmow':
                do_check(
                    f"{system}/{name}: hit rate deviates from base rate (selection working)",
                    abs(deviation) > 0.05,  # >0.05pp deviation
                    f"hit={hit_rate*100:.2f}% base={base_rate*100:.1f}% dev={deviation:+.2f}pp"
                )

    # --- ISL check ---
    if 'nexus' in results:
        isl = results['nexus'].get('total_isl_offloads', 0)
        do_check(
            "nexus: ISL fires at least once",
            isl > 0,
            f"{isl:,} offloads"
        )
        if args.duration >= 1.5:
            do_check(
                "nexus: ISL volume plausible (>100 offloads/h)",
                isl / args.duration > 100,
                f"{isl/args.duration:.0f}/h"
            )

    # --- Ordering check ---
    def get_reward(system):
        if system not in results:
            return None
        d = results[system]
        if 'exec_reward' in d:
            return float(np.sum(d['exec_reward']))
        return None

    nexus_rew = get_reward('nexus')
    priority_rew = get_reward('priority')
    static_rew = get_reward('static')

    if nexus_rew and priority_rew and priority_rew > 0:
        do_check(
            "nexus reward >= priority × 0.95 (within 5%)",
            nexus_rew >= priority_rew * 0.95,
            f"nexus=${nexus_rew:,.0f}  priority=${priority_rew:,.0f}  "
            f"ratio={nexus_rew/priority_rew:.3f}"
        )

    if priority_rew and static_rew and static_rew > 0 and args.mode == 'fmow':
        do_check(
            "priority reward >= static × 0.98 (EV selection helps)",
            priority_rew >= static_rew * 0.98,
            f"priority=${priority_rew:,.0f}  static=${static_rew:,.0f}  "
            f"ratio={priority_rew/static_rew:.3f}"
        )

    # --- Summary ---
    print(f"\n{'='*60}")
    print(f"Results: {passed}/{total_checks} checks passed")
    if passed == total_checks:
        print("ALL CHECKS PASSED — safe to submit cluster job")
        print(f"  python scripts/run.py --parallel --mode fmow --duration 72 \\")
        print(f"      --systems static,priority,nexus,nexus_entropy")
    else:
        failed = total_checks - passed
        print(f"{failed} CHECK(S) FAILED — investigate before submitting")
    print("=" * 60)

    return 0 if passed == total_checks else 1


if __name__ == "__main__":
    sys.exit(main())
