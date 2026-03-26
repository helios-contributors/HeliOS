#!/usr/bin/env python3
"""
Consolidated analysis script for Nexus simulation results.

Generates all figures and metrics from a single entry point.
Merges functionality from: 05_analyze_results, 06_analyze_auctions,
07_debug_budget, 09_analyze_arbitrage.

Usage:
    python scripts/analyze.py                  # Analyze latest run
    python scripts/analyze.py --run run_001    # Analyze specific run
    python scripts/analyze.py --list-runs      # List available runs
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import argparse
import json
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter

from src.metrics.arbitrage_logger import load_arbitrage_metrics

# Auction outcome codes (must match src/metrics/logger.py)
OUTCOME_EMPTY = 0
OUTCOME_PRICED_OUT = 1
OUTCOME_RESOURCE_LIMITED = 2
OUTCOME_SUCCESSFUL = 3

OUTCOME_LABELS = {
    OUTCOME_EMPTY: 'Empty (no events)',
    OUTCOME_PRICED_OUT: 'Priced out',
    OUTCOME_RESOURCE_LIMITED: 'Resource limited',
    OUTCOME_SUCCESSFUL: 'Successful',
}

AGENT_NAMES = {
    'agent_0': 'FIRE',
    'agent_1': 'FLOOD',
    'agent_2': 'SHIP',
    'agent_3': 'MONITOR',
}

AGENT_COLORS = {
    'agent_0': '#D62828',
    'agent_1': '#2E86AB',
    'agent_2': '#F18F01',
    'agent_3': '#888888',
}

SYSTEM_COLORS = {
    'static':             '#1f77b4',
    'priority':           '#ff7f0e',
    'esa':                '#bcbd22',
    'phoenix':            '#7f7f7f',
    'nexus':              '#2ca02c',
    'nexus_entropy':      '#d62728',
    'nexus_no_arb':       '#8c564b',
    'nexus_noisy_priors': '#17becf',
    'nexus_blind':        '#e377c2',
    'flat':               '#9467bd',
}
SYSTEM_LABELS = {
    'static':             'Static',
    'priority':           'Priority',
    'esa':                'ESA (Lyapunov)',
    'phoenix':            'Phoenix',
    'nexus':              'Nexus',
    'nexus_entropy':      'Nexus+Entropy',
    'nexus_no_arb':       'Nexus (No ISL)',
    'nexus_noisy_priors': 'Nexus (Noisy Priors)',
    'nexus_blind':        'Nexus (Blind)',
    'flat':               'Flat',
}
SYSTEM_ORDER = ['static', 'priority', 'esa', 'phoenix', 'flat', 'nexus_no_arb', 'nexus_blind', 'nexus', 'nexus_noisy_priors', 'nexus_entropy']

# Maps current display name → internal HDF5 group name, for runs completed before a rename.
SYSTEM_ALIASES = {
    'nexus_noisy_priors': 'nexus_hinted',
}

# Synthetic-mode base detection rates (used as fallback when Static not available)
AGENT_BASE_RATES = {
    'agent_0': 5.0,   # fire
    'agent_1': 8.0,   # flood
    'agent_2': 12.0,  # ship
    'agent_3': 10.0,  # monitor
}

# WTP per agent (determines staggered dropout order)
AGENT_WTPS = {
    'agent_0': 10,   # fire
    'agent_1':  8,   # flood
    'agent_2':  6,   # ship
    'agent_3':  2,   # monitor
}

RESULTS_DIR = Path("results")
RAW_DIR = RESULTS_DIR / "raw"
FIG_DIR = RESULTS_DIR / "figures"
PROC_DIR = RESULTS_DIR / "processed"

# Max points to load for time-series and distribution plots.
# Prevents OOM: nexus HDF5s are ~15 GB (37M per-step entries per array).
_MAX_PLOT_PTS = 50_000

# Physical constants for collective metrics
_ENERGY_PER_IMAGE_WH = 0.05    # Wh per backbone inference (TASK_ENERGY in auction.py)
_CRITICAL_SOC        = 0.15    # Hard battery floor (matches PricingEngine critical_soc)
_ORBIT_PERIOD_S      = 5640.0  # ~94-min LEO orbit in seconds


def _sample_ds(ds, max_pts=_MAX_PLOT_PTS):
    """Return at most max_pts evenly-spaced elements from an HDF5 dataset."""
    n = len(ds)
    if n == 0:
        return ds[:]
    stride = max(1, n // max_pts)
    return ds[::stride]


def _sum_ds(ds, chunk_size=200_000):
    """Sum a large HDF5 dataset in chunks — never loads the full array."""
    n = len(ds)
    total = 0.0
    for i in range(0, n, chunk_size):
        total += float(np.sum(ds[i: i + chunk_size]))
    return total


def _mean_ds(ds, chunk_size=200_000):
    """Mean of a large HDF5 dataset in chunks."""
    n = len(ds)
    if n == 0:
        return 0.0
    total = 0.0
    for i in range(0, n, chunk_size):
        total += float(np.sum(ds[i: i + chunk_size]))
    return total / n


# ---------------------------------------------------------------------------
# Run management helpers
# ---------------------------------------------------------------------------

def list_runs():
    """List all available simulation runs."""
    runs_dir = RAW_DIR
    if not runs_dir.exists():
        return []

    runs = []
    for path in runs_dir.iterdir():
        if path.is_dir():
            metadata_file = path / 'run_metadata.json'
            if metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                runs.append({
                    'run_id': path.name,
                    'path': path,
                    'metadata': metadata
                })

    # Sort by timestamp (newest first)
    runs.sort(key=lambda x: x['run_id'], reverse=True)
    return runs


def get_latest_run():
    """Get the latest simulation run directory."""
    runs = list_runs()
    if not runs:
        return None
    return runs[0]['path']


def get_run_dir(run_id=None):
    """Get run directory by ID or return latest.

    Args:
        run_id: Run identifier (e.g., 'run_20260216_143022') or None for latest

    Returns:
        Path object or None if not found
    """
    if run_id is None:
        return get_latest_run()

    run_path = RAW_DIR / run_id
    if run_path.exists() and run_path.is_dir():
        return run_path

    return None


def print_available_runs():
    """Print formatted list of available runs."""
    runs = list_runs()
    if not runs:
        print("No simulation runs found in results/raw/")
        return

    print(f"\n{'='*80}")
    print("Available Simulation Runs:")
    print(f"{'='*80}")

    for run in runs:
        meta = run['metadata']
        print(f"\n  Run ID: {run['run_id']}")
        if meta.get('run_name'):
            print(f"    Name: {meta['run_name']}")
        print(f"    Timestamp: {meta.get('timestamp', 'unknown')}")
        print(f"    Systems: {', '.join(meta.get('systems', []))}")
        print(f"    Duration: {meta.get('duration_hours', 'unknown')}h")
        print(f"    Mode: {meta.get('mode', 'unknown')}")

    print(f"\n{'='*80}\n")


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_results(system, run_dir=None):
    """Load simulation results for a system from HDF5.

    Args:
        system: System name (e.g., 'nexus', 'static')
        run_dir: Path to run directory (defaults to results/raw/)

    Returns:
        dict: Loaded data or None if not found
    """
    if run_dir is None:
        run_dir = RAW_DIR

    filepath = run_dir / f"{system}_results.h5"
    if not filepath.exists():
        print(f"  Warning: {filepath} not found, skipping {system}")
        return None
    try:
        with h5py.File(filepath, 'r') as _test:
            pass
    except OSError as e:
        print(f"  Warning: {filepath} is corrupted ({e}), skipping {system}")
        return None

    # Internal HDF5 group name may differ from the display name (e.g. after a rename).
    # Check whether the alias key actually exists in the file; fall back to the direct
    # system name for runs where no rename occurred (e.g. run_20260225_200718 where
    # nexus_noisy_priors is stored directly, not as nexus_hinted).
    alias = SYSTEM_ALIASES.get(system, system)
    with h5py.File(filepath, 'r') as f_check:
        hdf5_key = alias if f'executions/{alias}' in f_check else system

    with h5py.File(filepath, 'r') as f:
        # --- Execution counts ---
        # Use chunked sums for totals (never loads full 297 MB array into memory).
        # Keep sampled arrays only for the cumulative throughput plot.
        exec_ds = f[f'executions/{hdf5_key}/executed']
        drop_ds = f[f'executions/{hdf5_key}/dropped']
        exec_stride = max(1, len(exec_ds) // _MAX_PLOT_PTS)
        data = {
            'executed':       exec_ds[::exec_stride],   # sampled for plot
            'dropped':        drop_ds[::exec_stride],   # sampled for plot
            'executed_total': int(_sum_ds(exec_ds)),    # exact total for metrics
            'dropped_total':  int(_sum_ds(drop_ds)),    # exact total for metrics
            '_exec_stride':   exec_stride,
        }

        if f'executions/{hdf5_key}/reward' in f:
            rew_ds = f[f'executions/{hdf5_key}/reward']
            data['exec_reward_total'] = float(_sum_ds(rew_ds))  # exact total
            # Keep sampled version in case downstream code iterates over it
            data['exec_reward'] = rew_ds[::exec_stride]

        # State snapshots (~4320 entries — already tiny, load in full)
        data['times']     = f['states/times'][:]
        data['mean_soc']  = f['states/mean_soc'][:]
        data['std_soc']   = f['states/std_soc'][:]
        data['min_soc']   = f['states/min_soc'][:]   if 'states/min_soc'   in f else None
        data['mean_temp'] = f['states/mean_temp'][:] if 'states/mean_temp' in f else None
        data['max_temp']  = f['states/max_temp'][:]  if 'states/max_temp'  in f else None

        # --- Economic metrics (Nexus only) ---
        # All per-cycle arrays are 37 M entries (297 MB each).
        # Use chunked helpers for scalar totals; store only sampled arrays for plots.
        data['economics'] = None
        econ_key = f'economics/{hdf5_key}'
        if econ_key in f:
            eg = f[econ_key]
            data['economics'] = {
                'revenue_total':     float(_sum_ds(eg['revenue'])),
                'spot_price_mean':   float(_mean_ds(eg['spot_price'])),
                'num_winners_total': int(_sum_ds(eg['num_winners'])),
                'num_losers_total':  int(_sum_ds(eg['num_losers'])),
                'revenue':     _sample_ds(eg['revenue']),
                'spot_price':  _sample_ds(eg['spot_price']),
                'num_winners': _sample_ds(eg['num_winners']),
                'num_losers':  _sample_ds(eg['num_losers']),
            }
            if 'reward' in eg:
                data['economics']['reward_total'] = float(_sum_ds(eg['reward']))
                data['economics']['reward'] = _sample_ds(eg['reward'])

        # --- Auction metrics ---
        # Per-cycle arrays: 37 M entries × 297 MB each.
        # Flat event arrays (winner_wtps, loser_wtps, entropy_*): 70–308 M entries.
        # ALL sampled — these are only used for plotting, not for exact totals.
        data['auctions'] = None
        auc_key = f'auctions/{hdf5_key}'
        if auc_key in f:
            grp = f[auc_key]
            stride = max(1, len(grp['num_bids']) // _MAX_PLOT_PTS)
            data['auctions'] = {
                '_sample_stride':  stride,
                'num_bids':        _sample_ds(grp['num_bids']),
                'auction_success': _sample_ds(grp['auction_success']),
                'spot_price':      _sample_ds(grp['spot_price']),
                'battery_soc':     _sample_ds(grp['battery_soc']),
                'temp_c':          _sample_ds(grp['temp_c']),
                'offloaded':       _sample_ds(grp['offloaded']),
            }
            # Only load arrays that are actually used by the current plot functions.
            # winner_wtps, loser_wtps, entropy_*, retry_ages, expiry_ages are 70-308 M entries
            # each; strided HDF5 reads on them require 50 K random file seeks → 370 s load time.
            # They are no longer used by any plot, so we skip them entirely.
            for key in ['auction_outcome', 'num_events', 'reward',
                        'f_batt', 'f_thermal', 'f_queue',
                        'deferred_age_mean', 'deferred_age_max', 'deferred_age_p95']:
                if key in grp:
                    data['auctions'][key] = _sample_ds(grp[key])

        # Agent profit history (~4320 entries — already tiny, load in full)
        data['agents'] = None
        if 'agents' in f:
            data['agents'] = {}
            for agent_key in f['agents']:
                ag = f['agents'][agent_key]
                data['agents'][agent_key] = {
                    'total_reward': ag['total_reward'][:],
                    'total_cost':   ag['total_cost'][:],
                    'net_profit':   ag['net_profit'][:],
                    'images_won':   ag['images_won'][:],
                    'images_hit':   ag['images_hit'][:],
                }
                for key in ['rejection_count', 'total_wait_time', 'max_wait_time']:
                    if key in ag:
                        data['agents'][agent_key][key] = ag[key][:]
                # Model tier counts (available from new runs with tier tracking)
                for tier in ['light', 'standard', 'heavy']:
                    tk = f'tier_{tier}'
                    if tk in ag:
                        data['agents'][agent_key][tk] = ag[tk][:]

    return data


def _get_total_duration_h(data):
    """Derive total simulation duration in hours from state timestamps."""
    times = data['times']
    if len(times) >= 2:
        state_dt = (times[-1] - times[0]) / (len(times) - 1)
        return (times[-1] - times[0] + state_dt) / 3600
    return 1.0


def _time_axis(data, n_points):
    """Build a time axis (hours) with n_points matching an array."""
    total_h = _get_total_duration_h(data)
    return np.linspace(0, total_h, n_points)


def _sample_indices(n, max_pts=200):
    """Down-sample indices for readable plots."""
    rate = max(1, n // max_pts)
    return np.arange(0, n, rate)


def _gini(x):
    """Gini coefficient of array x.  0 = perfectly equal, 1 = maximally concentrated."""
    x = np.asarray(x, dtype=float)
    if x.sum() == 0:
        return 0.0
    x = np.sort(x)
    n = len(x)
    idx = np.arange(1, n + 1)
    return float((2 * np.sum(idx * x) / (n * x.sum())) - (n + 1) / n)


def _load_per_sat_reward_gini(filepath, hdf5_key, n_sats=143):
    """Compute per-satellite total reward Gini from HDF5 executions group.

    Reads sat_ids and reward in 2M-row chunks (avoids 37M-row OOM) and uses
    np.add.at for efficient per-satellite accumulation.

    Returns:
        float Gini coefficient, or None if sat_ids not present in this HDF5.
    """
    per_sat = np.zeros(n_sats, dtype=np.float64)
    chunk = 2_000_000
    try:
        with h5py.File(str(filepath), 'r') as f:
            grp = f[f'executions/{hdf5_key}']
            if 'sat_ids' not in grp or 'reward' not in grp:
                return None
            n = len(grp['sat_ids'])
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                sids = grp['sat_ids'][start:end].astype(int)
                rwds = grp['reward'][start:end].astype(np.float64)
                valid = (sids >= 0) & (sids < n_sats)
                np.add.at(per_sat, sids[valid], rwds[valid])
    except Exception as e:
        print(f"    [gini] Could not read {filepath}: {e}")
        return None
    return _gini(per_sat)


# ---------------------------------------------------------------------------
# Section 1: Hardware plots (battery, thermal)
# ---------------------------------------------------------------------------

def plot_battery_evolution(datasets):
    """Plot battery SoC over time — all systems overlaid for direct comparison."""
    available = [s for s in SYSTEM_ORDER if s in datasets]
    if not available:
        print("  No battery data available")
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    for system in available:
        d = datasets[system]
        t_h = (d['times'] - d['times'][0]) / 3600
        color = SYSTEM_COLORS.get(system, 'gray')
        label = SYSTEM_LABELS.get(system, system)
        final_soc = d['mean_soc'][-1] * 100
        steady = np.mean(d['mean_soc'][-len(d['mean_soc'])//4:]) * 100
        ax.plot(t_h, d['mean_soc'] * 100, lw=2, color=color,
                label=f'{label}  (steady ~{steady:.0f}%)')
        ax.fill_between(t_h,
                        np.clip((d['mean_soc'] - d['std_soc']) * 100, 0, 100),
                        np.clip((d['mean_soc'] + d['std_soc']) * 100, 0, 100),
                        alpha=0.12, color=color)

    ax.set_xlabel('Time (hours)', fontsize=12)
    ax.set_ylabel('Battery SoC (%)', fontsize=12)
    ax.set_title('Battery State of Charge — All Systems', fontsize=13, fontweight='bold')
    ax.set_ylim(0, 102)
    ax.set_xlim(left=0)
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'battery_evolution.pdf', dpi=300)
    print(f"  Saved battery_evolution.pdf ({len(available)} systems)")


def plot_thermal_evolution(datasets):
    """Plot temperature evolution for all available systems."""
    all_modes = ['static', 'priority', 'flat', 'nexus_no_arb', 'nexus_blind', 'nexus', 'nexus_noisy_priors', 'nexus_entropy']
    # Filter to only loaded systems with thermal data
    available = [s for s in all_modes if s in datasets and datasets[s]['mean_temp'] is not None]

    if not available:
        print("  No thermal data available")
        return

    n_systems = len(available)
    fig, axes = plt.subplots(1, n_systems, figsize=(5 * n_systems, 4), sharey=True)
    if n_systems == 1:
        axes = [axes]

    for i, system in enumerate(available):
        ax = axes[i]
        d = datasets[system]
        t_h = (d['times'] - d['times'][0]) / 3600
        ax.plot(t_h, d['mean_temp'], label='Mean', linewidth=2, color='red')
        ax.plot(t_h, d['max_temp'], label='Max', linewidth=1, ls='--', color='darkred')
        ax.axhline(85, color='orange', ls=':', label='Warning 85C')
        ax.axhline(100, color='red', ls=':', label='Critical 100C')
        ax.set_xlabel('Time (hours)')
        ax.grid(True, alpha=0.3)
        ax.set_title(f'{system.replace("_", " ").title()}')
        if i == 0:
            ax.set_ylabel('Temperature (C)')

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'thermal_evolution.pdf', dpi=300)
    print(f"  Saved thermal_evolution.pdf ({n_systems} systems)")


# ---------------------------------------------------------------------------
# Section 2: Task throughput
# ---------------------------------------------------------------------------

def plot_task_throughput(datasets):
    """Plot cumulative task completion over time for all systems."""
    fig, ax = plt.subplots(figsize=(10, 5))

    finals = {}
    for system in SYSTEM_ORDER:
        if system not in datasets:
            continue
        d = datasets[system]
        stride = d.get('_exec_stride', 1)
        cumul = np.cumsum(d['executed']) * stride
        t_h = _time_axis(d, len(cumul))
        idx = _sample_indices(len(cumul))
        color = SYSTEM_COLORS.get(system, 'gray')
        label = SYSTEM_LABELS.get(system, system)
        ax.plot(t_h[idx], cumul[idx], label=label, linewidth=2, color=color)
        finals[system] = (t_h[idx[-1]], cumul[idx[-1]])

    # Annotate final counts and % above static
    static_final = finals.get('static', (None, None))[1]
    for system, (tx, cy) in finals.items():
        if tx is None:
            continue
        total_m = cy / 1e6
        pct = f'+{(cy / static_final - 1) * 100:.0f}%' if static_final and system != 'static' else ''
        ax.annotate(f'{total_m:.1f}M {pct}',
                    xy=(tx, cy), xytext=(4, 0), textcoords='offset points',
                    fontsize=8, color=SYSTEM_COLORS.get(system, 'gray'),
                    va='center')

    ax.set_xlabel('Time (hours)', fontsize=12)
    ax.set_ylabel('Cumulative Images Processed', fontsize=12)
    ax.set_title('Task Execution Throughput', fontsize=13, fontweight='bold')
    ax.set_xlim(left=0)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'task_throughput.pdf', dpi=300)
    print("  Saved task_throughput.pdf")


# ---------------------------------------------------------------------------
# Section 3: Nexus economics (revenue, spot price, market clearing)
# ---------------------------------------------------------------------------

def plot_nexus_economics(nexus_data):
    """Plot Nexus economic metrics — reorganised around spot-price dynamics."""
    econ = nexus_data['economics']
    if econ is None:
        print("  No economic data for Nexus, skipping economics plot")
        return

    n = len(econ['revenue'])
    t_h_full = _time_axis(nexus_data, n)      # full 50K time axis
    idx = _sample_indices(n)                   # 200-pt downsampled indices for line plots

    fig = plt.figure(figsize=(14, 9))
    fig.suptitle('Nexus Market Dynamics', fontsize=14, fontweight='bold')

    # ── Top row: spot price (wide) ──────────────────────────────────────────
    ax_sp = fig.add_subplot(2, 1, 1)
    ax_sp.plot(t_h_full[idx], econ['spot_price'][idx], lw=0.8, color='#2E4057', alpha=0.85)
    # Shade eclipse/stress periods using the FULL 50K-point array.
    # Using only the 200-pt subsample misses narrow spikes (<21 min wide per point).
    spike_mask_full = econ['spot_price'] > 100
    ax_top = float(np.max(econ['spot_price']))
    ax_sp.fill_between(t_h_full, 0, ax_top,
                       where=spike_mask_full, color='#FFB703', alpha=0.20, linewidth=0,
                       label='Eclipse / battery stress')
    ax_sp.set_xlabel('Time (hours)', fontsize=11)
    ax_sp.set_ylabel('Spot Price ($)', fontsize=11)
    ax_sp.set_title('Spot Price Dynamics  (yellow = eclipse / battery stress)', fontsize=11)
    ax_sp.set_xlim(left=0)
    ax_sp.grid(True, alpha=0.3)

    # ── Bottom-left: cumulative revenue ────────────────────────────────────
    ax_rev = fig.add_subplot(2, 2, 3)
    ax_rev.plot(t_h_full[idx], np.cumsum(econ['revenue'])[idx], lw=2,
                color=SYSTEM_COLORS['nexus'])
    ax_rev.set_xlabel('Time (hours)', fontsize=11)
    ax_rev.set_ylabel('Cumulative Revenue ($)', fontsize=11)
    ax_rev.set_title('Auction Revenue Over Time', fontsize=11)
    ax_rev.set_xlim(left=0)
    ax_rev.grid(True, alpha=0.3)

    # ── Bottom-right: rolling-avg winners / losers ──────────────────────────
    # Compute the rolling average on the FULL array first, then downsample.
    # Using the 200-pt idx array gives window = max(1, 200//200) = 1 → no smoothing.
    ax_mc = fig.add_subplot(2, 2, 4)
    win_full = econ['num_winners'].astype(float)
    los_full = econ['num_losers'].astype(float)
    window = max(50, n // 200)
    win_sm = np.convolve(win_full, np.ones(window) / window, mode='valid')
    los_sm = np.convolve(los_full, np.ones(window) / window, mode='valid')
    t_sm_full = t_h_full[window - 1:]
    sm_idx = _sample_indices(len(win_sm))
    ax_mc.plot(t_sm_full[sm_idx], win_sm[sm_idx], lw=2, color='#2ca02c', label='Winners (rolling avg)')
    ax_mc.plot(t_sm_full[sm_idx], los_sm[sm_idx], lw=2, color='#d62728', label='Losers (rolling avg)')
    ax_mc.set_xlabel('Time (hours)', fontsize=11)
    ax_mc.set_ylabel('Images per cycle', fontsize=11)
    ax_mc.set_title('Market Clearing', fontsize=11)
    ax_mc.set_xlim(left=0)
    ax_mc.legend(fontsize=9)
    ax_mc.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'nexus_economics.pdf', dpi=300)
    print("  Saved nexus_economics.pdf")


# ---------------------------------------------------------------------------
# Section 4: Auction analysis
# ---------------------------------------------------------------------------

def print_auction_outcomes(nexus_data):
    """Print auction outcome breakdown to console."""
    auc = nexus_data.get('auctions')
    if auc is None:
        return

    print("\n--- Auction Outcomes ---")
    stride = auc.get('_sample_stride', 1)
    if 'auction_outcome' in auc:
        outcomes = auc['auction_outcome']
        total_sampled = len(outcomes)
        for code, label in OUTCOME_LABELS.items():
            cnt_sampled = int(np.sum(outcomes == code))
            pct = cnt_sampled / total_sampled * 100 if total_sampled else 0
            cnt_approx = cnt_sampled * stride
            print(f"  {label:<25} ~{cnt_approx:>9,}  ({pct:5.1f}%)")
        print(f"  (counts are approximate; data sampled at 1/{stride})")
    else:
        total_sampled = len(auc['auction_success'])
        ok = int(np.sum(auc['auction_success'])) * stride
        print(f"  Successful: ~{ok:,} / ~{total_sampled * stride:,}")

    # Bid totals (use pre-computed economics totals where available)
    total_bids = int(np.sum(auc['num_bids'])) * stride
    econ = nexus_data.get('economics')
    total_winners = econ.get('num_winners_total', int(np.sum(econ['num_winners'])) * stride) if econ else 0
    total_losers = total_bids - total_winners
    total_offloaded = int(np.sum(auc['offloaded'])) * stride

    print(f"\n  Total bids:     {total_bids:>10,}")
    print(f"  Winners:        {total_winners:>10,}")
    print(f"  Losers:         {total_losers:>10,}")
    print(f"    Offloaded:    {total_offloaded:>10,}")
    if total_bids > 0:
        print(f"  Win rate:       {total_winners / total_bids * 100:>9.1f}%")

    # Price stats
    prices = auc['spot_price']
    print(f"\n  Spot price  min=${np.min(prices):.4f}  mean=${np.mean(prices):.4f}"
          f"  max=${np.max(prices):.4f}")


def plot_auction_visualizations(nexus_data):
    """Create 2x2 auction visualization — most informative panels only."""
    auc = nexus_data.get('auctions')
    if auc is None:
        print("  No auction data, skipping auction plot")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle('Nexus Auction Internals', fontsize=14, fontweight='bold')

    # 1. Spot price distribution (log-y to show bimodal: nominal + $1000 cap)
    ax = axes[0, 0]
    sp = auc['spot_price']
    ax.hist(sp[sp < 100], bins=40, color='#2E86AB', alpha=0.85, label='Nominal (<$100)')
    ax.hist(sp[sp >= 100], bins=20, color='#D62828', alpha=0.85, label='Stress (≥$100)')
    ax.set_xlabel('Spot Price ($)', fontsize=11)
    ax.set_ylabel('Frequency (log)', fontsize=11)
    ax.set_yscale('log')
    ax.set_title('Spot Price Distribution', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which='both')

    # 2. Auction outcome composition over time (stacked area)
    ax = axes[0, 1]
    if 'auction_outcome' in auc:
        outcomes = auc['auction_outcome']
        window = max(1, len(outcomes) // 300)
        bins_n = len(outcomes) // window
        colors = ['#aaaaaa', '#e74c3c', '#f39c12', '#27ae60']
        labels = ['Empty', 'Priced out', 'Resource lim.', 'Successful']
        bottom = np.zeros(bins_n)
        for code in range(4):
            reshaped = outcomes[:bins_n * window].reshape(bins_n, window)
            fracs = np.mean(reshaped == code, axis=1)
            ax.fill_between(range(bins_n), bottom, bottom + fracs,
                            color=colors[code], label=labels[code], alpha=0.9, linewidth=0)
            bottom += fracs
        ax.legend(fontsize=8, loc='lower right')
        ax.set_ylim([0, 1.0])
    ax.set_xlabel('Time bin', fontsize=11)
    ax.set_ylabel('Fraction of cycles', fontsize=11)
    ax.set_title('Auction Outcomes Over Time', fontsize=11)
    ax.grid(True, alpha=0.2)

    # 3. Price vs Battery SoC (clip spot price to $50 to reveal barrier shape)
    ax = axes[1, 0]
    soc = auc['battery_soc'] * 100
    sp_clip = np.clip(auc['spot_price'], 0, 50)
    ax.scatter(soc, sp_clip, alpha=0.25, s=4, color='#2E4057')
    ax.set_xlabel('Battery SoC (%)', fontsize=11)
    ax.set_ylabel('Spot Price ($ clipped at 50)', fontsize=11)
    ax.set_title('Pricing Barrier Function (battery)', fontsize=11)
    ax.grid(True, alpha=0.3)

    # 4. Price vs Temperature
    ax = axes[1, 1]
    ax.scatter(auc['temp_c'], np.clip(auc['spot_price'], 0, 50),
               alpha=0.25, s=4, color='#D62828')
    ax.set_xlabel('Temperature (°C)', fontsize=11)
    ax.set_ylabel('Spot Price ($ clipped at 50)', fontsize=11)
    ax.set_title('Pricing Barrier Function (thermal)', fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'auction_analysis.pdf', dpi=300)
    print("  Saved auction_analysis.pdf")


# ---------------------------------------------------------------------------
# Section 5: Agent profit analysis (replaces budget depletion)
# ---------------------------------------------------------------------------

def print_agent_profits(nexus_data):
    """Print per-agent profit summary."""
    agents = nexus_data.get('agents')
    if not agents:
        print("\n  No agent profit data available.")
        return

    print("\n--- Agent Profit Summary ---")
    for key in sorted(agents.keys()):
        a = agents[key]
        name = AGENT_NAMES.get(key, key)
        final_reward = a['total_reward'][-1] if len(a['total_reward']) > 0 else 0
        final_cost = a['total_cost'][-1] if len(a['total_cost']) > 0 else 0
        final_profit = a['net_profit'][-1] if len(a['net_profit']) > 0 else 0
        won = int(a['images_won'][-1]) if len(a['images_won']) > 0 else 0
        hit = int(a['images_hit'][-1]) if len(a['images_hit']) > 0 else 0
        hit_rate = hit / won * 100 if won > 0 else 0

        print(f"\n  {name}:")
        print(f"    Images won:    {won:>8,}")
        print(f"    Hits:          {hit:>8,}  ({hit_rate:.1f}%)")
        print(f"    Total reward:  ${final_reward:>10,.2f}")
        print(f"    Total cost:    ${final_cost:>10,.2f}")
        print(f"    Net profit:    ${final_profit:>10,.2f}")


def plot_agent_profits(nexus_data):
    """Plot agent profit evolution with real time axis and base-rate references."""
    agents = nexus_data.get('agents')
    if not agents:
        return

    duration_h = _get_total_duration_h(nexus_data)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Nexus Agent Economics', fontsize=13, fontweight='bold')

    # 1. Net profit over time (x-axis in hours)
    ax = axes[0]
    for key in sorted(agents.keys()):
        a = agents[key]
        n_samples = len(a['net_profit'])
        t_h = np.linspace(0, duration_h, n_samples)
        ax.plot(t_h, a['net_profit'], lw=2,
                color=AGENT_COLORS.get(key, 'black'),
                label=AGENT_NAMES.get(key, key))
    ax.set_xlabel('Time (hours)', fontsize=11)
    ax.set_ylabel('Net Profit ($)', fontsize=11)
    ax.set_title('Net Profit Over Time', fontsize=11)
    ax.set_xlim(left=0)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 2. Total reward vs cost (grouped bars)
    ax = axes[1]
    names, rewards, costs = [], [], []
    for key in sorted(agents.keys()):
        a = agents[key]
        names.append(AGENT_NAMES.get(key, key))
        rewards.append(a['total_reward'][-1] if len(a['total_reward']) > 0 else 0)
        costs.append(a['total_cost'][-1] if len(a['total_cost']) > 0 else 0)

    x = np.arange(len(names))
    w = 0.35
    bars_r = ax.bar(x - w / 2, rewards, w, label='Reward', color='#2ca02c')
    bars_c = ax.bar(x + w / 2, costs,   w, label='Auction cost', color='#d62728')
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel('$', fontsize=11)
    ax.set_title('Total Reward vs Auction Cost', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    # 3. Hit rate bar chart with base-rate reference marks
    ax = axes[2]
    hit_rates = []
    for key in sorted(agents.keys()):
        a = agents[key]
        won = a['images_won'][-1] if len(a['images_won']) > 0 else 0
        hit = a['images_hit'][-1] if len(a['images_hit']) > 0 else 0
        hit_rates.append(hit / won * 100 if won > 0 else 0)

    bars = ax.bar(x, hit_rates,
                  color=[AGENT_COLORS.get(f'agent_{i}', 'gray') for i in range(len(names))],
                  alpha=0.85)
    # Add base-rate markers
    for i, key in enumerate(sorted(agents.keys())):
        base = AGENT_BASE_RATES.get(key, None)
        if base is not None:
            ax.plot([i - 0.45, i + 0.45], [base, base], color='black',
                    lw=1.5, ls='--', zorder=5)
    ax.plot([], [], color='black', lw=1.5, ls='--', label='Base rate')
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel('Hit Rate (%)', fontsize=11)
    ax.set_title('Target Event Hit Rate', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'agent_profits.pdf', dpi=300)
    print("  Saved agent_profits.pdf")


# ---------------------------------------------------------------------------
# Section 6: Arbitrage analysis
# ---------------------------------------------------------------------------

def analyze_arbitrage(run_dir=None):
    """Load and analyze arbitrage metrics.

    Args:
        run_dir: Path to run directory (defaults to results/raw/)
    """
    if run_dir is None:
        run_dir = RAW_DIR

    arb_path = run_dir / "nexus_results_arbitrage.h5"
    if not arb_path.exists():
        print("\n  No arbitrage data file found, skipping.")
        return

    data = load_arbitrage_metrics(str(arb_path), system='nexus')
    if data is None or data['summary']['total_offloads'] == 0:
        print("\n  No arbitrage activity detected.")
        return

    summary = data['summary']
    events = data['events']
    timeline = data['timeline']

    print("\n--- Arbitrage Summary ---")
    print(f"  Total offloads:          {summary['total_offloads']:>8,}")
    print(f"  Offload rate:            {summary['offload_rate'] * 100:>7.2f}%")
    print(f"  Avg savings/offload:     ${summary['avg_savings_per_offload']:>7.2f}")
    print(f"  Total savings:           ${summary['total_savings']:>10.2f}")
    print(f"  Satellites offloading:   {summary['num_satellites_offloading']:>8}")
    print(f"  Satellites receiving:    {summary['num_satellites_receiving']:>8}")

    # Plot arbitrage if events exist
    if events and len(events.get('source_sats', [])) > 0:
        # Sample events down to _MAX_PLOT_PTS to avoid OOM in scatter/hist/cumsum.
        # task_ids is a Python list of strings (~500MB for 6.6M events) — drop it
        # before building the sampled dict.
        n_ev = len(events['source_sats'])
        ev_stride = max(1, n_ev // _MAX_PLOT_PTS)
        sampled_events = {
            'source_sats':     events['source_sats'][::ev_stride],
            'dest_sats':       events['dest_sats'][::ev_stride],
            'wtps':            events['wtps'][::ev_stride],
            'local_prices':    events['local_prices'][::ev_stride],
            'neighbor_prices': events['neighbor_prices'][::ev_stride],
            'timestamps':      events['timestamps'][::ev_stride],
        }
        # Free full arrays before plotting
        del events
        _plot_arbitrage(sampled_events, timeline, summary)


def _plot_arbitrage(events, timeline, summary):
    """Create arbitrage visualization — clean 2×2 layout."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        f'ISL Arbitrage Analysis  '
        f'({summary["total_offloads"]:,} offloads, {summary["offload_rate"]*100:.1f}% of arrivals)',
        fontsize=13, fontweight='bold')

    savings = events['local_prices'] - events['neighbor_prices']

    # 1. Savings-per-offload histogram
    ax = axes[0, 0]
    ax.hist(np.clip(savings, 0, 10), bins=40, color='#A23B72', alpha=0.8, edgecolor='none')
    ax.axvline(float(np.mean(savings)), color='#D62828', ls='--', lw=1.5,
               label=f'Mean: ${float(np.mean(savings)):.2f}')
    ax.set_xlabel('Price savings per offload ($)', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.set_title('Cost Savings Distribution', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 2. WTP vs local price scatter.
    # ISL fires for BOTH priced-out (local_price > WTP, above diagonal) AND
    # compute-limited losers (local_price ≤ WTP, below diagonal).  Most offloads
    # are compute-limited, so most points fall below the diagonal.
    ax = axes[0, 1]
    lp_clip = np.clip(events['local_prices'], 0, 60)
    ax.scatter(events['wtps'], lp_clip, alpha=0.3, s=8, color='#F18F01')
    max_val = max(float(np.max(events['wtps'])), float(np.percentile(lp_clip, 99)))
    ax.plot([0, max_val], [0, max_val], 'r--', lw=1.5, label='WTP = Local Price')
    ax.set_xlabel('Agent WTP ($)', fontsize=11)
    ax.set_ylabel('Local spot price ($ clipped at 60)', fontsize=11)
    ax.set_title('ISL Offloads: WTP vs Local Price\n(below diagonal = compute-limited)', fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 3. Offload count per satellite (uniform distribution sanity check)
    ax = axes[1, 0]
    src_counts = Counter(events['source_sats'])
    all_counts = sorted(src_counts.values())
    ax.bar(range(len(all_counts)), all_counts, color='#6A994E', width=1.0)
    ax.axhline(float(np.mean(all_counts)), color='red', ls='--', lw=1.5,
               label=f'Mean: {float(np.mean(all_counts)):.0f}')
    ax.set_xlabel('Satellite (ranked by offload count)', fontsize=11)
    ax.set_ylabel('Offload count (sampled)', fontsize=11)
    ax.set_title('Load Distribution Across Satellites', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    # 4. Cumulative savings
    ax = axes[1, 1]
    ax.plot(np.cumsum(savings), lw=2, color='#06A77D')
    total_s = float(summary['total_savings'])
    ax.set_xlabel('Offload event (sampled)', fontsize=11)
    ax.set_ylabel('Cumulative savings ($)', fontsize=11)
    ax.set_title(f'Total ISL Savings: ${total_s:,.0f}', fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'arbitrage_analysis.pdf', dpi=300)
    print("  Saved arbitrage_analysis.pdf")


# ---------------------------------------------------------------------------
# Section 7: Enhanced analytics (entropy, starvation, factor decomposition)
# ---------------------------------------------------------------------------

def plot_entropy_analysis(nexus_data, output_path):
    """Plot entropy impact analysis in 2x2 grid.

    Args:
        nexus_data: Loaded nexus or nexus_entropy dataset
        output_path: Path to save figure
    """
    auctions = nexus_data.get('auctions')
    if auctions is None:
        print("  No auction data available for entropy analysis")
        return

    # Check if entropy data exists
    if 'entropy_winners' not in auctions:
        print("  No entropy data in auctions, skipping entropy analysis")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Entropy Impact Analysis', fontsize=14, fontweight='bold')

    # 1. Entropy histograms by outcome
    ax = axes[0, 0]
    if len(auctions['entropy_winners']) > 0:
        ax.hist(auctions['entropy_winners'], bins=30, alpha=0.6, label='Winners',
                color='green', edgecolor='black')
    if len(auctions['entropy_losers']) > 0:
        ax.hist(auctions['entropy_losers'], bins=30, alpha=0.6, label='Losers',
                color='red', edgecolor='black')
    if len(auctions['entropy_no_bid']) > 0:
        ax.hist(auctions['entropy_no_bid'], bins=30, alpha=0.6, label='No Bids',
                color='gray', edgecolor='black')
    ax.set_xlabel('Entropy')
    ax.set_ylabel('Count')
    ax.set_title('Entropy Distribution by Outcome')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Entropy vs spot price scatter
    ax = axes[0, 1]
    all_entropy = []
    all_prices = []
    all_outcomes = []
    n_cycles = len(auctions['spot_price'])

    # Sample to avoid overplotting
    sample_rate = max(1, n_cycles // 1000)
    for i in range(0, n_cycles, sample_rate):
        price = auctions['spot_price'][i]
        # Add winners
        if 'entropy_winners' in auctions and i < len(auctions['entropy_winners']):
            for e in auctions['entropy_winners'][i] if isinstance(auctions['entropy_winners'][i], (list, np.ndarray)) else []:
                all_entropy.append(e)
                all_prices.append(price)
                all_outcomes.append('winner')

    if len(all_entropy) > 0:
        ax.scatter(all_entropy, all_prices, alpha=0.3, s=10, c='green')
    ax.set_xlabel('Entropy')
    ax.set_ylabel('Spot Price ($)')
    ax.set_title('Entropy vs Spot Price')
    ax.grid(True, alpha=0.3)

    # 3. Entropy time series
    ax = axes[1, 0]
    if len(auctions['entropy_winners']) > 0:
        # Compute mean entropy per cycle
        mean_entropy_winners = []
        for item in auctions['entropy_winners']:
            if isinstance(item, (list, np.ndarray)) and len(item) > 0:
                mean_entropy_winners.append(np.mean(item))
            else:
                mean_entropy_winners.append(0)

        t = np.arange(len(mean_entropy_winners))
        idx = _sample_indices(len(t))
        ax.plot(t[idx], np.array(mean_entropy_winners)[idx], lw=1.5, color='green', label='Winners')

    ax.set_xlabel('Cycle')
    ax.set_ylabel('Mean Entropy')
    ax.set_title('Mean Entropy Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Correlation statistics
    ax = axes[1, 1]
    stats_text = "Entropy Statistics:\n\n"

    if len(auctions['entropy_winners']) > 0:
        ent_w = [e for item in auctions['entropy_winners'] for e in (item if isinstance(item, (list, np.ndarray)) else [])]
        if len(ent_w) > 0:
            stats_text += f"Winners:\n"
            stats_text += f"  Mean: {np.mean(ent_w):.3f}\n"
            stats_text += f"  Std:  {np.std(ent_w):.3f}\n\n"

    if len(auctions['entropy_losers']) > 0:
        ent_l = [e for item in auctions['entropy_losers'] for e in (item if isinstance(item, (list, np.ndarray)) else [])]
        if len(ent_l) > 0:
            stats_text += f"Losers:\n"
            stats_text += f"  Mean: {np.mean(ent_l):.3f}\n"
            stats_text += f"  Std:  {np.std(ent_l):.3f}\n\n"

    if len(auctions['entropy_no_bid']) > 0:
        ent_n = [e for item in auctions['entropy_no_bid'] for e in (item if isinstance(item, (list, np.ndarray)) else [])]
        if len(ent_n) > 0:
            stats_text += f"No Bids:\n"
            stats_text += f"  Mean: {np.mean(ent_n):.3f}\n"
            stats_text += f"  Std:  {np.std(ent_n):.3f}\n"

    ax.text(0.1, 0.5, stats_text, transform=ax.transAxes,
            fontsize=11, verticalalignment='center', family='monospace')
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"  Saved {output_path.name}")


def plot_starvation_metrics(data_dict, output_path):
    """Plot agent rejection rates — shows staggered dropout in action.

    Args:
        data_dict: Dict of {system: loaded_data} for economic systems
        output_path: Path to save figure
    """
    # Collect agent data across systems
    all_agents = {}
    for system, data in data_dict.items():
        if data.get('agents'):
            all_agents[system] = data['agents']

    if not all_agents:
        print("  No agent data available for starvation analysis")
        return

    systems = [s for s in SYSTEM_ORDER if s in all_agents]
    if not systems:
        return
    agent_keys = sorted(list(all_agents[systems[0]].keys()))
    agent_names = [AGENT_NAMES.get(k, k) for k in agent_keys]
    x = np.arange(len(agent_names))
    width = 0.8 / max(len(systems), 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle('Staggered Dropout: Agent Rejection Rates', fontsize=13, fontweight='bold')

    for i, system in enumerate(systems):
        rejection_rates = []
        for key in agent_keys:
            agent = all_agents[system][key]
            if 'rejection_count' in agent and len(agent['rejection_count']) > 0:
                final_rejections = agent['rejection_count'][-1]
                final_won = agent['images_won'][-1]
                total_attempts = final_rejections + final_won
                rate = final_rejections / total_attempts * 100 if total_attempts > 0 else 0
                rejection_rates.append(rate)
            else:
                rejection_rates.append(0)

        color = SYSTEM_COLORS.get(system, 'gray')
        label = SYSTEM_LABELS.get(system, system)
        ax.bar(x + i * width - (len(systems) - 1) * width / 2,
               rejection_rates, width, label=label, color=color, alpha=0.85)

    ax.set_xticks(x)
    # Build x-tick labels: show WTP from agent base_value if available, else just name
    xtick_labels = []
    for j, n in enumerate(agent_names):
        xtick_labels.append(n)
    ax.set_xticklabels(xtick_labels, fontsize=10)
    ax.set_ylabel('Rejection Rate (%)', fontsize=11)
    ax.set_ylim(0, 105)
    ax.set_title('Higher-WTP agents rejected less often → staggered dropout', fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"  Saved {output_path.name}")


def plot_cross_system_hit_rates(datasets):
    """Compare per-agent hit rates across all systems.

    Uses Static (FIFO, no selection) as the true fMoW base rate — not the
    synthetic priors — because the fMoW dataset has different event frequencies
    than the synthetic Bernoulli model.

    Two panels:
      Left  — Hit rate (%) per agent, showing quality of selection
      Right — Absolute detections (M), showing throughput × quality compound effect
    """
    available = [s for s in SYSTEM_ORDER if s in datasets and datasets[s].get('agents')]
    if not available:
        print("  No agent data for cross-system comparison, skipping")
        return

    agent_keys = ['agent_0', 'agent_1', 'agent_2', 'agent_3']
    agent_names = [AGENT_NAMES.get(k, k) for k in agent_keys]

    # Extract final hit rates and absolute hit counts for each system
    hit_rates = {}
    abs_hits  = {}
    for system in available:
        agents = datasets[system]['agents']
        hr, ah = [], []
        for key in agent_keys:
            a = agents.get(key, {})
            won = int(a['images_won'][-1]) if len(a.get('images_won', [])) > 0 else 0
            hit = int(a['images_hit'][-1]) if len(a.get('images_hit', [])) > 0 else 0
            hr.append(hit / won * 100 if won > 0 else 0.0)
            ah.append(hit / 1e6)
        hit_rates[system] = hr
        abs_hits[system]  = ah

    # Static FIFO = unbiased fMoW event frequency (the real "base rate" in fMoW mode)
    static_rates = hit_rates.get('static', [AGENT_BASE_RATES[k] for k in agent_keys])

    n_sys = len(available)
    width = 0.8 / n_sys
    x = np.arange(len(agent_names))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Per-Agent Detection Performance: Cross-System Comparison',
                 fontsize=13, fontweight='bold')

    # Panel 1: Hit rate (%) ─ selection quality
    ax = axes[0]
    for i, system in enumerate(available):
        offset = (i - n_sys / 2 + 0.5) * width
        ax.bar(x + offset, hit_rates[system], width,
               label=SYSTEM_LABELS.get(system, system),
               color=SYSTEM_COLORS.get(system, 'gray'), alpha=0.85)
    # Static reference line (true fMoW event frequency, NOT synthetic prior)
    for j, rate in enumerate(static_rates):
        ax.plot([j - 0.43, j + 0.43], [rate, rate],
                color='black', lw=2.0, ls='--', zorder=10)
    ax.plot([], [], color='black', lw=2.0, ls='--',
            label='Static FIFO (fMoW base rate)')
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f'{n}\n(WTP ${AGENT_WTPS[k]})' for n, k in zip(agent_names, agent_keys)],
        fontsize=10)
    ax.set_ylabel('Hit Rate (%)', fontsize=11)
    ax.set_title('Hit Rate per Agent\n(dashed = fMoW ground-truth base rate)', fontsize=11)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')

    # Panel 2: Absolute detections (M) ─ throughput × quality compound
    ax = axes[1]
    for i, system in enumerate(available):
        offset = (i - n_sys / 2 + 0.5) * width
        bars = ax.bar(x + offset, abs_hits[system], width,
                      label=SYSTEM_LABELS.get(system, system),
                      color=SYSTEM_COLORS.get(system, 'gray'), alpha=0.85)
    # Annotate Nexus improvement over Static for each agent
    static_abs = abs_hits.get('static')
    nexus_abs  = abs_hits.get('nexus')
    if static_abs and nexus_abs:
        nexus_offset = (available.index('nexus') - n_sys / 2 + 0.5) * width
        for j, (sa, na) in enumerate(zip(static_abs, nexus_abs)):
            if sa > 0:
                pct = (na - sa) / sa * 100
                ax.annotate(f'+{pct:.0f}%',
                            xy=(j + nexus_offset, na),
                            xytext=(0, 3), textcoords='offset points',
                            fontsize=7, ha='center',
                            color=SYSTEM_COLORS.get('nexus', 'green'))
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f'{n}\n(WTP ${AGENT_WTPS[k]})' for n, k in zip(agent_names, agent_keys)],
        fontsize=10)
    ax.set_ylabel('Total Detections (M)', fontsize=11)
    ax.set_title('Absolute Detections\n(throughput × selection quality)', fontsize=11)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'cross_system_hit_rates.pdf', dpi=300)
    print("  Saved cross_system_hit_rates.pdf")


def plot_model_tier_selection(datasets):
    """Show model-tier dynamics: per-WTP-agent selection and architecture tier usage.

    Panel 1: Per-agent dropout trajectory over time (Nexus) — shows WHEN each
             WTP tier drops out under battery/thermal stress.
    Panel 2: Architecture tier usage (light / standard / heavy).
             If tier_counts are available (new runs), shows actual breakdown.
             Otherwise explains the always-heavy design property.
    """
    nexus = datasets.get('nexus')
    if nexus is None or not nexus.get('agents'):
        print("  No Nexus agent data for tier selection analysis, skipping")
        return

    agents = nexus['agents']
    duration_h = _get_total_duration_h(nexus)
    agent_keys = sorted(agents.keys())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Model Tier Selection & Agent Dropout Dynamics', fontsize=13, fontweight='bold')

    # ── Panel 1: Rolling rejection rate per agent over time ──────────────────
    ax = axes[0]
    for key in agent_keys:
        a = agents[key]
        n = len(a['images_won'])
        t_h = np.linspace(0, duration_h, n)
        if 'rejection_count' not in a:
            continue
        won_diff = np.diff(a['images_won'].astype(float), prepend=0)
        rej_diff = np.diff(a['rejection_count'].astype(float), prepend=0)
        total_diff = won_diff + rej_diff
        with np.errstate(divide='ignore', invalid='ignore'):
            rate = np.where(total_diff > 0, rej_diff / total_diff, np.nan)
        # Smooth over ~20-step window (one state-snapshot per minute over 72h = 4320 pts)
        window = max(5, n // 200)
        rate_filled = np.where(np.isnan(rate), 0.0, rate)
        rate_sm = np.convolve(rate_filled, np.ones(window) / window, mode='valid')
        t_sm = t_h[window - 1:]
        wtp = AGENT_WTPS.get(key, '?')
        ax.plot(t_sm, rate_sm * 100, lw=2,
                color=AGENT_COLORS.get(key, 'black'),
                label=f'{AGENT_NAMES.get(key, key)}  (WTP=${wtp})')

    ax.set_xlabel('Time (hours)', fontsize=11)
    ax.set_ylabel('Rejection Rate (%)', fontsize=11)
    ax.set_title('WTP-Tier Dropout Over Time (Nexus)\n'
                 'As SoC falls during eclipse, lower-WTP agents drop out first',
                 fontsize=10)
    ax.set_xlim(left=0)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ── Panel 2: Architecture tier breakdown ─────────────────────────────────
    ax = axes[1]
    has_tier_data = any(f'tier_heavy' in agents.get(k, {}) for k in agent_keys)

    if has_tier_data:
        tier_names = ['light', 'standard', 'heavy']
        tier_colors = ['#AED6F1', '#2980B9', '#1A5276']
        x_pos = np.arange(len(agent_keys))
        for i, key in enumerate(agent_keys):
            a = agents[key]
            counts = [int(a.get(f'tier_{t}', np.array([0]))[-1]) for t in tier_names]
            total = sum(counts) or 1
            bottom = 0.0
            for j, (t, c) in enumerate(zip(tier_names, counts)):
                pct = c / total * 100
                ax.bar(i, pct, bottom=bottom, color=tier_colors[j],
                       label=t.capitalize() if i == 0 else '_nolegend_')
                if pct > 3:
                    ax.text(i, bottom + pct / 2, f'{pct:.0f}%',
                            ha='center', va='center', fontsize=8, color='white')
                bottom += pct
        ax.set_xticks(x_pos)
        ax.set_xticklabels([AGENT_NAMES.get(k, k) for k in agent_keys], fontsize=10)
        ax.set_ylabel('% of winning bids', fontsize=11)
        ax.set_title('Architecture Tier Usage per Agent\n'
                     '(light=0.39G/55-62% acc, standard=1.0G/60-68%, heavy=1.8G/65-72%)',
                     fontsize=9)
        ax.legend(fontsize=9)
    else:
        # No tier data — explain the always-heavy design property
        tier_info = (
            'Architecture Tier Logic:\n\n'
            'WTP = P(event | category) × accuracy × reward\n\n'
            '  Light    0.39 GFLOPs  accuracy 55-62%\n'
            '  Standard 1.0  GFLOPs  accuracy 60-68%\n'
            '  Heavy    1.8  GFLOPs  accuracy 65-72%\n\n'
            'Since heavy has highest accuracy → highest WTP,\n'
            'it always maximises profit at any spot price.\n\n'
            'Light/Standard would only be chosen if:\n'
            '  spot_price ∈ (WTP_standard, WTP_heavy]\n\n'
            'Example (fire at p=0.05, reward=$200):\n'
            '  WTP_heavy   = $6.50  (spot must be $6-$6.50)\n'
            '  WTP_standard= $6.00\n'
            '  WTP_light   = $5.50\n\n'
            'In practice: spot>$6.50 → no bid; spot<$6.50 → heavy.\n'
            'Run future simulations to capture tier_counts.'
        )
        ax.text(0.05, 0.95, tier_info, transform=ax.transAxes,
                fontsize=9, va='top', family='monospace',
                bbox=dict(boxstyle='round', facecolor='#F2F3F4', alpha=0.7))
        ax.axis('off')
        ax.set_title('Architecture Tier Analysis', fontsize=11)

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'model_tier_selection.pdf', dpi=300)
    print("  Saved model_tier_selection.pdf")


def plot_price_factor_decomposition(nexus_data, output_path):
    """Plot pricing factor decomposition — 1×3 layout with f_batt clipped to readable range.

    Args:
        nexus_data: Loaded nexus dataset (must have f_batt, f_thermal, f_queue)
        output_path: Path to save figure
    """
    auctions = nexus_data.get('auctions')
    if auctions is None or 'f_batt' not in auctions:
        print("  No factor decomposition data available")
        return

    n = len(auctions['f_batt'])
    idx = _sample_indices(n)

    # Clip f_batt at a fixed cap.  Near critical_soc the barrier diverges, so even
    # the 99th percentile can be ~5e7 — making a percentile clip useless.
    # Cap at 15: corresponds to SoC ≈ 0.161 (just above critical_soc 0.15), which is
    # already well into "danger zone".  Values above this all tell the same story.
    F_BATT_CAP = 15.0
    f_batt_raw = auctions['f_batt'][idx].astype(float)
    f_batt     = np.clip(f_batt_raw, 0, F_BATT_CAP)
    f_thermal  = auctions['f_thermal'][idx].astype(float)
    spot_price = auctions['spot_price'][idx].astype(float)
    battery_soc = auctions['battery_soc'][idx].astype(float) * 100
    temp_c      = auctions['temp_c'][idx].astype(float)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f'Pricing Factor Decomposition  (f_batt clipped at {F_BATT_CAP:.0f})',
                 fontsize=12, fontweight='bold')

    # 1. f_batt vs SoC — shows barrier function shape
    ax = axes[0]
    sc = ax.scatter(battery_soc, f_batt, c=np.clip(spot_price, 0, 50),
                    s=8, alpha=0.4, cmap='plasma')
    ax.set_xlabel('Battery SoC (%)', fontsize=11)
    ax.set_ylabel(f'f_batt  (clipped at {F_BATT_CAP:.0f})', fontsize=11)
    ax.set_title('Battery Barrier Factor', fontsize=11)
    plt.colorbar(sc, ax=ax, label='Spot Price ($, clipped 50)')
    ax.grid(True, alpha=0.3)

    # 2. f_thermal vs temperature — linear relationship
    ax = axes[1]
    sc = ax.scatter(temp_c, f_thermal, c=np.clip(spot_price, 0, 50),
                    s=8, alpha=0.4, cmap='plasma')
    ax.set_xlabel('Temperature (°C)', fontsize=11)
    ax.set_ylabel('f_thermal', fontsize=11)
    ax.set_title('Thermal Barrier Factor', fontsize=11)
    plt.colorbar(sc, ax=ax, label='Spot Price ($, clipped 50)')
    ax.grid(True, alpha=0.3)

    # 3. Correlation heatmap (drop f_queue — constant 1.0, all NaN in corr)
    ax = axes[2]
    factor_data = np.column_stack([f_batt, f_thermal, spot_price, battery_soc, temp_c])
    labels4 = ['f_batt', 'f_thermal', 'spot_price', 'SoC', 'temp']
    with np.errstate(invalid='ignore'):
        corr = np.corrcoef(factor_data.T)
    im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
    ax.set_xticks(range(len(labels4)))
    ax.set_yticks(range(len(labels4)))
    ax.set_xticklabels(labels4, rotation=35, ha='right', fontsize=9)
    ax.set_yticklabels(labels4, fontsize=9)
    ax.set_title('Factor Correlation Matrix', fontsize=11)
    plt.colorbar(im, ax=ax)
    for i in range(len(labels4)):
        for j in range(len(labels4)):
            val = corr[i, j]
            if np.isfinite(val):
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                        color='white' if abs(val) > 0.5 else 'black', fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"  Saved {output_path.name}")


# ---------------------------------------------------------------------------
# Section 8: Summary metrics table
# ---------------------------------------------------------------------------

def print_system_comparison_table(datasets, run_dir, collective_metrics=None):
    """Print a rich comparison table covering throughput, reward, latency, SoC, ISL.

    Reads latency_s from execution_traces HDF5 for each system and combines with
    the dataset metrics loaded into memory.
    """
    from src.metrics.arbitrage_logger import load_arbitrage_metrics

    # -- Gather latency medians and P90 from HDF5 --
    lat_stats = {}
    for system in SYSTEM_ORDER:
        if system not in datasets:
            continue
        alias = SYSTEM_ALIASES.get(system, system)
        filepath = run_dir / f"{system}_results.h5"
        try:
            with h5py.File(str(filepath), 'r') as f:
                trace_key = alias if f'execution_traces/{alias}' in f else (
                    system if f'execution_traces/{system}' in f else None)
                if trace_key and 'latency_s' in f.get(f'execution_traces/{trace_key}', {}):
                    lat_ds = f[f'execution_traces/{trace_key}/latency_s']
                    n = len(lat_ds)
                    stride = max(1, n // 200_000)
                    lats = lat_ds[::stride].astype(np.float32)
                    lat_stats[system] = {
                        'mean':   float(np.mean(lats)),
                        'median': float(np.median(lats)),
                        'p90':    float(np.percentile(lats, 90)),
                    }
        except Exception:
            pass

    # -- Gather ISL offload rates --
    isl_rates = {}
    for system in ['nexus', 'nexus_blind', 'nexus_noisy_priors', 'nexus_no_arb', 'nexus_entropy']:
        arb_path = run_dir / f"{system}_results_arbitrage.h5"
        if not arb_path.exists():
            continue
        try:
            data = load_arbitrage_metrics(str(arb_path), system=system)
            if data:
                isl_rates[system] = data['summary']['offload_rate'] * 100
        except Exception:
            pass

    # -- Print table --
    hdr = (f"{'System':<22} {'Executed':>10} {'Compl%':>7} {'Reward$M':>9} "
           f"{'$/img':>6} {'SEE$/Wh':>8} {'MeanSoC%':>9} "
           f"{'LatMed':>7} {'LatP90':>7} {'ISL%':>6} {'Gini':>6}")
    print(f"\n{'='*len(hdr)}")
    print("System Comparison Table (72h fMoW)")
    print(f"{'='*len(hdr)}")
    print(hdr)
    print(f"{'-'*len(hdr)}")

    for system in SYSTEM_ORDER:
        if system not in datasets:
            continue
        d = datasets[system]
        label = SYSTEM_LABELS.get(system, system)

        total_exec = d.get('executed_total', int(np.sum(d['executed'])))
        total_drop = d.get('dropped_total', int(np.sum(d['dropped'])))
        total = total_exec + total_drop
        compl = total_exec / total * 100 if total > 0 else 0.0

        reward = 0.0
        if 'exec_reward_total' in d:
            reward = d['exec_reward_total']
        elif d['economics'] and 'reward_total' in d['economics']:
            reward = d['economics']['reward_total']
        reward_per_img = reward / total_exec if total_exec > 0 else 0.0

        mean_soc = float(np.mean(d['mean_soc'])) * 100

        ls = lat_stats.get(system, {})
        lat_med = f"{ls['median']:>7.1f}" if ls else f"{'—':>7}"
        lat_p90 = f"{ls['p90']:>7.1f}" if ls else f"{'—':>7}"
        isl = f"{isl_rates[system]:>6.1f}" if system in isl_rates else f"{'—':>6}"

        cm = (collective_metrics or {}).get(system, {})
        see_str  = f"{cm['see']:>8.2f}"         if cm.get('see')         is not None else f"{'—':>8}"
        gini_str = f"{cm['reward_gini']:>6.3f}" if cm.get('reward_gini') is not None else f"{'—':>6}"

        print(f"{label:<22} {total_exec/1e6:>9.1f}M {compl:>6.1f}% {reward/1e6:>9.0f} "
              f"{reward_per_img:>6.2f} {see_str} {mean_soc:>8.1f}% "
              f"{lat_med} {lat_p90} {isl} {gini_str}")

    print(f"{'='*len(hdr)}\n")


def compute_metrics(datasets, output_dir=None, collective_metrics=None):
    """Compute and print summary metrics, save CSV.

    Args:
        datasets: Dict of loaded system data
        output_dir: Directory to save metrics (defaults to PROC_DIR)
    """
    if output_dir is None:
        output_dir = PROC_DIR

    rows = []
    for system in SYSTEM_ORDER:
        if system not in datasets:
            continue
        d = datasets[system]

        total_exec = d.get('executed_total', int(np.sum(d['executed'])))
        total_drop = d.get('dropped_total', int(np.sum(d['dropped'])))
        total = total_exec + total_drop
        compl = total_exec / total * 100 if total > 0 else 0

        mean_soc = np.mean(d['mean_soc']) * 100
        min_soc = np.min(d['min_soc']) * 100 if d['min_soc'] is not None else 0
        avg_temp = np.mean(d['mean_temp']) if d['mean_temp'] is not None else 0
        max_temp = np.max(d['max_temp']) if d['max_temp'] is not None else 0

        row = {
            'System': system.capitalize(),
            'Executed': total_exec,
            'Dropped': total_drop,
            'Completion %': f"{compl:.2f}",
            'Mean SoC %': f"{mean_soc:.1f}",
            'Min SoC %': f"{min_soc:.1f}",
            'Avg Temp C': f"{avg_temp:.1f}",
            'Max Temp C': f"{max_temp:.1f}",
        }

        # Economic fields for Nexus (use pre-computed totals, not sampled sums)
        if d['economics'] is not None:
            econ = d['economics']
            row['Revenue $'] = f"{econ.get('revenue_total', np.sum(econ['revenue'])):.2f}"
            row['Avg Spot $'] = f"{econ.get('spot_price_mean', np.mean(econ['spot_price'])):.4f}"
            if 'reward_total' in econ:
                row['Reward $'] = f"{econ['reward_total']:.2f}"
            elif 'reward' in econ:
                row['Reward $'] = f"{np.sum(econ['reward']):.2f}"

        # Reward from execution logs (baselines too)
        if 'exec_reward_total' in d:
            row['Reward $'] = f"{d['exec_reward_total']:.2f}"
        elif 'exec_reward' in d:
            row['Reward $'] = f"{np.sum(d['exec_reward']):.2f}"

        # New collective metrics (if available)
        if collective_metrics and system in collective_metrics:
            cm = collective_metrics[system]
            row['SEE $/Wh']           = f"{cm['see']:.4f}"
            row['TotalDetections']    = str(cm.get('total_detections', 0))
            row['WTP_Gap']            = f"{cm['wtp_gap']:.3f}" if cm.get('wtp_gap') is not None else ''
            row['EclipseEfficiency']  = f"{cm['eclipse_efficiency']:.3f}" if cm.get('eclipse_efficiency') is not None else ''
            row['Gini']               = f"{cm['reward_gini']:.4f}" if cm['reward_gini'] is not None else ''
            row['CycleDepth %']       = f"{cm['cycle_depth']*100:.2f}"
            row['Autonomy %']         = f"{cm['autonomy_margin']*100:.2f}"
            row['BreachRate %']       = f"{cm['breach_rate']*100:.2f}"
            agent_keys = ['agent_0', 'agent_1', 'agent_2', 'agent_3']
            agent_names_short = ['FIRE', 'FLOOD', 'SHIP', 'MON']
            for key, name in zip(agent_keys, agent_names_short):
                row[f'Recall_{name}%'] = f"{cm['recall'].get(key, 0)*100:.1f}"

        rows.append(row)

    df = pd.DataFrame(rows)
    print("\n=== Performance Summary ===")
    print(df.to_string(index=False))

    csv_path = output_dir / 'metrics_summary.csv'
    df.to_csv(csv_path, index=False)
    print(f"\n  Saved {csv_path}")


# ---------------------------------------------------------------------------
# Section 10+1: Machine-readable JSON metrics
# ---------------------------------------------------------------------------

# Base event probabilities from workload.yaml (used to measure selection deviation)
_BASE_HIT_RATES = {
    'FIRE': 0.05,
    'FLOOD': 0.08,
    'SHIP': 0.12,
    'MONITOR': 0.10,
}

def save_json_metrics(datasets, run_dir, output_dir=None):
    """Save comprehensive machine-readable metrics to JSON.

    Args:
        datasets: Dict of loaded system data
        run_dir: Path to run directory (for arbitrage data)
        output_dir: Where to save metrics_detail.json (defaults to PROC_DIR)
    """
    if output_dir is None:
        output_dir = PROC_DIR

    metrics = {}

    # Per-system completion and hardware metrics
    for system in SYSTEM_ORDER:
        if system not in datasets:
            continue
        d = datasets[system]

        total_exec = d.get('executed_total', int(np.sum(d['executed'])))
        total_drop = d.get('dropped_total', int(np.sum(d['dropped'])))
        total = total_exec + total_drop
        compl = total_exec / total * 100 if total > 0 else 0.0

        sys_metrics = {
            'executed': total_exec,
            'dropped': total_drop,
            'total': total,
            'completion_pct': round(compl, 2),
            'mean_soc_pct': round(float(np.mean(d['mean_soc'])) * 100, 1),
            'min_soc_pct': round(float(np.min(d['min_soc'])) * 100, 1) if d['min_soc'] is not None else None,
            'avg_temp_c': round(float(np.mean(d['mean_temp'])), 1) if d['mean_temp'] is not None else None,
            'max_temp_c': round(float(np.max(d['max_temp'])), 1) if d['max_temp'] is not None else None,
        }

        # Total reward — prefer pre-computed totals; fall back to agent sum
        if 'exec_reward_total' in d:
            sys_metrics['total_reward'] = round(d['exec_reward_total'], 2)
        elif d.get('economics') and 'reward_total' in d['economics']:
            sys_metrics['total_reward'] = round(d['economics']['reward_total'], 2)
        elif d.get('agents'):
            # Derive from agent snapshots (already small 4320-entry arrays)
            sys_metrics['total_reward'] = round(sum(
                float(a['total_reward'][-1]) for a in d['agents'].values()
                if len(a['total_reward']) > 0
            ), 2)
        else:
            sys_metrics['total_reward'] = None

        # Per-image reward
        if sys_metrics['total_reward'] is not None and total_exec > 0:
            sys_metrics['reward_per_image'] = round(sys_metrics['total_reward'] / total_exec, 4)

        # Agent hit rates (nexus has agent breakdown)
        agents = d.get('agents')
        if agents:
            agent_metrics = {}
            for key in sorted(agents.keys()):
                a = agents[key]
                name = AGENT_NAMES.get(key, key)
                won = int(a['images_won'][-1]) if len(a['images_won']) > 0 else 0
                hit = int(a['images_hit'][-1]) if len(a['images_hit']) > 0 else 0
                hit_rate = hit / won if won > 0 else 0.0
                base_rate = _BASE_HIT_RATES.get(name, 0.0)
                agent_metrics[name] = {
                    'images_won': won,
                    'images_hit': hit,
                    'hit_rate_pct': round(hit_rate * 100, 2),
                    'base_rate_pct': round(base_rate * 100, 1),
                    'deviation_pp': round((hit_rate - base_rate) * 100, 2),
                    'total_reward': round(float(a['total_reward'][-1]), 2) if len(a['total_reward']) > 0 else 0,
                    'total_cost': round(float(a['total_cost'][-1]), 2) if len(a['total_cost']) > 0 else 0,
                    'net_profit': round(float(a['net_profit'][-1]), 2) if len(a['net_profit']) > 0 else 0,
                }
            sys_metrics['agents'] = agent_metrics

        # Nexus economic metrics (use pre-computed totals)
        if system in ('nexus', 'nexus_entropy', 'flat', 'nexus_no_arb', 'nexus_noisy_priors', 'nexus_blind') and d.get('economics'):
            econ = d['economics']
            sys_metrics['mean_spot_price'] = round(
                econ.get('spot_price_mean', float(np.mean(econ['spot_price']))), 4)
            sys_metrics['total_revenue'] = round(
                econ.get('revenue_total', float(np.sum(econ['revenue']))), 2)

        # Nexus auction outcome breakdown
        if d.get('auctions') and 'auction_outcome' in d['auctions']:
            outcomes = d['auctions']['auction_outcome']
            n_total = len(outcomes)
            sys_metrics['auction_outcomes'] = {
                'empty': int(np.sum(outcomes == OUTCOME_EMPTY)),
                'priced_out': int(np.sum(outcomes == OUTCOME_PRICED_OUT)),
                'resource_limited': int(np.sum(outcomes == OUTCOME_RESOURCE_LIMITED)),
                'successful': int(np.sum(outcomes == OUTCOME_SUCCESSFUL)),
                'total_cycles': n_total,
            }

        # Price factor means (nexus only)
        if d.get('auctions') and 'f_batt' in d['auctions']:
            auc = d['auctions']
            sys_metrics['price_factors'] = {
                'f_batt_mean': round(float(np.mean(auc.get('f_batt', [1.0]))), 4),
                'f_thermal_mean': round(float(np.mean(auc.get('f_thermal', [1.0]))), 4),
                'f_queue_mean': round(float(np.mean(auc.get('f_queue', [1.0]))), 4),
            }

        metrics[system] = sys_metrics

    # ISL arbitrage metrics (nexus-family systems) — read attrs directly to avoid loading
    # the 6.6 M-event arrays that load_arbitrage_metrics() pulls in.
    for system in ('nexus', 'nexus_entropy', 'nexus_no_arb', 'nexus_noisy_priors', 'nexus_blind'):
        if system not in metrics:
            continue
        arb_path = run_dir / f"{system}_results_arbitrage.h5"
        if arb_path.exists():
            with h5py.File(str(arb_path), 'r') as af:
                grp_name = f'arbitrage/{system}'
                if grp_name in af and af[grp_name].attrs.get('total_offloads', 0) > 0:
                    s = dict(af[grp_name].attrs)
                    metrics[system]['isl'] = {
                        'total_offloads': int(s['total_offloads']),
                        'offload_rate_pct': round(float(s['offload_rate']) * 100, 2),
                        'avg_savings_per_offload': round(float(s['avg_savings_per_offload']), 2),
                        'total_savings': round(float(s['total_savings']), 2),
                        'satellites_offloading': int(s['num_satellites_offloading']),
                        'satellites_receiving': int(s['num_satellites_receiving']),
                    }

    # Derived: nexus advantage over priority and static
    if 'nexus' in metrics and 'priority' in metrics:
        n_rew = metrics['nexus'].get('total_reward')
        p_rew = metrics['priority'].get('total_reward')
        s_rew = metrics.get('static', {}).get('total_reward')
        if n_rew and p_rew and p_rew > 0:
            metrics['derived'] = {
                'nexus_vs_priority_reward_pct': round((n_rew - p_rew) / p_rew * 100, 2),
                'nexus_vs_static_reward_pct': round((n_rew - s_rew) / s_rew * 100, 2) if s_rew else None,
                'priority_vs_static_reward_pct': round((p_rew - s_rew) / s_rew * 100, 2) if s_rew else None,
            }
            # Selection working indicator (hit rates deviate from base)
            nexus_agents = metrics['nexus'].get('agents', {})
            ship_dev = nexus_agents.get('SHIP', {}).get('deviation_pp', 0)
            metrics['derived']['selection_working'] = abs(ship_dev) > 0.1

    # Cross-system hit rate comparison.
    # The synthetic priors (5/8/12/10%) are NOT the true fMoW event frequencies;
    # Static FIFO (no selection) gives the unbiased fMoW base rate.
    # Compare all systems against Static to measure selection lift.
    static_agents = metrics.get('static', {}).get('agents', {})
    if static_agents:
        hit_rate_comparison = {}
        for name in ['FIRE', 'FLOOD', 'SHIP', 'MONITOR']:
            s_info = static_agents.get(name, {})
            static_rate = s_info.get('hit_rate_pct', 0.0)
            comparison = {'fmow_base_rate_pct': round(static_rate, 2)}
            for sys in ['priority', 'nexus_no_arb', 'nexus_blind', 'nexus', 'nexus_noisy_priors', 'nexus_entropy']:
                sys_info = metrics.get(sys, {}).get('agents', {}).get(name, {})
                hr = sys_info.get('hit_rate_pct', 0.0)
                lift = hr - static_rate
                won = sys_info.get('images_won', 0)
                hit = sys_info.get('images_hit', 0)
                s_won = s_info.get('images_won', 0)
                s_hit = s_info.get('images_hit', 0)
                abs_lift = (hit - s_hit) / 1e6  # Extra detections vs Static (M)
                comparison[sys] = {
                    'hit_rate_pct': round(hr, 2),
                    'lift_vs_static_pp': round(lift, 2),
                    'abs_extra_detections_M': round(abs_lift, 3),
                }
            hit_rate_comparison[name] = comparison
        metrics['hit_rate_comparison'] = hit_rate_comparison

    output_path = output_dir / 'metrics_detail.json'
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Saved {output_path}")
    return metrics


# ---------------------------------------------------------------------------
# Section 10: Geographic coverage map
# ---------------------------------------------------------------------------

def _compute_trace_positions(run_dir, systems, max_per_system=6000):
    """Load execution trace lat/lon for listed systems via SGP4 propagation.

    Returns {system: {'lat': np.array, 'lon': np.array}} or {} if TLE unavailable.
    """
    from datetime import datetime as _dt, timedelta as _td
    try:
        from src.orbital.propagator import OrbitPropagator
        prop = OrbitPropagator()
    except Exception as e:
        print(f"  [geo] OrbitPropagator unavailable ({e}), skipping geographic plot")
        return {}

    epoch = _dt(2024, 1, 1, 0, 0, 0)
    result = {}

    for system in systems:
        alias = SYSTEM_ALIASES.get(system, system)
        filepath = run_dir / f"{system}_results.h5"
        if not filepath.exists():
            continue
        try:
            with h5py.File(str(filepath), 'r') as f:
                # Check both alias and direct name
                trace_key = alias if f'execution_traces/{alias}' in f else (
                    system if f'execution_traces/{system}' in f else None)
                if trace_key is None:
                    continue
                grp = f[f'execution_traces/{trace_key}']
                sat_ids_all = grp['sat_id'][:]
                sim_times_all = grp['sim_time'][:]
        except Exception as e:
            print(f"  [geo] Error reading traces for {system}: {e}")
            continue

        # Sub-sample to max_per_system points
        n = len(sat_ids_all)
        stride = max(1, n // max_per_system)
        sat_ids = sat_ids_all[::stride]
        sim_times = sim_times_all[::stride]

        # Round sim_times to nearest 60s to batch propagation calls
        rounded = (np.round(sim_times / 60) * 60).astype(int)
        unique_rt = np.unique(rounded)

        # Propagate all 143 sats at each unique rounded time
        pos_cache = {}
        for rt in unique_rt:
            try:
                t = epoch + _td(seconds=int(rt))
                positions = prop.get_all_positions(t)
                pos_cache[rt] = np.array([[p['lat'], p['lon']] for p in positions],
                                         dtype=np.float32)
            except Exception:
                pass

        # Map each sampled trace to lat/lon
        lats, lons = [], []
        for sid, rt in zip(sat_ids, rounded):
            if rt in pos_cache and 0 <= int(sid) < len(pos_cache[rt]):
                lats.append(pos_cache[rt][int(sid), 0])
                lons.append(pos_cache[rt][int(sid), 1])

        if lats:
            result[system] = {'lat': np.array(lats, dtype=np.float32),
                              'lon': np.array(lons, dtype=np.float32)}
            print(f"  [geo] {system}: {len(lats):,} trace points, "
                  f"{len(unique_rt)} propagation calls")

    return result


def plot_geographic_coverage(run_dir):
    """Plot geographic distribution of processed images per system.

    Shows where each allocation policy delivers compute results, revealing
    differences in eclipse compensation and ISL redistribution.
    """
    target_systems = [s for s in ['nexus', 'nexus_no_arb', 'priority', 'static']
                      if (run_dir / f"{s}_results.h5").exists()]
    if not target_systems:
        return

    print(f"  [geo] Propagating traces for: {', '.join(target_systems)} ...")
    positions = _compute_trace_positions(run_dir, target_systems)
    if not positions:
        return

    available = [s for s in target_systems if s in positions]
    n_sys = len(available)

    fig, axes = plt.subplots(2, n_sys, figsize=(5.5 * n_sys, 9),
                             squeeze=False)

    for col, system in enumerate(available):
        lat = positions[system]['lat']
        lon = positions[system]['lon']
        color = SYSTEM_COLORS.get(system, 'gray')
        label = SYSTEM_LABELS.get(system, system)

        # Top row: 2D hex density map (lat/lon scatter)
        ax_map = axes[0, col]
        hb = ax_map.hexbin(lon, lat, gridsize=45, cmap='YlOrRd', mincnt=1)
        ax_map.set_xlim(-180, 180)
        ax_map.set_ylim(-90, 90)
        ax_map.set_xlabel('Longitude (°)')
        ax_map.set_ylabel('Latitude (°)')
        ax_map.set_title(f'{label}\n({len(lat):,} sampled images)')
        # Geography reference lines
        ax_map.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.6)
        ax_map.set_xticks([-120, -60, 0, 60, 120])
        ax_map.set_yticks([-60, -30, 0, 30, 60])
        ax_map.grid(True, alpha=0.2, linewidth=0.4)
        plt.colorbar(hb, ax=ax_map, label='Image count', pad=0.02)

        # Bottom row: latitude histogram — clip to ±75° to suppress the
        # polar turnaround spike (orbit spends more time near inclination limit).
        ax_hist = axes[1, col]
        lat_clipped = np.array(lat)
        lat_clipped = lat_clipped[(lat_clipped >= -75) & (lat_clipped <= 75)]
        bin_edges = np.linspace(-75, 75, 31)
        ax_hist.hist(lat_clipped, bins=bin_edges, color=color, alpha=0.75,
                     density=True, orientation='vertical', edgecolor='none')
        ax_hist.set_xlabel('Latitude (°)')
        ax_hist.set_xlim(-78, 78)
        ax_hist.set_ylabel('Density' if col == 0 else '')
        ax_hist.axvline(0, color='gray', lw=0.8, ls='--', alpha=0.6)
        ax_hist.set_title('Latitude distribution (±75°)')
        ax_hist.grid(True, axis='y', alpha=0.3)

    fig.suptitle('Geographic Distribution of Processed Images\n'
                 '(97.5° inclination sun-synchronous orbit; ISL redistributes '
                 'eclipse-period images in Nexus)',
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'geographic_coverage.pdf', bbox_inches='tight')
    print("  Saved geographic_coverage.pdf")


# ---------------------------------------------------------------------------
# Section 11: Throughput timeline (gradual vs sharp cutoff)
# ---------------------------------------------------------------------------

def plot_throughput_timeline(datasets):
    """Per-timestep throughput showing eclipse-induced dips.

    Nexus (ISL) maintains smooth throughput during eclipse stress;
    Priority shows sharp periodic dips as eclipse drains battery and
    raises spot prices beyond low-WTP agents' thresholds.
    """
    available = [s for s in SYSTEM_ORDER if s in datasets]
    if not available:
        return

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    ax_thr, ax_acc = axes

    # Rolling window for smoothing (over ~10 min of sampled data)
    # sampled array has _MAX_PLOT_PTS=50K points over 72h → each point ≈ 5.2s of sim time
    # A 10-min window = 600s / 5.2s ≈ 115 sampled points
    WINDOW = 200  # ~17 minutes of smoothed throughput

    for system in available:
        d = datasets[system]
        color = SYSTEM_COLORS.get(system, 'gray')
        label = SYSTEM_LABELS.get(system, system)

        executed = d['executed'].astype(float)
        dropped = d['dropped'].astype(float)
        n = len(executed)

        time_h = _time_axis(d, n)

        # Throughput: images processed per sampled step (proportional to images/s)
        if n >= WINDOW:
            thr_smooth = np.convolve(executed, np.ones(WINDOW) / WINDOW, mode='valid')
            t_smooth = time_h[WINDOW // 2: WINDOW // 2 + len(thr_smooth)]
        else:
            thr_smooth = executed
            t_smooth = time_h

        ax_thr.plot(t_smooth, thr_smooth, color=color, label=label,
                    linewidth=1.0, alpha=0.85)

        # Acceptance fraction: executed / (executed + dropped), rolling mean
        total = executed + dropped
        acc_frac = np.where(total > 0, executed / total, np.nan)
        if n >= WINDOW:
            # Use pandas-style rolling: convolve over valid values
            valid = ~np.isnan(acc_frac)
            acc_filled = np.where(valid, acc_frac, 0.0)
            cnt = np.convolve(valid.astype(float), np.ones(WINDOW), mode='valid')
            acc_conv = np.convolve(acc_filled, np.ones(WINDOW), mode='valid')
            acc_smooth = np.where(cnt > 0, acc_conv / cnt, np.nan)
            ax_acc.plot(t_smooth, acc_smooth, color=color, label=label,
                        linewidth=1.0, alpha=0.85)
        else:
            ax_acc.plot(time_h, acc_frac, color=color, label=label,
                        linewidth=0.8, alpha=0.85)

    # Eclipse period reference lines (approximate: 37% eclipse fraction, period ≈ 94 min)
    ORBIT_PERIOD_H = 94 / 60   # ~1.567h
    ECLIPSE_FRAC = 0.37
    t_max = max(_get_total_duration_h(datasets[available[0]]), 1)
    n_orbits = int(t_max / ORBIT_PERIOD_H) + 1
    for i in range(n_orbits):
        t_start = i * ORBIT_PERIOD_H
        t_end = t_start + ORBIT_PERIOD_H * ECLIPSE_FRAC
        if t_start >= t_max:
            break
        t_end = min(t_end, t_max)
        for ax in axes:
            ax.axvspan(t_start, t_end, alpha=0.06, color='navy', zorder=0)

    ax_thr.set_ylabel('Images processed / sample step\n(rolling mean, ~17 min window)')
    ax_thr.legend(fontsize=9, ncol=3)
    ax_thr.grid(True, alpha=0.3)
    ax_thr.set_title('Throughput over time (shaded = eclipse periods)')

    ax_acc.set_ylabel('Acceptance fraction\n(executed / total arrivals, rolling mean)')
    ax_acc.set_xlabel('Simulation time (hours)')
    ax_acc.set_ylim(0, 1.05)
    ax_acc.grid(True, alpha=0.3)
    ax_acc.set_title('Acceptance rate — Nexus (ISL) maintains throughput; '
                     'Priority dips during eclipse')

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'throughput_timeline.pdf', bbox_inches='tight')
    print("  Saved throughput_timeline.pdf")


# ---------------------------------------------------------------------------
# Section 12: Latency metrics
# ---------------------------------------------------------------------------

def plot_latency_metrics(run_dir, datasets=None):
    """End-to-end latency: image capture → result availability.

    Fresh-event images have latency ≈ dt (1 timestep).
    Deferred images have latency = time spent in deferred queue (up to 300s TTL).
    Static/Priority have no deferred queue → all latency ≈ 0 (same-step processing).

    The third panel (completion-rate CDF) shows what fraction of *all arriving*
    images (executed + dropped) were processed within a given latency budget T.
    This combines throughput and latency into a single curve: systems that drop
    many images plateau at a low completion rate regardless of their latency.
    """
    target_systems = [s for s in SYSTEM_ORDER
                      if (run_dir / f"{s}_results.h5").exists()]

    latency_data = {}
    for system in target_systems:
        alias = SYSTEM_ALIASES.get(system, system)
        filepath = run_dir / f"{system}_results.h5"
        try:
            with h5py.File(str(filepath), 'r') as f:
                trace_key = alias if f'execution_traces/{alias}' in f else (
                    system if f'execution_traces/{system}' in f else None)
                if trace_key is None:
                    continue
                grp = f[f'execution_traces/{trace_key}']
                if 'latency_s' not in grp:
                    continue
                lat_ds = grp['latency_s']
                # Sample at most 100K values to avoid OOM
                n = len(lat_ds)
                stride = max(1, n // 100_000)
                lats = lat_ds[::stride].astype(np.float32)
                # Filter out zero-latency (fresh events or uninstrumented old runs)
                lats_all = lats
                lats_deferred = lats[lats > 1.5]  # > 1 timestep = was deferred
                latency_data[system] = {
                    'all': lats_all,
                    'deferred': lats_deferred,
                    'n_total': int(lat_ds.attrs.get('total_images', n)),
                }
        except Exception as e:
            print(f"  [latency] Error reading {system}: {e}")

    if not latency_data:
        print("  [latency] No latency_s data found (requires run with updated simulation code)")
        return

    # Compute summary stats
    stats = {}
    for system, d in latency_data.items():
        arr = d['all']
        if len(arr) == 0:
            continue
        stats[system] = {
            'mean': float(np.mean(arr)),
            'median': float(np.median(arr)),
            'p90': float(np.percentile(arr, 90)),
            'p99': float(np.percentile(arr, 99)),
            'max': float(np.max(arr)),
            'pct_deferred': 100.0 * len(d['deferred']) / max(len(arr), 1),
        }

    if not stats:
        print("  [latency] No latency data to plot")
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ax_bar, ax_cdf, ax_compl = axes

    systems_present = [s for s in SYSTEM_ORDER if s in stats]
    colors = [SYSTEM_COLORS.get(s, 'gray') for s in systems_present]
    labels = [SYSTEM_LABELS.get(s, s) for s in systems_present]

    # Bar chart: mean / median / P90
    x = np.arange(len(systems_present))
    width = 0.25
    means   = [stats[s]['mean']   for s in systems_present]
    medians = [stats[s]['median'] for s in systems_present]
    p90s    = [stats[s]['p90']    for s in systems_present]

    ax_bar.bar(x - width, means,   width, label='Mean',   color='#4c72b0', alpha=0.85)
    ax_bar.bar(x,         medians, width, label='Median', color='#55a868', alpha=0.85)
    ax_bar.bar(x + width, p90s,   width, label='P90',    color='#c44e52', alpha=0.85)

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, rotation=25, ha='right', fontsize=9)
    ax_bar.set_ylabel('Latency (seconds)')
    ax_bar.set_title('End-to-end latency: capture → result')
    ax_bar.legend()
    ax_bar.grid(True, axis='y', alpha=0.3)

    # Standard CDF (fraction of executed images) — symlog x so 1s jumps are visible
    for system, color, label in zip(systems_present, colors, labels):
        arr = latency_data[system]['all']
        if len(arr) == 0:
            continue
        arr_sorted = np.sort(arr)
        cdf = np.arange(1, len(arr_sorted) + 1) / len(arr_sorted)
        ax_cdf.plot(arr_sorted, cdf, color=color, label=label, linewidth=1.5)

    ax_cdf.set_xlabel('Latency (seconds, symlog)')
    ax_cdf.set_ylabel('Fraction of executed images')
    ax_cdf.set_title('Latency CDF (among executed images)')
    ax_cdf.set_xscale('symlog', linthresh=2)
    ax_cdf.legend(fontsize=9)
    ax_cdf.grid(True, alpha=0.3)
    ax_cdf.set_xlim(left=0)
    ax_cdf.axvline(300, color='red', ls='--', alpha=0.5, label='TTL (300s)')

    # Completion-rate CDF — y-axis is fraction of ALL arriving images.
    # Nexus plateaus at its completion rate (~66%); Static at ~45%.
    # A system that drops images never reaches 1.0 no matter how fast it is.
    # Symlog x-axis: spreads the 0–2s region so Static/Priority 1s jumps are
    # clearly visible alongside Nexus's 0–300s deferred ramp.
    for system, color, label in zip(systems_present, colors, labels):
        arr = latency_data[system]['all']
        if len(arr) == 0:
            continue
        # Completion rate from datasets if available, else estimate from latency sample
        if datasets is not None and system in datasets:
            d = datasets[system]
            total_exec  = d.get('executed_total', int(np.sum(d['executed'])))
            total_drop  = d.get('dropped_total',  int(np.sum(d['dropped'])))
            compl_rate  = total_exec / (total_exec + total_drop) if (total_exec + total_drop) > 0 else 1.0
        else:
            compl_rate = 1.0

        arr_sorted = np.sort(arr)
        # CDF scaled so the rightmost value = compl_rate, not 1.0
        cdf_scaled = np.arange(1, len(arr_sorted) + 1) / len(arr_sorted) * compl_rate
        ax_compl.plot(arr_sorted, cdf_scaled, color=color, label=label, linewidth=1.5)
        # Annotate plateau value at right edge of plot
        ax_compl.annotate(
            f'{compl_rate*100:.0f}%',
            xy=(1.002, compl_rate), xycoords=('axes fraction', 'data'),
            fontsize=7.5, color=color, va='center',
        )

    ax_compl.set_xlabel('Latency budget T (seconds, symlog)')
    ax_compl.set_ylabel('Fraction of ALL arriving images processed within T')
    ax_compl.set_title('Completion-rate CDF\n(drops penalize low-throughput systems regardless of latency)')
    ax_compl.set_xscale('symlog', linthresh=2)
    ax_compl.legend(fontsize=9)
    ax_compl.grid(True, alpha=0.3)
    ax_compl.set_xlim(left=0)
    ax_compl.set_ylim(0, 1.0)
    ax_compl.axvline(300, color='red', ls='--', alpha=0.4, label='TTL (300s)')

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'latency_metrics.pdf', bbox_inches='tight')
    print("  Saved latency_metrics.pdf")

    # Print table
    print("\n  Latency summary (seconds):")
    print(f"  {'System':<22} {'Mean':>7} {'Median':>8} {'P90':>7} {'P99':>7} "
          f"{'Max':>8} {'%Deferred':>10}")
    for system in systems_present:
        s = stats[system]
        print(f"  {SYSTEM_LABELS.get(system, system):<22} "
              f"{s['mean']:>7.1f} {s['median']:>8.1f} {s['p90']:>7.1f} "
              f"{s['p99']:>7.1f} {s['max']:>8.1f} {s['pct_deferred']:>9.1f}%")


# ---------------------------------------------------------------------------
# Section 13: Science Productivity Metrics
# ---------------------------------------------------------------------------

def _wtp_gap_from_hdf5(filepath, hdf5_key):
    """Compute mean(winner_wtps) - mean(loser_wtps) using chunked reads.

    Returns float or None if no auction data.
    """
    auc_path = f'auctions/{hdf5_key}'
    try:
        with h5py.File(str(filepath), 'r') as f:
            if auc_path not in f:
                return None
            grp = f[auc_path]
            if 'winner_wtps' not in grp or 'loser_wtps' not in grp:
                return None
            w_mean = float(_mean_ds(grp['winner_wtps']))
            l_mean = float(_mean_ds(grp['loser_wtps']))
            if l_mean == 0:
                return None
            return w_mean - l_mean
    except Exception as e:
        print(f"    [wtp_gap] {filepath}: {e}")
        return None


def _eclipse_efficiency_from_data(data):
    """Compute eclipse throughput efficiency from sampled auction data.

    Eclipse efficiency = mean success rate during eclipse / mean success rate during sunlit.
    Eclipse periods are inferred from declining battery SoC.
    Returns float or None if auction data not available.
    """
    auctions = data.get('auctions')
    if auctions is None:
        return None
    battery_soc = auctions.get('battery_soc')
    success = auctions.get('auction_success')
    if battery_soc is None or success is None or len(battery_soc) < 10:
        return None

    # Eclipse = SoC derivative < 0 (battery draining)
    deriv = np.gradient(battery_soc.astype(float))
    eclipse_mask = deriv < -1e-4
    sunlit_mask  = deriv > 1e-4

    if eclipse_mask.sum() < 5 or sunlit_mask.sum() < 5:
        return None

    success_f = success.astype(float)
    eclipse_rate = float(np.mean(success_f[eclipse_mask]))
    sunlit_rate  = float(np.mean(success_f[sunlit_mask]))
    if sunlit_rate < 1e-6:
        return None
    return eclipse_rate / sunlit_rate


def compute_collective_metrics(datasets, run_dir):
    """Compute science productivity, recall, load balance, and battery health.

    Returns a dict keyed by system name with keys:
        see                  – Scientific Energy Efficiency ($ reward per Wh consumed)
        recall               – {agent_key: fraction of arriving events detected}
        total_detections     – Absolute total event detections (sum images_hit across agents)
        wtp_gap              – Mean winner WTP minus mean loser WTP (market intelligence)
        eclipse_efficiency   – Success rate in eclipse / success rate in sunlit (ISL impact)
        reward_gini          – Gini coefficient of per-satellite total reward (load balance)
        cycle_depth          – Mean SoC depth-of-discharge per 94-min orbital period
        autonomy_margin      – Mean SoC minus critical SoC (headroom fraction)
        breach_rate          – Fraction of logged steps where min_soc < critical SoC
    """
    agent_keys = ['agent_0', 'agent_1', 'agent_2', 'agent_3']

    # Static FIFO = unbiased fMoW event frequency (best base-rate estimator)
    static_hit_rates = {}
    if 'static' in datasets and datasets['static'].get('agents'):
        for key in agent_keys:
            a = datasets['static']['agents'].get(key, {})
            won = int(a['images_won'][-1]) if len(a.get('images_won', [])) > 0 else 0
            hit = int(a['images_hit'][-1]) if len(a.get('images_hit', [])) > 0 else 0
            static_hit_rates[key] = hit / won if won > 0 else AGENT_BASE_RATES.get(key, 5.0) / 100
    else:
        for key in agent_keys:
            static_hit_rates[key] = AGENT_BASE_RATES.get(key, 5.0) / 100

    metrics = {}
    for system in SYSTEM_ORDER:
        if system not in datasets:
            continue
        d = datasets[system]
        alias    = SYSTEM_ALIASES.get(system, system)
        filepath = run_dir / f"{system}_results.h5"

        total_exec = d.get('executed_total', int(np.sum(d['executed'])))
        total_drop = d.get('dropped_total',  int(np.sum(d['dropped'])))
        total_arriving = total_exec + total_drop

        # Resolve total reward
        if 'exec_reward_total' in d:
            total_reward = d['exec_reward_total']
        elif d.get('economics') and 'reward_total' in d['economics']:
            total_reward = d['economics']['reward_total']
        else:
            total_reward = 0.0

        # --- Scientific Energy Efficiency ($/Wh) ---
        total_energy_Wh = total_exec * _ENERGY_PER_IMAGE_WH
        see = total_reward / total_energy_Wh if total_energy_Wh > 0 else 0.0

        # --- Detection Recall per agent ---
        # recall_i = events_detected_i / events_arriving_i
        # events_arriving_i ≈ total_arriving * base_rate_i (Static = unbiased estimator)
        recall = {}
        compl_rate = total_exec / total_arriving if total_arriving > 0 else 0.0
        if d.get('agents'):
            for key in agent_keys:
                a = d['agents'].get(key, {})
                hit = int(a['images_hit'][-1]) if len(a.get('images_hit', [])) > 0 else 0
                base = static_hit_rates.get(key, 0.05)
                events_arriving = total_arriving * base
                recall[key] = min(hit / events_arriving, 1.0) if events_arriving > 0 else 0.0
        else:
            # No per-agent hit tracking (old esa/phoenix runs without agent logging).
            # Approximate as completion_rate: valid for unbiased schedulers.
            # New runs have agent logging enabled and won't hit this path.
            for key in agent_keys:
                recall[key] = compl_rate

        # --- Per-satellite reward Gini (reads HDF5 directly) ---
        with h5py.File(str(filepath), 'r') as fc:
            hdf5_key = alias if f'executions/{alias}' in fc else system
        reward_gini = _load_per_sat_reward_gini(filepath, hdf5_key)

        # --- Battery health from states time series ---
        mean_soc = d['mean_soc']
        min_soc  = d.get('min_soc')
        times    = d['times']

        log_dt_s = float(times[1] - times[0]) if len(times) > 1 else 60.0
        steps_per_orbit = max(1, int(round(_ORBIT_PERIOD_S / log_dt_s)))
        n_orbits = len(mean_soc) // steps_per_orbit
        dods = [
            float(np.max(mean_soc[i * steps_per_orbit:(i + 1) * steps_per_orbit]) -
                  np.min(mean_soc[i * steps_per_orbit:(i + 1) * steps_per_orbit]))
            for i in range(n_orbits)
        ]
        cycle_depth     = float(np.mean(dods)) if dods else 0.0
        autonomy_margin = float(np.mean(mean_soc)) - _CRITICAL_SOC
        breach_rate     = float(np.mean(min_soc < _CRITICAL_SOC)) if min_soc is not None else 0.0

        # --- Total Detections (absolute event count, all agent types) ---
        total_detections = 0
        if d.get('agents'):
            for key in agent_keys:
                a = d['agents'].get(key, {})
                total_detections += int(a['images_hit'][-1]) if len(a.get('images_hit', [])) > 0 else 0

        # --- WTP Discrimination Gap (market intelligence: winner vs loser bid separation) ---
        wtp_gap = _wtp_gap_from_hdf5(filepath, hdf5_key)

        # --- Eclipse Throughput Efficiency (ISL impact: execution rate during eclipse) ---
        eclipse_efficiency = _eclipse_efficiency_from_data(d)

        metrics[system] = {
            'see':                see,
            'recall':             recall,
            'total_detections':   total_detections,
            'wtp_gap':            wtp_gap,
            'eclipse_efficiency': eclipse_efficiency,
            'reward_gini':        reward_gini,
            'cycle_depth':        cycle_depth,
            'autonomy_margin':    autonomy_margin,
            'breach_rate':        breach_rate,
        }

    return metrics


def plot_science_productivity(datasets, collective_metrics):
    """Section 13: Science per Watt, detection recall, and per-satellite load balance.

    Three panels:
      Left   — Scientific Energy Efficiency ($/Wh): how much reward per unit energy
      Centre — Detection Recall per event type: fraction of arriving events caught
      Right  — Per-satellite reward Gini: inequality of work distribution
    """
    available = [s for s in SYSTEM_ORDER if s in collective_metrics]
    if not available:
        print("  No data for science productivity plot, skipping")
        return

    colors = [SYSTEM_COLORS.get(s, 'gray') for s in available]
    labels = [SYSTEM_LABELS.get(s, s) for s in available]
    x = np.arange(len(available))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Collective Science Productivity Metrics', fontsize=13, fontweight='bold')

    # --- Panel 1: Scientific Energy Efficiency ---
    ax = axes[0]
    sees = [collective_metrics[s]['see'] for s in available]
    bars = ax.bar(x, sees, color=colors, alpha=0.85, width=0.6, edgecolor='white', linewidth=0.5)
    for bar, val in zip(bars, sees):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01 + 0.01,
                f'{val:.2f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('Scientific Energy Efficiency ($/Wh)', fontsize=10)
    ax.set_title('Science per Watt\n(Total Reward ÷ Total Energy Consumed)', fontsize=10)
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_ylim(bottom=0)

    # --- Panel 2: Detection Recall by event type ---
    ax = axes[1]
    agent_keys   = ['agent_0', 'agent_1', 'agent_2', 'agent_3']
    agent_names  = ['FIRE', 'FLOOD', 'SHIP', 'MONITOR']
    n_sys = len(available)
    width = 0.8 / n_sys
    xg = np.arange(len(agent_keys))
    for i, system in enumerate(available):
        recalls = [collective_metrics[system]['recall'].get(k, 0) * 100 for k in agent_keys]
        offset = (i - n_sys / 2 + 0.5) * width
        ax.bar(xg + offset, recalls, width,
               label=labels[i], color=colors[i], alpha=0.85)
    ax.axhline(100, color='black', ls='--', lw=1.5, alpha=0.6, label='Perfect recall')
    ax.set_xticks(xg)
    ax.set_xticklabels(agent_names, fontsize=10)
    ax.set_ylabel('Detection Recall (%)', fontsize=10)
    ax.set_title('Detection Recall by Event Type\n(events detected ÷ events arriving)', fontsize=10)
    ax.legend(fontsize=7, loc='upper right', ncol=2)
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_ylim(0, None)

    # --- Panel 3: Per-satellite reward Gini ---
    ax = axes[2]
    gini_data = [(s, collective_metrics[s]['reward_gini'], SYSTEM_COLORS.get(s, 'gray'),
                  SYSTEM_LABELS.get(s, s))
                 for s in available if collective_metrics[s]['reward_gini'] is not None]
    if gini_data:
        vs, vg, vc, vl = zip(*gini_data)
        bars = ax.bar(range(len(vs)), vg, color=vc, alpha=0.85, width=0.6,
                      edgecolor='white', linewidth=0.5)
        for bar, val in zip(bars, vg):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8)
        ax.set_xticks(range(len(vs)))
        ax.set_xticklabels(vl, rotation=30, ha='right', fontsize=9)
    ax.annotate('← lower = more equal load sharing', xy=(0.03, 0.05),
                xycoords='axes fraction', fontsize=8, color='gray')
    ax.set_ylabel('Gini Coefficient (per-satellite reward)', fontsize=10)
    ax.set_title('Spatial Load Balance\n(per-satellite reward inequality)', fontsize=10)
    ax.set_ylim(0, max(max(vg) * 1.15, 0.5) if gini_data else 1.0)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'science_productivity.pdf', bbox_inches='tight')
    print("  Saved science_productivity.pdf")


# ---------------------------------------------------------------------------
# Section 14: Battery Health & Operational Sustainability
# ---------------------------------------------------------------------------

def plot_battery_health(datasets, collective_metrics):
    """Section 14: Three battery health proxies across all systems.

    Left   — Mean depth-of-discharge (DoD) per 94-min orbital period
    Centre — Energy autonomy margin (mean SoC − 15% critical floor)
    Right  — Critical SoC breach rate (fraction of steps min_soc < 15%)
    """
    available = [s for s in SYSTEM_ORDER if s in collective_metrics]
    if not available:
        return

    colors = [SYSTEM_COLORS.get(s, 'gray') for s in available]
    labels = [SYSTEM_LABELS.get(s, s) for s in available]
    x = np.arange(len(available))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Battery Health & Operational Sustainability', fontsize=13, fontweight='bold')

    panels = [
        ([collective_metrics[s]['cycle_depth'] * 100 for s in available],
         'Mean Depth of Discharge (% SoC per orbit)',
         'Mean Cycle Depth\n(DoD per 94-min orbital period)',
         '← lower = less battery stress'),
        ([collective_metrics[s]['autonomy_margin'] * 100 for s in available],
         'Autonomy Margin (% SoC above 15% floor)',
         'Energy Autonomy Margin\n(mean SoC − critical SoC)',
         '↑ higher = more headroom for demand spikes'),
        ([collective_metrics[s]['breach_rate'] * 100 for s in available],
         'Critical SoC Breach Rate (% of steps)',
         'Critical SoC Breach Rate\n(fraction of steps min_soc < 15%)',
         '← lower = safer operation'),
    ]

    for ax, (vals, ylabel, title, note) in zip(axes, panels):
        bars = ax.bar(x, vals, color=colors, alpha=0.85, width=0.6,
                      edgecolor='white', linewidth=0.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01 + 0.05,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=9)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=10)
        ax.annotate(note, xy=(0.03, 0.97), xycoords='axes fraction',
                    fontsize=8, color='gray', va='top')
        ax.grid(True, axis='y', alpha=0.3)
        ax.set_ylim(bottom=0)

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'battery_health.pdf', bbox_inches='tight')
    print("  Saved battery_health.pdf")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description='Analyze Nexus simulation results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/analyze.py                        # Analyze latest run
  python scripts/analyze.py --run run_20260216     # Analyze specific run
  python scripts/analyze.py --list-runs            # List available runs
        """
    )
    parser.add_argument('--run', type=str, default=None,
                        help='Run ID to analyze (default: latest run)')
    parser.add_argument('--list-runs', action='store_true',
                        help='List all available simulation runs and exit')
    args = parser.parse_args()

    # Handle --list-runs
    if args.list_runs:
        print_available_runs()
        return

    # Get run directory
    run_dir = get_run_dir(args.run)
    if run_dir is None:
        if args.run:
            print(f"Error: Run '{args.run}' not found in results/raw/")
            print("\nAvailable runs:")
            print_available_runs()
        else:
            print("No simulation runs found in results/raw/")
            print("Run a simulation first with: python scripts/04_run_simulation.py")
        return

    # Load run metadata
    metadata_file = run_dir / 'run_metadata.json'
    if metadata_file.exists():
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        print(f"\n{'='*60}")
        print(f"Analyzing run: {metadata.get('run_id', run_dir.name)}")
        if metadata.get('run_name'):
            print(f"  Name: {metadata['run_name']}")
        print(f"  Timestamp: {metadata.get('timestamp', 'unknown')}")
        print(f"  Systems: {', '.join(metadata.get('systems', []))}")
        print(f"{'='*60}\n")

    # Create output directories for this run and redirect globals so all
    # plt.savefig() calls in helper functions use the per-run directories.
    run_fig_dir = RESULTS_DIR / "figures" / run_dir.name
    run_proc_dir = RESULTS_DIR / "processed" / run_dir.name
    run_fig_dir.mkdir(parents=True, exist_ok=True)
    run_proc_dir.mkdir(parents=True, exist_ok=True)
    global FIG_DIR, PROC_DIR
    FIG_DIR = run_fig_dir
    PROC_DIR = run_proc_dir

    # Load all available system results (iterate SYSTEM_ORDER to respect display ordering)
    datasets = {}
    for system in SYSTEM_ORDER:
        d = load_results(system, run_dir)
        if d is not None:
            datasets[system] = d

    if not datasets:
        print(f"No result files found in {run_dir}/")
        print("Run a simulation first.")
        return

    print(f"Loaded results for: {', '.join(datasets.keys())}\n")

    # Battery evolution (overlaid)
    print("[1/14] Battery evolution...")
    plot_battery_evolution(datasets)
    plt.close('all')

    # Throughput
    print("[2/14] Throughput plot...")
    plot_task_throughput(datasets)
    plt.close('all')

    # Nexus market dynamics
    print("[3/14] Nexus economics...")
    if 'nexus' in datasets:
        plot_nexus_economics(datasets['nexus'])
    plt.close('all')

    # Auction internals (2x2)
    print("[4/14] Auction analysis...")
    if 'nexus' in datasets:
        print_auction_outcomes(datasets['nexus'])
        plot_auction_visualizations(datasets['nexus'])
    plt.close('all')

    # Agent profits
    print("[5/14] Agent profit analysis...")
    if 'nexus' in datasets:
        print_agent_profits(datasets['nexus'])
        plot_agent_profits(datasets['nexus'])
    plt.close('all')

    # ISL arbitrage
    print("[6/14] Arbitrage analysis...")
    analyze_arbitrage(run_dir)
    plt.close('all')

    # Starvation (rejection rates only) + price factor decomposition
    print("[7/14] Starvation & pricing factors...")
    economic_systems = {k: v for k, v in datasets.items()
                        if k in ('nexus', 'nexus_entropy', 'nexus_no_arb', 'nexus_noisy_priors', 'nexus_blind', 'flat')}
    if economic_systems:
        plot_starvation_metrics(economic_systems, FIG_DIR / 'starvation_metrics.pdf')
    plt.close('all')
    if 'nexus' in datasets and datasets['nexus'].get('auctions'):
        plot_price_factor_decomposition(datasets['nexus'], FIG_DIR / 'price_decomposition.pdf')
    plt.close('all')

    # Cross-system hit rate comparison (uses fMoW base rate from Static FIFO)
    print("[8/14] Cross-system hit rate comparison...")
    plot_cross_system_hit_rates(datasets)
    plt.close('all')

    # Model tier selection analysis
    print("[9/14] Model tier selection & agent dropout dynamics...")
    if 'nexus' in datasets:
        plot_model_tier_selection(datasets)
    plt.close('all')

    # Geographic coverage
    print("[10/14] Geographic coverage map (requires TLE propagation ~10s)...")
    plot_geographic_coverage(run_dir)
    plt.close('all')

    # Throughput timeline (gradual vs sharp cutoff)
    print("[11/14] Throughput timeline (eclipse dip analysis)...")
    plot_throughput_timeline(datasets)
    plt.close('all')

    # Latency metrics
    print("[12/14] Latency metrics (requires fresh simulation run for full data)...")
    plot_latency_metrics(run_dir, datasets=datasets)
    plt.close('all')

    # Collective science productivity (SEE, recall, load balance Gini)
    print("[13/14] Science productivity metrics (SEE, recall, Gini)...")
    collective_metrics = compute_collective_metrics(datasets, run_dir)
    plot_science_productivity(datasets, collective_metrics)
    plt.close('all')

    # Battery health (cycle depth, autonomy margin, breach rate)
    print("[14/14] Battery health metrics (cycle depth, autonomy, breach rate)...")
    plot_battery_health(datasets, collective_metrics)
    plt.close('all')

    # Summary table
    print("\n[Metrics] Summary metrics...")
    compute_metrics(datasets, PROC_DIR, collective_metrics=collective_metrics)
    print_system_comparison_table(datasets, run_dir, collective_metrics=collective_metrics)

    # Machine-readable JSON metrics (now includes cross-system hit rate comparison)
    json_metrics = save_json_metrics(datasets, run_dir, PROC_DIR)
    # Print quick derived summary if available
    derived = json_metrics.get('derived', {})
    if derived:
        print(f"\n  Nexus vs Priority: {derived.get('nexus_vs_priority_reward_pct', 'N/A'):+.2f}%")
        print(f"  Nexus vs Static:   {derived.get('nexus_vs_static_reward_pct', 'N/A'):+.2f}%")
        print(f"  Selection working: {derived.get('selection_working', '?')}")
    # Print cross-system hit rate summary
    hr_cmp = json_metrics.get('hit_rate_comparison', {})
    if hr_cmp:
        print("\n  Hit rate lift vs Static FIFO (fMoW base rate):")
        print(f"  {'Agent':<8} {'Base%':>7} {'Priority':>11} {'Nexus':>11}")
        for name in ['FIRE', 'FLOOD', 'SHIP', 'MONITOR']:
            info = hr_cmp.get(name, {})
            base = info.get('fmow_base_rate_pct', 0)
            p_lift = info.get('priority', {}).get('lift_vs_static_pp', 0)
            n_lift = info.get('nexus', {}).get('lift_vs_static_pp', 0)
            print(f"  {name:<8} {base:>7.2f}% {p_lift:>+10.2f}pp {n_lift:>+10.2f}pp")

    # SoC-bucketed agent wins (staggered dropout validation — only if new run data)
    print("[New] SoC-bucketed agent execution (staggered dropout validation)...")
    plot_soc_bucketed_wins(run_dir)
    plt.close('all')

    print(f"\n{'='*60}")
    print("Analysis complete!")
    print(f"  Figures saved to: {FIG_DIR}")
    print(f"  Metrics saved to: {PROC_DIR}")
    print(f"{'='*60}\n")


def plot_soc_bucketed_wins(run_dir):
    """Plot per-agent execution counts by SoC bucket for Nexus variants.

    Validates staggered dropout: at low SoC, high-value agents (fire, flood) should
    dominate while low-value agents (monitor) drop out.  Requires new run data with
    winner_task_ids tracking enabled.
    """
    BUCKET_LABELS = ['< 0.22\n(critical)', '0.22–0.35\n(stressed)', '0.35–0.50\n(moderate)', '> 0.50\n(healthy)']
    AGENT_COLORS_LOCAL = ['#D62828', '#2E86AB', '#F18F01', '#888888']
    AGENT_NAMES_LOCAL  = ['Fire', 'Flood', 'Ship', 'Monitor']

    systems_to_plot = ['nexus', 'nexus_no_arb', 'priority', 'static']
    available = []
    data_by_sys = {}

    for system in systems_to_plot:
        h5_path = run_dir / f"{system}_results.h5"
        if not h5_path.exists():
            continue
        alias = SYSTEM_ALIASES.get(system, system)
        try:
            with h5py.File(str(h5_path), 'r') as f:
                hdf5_key = alias if f'executions/{alias}' in f else system
                soc_key = f'soc_analysis/{hdf5_key}'
                if soc_key not in f:
                    continue
                wins = f[soc_key]['wins'][:]  # shape (4 agents, 4 buckets)
                data_by_sys[system] = wins
                available.append(system)
        except Exception as e:
            print(f"    [soc_wins] {system}: {e}")

    if not available:
        print("  No soc_analysis data found (requires new run with winner_task_ids tracking)")
        return

    n_sys = len(available)
    fig, axes = plt.subplots(1, n_sys, figsize=(4 * n_sys, 4), sharey=False)
    if n_sys == 1:
        axes = [axes]

    for ax, system in zip(axes, available):
        wins = data_by_sys[system]  # (4 agents, 4 buckets)
        # Normalize: fraction of each bucket's total wins per agent
        bucket_totals = wins.sum(axis=0).clip(min=1)
        fracs = wins / bucket_totals[np.newaxis, :]  # (4 agents, 4 buckets)

        x = np.arange(4)
        width = 0.18
        for aid in range(4):
            offset = (aid - 1.5) * width
            ax.bar(x + offset, fracs[aid], width,
                   label=AGENT_NAMES_LOCAL[aid], color=AGENT_COLORS_LOCAL[aid],
                   edgecolor='white', linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels(BUCKET_LABELS, fontsize=7)
        ax.set_title(SYSTEM_LABELS.get(system, system), fontsize=9)
        ax.set_ylabel('Fraction of bucket wins' if system == available[0] else '')
        ax.set_ylim(0, 1)
        ax.yaxis.grid(True, ls=':', lw=0.4, alpha=0.4)
        ax.set_axisbelow(True)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if system == available[0]:
            ax.legend(fontsize=7, loc='upper right')

    fig.suptitle('Per-Agent Win Distribution by Battery SoC Bucket', fontsize=10, fontweight='bold')
    fig.tight_layout()
    out = FIG_DIR / 'soc_bucketed_wins.pdf'
    fig.savefig(out, dpi=300, bbox_inches='tight')
    print(f"  Saved {out}")


if __name__ == "__main__":
    main()
