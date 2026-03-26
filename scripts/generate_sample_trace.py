#!/usr/bin/env python3
"""
generate_sample_trace.py — Create a small synthetic execution trace for Jetson testing.

Produces a minimal HDF5 file with the same schema as a real simulation trace
so all hardware/ scripts work without needing the full 15 GB cluster output.

Usage:
    python scripts/generate_sample_trace.py \
        --output data/sample/nexus_sample_trace.h5 \
        --n-records 5000
"""

import argparse
import os
import sys
from pathlib import Path

import h5py
import numpy as np

TIER_DIST = {'light': 0.10, 'standard': 0.25, 'heavy': 0.65}
CATEGORIES = ['airport', 'port', 'oil_or_gas_facility', 'construction_site',
              'storage_tanks', 'parking_lot', 'ship', 'flooded_road', 'forest_fire', '_default']

rng = np.random.default_rng(42)


def make_image_ids(n):
    cats = rng.choice(CATEGORIES, size=n)
    ids = [f'train/{c}/{c}_{i}/rgb_{i}.tif'.encode() for i, c in enumerate(cats)]
    return np.array(ids, dtype=object), cats.astype(object)


def make_tiers(n):
    weights = list(TIER_DIST.values())
    choices = rng.choice(list(TIER_DIST.keys()), size=n, p=weights)
    return choices.astype(object)


def make_latencies(n, deferred_frac=0.35):
    """Mix of fresh (≈1s) and deferred (1–300s) latencies."""
    is_deferred = rng.random(n) < deferred_frac
    lat = np.where(is_deferred,
                   rng.uniform(2.0, 300.0, n),
                   rng.uniform(0.5, 1.5, n))
    return lat.astype(np.float32)


def write_trace(path: Path, n: int):
    path.parent.mkdir(parents=True, exist_ok=True)

    image_ids, categories = make_image_ids(n)
    tiers = make_tiers(n)
    sat_ids = rng.integers(0, 143, size=n).astype(np.int16)
    sim_times = np.sort(rng.uniform(0.0, 72 * 3600, n)).astype(np.float32)
    latencies = make_latencies(n)

    # Build execution_traces group (matches real HDF5 schema)
    with h5py.File(str(path), 'w') as f:
        grp = f.require_group('execution_traces/nexus')
        dt_obj = h5py.special_dtype(vlen=str)
        grp.create_dataset('image_id',   data=image_ids,  dtype=dt_obj)
        grp.create_dataset('category',   data=categories, dtype=dt_obj)
        grp.create_dataset('model_tier', data=tiers,      dtype=dt_obj)
        grp.create_dataset('sat_id',     data=sat_ids)
        grp.create_dataset('sim_time',   data=sim_times)
        grp.create_dataset('latency_s',  data=latencies)
        grp['latency_s'].attrs['total_images'] = n

        # Minimal executions group (used by analyze.py load_results)
        # Use 60-second resolution to keep file small
        dt_step = 60.0
        n_steps = int(72 * 3600 / dt_step)  # 4320 steps
        exec_grp = f.require_group('executions/nexus')
        step_times = np.linspace(0, 72 * 3600, n_steps, dtype=np.float32)
        # Spread the n records across steps
        exec_counts = np.zeros(n_steps, dtype=np.int32)
        step_indices = np.searchsorted(step_times, sim_times).clip(0, n_steps - 1)
        for idx in step_indices:
            exec_counts[idx] += 1
        drop_counts = (exec_counts * rng.uniform(0.5, 1.5, n_steps)).astype(np.int32)

        exec_grp.create_dataset('executed', data=exec_counts)
        exec_grp.create_dataset('dropped',  data=drop_counts)

        # Reward: ~$25 per executed image
        reward_per_step = exec_counts.astype(np.float32) * 25.0
        exec_grp.create_dataset('reward', data=reward_per_step)

        # Minimal states group
        n_snap = 72 * 60  # one snapshot per minute
        states = f.require_group('states')
        times_s = np.linspace(0, 72 * 3600, n_snap, dtype=np.float32)
        # Simulate SoC cycling between 0.15 and 0.80
        soc_cycle = 0.475 + 0.325 * np.sin(2 * np.pi * times_s / (94 * 60))
        soc_cycle = np.clip(soc_cycle, 0.15, 0.85).astype(np.float32)
        temp = (60.0 + 10.0 * np.sin(2 * np.pi * times_s / (94 * 60))).astype(np.float32)

        states.create_dataset('times',     data=times_s)
        states.create_dataset('mean_soc',  data=soc_cycle)
        states.create_dataset('std_soc',   data=np.full(n_snap, 0.05, dtype=np.float32))
        states.create_dataset('min_soc',   data=(soc_cycle - 0.08).clip(0.15))
        states.create_dataset('mean_temp', data=temp)
        states.create_dataset('max_temp',  data=(temp + 5.0))

    size_kb = path.stat().st_size / 1024
    print(f"  Wrote {path}  ({n:,} records, {size_kb:.0f} KB)")


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic Nexus sample trace')
    parser.add_argument('--output', default='hardware/data/nexus_sample_trace.h5')
    parser.add_argument('--n-records', type=int, default=5000,
                        help='Number of execution records (default: 5000)')
    args = parser.parse_args()

    out = Path(args.output)
    print(f"Generating sample trace: {out} ({args.n_records:,} records) ...")
    write_trace(out, args.n_records)
    print("Done.")


if __name__ == '__main__':
    main()
