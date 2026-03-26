#!/usr/bin/env python3
"""
replay_trace.py — Replay a Nexus simulation execution trace on the Jetson Orin Nano.

Loads the sampled execution trace from a simulation HDF5 file, then runs each
recorded image through the corresponding EfficientNet model tier on the Jetson GPU.
Records actual latency, GPU power, and (if fMoW images are available) detection output.

This validates the simulation's power model: the SoC trajectory derived from
measured energy-per-image should match the simulation's predicted SoC evolution.

Usage:
    # Transfer trace from cluster first:
    scp user@cluster:/path/to/nexus_results.h5 /tmp/nexus_results.h5

    # Run replay (random tensors if fMoW images unavailable):
    python hardware/replay_trace.py --trace /tmp/nexus_results.h5 --system nexus

    # Run replay with actual fMoW images:
    python hardware/replay_trace.py \
        --trace /tmp/nexus_results.h5 \
        --system nexus \
        --images /path/to/fmow/ \
        --sample-pct 0.05
"""

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

try:
    import torch
    import torchvision.models as tv_models
    import torchvision.transforms as T
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

_script_dir = Path(__file__).parent
sys.path.insert(0, str(_script_dir))

try:
    from power_monitor import read_tegrastats_line
    POWER_AVAILABLE = True
except ImportError:
    POWER_AVAILABLE = False

PREPROCESS = T.Compose([
    T.Resize(256), T.CenterCrop(224), T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
]) if TORCH_AVAILABLE else None


# ---------------------------------------------------------------------------
# Model cache
# ---------------------------------------------------------------------------

_MODEL_CACHE = {}
TIER_MODELS = {
    'light':    'efficientnet_b0',
    'standard': 'efficientnet_b2',
    'heavy':    'efficientnet_b3',
}


def get_model(tier):
    """Load (or return cached) model for the given tier, in FP16 eval mode."""
    if tier not in _MODEL_CACHE:
        fn = TIER_MODELS.get(tier, 'efficientnet_b3')
        model = getattr(tv_models, fn)(weights='IMAGENET1K_V1')
        _MODEL_CACHE[tier] = model.cuda().half().eval()
    return _MODEL_CACHE[tier]


# ---------------------------------------------------------------------------
# Power reading
# ---------------------------------------------------------------------------

def read_gpu_power_mw():
    if not POWER_AVAILABLE:
        return None
    ts = read_tegrastats_line()
    if ts:
        for key in ('VDD_GPU_SOC_mw', 'GPU_mw'):
            if key in ts:
                return ts[key]
    return None


# ---------------------------------------------------------------------------
# Image loading helpers
# ---------------------------------------------------------------------------

def try_load_fmow_image(image_id, image_root):
    """Try to load a fMoW image given its path relative to image_root."""
    if not image_id or not image_root:
        return None
    # image_id may look like 'train/port/port_00123/port_00123_0.jpg'
    for candidate in [
        Path(image_root) / image_id,
        Path(image_root) / Path(image_id).name,
    ]:
        if candidate.exists():
            try:
                from PIL import Image
                img = Image.open(candidate).convert('RGB')
                return PREPROCESS(img).unsqueeze(0)
            except Exception:
                pass
    return None


# ---------------------------------------------------------------------------
# Battery SoC simulation from measured energy
# ---------------------------------------------------------------------------

def simulate_soc_from_energy(energy_wh_per_image, sim_times_s, solar_params):
    """Compute SoC trajectory from measured energy consumption.

    Args:
        energy_wh_per_image: array of measured energy per image (Wh)
        sim_times_s:         simulation timestamps for each image (s)
        solar_params:        dict with battery_capacity_wh, solar_max_w, idle_power_w

    Returns:
        (times_s, soc_trajectory) arrays
    """
    capacity = solar_params['battery_capacity_wh']
    solar_max = solar_params['solar_max_w']
    idle_w    = solar_params['idle_power_w']
    soc = solar_params['initial_soc']

    orbit_period_s = 5640.0   # ~94-minute orbit
    eclipse_frac   = 0.372    # 35.1 / 94.4 min

    times  = [0.0]
    socs   = [soc]

    for i in range(1, len(sim_times_s)):
        dt = sim_times_s[i] - sim_times_s[i - 1]
        if dt <= 0:
            continue

        # Approximate eclipse detection from orbital phase
        phase = (sim_times_s[i] % orbit_period_s) / orbit_period_s
        in_eclipse = phase > (1 - eclipse_frac)
        solar_w = 0.0 if in_eclipse else solar_max * 0.5  # avg angle factor

        # Measured task power from energy/latency
        task_w = energy_wh_per_image[i] * 3600 / max(dt, 1e-6)

        net_w = solar_w - idle_w - task_w
        delta_wh = net_w * dt / 3600.0
        soc = max(0.0, min(1.0, soc + delta_wh / capacity))
        times.append(sim_times_s[i])
        socs.append(soc)

    return np.array(times), np.array(socs)


# ---------------------------------------------------------------------------
# Main replay loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Replay Nexus simulation trace on Jetson')
    parser.add_argument('--trace',      type=str,   required=True,
                        help='Path to simulation HDF5 results file')
    parser.add_argument('--system',     type=str,   default='nexus',
                        help='System to replay from trace (default: nexus)')
    parser.add_argument('--images',     type=str,   default=None,
                        help='Root directory for fMoW images (optional)')
    parser.add_argument('--sample-pct', type=float, default=1.0,
                        help='Fraction of trace to replay 0–1 (default: 1.0 = all)')
    parser.add_argument('--output',     type=str,   default='results/jetson/replay_results.json',
                        help='Output JSON path')
    parser.add_argument('--satellite',  type=int,   default=None,
                        help='Replay only this satellite ID (default: all)')
    args = parser.parse_args()

    if not TORCH_AVAILABLE:
        print("ERROR: PyTorch not available. Install the Jetson wheel.")
        sys.exit(1)
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available.")
        sys.exit(1)

    # Load trace
    print(f"Loading trace: {args.trace} / execution_traces/{args.system}")
    with h5py.File(args.trace, 'r') as f:
        grp_path = f'execution_traces/{args.system}'
        if grp_path not in f:
            print(f"ERROR: '{grp_path}' not found in HDF5. "
                  f"Available keys: {list(f.keys())}")
            sys.exit(1)
        grp = f[grp_path]
        sat_ids    = grp['sat_id'][:]
        image_ids  = [x.decode() for x in grp['image_id'][:]]
        tiers      = [x.decode() for x in grp['model_tier'][:]]
        categories = [x.decode() for x in grp['category'][:]]
        sim_times  = grp['sim_time'][:]
        total_orig = grp.attrs.get('total_images', len(sat_ids))
        sample_n   = grp.attrs.get('sample_n', 20)

    print(f"Trace: {len(image_ids)} records "
          f"(sampled 1:{sample_n} of {total_orig} total images)")

    # Filter by satellite if requested
    if args.satellite is not None:
        mask = sat_ids == args.satellite
        image_ids  = [x for x, m in zip(image_ids, mask) if m]
        tiers      = [x for x, m in zip(tiers, mask) if m]
        categories = [x for x, m in zip(categories, mask) if m]
        sim_times  = sim_times[mask]
        print(f"Filtered to satellite {args.satellite}: {len(image_ids)} records")

    # Subsample if requested
    n_total = len(image_ids)
    n_run   = max(1, int(n_total * args.sample_pct))
    if n_run < n_total:
        idx        = np.random.choice(n_total, n_run, replace=False)
        idx        = np.sort(idx)
        image_ids  = [image_ids[i] for i in idx]
        tiers      = [tiers[i]     for i in idx]
        categories = [categories[i] for i in idx]
        sim_times  = sim_times[idx]
        print(f"Subsampled to {n_run} records ({args.sample_pct*100:.0f}%)")

    # Warmup each model
    print("Warming up models...")
    dummy = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        for tier_name in set(tiers):
            m = get_model(tier_name)
            for _ in range(20):
                _ = m(dummy.cuda().half())
        torch.cuda.synchronize()

    # Replay
    records = []
    print(f"Replaying {len(image_ids)} inferences...")

    with torch.no_grad():
        for i, (image_id, tier, cat, sim_t) in enumerate(
                zip(image_ids, tiers, categories, sim_times)):

            # Load image or fall back to random tensor
            inp = try_load_fmow_image(image_id, args.images)
            used_real_image = inp is not None
            if inp is None:
                inp = torch.randn(1, 3, 224, 224)

            model = get_model(tier)
            pwr_before = read_gpu_power_mw()

            t0 = time.perf_counter()
            out = model(inp.cuda().half())
            torch.cuda.synchronize()
            t1 = time.perf_counter()

            pwr_after = read_gpu_power_mw()
            latency_s = t1 - t0
            pwr_mw    = ((pwr_before or 0) + (pwr_after or 0)) / 2.0
            energy_wh = pwr_mw / 1000.0 * latency_s / 3600.0

            records.append({
                'image_id':       image_id,
                'model_tier':     tier,
                'category':       cat,
                'sim_time_s':     float(sim_t),
                'latency_s':      latency_s,
                'gpu_power_mw':   pwr_mw if pwr_mw else None,
                'energy_wh':      energy_wh if pwr_mw else None,
                'used_real_image': used_real_image,
                'top1_class':     int(out.argmax(dim=1).item()),
            })

            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(image_ids)} done  "
                      f"lat={latency_s*1000:.1f}ms  pwr={pwr_mw:.0f}mW", flush=True)

    # Aggregate statistics
    lats    = np.array([r['latency_s'] for r in records])
    pwrs_mw = np.array([r['gpu_power_mw'] for r in records if r['gpu_power_mw']])
    engs    = np.array([r['energy_wh']    for r in records if r['energy_wh']])
    real_img_count = sum(r['used_real_image'] for r in records)

    stats = {
        'n_records':          len(records),
        'n_real_images_used': real_img_count,
        'latency': {
            'p50_s': float(np.percentile(lats, 50)),
            'p95_s': float(np.percentile(lats, 95)),
            'mean_s': float(np.mean(lats)),
        },
    }
    if len(pwrs_mw):
        stats['gpu_power_mw'] = {
            'mean': float(np.mean(pwrs_mw)),
            'p95':  float(np.percentile(pwrs_mw, 95)),
        }
    if len(engs):
        stats['energy_per_image_wh'] = {
            'mean': float(np.mean(engs)),
            'total': float(np.sum(engs)),
        }

    # Simulate SoC trajectory from measured energy
    soc_times, soc_traj = simulate_soc_from_energy(
        energy_wh_per_image=np.array([r.get('energy_wh') or 0 for r in records]),
        sim_times_s=sim_times,
        solar_params={
            'battery_capacity_wh': 100.0,
            'solar_max_w': 120.0,
            'idle_power_w': 25.0,
            'initial_soc': 0.80,
        }
    )
    stats['soc_trajectory'] = {
        'min': float(soc_traj.min()),
        'final': float(soc_traj[-1]),
        'times_s': soc_times.tolist()[:100],    # first 100 points for JSON
        'soc_values': soc_traj.tolist()[:100],
    }

    # Save output
    output = {
        'system':     args.system,
        'trace_file': args.trace,
        'stats':      stats,
        'records_sample': records[:50],   # first 50 detailed records
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2, default=float)

    print(f"\nResults saved to {out_path}")
    print(f"Latency p50={stats['latency']['p50_s']*1000:.1f}ms  "
          f"p95={stats['latency']['p95_s']*1000:.1f}ms")
    if 'gpu_power_mw' in stats:
        print(f"GPU power mean={stats['gpu_power_mw']['mean']:.0f}mW")
    print(f"SoC min={stats['soc_trajectory']['min']:.3f}  "
          f"final={stats['soc_trajectory']['final']:.3f}")


if __name__ == '__main__':
    main()
