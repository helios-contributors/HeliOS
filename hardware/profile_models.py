#!/usr/bin/env python3
"""
profile_models.py — Measure EfficientNet-B0/B2/B3 latency, power, and accuracy
on the Jetson Orin Nano. Writes results to JSON for simulation calibration.

Usage:
    python hardware/profile_models.py --output results/jetson/model_profiles.json
    python hardware/profile_models.py --images /path/to/fmow_sample/ --n-images 500
    python hardware/profile_models.py --use-trt   # TensorRT FP16 (faster)

Output JSON format:
    {
      "device": "Jetson Orin Nano 8GB",
      "timestamp": "2026-03-01T10:00:00",
      "pytorch_version": "2.1.0",
      "precision": "float16",
      "tiers": {
        "light":    {"arch": "EfficientNet-B0", "latency_p50_s": 0.042, ...},
        "standard": {"arch": "EfficientNet-B2", "latency_p50_s": 0.091, ...},
        "heavy":    {"arch": "EfficientNet-B3", "latency_p50_s": 0.148, ...}
      }
    }
"""

import argparse
import json
import os
import re
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Try importing torch — provide a helpful error if not installed
# ---------------------------------------------------------------------------
try:
    import torch
    import torchvision.models as tv_models
    import torchvision.transforms as T
except ImportError:
    print("ERROR: PyTorch not found. Install the Jetson wheel:")
    print("  pip install --pre torch torchvision \\")
    print("    --index-url https://developer.download.nvidia.com/"
          "compute/redist/jp/v60/pytorch/")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Power reading (from power_monitor module)
# ---------------------------------------------------------------------------
_script_dir = Path(__file__).parent
sys.path.insert(0, str(_script_dir))
try:
    from power_monitor import read_ina3221_rails, read_tegrastats_line
    POWER_AVAILABLE = True
except ImportError:
    POWER_AVAILABLE = False


def read_gpu_power_mw():
    """Best-effort GPU power in milliwatts via INA3221 sysfs (instantaneous).

    Reads directly from /sys rather than spawning tegrastats — tegrastats is a
    daemon (start/stop) on this JetPack version and cannot be called per-inference.
    """
    if POWER_AVAILABLE:
        rails = read_ina3221_rails()
        for name, mw in rails.items():
            if 'GPU' in name.upper():
                return mw
    return None


# ---------------------------------------------------------------------------
# Model tier definitions
# ---------------------------------------------------------------------------

TIERS = {
    'light': {
        'arch':    'EfficientNet-B0',
        'fn':      'efficientnet_b0',
        'weights': 'IMAGENET1K_V1',
    },
    'standard': {
        'arch':    'EfficientNet-B2',
        'fn':      'efficientnet_b2',
        'weights': 'IMAGENET1K_V1',
    },
    'heavy': {
        'arch':    'EfficientNet-B3',
        'fn':      'efficientnet_b3',
        'weights': 'IMAGENET1K_V1',
    },
}

PREPROCESS = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

def load_images(image_dir, n_images=200):
    """Load up to n_images from image_dir (jpg/png). Returns list of tensors."""
    from PIL import Image
    paths = []
    for ext in ('*.jpg', '*.jpeg', '*.png'):
        paths.extend(sorted(Path(image_dir).rglob(ext)))
    paths = paths[:n_images]
    if not paths:
        print(f"WARNING: no images found in {image_dir}, using random tensors")
        return None
    imgs = []
    for p in paths:
        try:
            img = Image.open(p).convert('RGB')
            imgs.append(PREPROCESS(img).unsqueeze(0))
        except Exception:
            pass
    print(f"Loaded {len(imgs)} images from {image_dir}")
    return imgs


def make_random_images(n=200):
    """Fall-back: random tensors (valid for latency/power but not accuracy)."""
    return [torch.randn(1, 3, 224, 224) for _ in range(n)]


# ---------------------------------------------------------------------------
# Single-tier profiling
# ---------------------------------------------------------------------------

def _start_tegrastats(logfile, interval_ms=100):
    """Start tegrastats daemon writing to logfile. Returns True on success."""
    try:
        subprocess.Popen(
            ['tegrastats', '--interval', str(interval_ms),
             '--logfile', logfile, '--start'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        time.sleep(0.3)  # let daemon write at least one line
        return True
    except Exception:
        return False


def _stop_tegrastats():
    try:
        subprocess.run(['tegrastats', '--stop'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=3)
    except Exception:
        pass


def _parse_tegrastats_log(logfile):
    """Read all power samples from a tegrastats logfile, return mean mW per rail."""
    rail_samples = {}
    try:
        with open(logfile) as f:
            for line in f:
                for m in re.finditer(r'(\w+)\s+(\d+)mW/\d+mW', line):
                    rail_samples.setdefault(m.group(1), []).append(float(m.group(2)))
    except Exception:
        return {}
    return {k: float(np.mean(v)) for k, v in rail_samples.items() if v}


def profile_tier(tier_name, cfg, images, n_warmup=30, use_trt=False):
    """Run inference and measure latency/power for one model tier.

    Args:
        tier_name: 'light' / 'standard' / 'heavy'
        cfg:       tier config dict from TIERS
        images:    list of (1, 3, 224, 224) float tensors
        n_warmup:  number of warmup inferences before measurement
        use_trt:   if True, compile with torch_tensorrt (FP16)

    Returns:
        dict with latency / power / energy statistics
    """
    print(f"\n  [{tier_name}] Loading {cfg['arch']}...", flush=True)
    model_fn = getattr(tv_models, cfg['fn'])
    model = model_fn(weights=cfg['weights']).cuda().half().eval()

    if use_trt:
        try:
            import torch_tensorrt
            model = torch_tensorrt.compile(
                model,
                inputs=[torch_tensorrt.Input((1, 3, 224, 224), dtype=torch.float16)],
                enabled_precisions={torch.float16},
            )
            print(f"  [{tier_name}] TensorRT compiled", flush=True)
        except Exception as e:
            print(f"  [{tier_name}] TensorRT failed ({e}), using PyTorch FP16")

    # Warmup (no power measurement — let GPU reach steady state first)
    print(f"  [{tier_name}] Warming up ({n_warmup} iters)...", flush=True)
    with torch.no_grad():
        for img in images[:n_warmup]:
            _ = model(img.cuda().half())
        torch.cuda.synchronize()

    # Start tegrastats daemon for the measurement window
    teg_log = f'/tmp/_nexus_teg_{tier_name}.log'
    power_daemon = _start_tegrastats(teg_log)
    if not power_daemon:
        # Fallback: try INA3221 sysfs per-inference
        print(f"  [{tier_name}] tegrastats unavailable, trying INA3221 sysfs...",
              flush=True)

    # Measurement — latency only in the hot loop, no per-inference power calls
    latencies_s = []
    gpu_powers_mw = []

    print(f"  [{tier_name}] Profiling {len(images)} inferences...", flush=True)
    with torch.no_grad():
        for img in images:
            # INA3221 fallback only (instantaneous sysfs read, ~5µs)
            pwr = read_gpu_power_mw() if not power_daemon else None

            t0 = time.perf_counter()
            _ = model(img.cuda().half())
            torch.cuda.synchronize()
            t1 = time.perf_counter()

            latencies_s.append(t1 - t0)
            if pwr is not None:
                gpu_powers_mw.append(pwr)

    # Stop tegrastats and harvest average power from its logfile
    if power_daemon:
        _stop_tegrastats()
        rail_means = _parse_tegrastats_log(teg_log)
        # Prefer VDD_GPU_SOC; fall back to any GPU rail
        for key in ('VDD_GPU_SOC', 'GPU'):
            if key in rail_means:
                gpu_powers_mw = [rail_means[key]]
                break
        if not gpu_powers_mw:
            # Use sum of all non-CPU rails as proxy for GPU+SOC power
            gpu_powers_mw = [v for k, v in rail_means.items()
                             if 'CPU' not in k.upper() and 'DRAM' not in k.upper()]
        try:
            os.remove(teg_log)
        except OSError:
            pass

    lat = np.array(latencies_s)
    result = {
        'arch':            cfg['arch'],
        'latency_p50_s':   float(np.percentile(lat, 50)),
        'latency_p95_s':   float(np.percentile(lat, 95)),
        'latency_p99_s':   float(np.percentile(lat, 99)),
        'latency_mean_s':  float(np.mean(lat)),
        'n_samples':       len(lat),
        'power_available': len(gpu_powers_mw) > 0,
    }

    if gpu_powers_mw:
        pwr = np.array(gpu_powers_mw)
        result['gpu_power_mean_mw'] = float(np.mean(pwr))
        result['gpu_power_p95_mw']  = float(np.percentile(pwr, 95))
        result['gpu_power_mean_w']  = float(np.mean(pwr)) / 1000.0
        # Energy per inference = mean_power × mean_latency
        result['energy_per_image_wh'] = (
            float(np.mean(pwr)) / 1000.0 * float(np.mean(lat)) / 3600.0
        )

    print(f"  [{tier_name}] p50={result['latency_p50_s']*1000:.1f}ms  "
          f"p95={result['latency_p95_s']*1000:.1f}ms  "
          f"power={result.get('gpu_power_mean_w', 'N/A'):.1f}W"
          if result['power_available'] else
          f"  [{tier_name}] p50={result['latency_p50_s']*1000:.1f}ms  "
          f"p95={result['latency_p95_s']*1000:.1f}ms  power=N/A",
          flush=True)

    # Free GPU memory
    del model
    torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# Device info
# ---------------------------------------------------------------------------

def get_device_info():
    """Collect Jetson board / CUDA info."""
    info = {
        'hostname':       platform.node(),
        'python_version': platform.python_version(),
        'torch_version':  torch.__version__,
        'cuda_version':   torch.version.cuda,
        'gpu_name':       torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A',
    }
    # Jetson model from /proc/device-tree/model
    try:
        info['jetson_model'] = open('/proc/device-tree/model').read().strip('\x00')
    except OSError:
        info['jetson_model'] = 'unknown'
    return info


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Profile EfficientNet tiers on Jetson Orin Nano'
    )
    parser.add_argument('--images',   type=str,  default=None,
                        help='Directory of fMoW images (optional; uses random tensors if absent)')
    parser.add_argument('--n-images', type=int,  default=500,
                        help='Number of images to profile per tier (default: 500)')
    parser.add_argument('--n-warmup', type=int,  default=50,
                        help='Number of warmup inferences per tier (default: 50)')
    parser.add_argument('--output',   type=str,  default='results/jetson/model_profiles.json',
                        help='Output JSON path')
    parser.add_argument('--use-trt',  action='store_true',
                        help='Compile with TensorRT FP16 before profiling')
    parser.add_argument('--tiers',    type=str,  default='light,standard,heavy',
                        help='Comma-separated tiers to profile (default: all)')
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available. Run on the Jetson with GPU enabled.")
        sys.exit(1)

    # Load images
    images = None
    if args.images:
        images = load_images(args.images, args.n_images)
    if not images:
        print(f"Using {args.n_images} random tensors (no images provided — "
              f"latency/power valid, accuracy N/A)")
        images = make_random_images(args.n_images)

    # Profile each requested tier
    tiers_to_run = [t.strip() for t in args.tiers.split(',')]
    profiles = {}
    for name in tiers_to_run:
        if name not in TIERS:
            print(f"WARNING: unknown tier '{name}', skipping")
            continue
        profiles[name] = profile_tier(
            name, TIERS[name], images,
            n_warmup=args.n_warmup, use_trt=args.use_trt
        )

    # Assemble output
    output = {
        'device':      get_device_info(),
        'timestamp':   datetime.now().isoformat(timespec='seconds'),
        'n_images':    len(images),
        'precision':   'float16' + ('+TensorRT' if args.use_trt else ''),
        'tiers':       profiles,
    }

    # Comparison with simulated values
    SIM_VALUES = {
        'light':    {'latency_s': 0.5,  'power_w': 3.0},
        'standard': {'latency_s': 1.3,  'power_w': 6.0},
        'heavy':    {'latency_s': 2.3,  'power_w': 10.0},
    }
    output['comparison_vs_simulation'] = {}
    for name, measured in profiles.items():
        sim = SIM_VALUES.get(name, {})
        row = {}
        if 'latency_p50_s' in measured and 'latency_s' in sim:
            ratio = measured['latency_p50_s'] / sim['latency_s']
            row['latency_ratio_measured_vs_sim'] = round(ratio, 3)
        if 'gpu_power_mean_w' in measured and 'power_w' in sim:
            ratio = measured['gpu_power_mean_w'] / sim['power_w']
            row['power_ratio_measured_vs_sim'] = round(ratio, 3)
        output['comparison_vs_simulation'][name] = row

    # Save
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nProfile saved to {out_path}")
    print("\nSummary:")
    for name, r in profiles.items():
        lat  = r.get('latency_p50_s', 0) * 1000
        pwr  = r.get('gpu_power_mean_w', float('nan'))
        nrg  = r.get('energy_per_image_wh', float('nan'))
        print(f"  {name:>8}: latency={lat:.1f}ms  "
              f"gpu_power={pwr:.2f}W  energy={nrg*1e6:.2f}µWh/img")

    print("\nRun 'python hardware/calibrate_config.py' to update models_orin_nano.yaml")


if __name__ == '__main__':
    main()
