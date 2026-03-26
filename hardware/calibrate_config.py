#!/usr/bin/env python3
"""
calibrate_config.py — Update models_orin_nano.yaml from hardware profiling results.

Reads the JSON output of profile_models.py, computes the ratio between measured
and simulated values, and writes a calibrated YAML config. Values that deviate
by less than 15% from the simulation baseline are left unchanged.

Usage:
    python hardware/calibrate_config.py \
        --profiles results/jetson/model_profiles.json \
        --input config/models_orin_nano.yaml \
        --output config/models_orin_nano_measured.yaml
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

# Threshold: if measured/simulated ratio is within ±THRESHOLD, keep simulated value.
THRESHOLD = 0.15


def main():
    parser = argparse.ArgumentParser(description='Calibrate model config from Jetson profiles')
    parser.add_argument('--profiles', type=str, required=True,
                        help='Path to model_profiles.json from profile_models.py')
    parser.add_argument('--input', type=str,
                        default='config/models_orin_nano.yaml',
                        help='Input model config YAML to calibrate')
    parser.add_argument('--output', type=str,
                        default='config/models_orin_nano_measured.yaml',
                        help='Output calibrated YAML path')
    parser.add_argument('--hardware-output', type=str,
                        default='config/hardware_orin_nano_measured.yaml',
                        help='Output calibrated hardware YAML (compute_rate only)')
    args = parser.parse_args()

    # Load profile results
    with open(args.profiles) as f:
        profiles = json.load(f)
    tiers_measured = profiles.get('tiers', {})

    # Load existing model config
    with open(args.input) as f:
        config = yaml.safe_load(f)

    print(f"Calibrating {args.input} from {args.profiles}")
    print(f"Threshold: ±{THRESHOLD*100:.0f}% deviation triggers update\n")

    changes = []

    for task_name, task_tiers in config.get('models', {}).items():
        for tier_name, tier_cfg in task_tiers.items():
            measured = tiers_measured.get(tier_name, {})

            # --- duration_s (from latency_p50) ---
            if 'latency_p50_s' in measured:
                meas_lat = measured['latency_p50_s']
                sim_lat  = tier_cfg.get('duration_s', 1.0)
                ratio    = meas_lat / sim_lat if sim_lat else None
                if ratio and abs(ratio - 1.0) > THRESHOLD:
                    new_val = round(meas_lat, 3)
                    changes.append(
                        f"  {task_name}/{tier_name}/duration_s: "
                        f"{sim_lat:.3f} → {new_val:.3f} (ratio={ratio:.2f})"
                    )
                    tier_cfg['duration_s'] = new_val
                    # Update energy_wh = power_w * duration_s / 3600
                    tier_cfg['energy_wh'] = round(
                        tier_cfg.get('power_w', 2.0) * new_val / 3600.0, 7
                    )

            # --- power_w (from gpu_power_mean_w, per-agent = total/4) ---
            if 'gpu_power_mean_w' in measured:
                meas_pwr_total = measured['gpu_power_mean_w']
                meas_pwr_agent = meas_pwr_total / 4.0  # 4 agents share the GPU
                sim_pwr  = tier_cfg.get('power_w', 2.0)
                ratio    = meas_pwr_agent / sim_pwr if sim_pwr else None
                if ratio and abs(ratio - 1.0) > THRESHOLD:
                    new_val = round(meas_pwr_agent, 3)
                    changes.append(
                        f"  {task_name}/{tier_name}/power_w: "
                        f"{sim_pwr:.3f} → {new_val:.3f} "
                        f"(total_gpu={meas_pwr_total:.1f}W / 4 agents, ratio={ratio:.2f})"
                    )
                    tier_cfg['power_w'] = new_val
                    tier_cfg['energy_wh'] = round(
                        new_val * tier_cfg.get('duration_s', 1.0) / 3600.0, 7
                    )

    if changes:
        print("Changes applied:")
        for c in changes:
            print(c)
    else:
        print("No changes needed — all values within threshold.")

    # Save calibrated config
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header = (
        f"# Calibrated from Jetson Orin Nano profiling ({profiles.get('timestamp', 'unknown')})\n"
        f"# Device: {profiles.get('device', {}).get('jetson_model', 'unknown')}\n"
        f"# Changes applied: {len(changes)}\n"
        f"# Source: {args.profiles}\n\n"
    )
    with open(out_path, 'w') as f:
        f.write(header)
        yaml.dump(config, f, default_flow_style=False)

    print(f"\nCalibrated config saved to {out_path}")

    # Also compute calibrated compute_rate_gflops_per_sec for hardware config
    # Base: heavy tier latency determines max throughput
    if 'heavy' in tiers_measured and 'latency_p50_s' in tiers_measured['heavy']:
        heavy_lat = tiers_measured['heavy']['latency_p50_s']
        # Throughput = 1 / latency images/s → GFLOPs/s = throughput × backbone (1.8G)
        throughput = 1.0 / heavy_lat
        compute_rate = round(throughput * 1.8, 4)
        print(f"\nCalibrated compute_rate_gflops_per_sec = {compute_rate:.4f}")
        print(f"  (based on heavy tier latency {heavy_lat*1000:.1f}ms → "
              f"{throughput:.3f} img/s × 1.8 GFLOPs)")
        print(f"  Update config/hardware_orin_nano.yaml: "
              f"compute_rate_gflops_per_sec: {compute_rate}")


if __name__ == '__main__':
    main()
