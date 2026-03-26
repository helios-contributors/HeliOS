#!/usr/bin/env python3
"""
power_monitor.py — Continuous power and temperature logging on Jetson Orin Nano.

Reads INA3221 power rails and /sys/thermal zones every <interval> seconds,
writing CSV to stdout or a file. Run in a background thread during inference.

Usage:
    # Background logging during a benchmark:
    python hardware/power_monitor.py --output /tmp/power_log.csv --interval 0.1 &
    MONITOR_PID=$!
    python hardware/profile_models.py
    kill $MONITOR_PID

    # Foreground (Ctrl+C to stop):
    python hardware/power_monitor.py --interval 0.5
"""

import argparse
import csv
import glob
import os
import re
import subprocess
import sys
import time


# ---------------------------------------------------------------------------
# INA3221 power rail helpers
# ---------------------------------------------------------------------------

def _find_ina3221_dirs():
    """Return list of sysfs directories for INA3221 power monitors."""
    return glob.glob('/sys/bus/i2c/drivers/ina3221x/*/iio:device*') + \
           glob.glob('/sys/bus/i2c/drivers/ina3221/*/iio:device*')


def read_ina3221_rails():
    """Read all available INA3221 power rails.

    Returns dict: rail_name -> milliwatts (float), e.g. {'VDD_GPU_SOC': 2340.5}.
    """
    results = {}
    for dev_dir in _find_ina3221_dirs():
        # Channel names
        for name_path in sorted(glob.glob(f'{dev_dir}/in_power*_label')):
            idx = re.search(r'in_power(\d+)_label', name_path)
            if not idx:
                continue
            i = idx.group(1)
            pwr_path = f'{dev_dir}/in_power{i}_input'
            try:
                name = open(name_path).read().strip()
                pwr  = float(open(pwr_path).read().strip())
                results[name] = pwr  # milliwatts
            except (OSError, ValueError):
                pass
    return results


def read_tegrastats_line(logfile='/tmp/_nexus_tegrastats.log'):
    """Get the latest tegrastats sample by reading the daemon's logfile.

    tegrastats on this JetPack version is a daemon (--start / --stop), not a
    one-shot tool.  power_monitor.py starts the daemon before its loop and stops
    it on exit; this function just reads the last written line.

    Returns dict or None on failure / logfile not yet written.
    """
    try:
        with open(logfile, 'rb') as f:
            # Seek to last line efficiently without loading the whole file
            f.seek(0, 2)
            size = f.tell()
            if size == 0:
                return None
            f.seek(max(0, size - 512))
            last_line = f.read().decode(errors='ignore').strip().splitlines()[-1]
        out = last_line
    except Exception:
        return None

    result = {}

    # Power fields: e.g. "VDD_GPU_SOC 1234mW/2000mW"
    for m in re.finditer(r'(\w+)\s+(\d+)mW/\d+mW', out):
        result[m.group(1) + '_mw'] = float(m.group(2))

    # GPU % utilization: "GR3D_FREQ 45%"
    m = re.search(r'GR3D_FREQ\s+(\d+)%', out)
    if m:
        result['gpu_util_pct'] = float(m.group(1))

    # CPU temperature
    m = re.search(r'CPU@([\d.]+)C', out)
    if m:
        result['cpu_temp_c'] = float(m.group(1))

    # GPU temperature
    m = re.search(r'GPU@([\d.]+)C', out)
    if m:
        result['gpu_temp_c'] = float(m.group(1))

    return result if result else None


# ---------------------------------------------------------------------------
# Thermal zone reader (fallback / supplement to tegrastats)
# ---------------------------------------------------------------------------

def read_thermal_zones():
    """Read /sys/class/thermal/thermal_zone*/temp (millidegrees → Celsius)."""
    temps = {}
    for zone_dir in sorted(glob.glob('/sys/class/thermal/thermal_zone*')):
        try:
            type_raw = open(f'{zone_dir}/type', 'rb').read()
            temp_raw = open(f'{zone_dir}/temp', 'rb').read()
            if type_raw is None or temp_raw is None:
                continue
            zone_type = type_raw.decode('utf-8', errors='replace').strip()
            temp_mc   = int(temp_raw.decode('utf-8', errors='replace').strip())
            temps[zone_type] = temp_mc / 1000.0
        except (OSError, ValueError):
            pass
    return temps


# ---------------------------------------------------------------------------
# Main logger
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Jetson power + thermal logger')
    parser.add_argument('--output',   type=str, default=None,
                        help='CSV output file (default: stdout)')
    parser.add_argument('--interval', type=float, default=0.2,
                        help='Sampling interval in seconds (default: 0.2)')
    parser.add_argument('--duration', type=float, default=None,
                        help='Stop after N seconds (default: run until Ctrl+C)')
    args = parser.parse_args()

    out_file = open(args.output, 'w', newline='') if args.output else sys.stdout
    writer = None
    start  = time.time()

    # Start tegrastats daemon so read_tegrastats_line() has a logfile to read
    _TEG_LOG = '/tmp/_nexus_tegrastats.log'
    try:
        subprocess.Popen(
            ['tegrastats', '--interval', '100', '--logfile', _TEG_LOG, '--start'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        time.sleep(0.2)  # give daemon time to write first line
    except Exception:
        pass  # tegrastats unavailable; INA3221 sysfs will cover power rails

    try:
        while True:
            t = time.time()
            row = {'timestamp_s': round(t - start, 3)}

            # INA3221 rails (instantaneous sysfs reads)
            rails = read_ina3221_rails()
            for name, mw in rails.items():
                row[name + '_mw'] = mw

            # tegrastats daemon logfile (adds GPU util + temps)
            ts = read_tegrastats_line(_TEG_LOG)
            if ts:
                row.update(ts)

            # Thermal zones (catch anything tegrastats misses)
            thermals = read_thermal_zones()
            for zone, temp_c in thermals.items():
                col = f'thermal_{zone.replace("-", "_")}_c'
                if col not in row:
                    row[col] = round(temp_c, 1)

            # Lazy-init CSV writer on first row (so we know all column names)
            if writer is None:
                writer = csv.DictWriter(out_file, fieldnames=list(row.keys()),
                                        extrasaction='ignore')
                writer.writeheader()

            writer.writerow(row)
            out_file.flush()

            if args.duration and (t - start) >= args.duration:
                break

            elapsed = time.time() - t
            sleep   = max(0, args.interval - elapsed)
            time.sleep(sleep)

    except KeyboardInterrupt:
        pass
    finally:
        try:
            subprocess.Popen(
                ['tegrastats', '--stop'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
        except Exception:
            pass
        if args.output:
            out_file.close()


if __name__ == '__main__':
    main()
