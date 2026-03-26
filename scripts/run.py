#!/usr/bin/env python3
"""
Nexus simulation launcher with optional parallel Slurm submission.

Sequential mode (default — same behaviour as 04_run_simulation.py):
    python scripts/run.py --duration 96 --mode fmow

Parallel mode (one Slurm job per system, shared run directory):
    python scripts/run.py --parallel --duration 96 --mode fmow
    python scripts/run.py --parallel --systems nexus,nexus_entropy --walltime 4:00:00

The parallel launcher:
  1. Pre-creates the shared results/raw/<run_id>/ directory and writes run_metadata.json
  2. Generates one sbatch script per system under logs/<run_id>/sbatch/
  3. Submits all system jobs simultaneously
  4. Submits an analyze job with afterok dependencies (unless --no-analyze)
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

NEXUS_ROOT = Path(__file__).resolve().parent.parent
VENV_ACTIVATE = NEXUS_ROOT / "nexus" / "bin" / "activate"
EMB_DEFAULT = ""

# ---------------------------------------------------------------------------
# Sbatch script templates
# ---------------------------------------------------------------------------

_SYSTEM_TEMPLATE = """\
#!/bin/bash
#SBATCH --job-name=nexus_{system}_{short_id}
#SBATCH --account={account}
#SBATCH --partition={partition}
#SBATCH --qos={qos}
#SBATCH --time={walltime}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --mail-type=ALL
#SBATCH --mail-user={mail}
#SBATCH --output={log_dir}/{system}_%j_stdout.log
#SBATCH --error={log_dir}/{system}_%j_stderr.log

mkdir -p {log_dir}
cd {nexus_root}
source {venv_activate}

python scripts/04_run_simulation.py \\
    --run-id {run_id} \\
    --systems {system} \\
    --duration {duration} \\
    --dt {dt}{mode_arg}{embeddings_arg}{hardware_arg}{geo_arg}{workload_arg}{market_arg}{isl_failure_arg}
"""

_ANALYZE_TEMPLATE = """\
#!/bin/bash
#SBATCH --job-name=nexus_analyze_{short_id}
#SBATCH --account={account}
#SBATCH --partition={partition}
#SBATCH --qos={qos}
#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user={mail}
#SBATCH --output={log_dir}/analyze_%j_stdout.log
#SBATCH --error={log_dir}/analyze_%j_stderr.log

cd {nexus_root}
source {venv_activate}

python scripts/analyze.py --run {run_id}
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_system_sbatch(system, run_id, short_id, args, log_dir):
    mode_arg     = f" \\\n    --mode {args.mode}" if args.mode else ""
    emb_arg      = f" \\\n    --embeddings {args.embeddings}" if args.embeddings else ""
    hardware_arg = f" \\\n    --hardware {args.hardware}" if args.hardware else ""
    geo_arg      = " \\\n    --geo" if getattr(args, 'geo', False) else ""
    workload_arg = f" \\\n    --workload {args.workload}" if getattr(args, 'workload', None) else ""
    market_arg   = f" \\\n    --market {args.market}" if getattr(args, 'market', None) else ""
    isl_fail     = getattr(args, 'isl_failure', 0.0)
    isl_failure_arg = f" \\\n    --isl-failure {isl_fail}" if isl_fail > 0.0 else ""
    return _SYSTEM_TEMPLATE.format(
        system=system,
        short_id=short_id,
        account=args.account,
        partition=args.partition,
        qos=args.qos,
        walltime=args.walltime,
        cpus=args.cpus,
        mem=args.mem,
        mail=args.mail,
        log_dir=log_dir,
        nexus_root=NEXUS_ROOT,
        venv_activate=VENV_ACTIVATE,
        run_id=run_id,
        duration=args.duration,
        dt=args.dt,
        mode_arg=mode_arg,
        embeddings_arg=emb_arg,
        hardware_arg=hardware_arg,
        geo_arg=geo_arg,
        workload_arg=workload_arg,
        market_arg=market_arg,
        isl_failure_arg=isl_failure_arg,
    )


def _make_analyze_sbatch(run_id, short_id, args, log_dir):
    return _ANALYZE_TEMPLATE.format(
        short_id=short_id,
        account=args.account,
        partition=args.partition,
        qos=args.qos,
        mail=args.mail,
        log_dir=log_dir,
        nexus_root=NEXUS_ROOT,
        venv_activate=VENV_ACTIVATE,
        run_id=run_id,
    )


def _sbatch_submit(script_path, dependency_ids=None):
    """Run sbatch on *script_path*, return the Slurm job ID string."""
    cmd = ["sbatch"]
    if dependency_ids:
        dep = ":".join(dependency_ids)
        cmd.append(f"--dependency=afterok:{dep}")
    cmd.append(str(script_path))

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ERROR: sbatch failed for {script_path.name}:\n{result.stderr}",
              file=sys.stderr)
        sys.exit(1)

    # Output is: "Submitted batch job 12345"
    return result.stdout.strip().split()[-1]


# ---------------------------------------------------------------------------
# Parallel mode
# ---------------------------------------------------------------------------

def run_parallel(args, systems, run_id, run_dir):
    short_id = run_id[-12:]          # tail used in Slurm job names
    log_dir  = NEXUS_ROOT / "logs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)

    sbatch_dir = log_dir / "sbatch"
    sbatch_dir.mkdir(exist_ok=True)

    print("Submitting system jobs:")
    job_ids = []
    for system in systems:
        content = _make_system_sbatch(system, run_id, short_id, args, log_dir)
        script  = sbatch_dir / f"{system}.sbatch"
        script.write_text(content)

        job_id = _sbatch_submit(script)
        job_ids.append(job_id)
        print(f"  {system:>18}  →  job {job_id}")

    if not args.no_analyze and job_ids:
        content = _make_analyze_sbatch(run_id, short_id, args, log_dir)
        script  = sbatch_dir / "analyze.sbatch"
        script.write_text(content)

        analyze_id = _sbatch_submit(script, dependency_ids=job_ids)
        deps = ", ".join(job_ids)
        print(f"  {'analyze':>18}  →  job {analyze_id}  (after: {deps})")

    print(f"\n  Sbatch scripts : {sbatch_dir}")
    print(f"  Logs directory : {log_dir}")
    print(f"\n  Monitor jobs   : squeue -u $USER")
    print(f"  Manual analyze : python scripts/analyze.py --run {run_id}")


# ---------------------------------------------------------------------------
# Sequential mode
# ---------------------------------------------------------------------------

def run_sequential(args, systems, run_id):
    sim_script = NEXUS_ROOT / "scripts" / "04_run_simulation.py"
    cmd = [
        sys.executable, str(sim_script),
        "--run-id",  run_id,
        "--systems", ",".join(systems),
        "--duration", str(args.duration),
        "--dt",       str(args.dt),
    ]
    if args.mode:
        cmd += ["--mode", args.mode]
    if args.embeddings:
        cmd += ["--embeddings", args.embeddings]
    if getattr(args, 'geo', False):
        cmd += ["--geo"]
    if getattr(args, 'workload', None):
        cmd += ["--workload", args.workload]
    if getattr(args, 'market', None):
        cmd += ["--market", args.market]
    if getattr(args, 'isl_failure', 0.0) > 0.0:
        cmd += ["--isl-failure", str(args.isl_failure)]

    result = subprocess.run(cmd)
    return result.returncode


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Nexus simulation launcher (sequential or parallel Slurm)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Simulation options (mirror 04_run_simulation.py) ---
    parser.add_argument("--dt", type=float, default=1.0,
                        help="Timestep in seconds")
    parser.add_argument("--duration", type=float, default=72.0,
                        help="Simulation duration in hours")
    parser.add_argument("--systems", type=str,
                        default="static,priority,nexus,nexus_entropy",
                        help="Comma-separated systems to run")
    parser.add_argument("--mode", type=str, default="fmow",
                        choices=["synthetic", "fmow"],
                        help="Workload mode")
    parser.add_argument("--embeddings", type=str, default=EMB_DEFAULT,
                        help="Path to embeddings HDF5 file")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Human-readable prefix prepended to the run ID")
    parser.add_argument("--hardware", type=str, default=None,
                        choices=["agx_orin", "orin_nano", "orin_nano_small"],
                        help="Hardware profile (default: hardware.yaml; agx_orin, orin_nano, or orin_nano_small)")
    parser.add_argument("--geo", action="store_true", default=False,
                        help="Enable geographic image-to-satellite matching (requires populated fmow_metadata.h5)")
    parser.add_argument("--workload", type=str, default=None,
                        help="Path to custom workload YAML file (overrides config/workload.yaml)")
    parser.add_argument("--market", type=str, default=None,
                        help="Path to custom market YAML file (overrides config/market.yaml)")
    parser.add_argument("--isl-failure", type=float, default=0.0,
                        help="ISL link failure probability per step (0.0-1.0)")

    # --- Parallel mode ---
    parser.add_argument("--parallel", action="store_true",
                        help="Submit one Slurm job per system (all share the same run directory)")
    parser.add_argument("--no-analyze", action="store_true",
                        help="Skip auto-submission of the analyze job after parallel runs complete")

    # --- Slurm resource options ---
    slurm = parser.add_argument_group("Slurm options (only relevant with --parallel)")
    slurm.add_argument("--account",   type=str, default="")
    slurm.add_argument("--partition", type=str, default="cpu-large")
    slurm.add_argument("--qos",       type=str, default="inferno")
    slurm.add_argument("--walltime",  type=str, default="14:00:00",
                       help="Wall time per system job (HH:MM:SS)")
    slurm.add_argument("--cpus",      type=int, default=8,
                       help="CPUs per system job")
    slurm.add_argument("--mem",       type=str, default="256G",
                       help="Memory per system job")
    slurm.add_argument("--mail",      type=str, default="")

    args = parser.parse_args()

    systems = [s.strip() for s in args.systems.split(",")]

    # Build the shared run ID
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix    = args.run_name if args.run_name else "run"
    run_id    = f"{prefix}_{timestamp}"

    run_dir = NEXUS_ROOT / "results" / "raw" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Write shared metadata once (before any jobs start)
    metadata = {
        "run_id":         run_id,
        "timestamp":      timestamp,
        "systems":        systems,
        "duration_hours": args.duration,
        "dt_seconds":     args.dt,
        "mode":           args.mode,
        "embeddings":     args.embeddings,
        "parallel":       args.parallel,
        "run_name":       args.run_name,
        "hardware":       args.hardware or "default",
    }
    with open(run_dir / "run_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Banner
    mode_label = "PARALLEL (Slurm)" if args.parallel else "sequential"
    print(f"\n{'='*60}")
    print(f"Run ID    : {run_id}")
    print(f"Mode      : {mode_label}")
    print(f"Systems   : {', '.join(systems)}")
    print(f"Duration  : {args.duration}h  |  dt={args.dt}s")
    print(f"Results   : results/raw/{run_id}/")
    print(f"{'='*60}\n")

    if args.parallel:
        run_parallel(args, systems, run_id, run_dir)
    else:
        rc = run_sequential(args, systems, run_id)
        sys.exit(rc)

    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    main()
