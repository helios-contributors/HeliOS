"""
Arbitrage-specific metrics tracking and analysis.
"""

import numpy as np
import h5py
from pathlib import Path
from collections import defaultdict
import json

class ArbitrageMetrics:
    """Tracks arbitrage decisions and inter-satellite task offloading."""

    def __init__(self):
        """Initialize arbitrage metrics tracker."""
        self.offload_events = []  # List of all offload decisions
        self.satellite_stats = defaultdict(lambda: {
            'tasks_offloaded': 0,
            'tasks_received': 0,
            'offload_savings': 0.0,
            'offload_costs': 0.0,
            'neighbor_links_used': set()
        })
        self.timeline = []  # Time-series of offload rates
        self.total_arrivals = 0  # Total fresh events presented to ISL router (denominator for rate)

    def record_arrivals(self, n_fresh_events):
        """Track total fresh events seen by ISL router (used as offload rate denominator).

        Call once per nexus/nexus_entropy satellite cycle with the number of fresh
        image events this step. Total arrivals = correct denominator for ISL offload rate.

        Args:
            n_fresh_events: Number of fresh images this cycle (len(event_map)).
        """
        self.total_arrivals += n_fresh_events

    def log_offload_decision(self, decision):
        """
        Log a single arbitrage offload decision.

        Args:
            decision: dict with keys:
                - task_id: Task identifier
                - image_id: Image identifier
                - wtp: Task willingness to pay
                - local_price: Local spot price
                - neighbor_id: Destination satellite ID
                - neighbor_price: Neighbor's spot price
                - timestamp: Decision time
                - sat_id: Source satellite ID (added by caller)
        """
        self.offload_events.append(decision)

        # Update source satellite stats
        source_sat = decision['sat_id']
        self.satellite_stats[source_sat]['tasks_offloaded'] += 1

        # Calculate savings (local price - neighbor price)
        savings = decision['local_price'] - decision['neighbor_price']
        self.satellite_stats[source_sat]['offload_savings'] += savings

        # Track link usage
        neighbor = decision['neighbor_id']
        self.satellite_stats[source_sat]['neighbor_links_used'].add(neighbor)

        # Update destination satellite stats
        self.satellite_stats[neighbor]['tasks_received'] += 1

    def log_timestep(self, timestamp, total_bids, offloaded_count):
        """
        Log aggregate stats for a timestep.

        Args:
            timestamp: Current simulation time
            total_bids: Total bids placed this timestep
            offloaded_count: Number of tasks offloaded this timestep
        """
        self.timeline.append({
            'timestamp': timestamp,
            'total_bids': total_bids,
            'offloaded': offloaded_count,
            'offload_rate': offloaded_count / total_bids if total_bids > 0 else 0.0
        })

    def get_summary_stats(self):
        """
        Calculate summary statistics for arbitrage.

        Returns:
            dict: Summary metrics
        """
        if len(self.offload_events) == 0:
            return {
                'total_offloads': 0,
                'offload_rate': 0.0,
                'avg_savings_per_offload': 0.0,
                'total_savings': 0.0,
                'num_satellites_offloading': 0,
                'num_satellites_receiving': 0,
                'avg_offloads_per_satellite': 0.0
            }

        total_offloads = len(self.offload_events)

        # Calculate savings
        total_savings = sum(
            e['local_price'] - e['neighbor_price']
            for e in self.offload_events
        )

        # Count active satellites
        offloading_sats = set(e['sat_id'] for e in self.offload_events)
        receiving_sats = set(e['neighbor_id'] for e in self.offload_events)

        # Offload rate = ISL offloads / total fresh arrivals.
        # total_arrivals is tracked via record_arrivals() called each cycle.
        # Fallback to timeline total_bids (legacy path, may be 0 if log_timestep not called).
        if self.total_arrivals > 0:
            offload_rate = total_offloads / self.total_arrivals
        else:
            total_bids = sum(t['total_bids'] for t in self.timeline)
            offload_rate = total_offloads / total_bids if total_bids > 0 else 0.0

        return {
            'total_offloads': total_offloads,
            'offload_rate': offload_rate,
            'avg_savings_per_offload': total_savings / total_offloads,
            'total_savings': total_savings,
            'num_satellites_offloading': len(offloading_sats),
            'num_satellites_receiving': len(receiving_sats),
            'avg_offloads_per_satellite': total_offloads / len(offloading_sats)
        }

    def get_satellite_breakdown(self):
        """
        Get per-satellite arbitrage statistics.

        Returns:
            dict: Satellite ID -> stats dict
        """
        breakdown = {}
        for sat_id, stats in self.satellite_stats.items():
            breakdown[sat_id] = {
                'tasks_offloaded': stats['tasks_offloaded'],
                'tasks_received': stats['tasks_received'],
                'net_offload': stats['tasks_offloaded'] - stats['tasks_received'],
                'offload_savings': stats['offload_savings'],
                'num_neighbors_used': len(stats['neighbor_links_used'])
            }
        return breakdown

    def get_link_utilization(self):
        """
        Calculate ISL link utilization for arbitrage.

        Returns:
            dict: (source, dest) -> number of tasks transferred
        """
        link_counts = defaultdict(int)

        for event in self.offload_events:
            link = (event['sat_id'], event['neighbor_id'])
            link_counts[link] += 1

        return dict(link_counts)

    def save_to_hdf5(self, filepath, system='nexus'):
        """
        Save arbitrage metrics to HDF5 file.

        Args:
            filepath: Path to HDF5 file
            system: System name (e.g., 'nexus')
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        with h5py.File(filepath, 'a') as f:
            grp_name = f'arbitrage/{system}'

            if grp_name in f:
                del f[grp_name]

            grp = f.create_group(grp_name)

            # Save offload events
            if len(self.offload_events) > 0:
                grp.create_dataset('task_ids',
                    data=[e['task_id'] for e in self.offload_events])
                grp.create_dataset('source_sats',
                    data=[e['sat_id'] for e in self.offload_events])
                grp.create_dataset('dest_sats',
                    data=[e['neighbor_id'] for e in self.offload_events])
                grp.create_dataset('wtps',
                    data=[e['wtp'] for e in self.offload_events])
                grp.create_dataset('local_prices',
                    data=[e['local_price'] for e in self.offload_events])
                grp.create_dataset('neighbor_prices',
                    data=[e['neighbor_price'] for e in self.offload_events])
                grp.create_dataset('timestamps',
                    data=[e['timestamp'].timestamp() for e in self.offload_events])

            # Save timeline
            if len(self.timeline) > 0:
                timeline_grp = grp.create_group('timeline')
                timeline_grp.create_dataset('timestamps',
                    data=[t['timestamp'].timestamp() for t in self.timeline])
                timeline_grp.create_dataset('total_bids',
                    data=[t['total_bids'] for t in self.timeline])
                timeline_grp.create_dataset('offloaded',
                    data=[t['offloaded'] for t in self.timeline])
                timeline_grp.create_dataset('offload_rates',
                    data=[t['offload_rate'] for t in self.timeline])

            # Save summary stats as attributes
            summary = self.get_summary_stats()
            for key, value in summary.items():
                grp.attrs[key] = value
            grp.attrs['total_arrivals'] = self.total_arrivals

    def save_to_json(self, filepath):
        """
        Save detailed arbitrage data to JSON for debugging.

        Args:
            filepath: Path to JSON file
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        output = {
            'summary': self.get_summary_stats(),
            'satellite_breakdown': self.get_satellite_breakdown(),
            'link_utilization': {
                f"{src}->{dst}": count
                for (src, dst), count in self.get_link_utilization().items()
            },
            'timeline': [
                {
                    'timestamp': t['timestamp'].isoformat(),
                    'total_bids': t['total_bids'],
                    'offloaded': t['offloaded'],
                    'offload_rate': t['offload_rate']
                }
                for t in self.timeline
            ]
        }

        with open(filepath, 'w') as f:
            json.dump(output, f, indent=2)

    def print_summary(self):
        """Print human-readable summary of arbitrage activity."""
        stats = self.get_summary_stats()

        print("\n" + "="*70)
        print("ARBITRAGE METRICS SUMMARY")
        print("="*70)

        print(f"\nTotal tasks offloaded: {stats['total_offloads']:,}")
        print(f"Offload rate: {stats['offload_rate']*100:.2f}%")
        print(f"Average savings per offload: ${stats['avg_savings_per_offload']:.2f}")
        print(f"Total cost savings: ${stats['total_savings']:.2f}")

        print(f"\nSatellites offloading tasks: {stats['num_satellites_offloading']}")
        print(f"Satellites receiving tasks: {stats['num_satellites_receiving']}")
        print(f"Avg offloads per active satellite: {stats['avg_offloads_per_satellite']:.1f}")

        # Top offloaders and receivers
        breakdown = self.get_satellite_breakdown()
        if breakdown:
            top_offloaders = sorted(
                breakdown.items(),
                key=lambda x: x[1]['tasks_offloaded'],
                reverse=True
            )[:5]

            print("\nTop 5 satellites offloading tasks:")
            for sat_id, data in top_offloaders:
                print(f"  Sat {sat_id}: {data['tasks_offloaded']} tasks, "
                      f"${data['offload_savings']:.2f} saved")

        # Link utilization
        link_util = self.get_link_utilization()
        if link_util:
            top_links = sorted(link_util.items(), key=lambda x: x[1], reverse=True)[:5]
            print("\nTop 5 ISL links used for arbitrage:")
            for (src, dst), count in top_links:
                print(f"  Sat {src} → Sat {dst}: {count} tasks")

        print("="*70 + "\n")


def load_arbitrage_metrics(filepath, system='nexus'):
    """
    Load arbitrage metrics from HDF5 file.

    Args:
        filepath: Path to HDF5 file
        system: System name

    Returns:
        dict: Loaded metrics data
    """
    with h5py.File(filepath, 'r') as f:
        grp_name = f'arbitrage/{system}'

        if grp_name not in f:
            return None

        grp = f[grp_name]

        data = {
            'summary': dict(grp.attrs),
            'events': {},
            'timeline': {}
        }

        # Load events
        if 'task_ids' in grp:
            data['events'] = {
                'task_ids': list(grp['task_ids'][:]),
                'source_sats': grp['source_sats'][:],
                'dest_sats': grp['dest_sats'][:],
                'wtps': grp['wtps'][:],
                'local_prices': grp['local_prices'][:],
                'neighbor_prices': grp['neighbor_prices'][:],
                'timestamps': grp['timestamps'][:]
            }

        # Load timeline
        if 'timeline' in grp:
            tl = grp['timeline']
            data['timeline'] = {
                'timestamps': tl['timestamps'][:],
                'total_bids': tl['total_bids'][:],
                'offloaded': tl['offloaded'][:],
                'offload_rates': tl['offload_rates'][:]
            }

        return data
