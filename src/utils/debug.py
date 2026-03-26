"""
Debug utilities for simulation tracing.
"""

import threading
import yaml
from pathlib import Path
from datetime import datetime


class DebugTracer:
    """Centralized debug tracing with toggleable flags."""

    def __init__(self, config_path='config/debug.yaml'):
        """Load debug configuration."""
        if Path(config_path).exists():
            with open(config_path) as f:
                config = yaml.safe_load(f)
                self.config = config.get('debug', {})
        else:
            # Default: all disabled
            self.config = {}

        self.log_file = None
        self.enable_file_logging = False
        self._lock = threading.Lock()

    def is_enabled(self, category, flag=None):
        """Check if a debug flag is enabled."""
        if category not in self.config:
            return False

        cat_config = self.config[category]

        # Check category-level enable
        if not cat_config.get('enabled', False):
            return False

        # If no specific flag, return category status
        if flag is None:
            return True

        # Check specific flag
        return cat_config.get(flag, False)

    def log(self, category, message, flag=None):
        """Log a debug message if enabled (thread-safe)."""
        if not self.is_enabled(category, flag):
            return

        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
        log_msg = f"[{timestamp}] [{category.upper()}] {message}"

        with self._lock:
            print(log_msg)

            if self.enable_file_logging and self.log_file:
                with open(self.log_file, 'a') as f:
                    f.write(log_msg + '\n')

    def log_auction_bid(self, bid):
        """Log auction bid submission."""
        if self.is_enabled('auction', 'log_bids'):
            msg = (f"Bid submitted - Task: {bid['task_id']}, "
                   f"Image: {bid['image_id']}, WTP: ${bid['wtp']:.2f}")
            self.log('auction', msg, 'log_bids')

    def log_auction_clearing(self, n_winners, n_losers, revenue, spot_price):
        """Log market clearing results."""
        if self.is_enabled('auction', 'log_clearing'):
            msg = (f"Market cleared - Winners: {n_winners}, "
                   f"Losers: {n_losers}, Revenue: ${revenue:.2f}, "
                   f"Spot Price: ${spot_price:.4f}")
            self.log('auction', msg, 'log_clearing')

    def log_spot_price(self, sat_id, price, battery_soc, temp, queue):
        """Log spot price calculation."""
        if self.is_enabled('pricing', 'log_spot_price'):
            msg = (f"Sat {sat_id} - Spot Price: ${price:.4f}, "
                   f"SoC: {battery_soc*100:.1f}%, Temp: {temp:.1f}°C, "
                   f"Queue: {queue}")
            self.log('pricing', msg, 'log_spot_price')

    def log_execution_result(self, system, sat_id, executed, dropped):
        """Log system execution results."""
        flag_map = {
            'static': 'log_static',
            'priority': 'log_priority',
            'nexus': 'log_nexus'
        }
        flag = flag_map.get(system)

        if flag and self.is_enabled('execution', flag):
            msg = (f"Sat {sat_id} - Executed: {executed}, Dropped: {dropped}")
            self.log('execution', msg, flag)

    def log_battery_state(self, sat_id, soc, energy_wh, charging):
        """Log battery state change."""
        if self.is_enabled('hardware', 'log_battery'):
            action = "Charging" if charging else "Discharging"
            msg = (f"Sat {sat_id} - {action}, SoC: {soc*100:.1f}%, "
                   f"Energy: {energy_wh:.1f} Wh")
            self.log('hardware', msg, 'log_battery')

    def log_thermal_update(self, sat_id, temp, power):
        """Log thermal model update."""
        if self.is_enabled('hardware', 'log_thermal'):
            msg = (f"Sat {sat_id} - Temp: {temp:.1f}°C, Power: {power:.1f}W")
            self.log('hardware', msg, 'log_thermal')

    def log_workload_event(self, event):
        """Log workload generation event."""
        if self.is_enabled('workload', 'log_events'):
            msg = (f"Event generated - Sat: {event['sat_id']}, "
                   f"Image: {event['image_id']}, "
                   f"Entropy: {event['entropy']:.3f}, "
                   f"Anomaly: {event['is_anomaly']}")
            self.log('workload', msg, 'log_events')

    def log_arbitrage_decision(self, sat_id, task_id, decision, neighbor_id=None):
        """Log arbitrage routing decision."""
        if self.is_enabled('network', 'log_arbitrage'):
            if neighbor_id is not None:
                msg = (f"Sat {sat_id} - Task {task_id} offloaded to "
                       f"neighbor {neighbor_id}")
            else:
                msg = f"Sat {sat_id} - Task {task_id} processed locally"
            self.log('network', msg, 'log_arbitrage')

    def set_file_logging(self, filepath):
        """Enable logging to file."""
        self.log_file = filepath
        self.enable_file_logging = True

        # Create log file with header
        with open(filepath, 'w') as f:
            f.write(f"=== Nexus Debug Log ===\n")
            f.write(f"Started: {datetime.now()}\n\n")


# Global debug tracer instance
_global_tracer = None


def get_tracer():
    """Get or create global debug tracer."""
    global _global_tracer
    if _global_tracer is None:
        _global_tracer = DebugTracer()
    return _global_tracer


def set_tracer(tracer):
    """Set global debug tracer."""
    global _global_tracer
    _global_tracer = tracer
