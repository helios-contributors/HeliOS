"""
Generate realistic satellite imaging workload.
"""

import numpy as np
import h5py
from datetime import datetime, timedelta


class WorkloadGenerator:
    """Generates imaging tasks based on satellite ground coverage."""

    def __init__(self, embeddings_path, event_rate=0.05,
                 anomaly_fraction=0.05, n_sats=143,
                 content_probabilities=None):
        """
        Args:
            embeddings_path: Path to pre-computed embeddings
            event_rate: Probability of imaging per satellite per second
            anomaly_fraction: Legacy (unused — content_probabilities used)
            n_sats: Number of satellites (for per-satellite RNG creation)
            content_probabilities: Dict of event_name -> probability
        """
        self.event_rate = event_rate
        self.anomaly_fraction = anomaly_fraction

        # Content probabilities for random image labeling
        self.content_probabilities = content_probabilities or {
            'fire': 0.05,
            'flood': 0.08,
            'ship': 0.12,
            'other_anomaly': 0.10,
        }

        # Load pre-computed embeddings
        with h5py.File(embeddings_path, 'r') as f:
            self.embeddings = f['embeddings'][:]
            self.image_ids = [id.decode() for id in f['image_ids'][:]]

        self.n_images = len(self.embeddings)

        # Per-satellite RNG instances for thread safety
        self._rngs = {
            sat_id: np.random.default_rng(seed=42 + sat_id)
            for sat_id in range(n_sats)
        }

    def generate_workload(self, sat_id, time, positions, duration_seconds):
        """
        Generate imaging events for a satellite.

        Args:
            sat_id: Satellite ID
            time: Current time
            positions: All satellite positions
            duration_seconds: Duration of workload generation window

        Returns:
            list: List of image events
        """
        rng = self._rngs[sat_id]
        events = []

        # Poisson arrivals: number of events is Poisson-distributed
        n_events = rng.poisson(self.event_rate * duration_seconds)

        for _ in range(n_events):
            event_time = time + timedelta(seconds=rng.uniform(0, duration_seconds))
            # Random image from dataset
            img_idx = rng.integers(0, self.n_images)
            embedding = self.embeddings[img_idx]
            image_id = self.image_ids[img_idx]

            # Assign random content labels (independent draws)
            content = self._assign_content(rng)

            # is_anomaly = image contains any event
            is_anomaly = any(content.values())

            event = {
                'sat_id': sat_id,
                'time': event_time,
                'image_id': f"{sat_id}_{image_id}_{event_time.timestamp()}",
                'embedding': embedding,
                'entropy': 0.0,  # Constant — entropy feature not implemented
                'is_anomaly': is_anomaly,
                'content': content,
                'lat': positions[0]['lat'],
                'lon': positions[0]['lon']
            }

            events.append(event)

        return events

    def _assign_content(self, rng):
        """
        Randomly assign content labels to an image.

        Each event type is an independent Bernoulli draw.

        Returns:
            dict: {event_name: bool} for each event type
        """
        content = {}
        for event_name, prob in self.content_probabilities.items():
            content[event_name] = bool(rng.random() < prob)
        return content
