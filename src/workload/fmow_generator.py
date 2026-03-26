"""
fMoW-based workload generator for realistic satellite imaging tasks.

Uses real Functional Map of the World (fMoW) imagery metadata to generate
workloads where image content depends on the scene category (e.g., port
images have high ship probability) and optionally on geographic location.
"""

import numpy as np
import h5py
import yaml
from pathlib import Path
from datetime import timedelta


def _extract_category(image_id, known_categories=None):
    """Extract fMoW category from image_id path.

    Searches ALL path components for a known category name first, then falls
    back to parts[1] (fMoW standard: {split}/{category}/{sample}/{file}).
    This handles any path prefix format (absolute paths, 'fmow/' prefixes, etc.).

    Args:
        image_id: Path string from fMoW dataset (any prefix format).
        known_categories: Set of valid category names to search for.
            If provided, every path component is checked against this set.

    Returns:
        str: Category name, or "unknown" if no match found.
    """
    parts = Path(image_id).parts
    if known_categories:
        for part in parts:
            if part in known_categories:
                return part
    # Fallback: parts[1] per fMoW standard split/category/sample/file
    if len(parts) >= 2:
        return parts[1]
    return 'unknown'


def _compute_entropy(embeddings, k=10, batch_size=1000):
    """Compute information entropy for each embedding via kNN distances.

    Uses average distance to k nearest neighbors as an entropy proxy:
    images in dense embedding regions (common scenes) get low entropy,
    unusual/novel images get high entropy.

    Args:
        embeddings: (N, D) array of embedding vectors.
        k: Number of nearest neighbors.
        batch_size: Process in batches to limit memory.

    Returns:
        (N,) array of entropy values normalized to [0, 1].
    """
    from sklearn.neighbors import NearestNeighbors
    from tqdm import tqdm

    n_samples = len(embeddings)
    k_actual = min(k + 1, n_samples)  # +1 because query includes self

    # Normalize embeddings for cosine-like distance
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    embeddings_norm = embeddings / norms

    nbrs = NearestNeighbors(n_neighbors=k_actual, algorithm='auto')
    nbrs.fit(embeddings_norm)

    # Query in batches to limit memory
    all_entropy = np.zeros(n_samples)
    for start in tqdm(range(0, n_samples, batch_size), desc="Entropy batches"):
        end = min(start + batch_size, n_samples)
        distances, _ = nbrs.kneighbors(embeddings_norm[start:end])
        # Skip self (index 0), take mean of k neighbor distances
        mean_dist = np.mean(distances[:, 1:], axis=1)
        all_entropy[start:end] = np.log(mean_dist + 1e-8)

    # Normalize to [0, 1]
    e_min, e_max = all_entropy.min(), all_entropy.max()
    if e_max - e_min > 1e-8:
        all_entropy = (all_entropy - e_min) / (e_max - e_min)
    else:
        all_entropy[:] = 0.5

    return all_entropy


class FmowWorkloadGenerator:
    """Generates imaging tasks using real fMoW dataset metadata.

    Drop-in replacement for WorkloadGenerator with the same
    generate_workload() interface. Content probabilities are
    conditioned on fMoW scene categories rather than uniform
    Bernoulli draws.
    """

    def __init__(self, embeddings_path, event_rate=0.50,
                 n_sats=143, category_map=None, category_map_path=None,
                 content_probabilities=None, metadata_path=None,
                 geo_enabled=False, geo_resolution_deg=5.0):
        """
        Args:
            embeddings_path: Path to HDF5 file with 'embeddings' and
                'image_ids' datasets (produced by 03_precompute_embeddings.py).
            event_rate: Poisson rate for imaging events per sat per second.
            n_sats: Number of satellites (for per-satellite RNG creation).
            category_map: Dict mapping category names to event probability
                dicts. If None, loaded from category_map_path.
            category_map_path: Path to YAML file with category mapping.
                Ignored if category_map is provided directly.
            content_probabilities: Fallback probabilities used as _default
                if no category mapping matches. Also used for events not
                listed in a category's mapping.
            metadata_path: Optional path to HDF5 with 'latitudes' and
                'longitudes' datasets for geographic sampling.
            geo_enabled: If True and metadata available, sample images
                near the satellite's ground position.
            geo_resolution_deg: Grid cell size in degrees for geographic
                binning (default 5.0).
        """
        self.event_rate = event_rate

        # Default probabilities (matches synthetic generator)
        self.default_probs = content_probabilities or {
            'fire': 0.05,
            'flood': 0.08,
            'ship': 0.12,
            'other_anomaly': 0.10,
        }

        # Load embeddings and image IDs
        with h5py.File(embeddings_path, 'r') as f:
            self.embeddings = f['embeddings'][:]
            self.image_ids = [id.decode() for id in f['image_ids'][:]]

            # Load cached entropy if available
            if 'entropy' in f:
                self.entropy = f['entropy'][:]
            else:
                self.entropy = None

        self.n_images = len(self.embeddings)

        # Load category → event probability mapping FIRST (needed for robust extraction)
        self.category_map = self._load_category_map(
            category_map, category_map_path
        )

        # Infer categories from image_id paths — search ALL path parts for known categories
        # so that any path prefix format (absolute, 'fmow/', train/test split, etc.) works.
        known_categories = set(self.category_map.keys()) - {'_default'}
        self.categories = [_extract_category(img_id, known_categories) for img_id in self.image_ids]

        # Diagnostic: log fraction of images without a recognized category.
        # If >1% are 'unknown', category-conditioned probabilities are NOT working.
        n_unknown = sum(1 for c in self.categories if c == 'unknown')
        if self.n_images > 0:
            pct_unknown = 100.0 * n_unknown / self.n_images
            status = "OK" if pct_unknown < 1.0 else "WARNING: most images uncategorized!"
            print(f"  Category extraction: {n_unknown:,}/{self.n_images:,} 'unknown' "
                  f"({pct_unknown:.1f}%), {len(known_categories)} known categories — {status}")

        # Build category → index lookup for efficient sampling
        self._category_indices = {}
        for idx, cat in enumerate(self.categories):
            self._category_indices.setdefault(cat, []).append(idx)

        # Compute entropy from embeddings if not cached
        if self.entropy is None:
            print("Computing embedding entropy (one-time, will be cached)...")
            self.entropy = _compute_entropy(self.embeddings)
            # Cache to HDF5 for next load
            try:
                with h5py.File(embeddings_path, 'a') as f:
                    if 'entropy' not in f:
                        f.create_dataset('entropy', data=self.entropy)
                print(f"  Cached entropy to {embeddings_path}")
            except (OSError, PermissionError):
                pass  # Read-only filesystem; entropy recomputed next time

        # Geographic sampling setup
        self.geo_enabled = geo_enabled
        self.geo_resolution = geo_resolution_deg
        self._geo_grid = None
        self._image_lats = None
        self._image_lons = None

        if metadata_path:
            self._load_geographic_data(metadata_path)

        # Per-satellite RNG instances (same pattern as synthetic generator)
        self._rngs = {
            sat_id: np.random.default_rng(seed=42 + sat_id)
            for sat_id in range(n_sats)
        }

    def _invert_category_map(self, task_probs):
        """Convert task-oriented YAML structure to category-oriented probabilities.

        The fmow_category_map.yaml stores data as:
            categories.{task_type}.{category} = P(task_type in category)
        e.g. categories.ship.port = 0.70

        But _assign_content_from_category() needs:
            category_map[category][event_name] = probability
        e.g. category_map['port']['ship'] = 0.70

        This method performs the inversion.

        Args:
            task_probs: Dict {task_type: {category: probability}}

        Returns:
            dict: {category: {event_name: probability}, '_default': {...}}
        """
        # Map task type names to event names (monitor task → other_anomaly event)
        task_to_event = {
            'fire': 'fire',
            'flood': 'flood',
            'ship': 'ship',
            'monitor': 'other_anomaly',
        }

        # Collect all category names mentioned across all task types
        all_cats = set()
        for cat_probs in task_probs.values():
            if isinstance(cat_probs, dict):
                all_cats.update(cat_probs.keys())

        # Build inverted map: category → {event: probability}
        inverted = {}
        for cat in all_cats:
            inverted[cat] = {}
            for task_name, cat_dict in task_probs.items():
                event = task_to_event.get(task_name, task_name)
                if isinstance(cat_dict, dict):
                    inverted[cat][event] = cat_dict.get(cat, self.default_probs.get(event, 0.05))
                else:
                    inverted[cat][event] = self.default_probs.get(event, 0.05)

        inverted['_default'] = dict(self.default_probs)
        return inverted

    def _load_category_map(self, category_map, category_map_path):
        """Load category → event probability mapping.

        Handles two YAML structures:
          1. Category-oriented (direct): {category: {event: prob}, '_default': {...}}
          2. Task-oriented (fmow_category_map.yaml): {categories: {task_type: {category: prob}}}
             This is automatically inverted to category-oriented format.

        Args:
            category_map: Dict provided directly, or None.
            category_map_path: Path to YAML file, or None.

        Returns:
            dict: Mapping of category name → {event: probability}.
        """
        if category_map is not None:
            return category_map

        if category_map_path is not None:
            path = Path(category_map_path)
            if path.exists():
                with open(path) as f:
                    raw = yaml.safe_load(f)

                # Detect task-oriented structure: single top-level key 'categories'
                # containing {task_type: {category: prob}} — invert it.
                if isinstance(raw, dict) and list(raw.keys()) == ['categories']:
                    inverted = self._invert_category_map(raw['categories'])
                    n_cats = len(inverted) - 1  # exclude '_default'
                    print(f"  Category map: inverted task-oriented YAML → "
                          f"{n_cats} categories × {len(raw['categories'])} task types")
                    return inverted

                return raw

        # No mapping provided — use default for everything
        return {'_default': dict(self.default_probs)}

    def _load_geographic_data(self, metadata_path):
        """Load lat/lon from metadata and build spatial grid index.

        Args:
            metadata_path: Path to HDF5 with 'latitudes'/'longitudes'.
        """
        path = Path(metadata_path)
        if not path.exists():
            print(f"  Warning: metadata file {metadata_path} not found, "
                  f"geographic sampling disabled.")
            self.geo_enabled = False
            return

        with h5py.File(metadata_path, 'r') as f:
            if 'latitudes' not in f or 'longitudes' not in f:
                print("  Warning: metadata missing lat/lon datasets, "
                      "geographic sampling disabled.")
                self.geo_enabled = False
                return

            self._image_lats = f['latitudes'][:]
            self._image_lons = f['longitudes'][:]

        # Build spatial grid: (lat_bin, lon_bin) → [image_indices]
        self._geo_grid = {}
        res = self.geo_resolution
        for idx in range(min(len(self._image_lats), self.n_images)):
            lat_bin = int(np.floor(self._image_lats[idx] / res))
            lon_bin = int(np.floor(self._image_lons[idx] / res))
            key = (lat_bin, lon_bin)
            self._geo_grid.setdefault(key, []).append(idx)

        n_cells = len(self._geo_grid)
        print(f"  Geographic grid: {n_cells} cells "
              f"({res}° resolution), {self.n_images} images")

    def _sample_image_index(self, rng, sat_lat=None, sat_lon=None):
        """Sample an image index, optionally using geographic proximity.

        Args:
            rng: numpy random Generator for this satellite.
            sat_lat: Satellite latitude (for geographic mode).
            sat_lon: Satellite longitude (for geographic mode).

        Returns:
            int: Index into self.embeddings / self.image_ids / etc.
        """
        if self.geo_enabled and self._geo_grid is not None and \
           sat_lat is not None and sat_lon is not None:
            res = self.geo_resolution
            lat_bin = int(np.floor(sat_lat / res))
            lon_bin = int(np.floor(sat_lon / res))

            # Check current cell and immediate neighbors
            candidates = []
            for dlat in (-1, 0, 1):
                for dlon in (-1, 0, 1):
                    key = (lat_bin + dlat, lon_bin + dlon)
                    if key in self._geo_grid:
                        candidates.extend(self._geo_grid[key])

            if candidates:
                return rng.choice(candidates)

        # Fallback: uniform random from full pool
        return rng.integers(0, self.n_images)

    def _assign_content_from_category(self, rng, category):
        """Assign content labels using category-conditioned probabilities.

        Args:
            rng: numpy random Generator.
            category: fMoW category string.

        Returns:
            dict: {event_name: bool} for each event type.
        """
        probs = self.category_map.get(category,
                self.category_map.get('_default', self.default_probs))

        content = {}
        for event_name in self.default_probs:
            p = probs.get(event_name, self.default_probs[event_name])
            content[event_name] = bool(rng.random() < p)
        return content

    def generate_workload(self, sat_id, time, positions, duration_seconds):
        """Generate imaging events for a satellite using fMoW data.

        Same interface as WorkloadGenerator.generate_workload().

        Args:
            sat_id: Satellite ID.
            time: Current simulation time (datetime).
            positions: List of satellite position dicts.
            duration_seconds: Timestep duration.

        Returns:
            list: Image event dicts compatible with the simulation pipeline.
        """
        rng = self._rngs[sat_id]
        events = []

        # Poisson arrivals: number of events is Poisson-distributed
        n_events = rng.poisson(self.event_rate * duration_seconds)

        # Satellite ground position for geographic sampling
        sat_lat = positions[0].get('lat') if positions else None
        sat_lon = positions[0].get('lon') if positions else None

        for _ in range(n_events):
            event_time = time + timedelta(seconds=rng.uniform(0, duration_seconds))
            # Sample image (geographically if enabled)
            img_idx = self._sample_image_index(rng, sat_lat, sat_lon)

            embedding = self.embeddings[img_idx]
            image_id = self.image_ids[img_idx]
            category = self.categories[img_idx]
            entropy = float(self.entropy[img_idx])

            # Category-conditioned content assignment
            content = self._assign_content_from_category(rng, category)
            is_anomaly = any(content.values())

            event = {
                'sat_id': sat_id,
                'time': event_time,
                'image_id': f"{sat_id}_{image_id}_{event_time.timestamp()}",
                'embedding': embedding,
                'entropy': entropy,
                'is_anomaly': is_anomaly,
                'content': content,
                'lat': positions[0]['lat'],
                'lon': positions[0]['lon'],
                'category': category,
            }

            events.append(event)

        return events
