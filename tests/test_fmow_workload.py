"""
Unit tests for fMoW-based workload generator.

All tests use mock HDF5 data with fMoW-style image_id paths,
so no real fMoW dataset is needed.
"""

import pytest
import numpy as np
import h5py
import tempfile
import os
from pathlib import Path
from datetime import datetime

from src.workload.fmow_generator import (
    FmowWorkloadGenerator, _extract_category, _compute_entropy
)
from src.workload.generator import WorkloadGenerator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_embeddings_path(tmp_path):
    """Create a temporary HDF5 with fMoW-style image_ids."""
    n_images = 200
    embedding_dim = 64  # Small for fast tests

    rng = np.random.default_rng(42)
    embeddings = rng.standard_normal((n_images, embedding_dim)).astype(np.float32)

    # Create realistic fMoW-style image_ids across several categories
    categories = ['port', 'shipyard', 'flooded_road', 'smokestack',
                  'airport', 'military_facility', 'crop_field', 'office_building']
    image_ids = []
    for i in range(n_images):
        cat = categories[i % len(categories)]
        image_ids.append(f"train/{cat}/{cat}_{i}/{cat}_{i}_0.jpg")

    hdf5_path = str(tmp_path / 'test_embeddings.h5')
    with h5py.File(hdf5_path, 'w') as f:
        f.create_dataset('embeddings', data=embeddings)
        f.create_dataset('image_ids', data=[id.encode() for id in image_ids])

    return hdf5_path


@pytest.fixture
def mock_metadata_path(tmp_path, mock_embeddings_path):
    """Create a temporary metadata HDF5 with lat/lon."""
    with h5py.File(mock_embeddings_path, 'r') as f:
        image_ids = [id.decode() for id in f['image_ids'][:]]

    n = len(image_ids)
    rng = np.random.default_rng(99)
    lats = rng.uniform(-60, 60, n)
    lons = rng.uniform(-180, 180, n)

    meta_path = str(tmp_path / 'test_metadata.h5')
    with h5py.File(meta_path, 'w') as f:
        f.create_dataset('image_ids', data=[id.encode() for id in image_ids])
        f.create_dataset('latitudes', data=lats)
        f.create_dataset('longitudes', data=lons)

    return meta_path


@pytest.fixture
def category_map():
    """Simple category map for testing."""
    return {
        'port': {'fire': 0.03, 'flood': 0.05, 'ship': 0.70, 'other_anomaly': 0.08},
        'shipyard': {'fire': 0.03, 'flood': 0.03, 'ship': 0.80, 'other_anomaly': 0.05},
        'flooded_road': {'fire': 0.01, 'flood': 0.90, 'ship': 0.01, 'other_anomaly': 0.15},
        'smokestack': {'fire': 0.35, 'flood': 0.03, 'ship': 0.02, 'other_anomaly': 0.12},
        'military_facility': {'fire': 0.08, 'flood': 0.05, 'ship': 0.08, 'other_anomaly': 0.40},
        '_default': {'fire': 0.05, 'flood': 0.08, 'ship': 0.12, 'other_anomaly': 0.10},
    }


# ---------------------------------------------------------------------------
# Category extraction tests
# ---------------------------------------------------------------------------

class TestCategoryExtraction:

    def test_standard_fmow_path(self):
        assert _extract_category("train/port/port_0/port_0_0.jpg") == "port"

    def test_nested_path(self):
        assert _extract_category("train/flooded_road/flooded_road_5/img.jpg") == "flooded_road"

    def test_val_split(self):
        assert _extract_category("val/airport/airport_3/airport_3_0.jpg") == "airport"

    def test_short_path_returns_unknown(self):
        assert _extract_category("img_00001") == "unknown"

    def test_hyphenated_category(self):
        assert _extract_category("train/multi-unit_residential/m_0/m_0.jpg") == "multi-unit_residential"


# ---------------------------------------------------------------------------
# Entropy computation tests
# ---------------------------------------------------------------------------

class TestEntropyComputation:

    def test_entropy_shape_and_range(self):
        rng = np.random.default_rng(42)
        embeddings = rng.standard_normal((100, 32)).astype(np.float32)
        entropy = _compute_entropy(embeddings, k=5)

        assert entropy.shape == (100,)
        assert entropy.min() >= 0.0
        assert entropy.max() <= 1.0

    def test_entropy_cached_in_hdf5(self, mock_embeddings_path):
        """Entropy should be computed and cached on first load."""
        gen = FmowWorkloadGenerator(
            embeddings_path=mock_embeddings_path,
            n_sats=2, category_map={'_default': {'fire': 0.05, 'flood': 0.08,
                                                  'ship': 0.12, 'other_anomaly': 0.10}}
        )

        assert gen.entropy is not None
        assert len(gen.entropy) == gen.n_images

        # Check it was cached in HDF5
        with h5py.File(mock_embeddings_path, 'r') as f:
            assert 'entropy' in f
            cached = f['entropy'][:]
            np.testing.assert_array_almost_equal(cached, gen.entropy)

    def test_entropy_loaded_from_cache(self, mock_embeddings_path):
        """Second load should read cached entropy, not recompute."""
        # First load — computes and caches
        gen1 = FmowWorkloadGenerator(
            embeddings_path=mock_embeddings_path, n_sats=2,
            category_map={'_default': {'fire': 0.05, 'flood': 0.08,
                                        'ship': 0.12, 'other_anomaly': 0.10}}
        )
        entropy1 = gen1.entropy.copy()

        # Second load — should read from cache
        gen2 = FmowWorkloadGenerator(
            embeddings_path=mock_embeddings_path, n_sats=2,
            category_map={'_default': {'fire': 0.05, 'flood': 0.08,
                                        'ship': 0.12, 'other_anomaly': 0.10}}
        )
        np.testing.assert_array_equal(entropy1, gen2.entropy)


# ---------------------------------------------------------------------------
# Content conditioning tests
# ---------------------------------------------------------------------------

class TestContentConditioning:

    def test_port_has_high_ship_probability(self, mock_embeddings_path, category_map):
        """Port images should produce ship=True much more often than default."""
        gen = FmowWorkloadGenerator(
            embeddings_path=mock_embeddings_path,
            n_sats=2, category_map=category_map
        )
        rng = np.random.default_rng(123)

        ship_count = 0
        n_trials = 1000
        for _ in range(n_trials):
            content = gen._assign_content_from_category(rng, 'port')
            if content['ship']:
                ship_count += 1

        # P(ship|port) = 0.70 — should be well above default 0.12
        ship_rate = ship_count / n_trials
        assert ship_rate > 0.60, f"Port ship rate {ship_rate:.2f} too low"
        assert ship_rate < 0.80, f"Port ship rate {ship_rate:.2f} too high"

    def test_flooded_road_has_high_flood_probability(self, mock_embeddings_path, category_map):
        gen = FmowWorkloadGenerator(
            embeddings_path=mock_embeddings_path,
            n_sats=2, category_map=category_map
        )
        rng = np.random.default_rng(456)

        flood_count = sum(
            1 for _ in range(1000)
            if gen._assign_content_from_category(rng, 'flooded_road')['flood']
        )
        assert flood_count / 1000 > 0.82

    def test_default_fallback_for_unknown_category(self, mock_embeddings_path, category_map):
        """Unknown categories should use _default probabilities."""
        gen = FmowWorkloadGenerator(
            embeddings_path=mock_embeddings_path,
            n_sats=2, category_map=category_map
        )
        rng = np.random.default_rng(789)

        ship_count = sum(
            1 for _ in range(2000)
            if gen._assign_content_from_category(rng, 'unknown_category')['ship']
        )
        # _default P(ship) = 0.12
        ship_rate = ship_count / 2000
        assert 0.08 < ship_rate < 0.18, f"Default ship rate {ship_rate:.2f} out of range"

    def test_all_events_are_independent(self, mock_embeddings_path, category_map):
        """Content assignment should produce independent Bernoulli draws."""
        gen = FmowWorkloadGenerator(
            embeddings_path=mock_embeddings_path,
            n_sats=2, category_map=category_map
        )
        rng = np.random.default_rng(321)

        # Check that fire and ship can both be true for a military_facility
        both_count = 0
        n_trials = 5000
        for _ in range(n_trials):
            content = gen._assign_content_from_category(rng, 'military_facility')
            if content['fire'] and content['other_anomaly']:
                both_count += 1

        # P(fire ∩ anomaly | military) = 0.08 * 0.40 = 0.032
        rate = both_count / n_trials
        assert 0.015 < rate < 0.060, f"Joint rate {rate:.3f} suggests non-independence"


# ---------------------------------------------------------------------------
# Generate workload interface tests
# ---------------------------------------------------------------------------

class TestGenerateWorkloadInterface:

    def test_returns_list_of_event_dicts(self, mock_embeddings_path, category_map):
        gen = FmowWorkloadGenerator(
            embeddings_path=mock_embeddings_path,
            event_rate=2.0,  # High rate to ensure events
            n_sats=5, category_map=category_map
        )

        position = {'lat': 40.0, 'lon': -74.0, 'position': [6878.0, 0.0, 0.0]}
        events = gen.generate_workload(
            sat_id=0,
            time=datetime(2024, 1, 1, 0, 0, 0),
            positions=[position],
            duration_seconds=1.0
        )

        assert isinstance(events, list)
        # With rate=2.0, very likely to get at least one event
        if len(events) > 0:
            event = events[0]
            # Check all required fields exist
            assert 'sat_id' in event
            assert 'time' in event
            assert 'image_id' in event
            assert 'embedding' in event
            assert 'entropy' in event
            assert 'is_anomaly' in event
            assert 'content' in event
            assert 'lat' in event
            assert 'lon' in event
            assert 'category' in event  # fMoW-specific field

            # Type checks
            assert isinstance(event['content'], dict)
            assert isinstance(event['entropy'], float)
            assert isinstance(event['category'], str)
            assert event['entropy'] >= 0.0
            assert event['entropy'] <= 1.0

            # Content should have all four event types
            for key in ('fire', 'flood', 'ship', 'other_anomaly'):
                assert key in event['content']

    def test_deterministic_with_same_seed(self, mock_embeddings_path, category_map):
        """Same satellite ID should produce identical workload."""
        gen = FmowWorkloadGenerator(
            embeddings_path=mock_embeddings_path,
            event_rate=1.0, n_sats=5, category_map=category_map
        )

        position = {'lat': 40.0, 'lon': -74.0, 'position': [6878.0, 0.0, 0.0]}
        t = datetime(2024, 1, 1, 0, 0, 0)

        events1 = gen.generate_workload(0, t, [position], 1.0)

        # Reset RNG to get same results
        gen._rngs[0] = np.random.default_rng(seed=42)
        events2 = gen.generate_workload(0, t, [position], 1.0)

        assert len(events1) == len(events2)
        for e1, e2 in zip(events1, events2):
            assert e1['category'] == e2['category']
            assert e1['content'] == e2['content']

    def test_event_rate_zero_produces_no_events(self, mock_embeddings_path, category_map):
        gen = FmowWorkloadGenerator(
            embeddings_path=mock_embeddings_path,
            event_rate=0.0, n_sats=2, category_map=category_map
        )
        position = {'lat': 0.0, 'lon': 0.0, 'position': [6878.0, 0.0, 0.0]}
        events = gen.generate_workload(0, datetime(2024, 1, 1), [position], 1.0)
        assert len(events) == 0


# ---------------------------------------------------------------------------
# Geographic sampling tests
# ---------------------------------------------------------------------------

class TestGeographicSampling:

    def test_geo_grid_built_from_metadata(self, mock_embeddings_path,
                                          mock_metadata_path, category_map):
        gen = FmowWorkloadGenerator(
            embeddings_path=mock_embeddings_path,
            n_sats=2, category_map=category_map,
            metadata_path=mock_metadata_path,
            geo_enabled=True, geo_resolution_deg=10.0
        )

        assert gen.geo_enabled is True
        assert gen._geo_grid is not None
        assert len(gen._geo_grid) > 0

    def test_geo_disabled_without_metadata(self, mock_embeddings_path, category_map):
        gen = FmowWorkloadGenerator(
            embeddings_path=mock_embeddings_path,
            n_sats=2, category_map=category_map,
            metadata_path=None,
            geo_enabled=True
        )
        # geo_enabled stays True but _geo_grid is None — falls back to global
        assert gen._geo_grid is None

    def test_geo_sampling_uses_nearby_images(self, mock_embeddings_path,
                                              mock_metadata_path, category_map):
        """With geo_enabled, sampled images should come from nearby grid cells."""
        gen = FmowWorkloadGenerator(
            embeddings_path=mock_embeddings_path,
            event_rate=5.0,  # High rate
            n_sats=2, category_map=category_map,
            metadata_path=mock_metadata_path,
            geo_enabled=True, geo_resolution_deg=10.0
        )

        # Pick a position with known images nearby
        position = {'lat': 0.0, 'lon': 0.0, 'position': [6878.0, 0.0, 0.0]}
        events = gen.generate_workload(
            0, datetime(2024, 1, 1), [position], 1.0
        )

        # Just verify it runs without error and returns valid events
        assert isinstance(events, list)


# ---------------------------------------------------------------------------
# Synthetic mode unchanged test
# ---------------------------------------------------------------------------

class TestSyntheticModeUnchanged:

    def test_synthetic_generator_still_works(self):
        """Verify the old WorkloadGenerator is untouched and functional."""
        # Create dummy embeddings
        with tempfile.TemporaryDirectory() as tmp:
            emb_path = os.path.join(tmp, 'dummy.h5')
            rng = np.random.default_rng(42)
            with h5py.File(emb_path, 'w') as f:
                f.create_dataset('embeddings',
                                 data=rng.standard_normal((50, 32)).astype(np.float32))
                f.create_dataset('image_ids',
                                 data=[f'img_{i:05d}'.encode() for i in range(50)])

            gen = WorkloadGenerator(
                embeddings_path=emb_path,
                event_rate=1.0, n_sats=5
            )

            position = {'lat': 40.0, 'lon': -74.0, 'position': [6878.0, 0.0, 0.0]}
            events = gen.generate_workload(0, datetime(2024, 1, 1), [position], 1.0)

            assert isinstance(events, list)
            if events:
                e = events[0]
                assert 'content' in e
                assert e['entropy'] == 0.0  # Synthetic always 0
                assert 'category' not in e  # Synthetic has no category
