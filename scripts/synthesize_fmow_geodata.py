#!/usr/bin/env python3
"""
Synthesize realistic lat/lon for fMoW images based on category geography.

The raw fMoW JSON sidecar files (which contain per-image coordinates) are not
available on this cluster. This script assigns plausible lat/lon using
category-level geographic hotspot distributions derived from fMoW's known
geographic coverage.

Each category maps to a set of (lat, lon, weight) hotspots. For each image,
a hotspot is sampled (weighted), then Gaussian noise (σ=8°) is added to spread
images within the region. Results are written to the metadata HDF5.

Usage:
    python scripts/synthesize_fmow_geodata.py
    python scripts/synthesize_fmow_geodata.py --output /path/to/metadata.h5
"""

import argparse
import numpy as np
import h5py
from pathlib import Path

DATA_ROOT = Path("/storage/scratch1/6/aerol3/nexus/data")
METADATA_PATH = DATA_ROOT / "processed/metadata/fmow_metadata.h5"

# ---------------------------------------------------------------------------
# Category geographic hotspot definitions
# Each entry: (lat, lon, relative_weight)
# Sigma (spread) applied per category.
# ---------------------------------------------------------------------------
# For categories not listed, a worldwide uniform distribution is used.

_WORLDWIDE = [
    # Roughly uniform sampling across populated land areas
    (40,  -100, 1), (45,   -75, 1), (35,   -80, 1), (30,   -90, 1),
    (51,     0, 1), (48,    14, 1), (52,    20, 1), (55,    37, 1),
    (35,   137, 1), (37,   127, 1), (31,   121, 1), (23,   113, 1),
    (28,    77, 1), (19,    73, 1), (-34,  -58, 1), (-23,  -43, 1),
    (-33,   18, 1), ( 6,     3, 1), (30,    31, 1), (25,    45, 1),
    (-38,  145, 1), (-34,  151, 1),
]

_COASTAL = [
    # Major port / coastal locations worldwide
    (52,     4, 3),   # Rotterdam
    ( 1,   104, 3),   # Singapore
    (31,   121, 3),   # Shanghai
    (22,   114, 2),   # Hong Kong
    (25,    55, 2),   # Dubai
    (34,  -118, 2),   # Los Angeles
    (30,   -95, 2),   # Houston
    (41,   -74, 2),   # New York
    (19,    73, 2),   # Mumbai
    (37,   126, 2),   # Busan
    (60,    25, 1),   # Helsinki
    (-34,  151, 1),   # Sydney
    (-34,  -58, 1),   # Buenos Aires
    (51,     0, 1),   # Thames
    (48,   -17, 1),   # Atlantic coast
    (14,  -17, 1),    # Dakar
    (-4,   15, 1),    # Congo coast
    (10,   -75, 1),   # Caribbean
]

_AIRPORT = [
    # Major airport hubs worldwide
    (40,   -74, 3),   # New York JFK
    (51,    -0, 3),   # London Heathrow
    (49,     2, 2),   # Paris CDG
    (52,    14, 2),   # Frankfurt
    (25,    55, 2),   # Dubai
    (35,   140, 2),   # Tokyo
    (22,   114, 2),   # Hong Kong
    (31,   121, 2),   # Shanghai
    (23,   113, 2),   # Guangzhou
    (40,   116, 2),   # Beijing
    (33,   -84, 2),   # Atlanta
    (34,  -118, 2),   # Los Angeles
    (41,   -88, 2),   # Chicago O'Hare
    (-34,  151, 1),   # Sydney
    (-34,  -58, 1),   # Buenos Aires
    (19,   -99, 1),   # Mexico City
    (28,    77, 1),   # Delhi
    (19,    73, 1),   # Mumbai
    (-26,   28, 1),   # Johannesburg
    (30,    31, 1),   # Cairo
]

_INDUSTRIAL = [
    # Oil/gas, industrial facilities
    (26,    50, 3),   # Arabian Gulf
    (29,    48, 3),   # Kuwait
    (25,    56, 2),   # Qatar / UAE
    (56,    44, 2),   # Western Siberia
    (62,    75, 2),   # Ob River basin (Russia)
    (30,   -95, 2),   # Texas Gulf
    (29,   -90, 2),   # Louisiana
    (52,   -114, 2),  # Alberta (Canada)
    (53,     3, 1),   # North Sea
    (-8,   -35, 1),   # Brazil offshore
    ( 4,     8, 1),   # Nigeria delta
    (16,    53, 1),   # Oman
    (40,    50, 1),   # Azerbaijan
]

_SOLAR = [
    # Solar farms: deserts and sunny regions
    (32,    -6, 3),   # Morocco / Sahara
    (25,    30, 3),   # Egypt / Sahara
    (24,    45, 2),   # Saudi Arabia
    (22,    58, 2),   # Oman desert
    (36,  -116, 3),   # Mojave Desert, CA
    (32,  -112, 2),   # Arizona
    (34,    -3, 1),   # Spain
    (40,    16, 1),   # Italy
    (38,   115, 2),   # China (Inner Mongolia)
    (41,   108, 2),   # Gobi Desert
    (-27,   25, 1),   # Karoo, South Africa
    (-30,   25, 1),   # South Africa
    (-23,   133, 1),  # Central Australia
]

_URBAN = [
    # Dense urban, residential, commercial
    (40,   -74, 2), (51,     0, 2), (35,   139, 2), (23,   113, 2),
    (19,    73, 1), (28,    77, 1), (30,    31, 1), (37,   127, 1),
    (34,  -118, 1), (41,   -74, 1), (52,    13, 1), (48,     2, 1),
    (-23,  -43, 1), (-34,  -58, 1), (-34,  151, 1), (25,    55, 1),
    (31,   121, 1), (22,   114, 1), (40,   116, 1), (-26,   28, 1),
    (14,   -17, 1), (6,      3, 1), (4,    101, 1), (18,    79, 1),
]

_FOREST = [
    # Forest, vegetation, fire-prone areas
    (-5,   -60, 3),   # Amazon
    (52,    60, 2),   # Siberia
    (48,    10, 1),   # Central Europe
    (44,   -80, 2),   # Eastern Canada / Great Lakes
    (37,  -120, 2),   # California
    (45,  -122, 1),   # Pacific Northwest
    (-15,   30, 1),   # Southern Africa
    ( 0,    20, 2),   # Congo basin
    (10,  -14, 1),    # West Africa
    (-20,   55, 1),   # Madagascar
    (0,    115, 2),   # Borneo
    (5,    102, 1),   # Sumatra
]

_WATER = [
    # Rivers, lakes, flood-prone areas
    (52,    20, 2),   # Central Europe (Danube, Rhine)
    (31,   121, 2),   # Yangtze delta
    (24,    90, 3),   # Bangladesh / Ganges delta
    (-5,   -60, 2),   # Amazon
    (30,    31, 2),   # Nile delta
    ( 0,    20, 1),   # Congo River
    (-17,   35, 1),   # Zambezi
    (15,    32, 1),   # Sudan / South Sudan
    (47,    -2, 1),   # Loire, France
    (45,   -74, 1),   # St. Lawrence
    (43,   -79, 1),   # Great Lakes
    (29,   -90, 2),   # Mississippi delta
    (53,    48, 1),   # Volga
]

# ---------------------------------------------------------------------------
# Category → (hotspot_list, sigma_deg)
# sigma is how far images spread from the hotspot center
# ---------------------------------------------------------------------------
CATEGORY_GEO = {
    # Coastal / maritime
    'port':                    (_COASTAL, 6),
    'maritime_vessel':         (_COASTAL, 8),
    'fishing_village':         (_COASTAL, 5),
    'lighthouse':              (_COASTAL, 4),
    'beach':                   (_COASTAL, 7),
    'water_treatment_facility':(_COASTAL, 6),
    'wastewater_treatment_plant':(_COASTAL,6),

    # Airports / transport
    'airport':                 (_AIRPORT, 5),
    'airport_hangar':          (_AIRPORT, 4),
    'airport_terminal':        (_AIRPORT, 3),
    'runway':                  (_AIRPORT, 4),
    'helipad':                 (_WORLDWIDE, 8),
    'road_bridge':             (_WORLDWIDE, 8),
    'railway_bridge':          (_WORLDWIDE, 8),
    'storage_tank':            (_INDUSTRIAL, 7),
    'oil_or_gas_facility':     (_INDUSTRIAL, 6),
    'pipeline':                (_INDUSTRIAL, 8),
    'petroleum_refinery':      (_INDUSTRIAL, 5),
    'chemical_plant':          (_INDUSTRIAL, 5),

    # Energy
    'solar_farm':              (_SOLAR, 6),
    'nuclear_powerplant':      ([(47,2,2),(35,136,2),(38,-77,2),(52,30,2),(59,18,1),(50,14,1)], 3),
    'power_plant':             (_INDUSTRIAL, 7),
    'wind_farm':               ([(55,8,2),(52,5,2),(42,-5,1),(30,31,1),(45,-90,1)], 5),

    # Urban
    'shopping_mall':           (_URBAN, 5),
    'office_building':         (_URBAN, 4),
    'educational_institution': (_URBAN, 5),
    'hospital':                (_URBAN, 5),
    'amusement_park':          (_URBAN, 6),
    'stadium':                 (_URBAN, 5),
    'place_of_worship':        (_URBAN, 6),
    'government_offices':      (_URBAN, 5),
    'construction_site':       (_URBAN, 6),
    'parking_lot_or_garage':   (_URBAN, 5),
    'apartment_or_condo':      (_URBAN, 4),
    'single-unit_residential': (_URBAN, 5),
    'swimming_pool':           (_URBAN, 6),
    'waste_disposal':          (_URBAN, 6),
    'toll_booth':              (_URBAN, 7),
    'police_station':          (_URBAN, 6),
    'fire_station':            (_URBAN, 6),

    # Natural / water
    'flooded_road':            (_WATER, 8),
    'flood_channel':           (_WATER, 7),
    'river':                   (_WATER, 8),
    'lake_or_pond':            (_WATER, 8),
    'dam':                     (_WORLDWIDE, 9),
    'water_treatment_plant':   (_WATER, 5),

    # Agriculture / land
    'crop_field':              (_WORLDWIDE, 9),
    'orchard':                 (_WORLDWIDE, 8),
    'greenhouse':              (_WORLDWIDE, 8),
    'vineyard':                (_WORLDWIDE, 7),
    'plant_nursery':           (_WORLDWIDE, 8),
    'golf_course':             (_URBAN, 7),
    'race_track':              (_URBAN, 7),
    'zoo':                     (_URBAN, 7),
    'tower':                   (_WORLDWIDE, 9),
    'smokestack':              (_INDUSTRIAL, 7),

    # Forest / fire
    'impoverished_settlement': ([(24,90,2),(14,-17,2),(-8,-35,1),(6,3,2),(28,77,1)], 6),
    'debris_or_rubble':        (_WORLDWIDE, 9),
    'quarry_or_open_pit_mine': (_WORLDWIDE, 9),
    'space_facility':          ([(28,-97,2),(46,63,2),(28,87,1),(-31,-65,1)], 5),
    'archaeological_site':     ([(30,31,2),(36,32,2),(27,77,1),(35,139,1)], 5),
    'ski_resort':              ([(46,8,2),(43,-110,2),(37,138,2),(47,15,1)], 4),
    'military_facility':       (_WORLDWIDE, 7),
    'prison':                  (_WORLDWIDE, 8),
    'park':                    (_URBAN, 6),
    'car_dealership':          (_URBAN, 6),
    'car_lot':                 (_URBAN, 6),
}

# Default for unlisted categories
_DEFAULT_GEO = (_WORLDWIDE, 10)


def sample_latlon(category, rng, n):
    """Sample n (lat, lon) pairs for the given fMoW category.

    Uses the category's hotspot distribution with Gaussian spread.
    Clamps to valid lat/lon ranges.
    """
    hotspots, sigma = CATEGORY_GEO.get(category, _DEFAULT_GEO)

    lats_h = np.array([h[0] for h in hotspots], dtype=float)
    lons_h = np.array([h[1] for h in hotspots], dtype=float)
    weights = np.array([h[2] for h in hotspots], dtype=float)
    weights /= weights.sum()

    # Sample hotspot indices
    idx = rng.choice(len(hotspots), size=n, p=weights)
    lats = lats_h[idx] + rng.normal(0, sigma, size=n)
    lons = lons_h[idx] + rng.normal(0, sigma, size=n)

    # Clamp
    lats = np.clip(lats, -90, 90)
    lons = ((lons + 180) % 360) - 180  # wrap longitude
    return lats.astype(np.float32), lons.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description='Synthesize lat/lon for fMoW metadata')
    parser.add_argument('--metadata', type=str, default=str(METADATA_PATH))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    print(f"Reading metadata from {args.metadata}...")
    with h5py.File(args.metadata, 'r') as f:
        image_ids = f['image_ids'][:]
        n = len(image_ids)

    print(f"  {n:,} images total")

    # Extract categories from image_ids (path format: train/{category}/{category}_N/...)
    print("Extracting categories from image_ids...")
    categories = []
    for img_id in image_ids:
        if isinstance(img_id, bytes):
            img_id = img_id.decode()
        parts = img_id.split('/')
        cat = parts[1] if len(parts) >= 2 else 'unknown'
        categories.append(cat)

    from collections import Counter
    cat_counts = Counter(categories)
    print(f"  {len(cat_counts)} unique categories found")

    # Sample lat/lon per category batch
    print("Sampling lat/lon from category distributions...")
    lats = np.zeros(n, dtype=np.float32)
    lons = np.zeros(n, dtype=np.float32)

    cats_arr = np.array(categories)
    for cat, count in cat_counts.items():
        mask = cats_arr == cat
        idx = np.where(mask)[0]
        cat_lats, cat_lons = sample_latlon(cat, rng, len(idx))
        lats[idx] = cat_lats
        lons[idx] = cat_lons
        if count > 10000:
            print(f"  {cat}: {count:,} images, "
                  f"lat=[{cat_lats.min():.1f},{cat_lats.max():.1f}], "
                  f"lon=[{cat_lons.min():.1f},{cat_lons.max():.1f}]")

    # Write back to HDF5
    print(f"\nWriting lat/lon to {args.metadata}...")
    with h5py.File(args.metadata, 'a') as f:
        if 'latitudes' in f:
            del f['latitudes']
        if 'longitudes' in f:
            del f['longitudes']
        if 'categories' in f:
            del f['categories']
        f.create_dataset('latitudes', data=lats)
        f.create_dataset('longitudes', data=lons)
        # Write corrected categories
        cat_bytes = np.array([c.encode() for c in categories])
        f.create_dataset('categories', data=cat_bytes)

    print(f"Done. Lat range: [{lats.min():.2f}, {lats.max():.2f}], "
          f"Lon range: [{lons.min():.2f}, {lons.max():.2f}]")
    print("Geographic sampling is now enabled. Set geo_enabled: true in config/workload.yaml")


if __name__ == '__main__':
    main()
