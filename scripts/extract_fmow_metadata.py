#!/usr/bin/env python3
"""
Extract metadata from fMoW dataset JSON files and save as compact HDF5.

Run this once on the cluster to enable geographic workload sampling.
The output file is used by FmowWorkloadGenerator when geo_enabled=True.

Usage:
    python scripts/extract_fmow_metadata.py --fmow-dir data/raw/fmow
    python scripts/extract_fmow_metadata.py --fmow-dir /path/to/fmow --output metadata.h5
    python scripts/extract_fmow_metadata.py --fmow-dir data/raw/fmow --splits train val
"""

import argparse
import json
import os
import h5py
import numpy as np
from pathlib import Path
from tqdm import tqdm

DATA_ROOT = Path(os.getenv(
    "NEXUS_DATA_ROOT",
    "/storage/scratch1/6/aerol3/nexus/data",
))
IMAGE_DIR = DATA_ROOT / "raw/fmow"
EMB_FILE_PATH = DATA_ROOT / "processed/embeddings/fmow_embeddings.h5"
METADATA_ROOT = DATA_ROOT / "processed/metadata"


def extract_metadata(fmow_dir, splits=('train',)):
    """Walk fMoW directory and extract metadata from JSON files.

    Args:
        fmow_dir: Root fMoW directory containing split subdirectories.
        splits: Which splits to process (default: train only).

    Returns:
        list of dicts with keys: image_id, category, lat, lon
    """
    fmow_root = Path(fmow_dir)
    samples = []

    for split in splits:
        split_dir = fmow_root / split
        if not split_dir.exists():
            print(f"  Warning: split directory {split_dir} not found, skipping")
            continue

        categories = sorted([d for d in split_dir.iterdir() if d.is_dir()])
        print(f"  Processing {split}/ ({len(categories)} categories)...")

        for category_dir in tqdm(categories, desc=f"  {split}"):
            category_name = category_dir.name
            sample_dirs = sorted([d for d in category_dir.iterdir() if d.is_dir()])

            for sample_dir in sample_dirs:
                # Find JSON metadata file
                json_files = list(sample_dir.glob("*.json"))
                if not json_files:
                    continue

                try:
                    with open(json_files[0]) as f:
                        metadata = json.load(f)
                except (json.JSONDecodeError, IOError):
                    continue

                # Extract lat/lon from bounding_boxes
                bboxes = metadata.get('bounding_boxes', [])
                if bboxes and isinstance(bboxes, list):
                    lat = bboxes[0].get('center_lat', 0.0)
                    lon = bboxes[0].get('center_lon', 0.0)
                else:
                    lat, lon = 0.0, 0.0

                # Find corresponding image file to match embedding image_id format
                img_files = list(sample_dir.glob("*.jpg"))
                if not img_files:
                    img_files = list(sample_dir.glob("*.png"))
                if not img_files:
                    continue

                # image_id matches format from 03_precompute_embeddings.py:
                # relative path from fmow root
                image_id = str(img_files[0].relative_to(fmow_root))

                samples.append({
                    'image_id': image_id,
                    'category': category_name,
                    'lat': float(lat),
                    'lon': float(lon),
                })

    return samples


def save_metadata(samples, output_path, embeddings_path=None):
    """Save extracted metadata to HDF5.

    If embeddings_path is provided, reorder samples to match the
    image_id ordering in the embeddings file.

    Args:
        samples: List of metadata dicts.
        output_path: Output HDF5 file path.
        embeddings_path: Optional path to embeddings HDF5 for ordering.
    """
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Build lookup by image_id
    sample_lookup = {}
    for s in samples:
        # Normalize path separators
        key = s['image_id'].replace('\\', '/')
        sample_lookup[key] = s

    # If embeddings file exists, match ordering
    if embeddings_path and Path(embeddings_path).exists():
        with h5py.File(embeddings_path, 'r') as f:
            embed_ids = [id.decode().replace('\\', '/')
                         for id in f['image_ids'][:]]

        ordered = []
        matched = 0
        for eid in embed_ids:
            if eid in sample_lookup:
                ordered.append(sample_lookup[eid])
                matched += 1
            else:
                # No metadata for this embedding — use defaults
                ordered.append({
                    'image_id': eid,
                    'category': 'unknown',
                    'lat': 0.0,
                    'lon': 0.0,
                })
        samples = ordered
        print(f"  Matched {matched}/{len(embed_ids)} embeddings to metadata")

    # Save to HDF5
    image_ids = [s['image_id'].encode('utf-8') for s in samples]
    categories = [s['category'].encode('utf-8') for s in samples]
    lats = np.array([s['lat'] for s in samples], dtype=np.float64)
    lons = np.array([s['lon'] for s in samples], dtype=np.float64)

    with h5py.File(output, 'w') as f:
        f.create_dataset('image_ids', data=image_ids)
        f.create_dataset('categories', data=categories)
        f.create_dataset('latitudes', data=lats)
        f.create_dataset('longitudes', data=lons)

    print(f"\nSaved {len(samples)} samples to {output}")
    print(f"  Lat range: [{lats.min():.2f}, {lats.max():.2f}]")
    print(f"  Lon range: [{lons.min():.2f}, {lons.max():.2f}]")
    print(f"  Categories: {len(set(s['category'] for s in samples))}")


def main():
    parser = argparse.ArgumentParser(
        description='Extract fMoW metadata for geographic workload sampling'
    )
    parser.add_argument('--fmow-dir', type=str, default=IMAGE_DIR,
                        help='Path to fMoW dataset root directory')
    parser.add_argument('--output', type=str,
                        default=METADATA_ROOT / "fmow_metadata.h5",
                        help='Output HDF5 path (default: data/processed/fmow_metadata.h5)')
    parser.add_argument('--embeddings', type=str, default=EMB_FILE_PATH,
                        help='Path to embeddings HDF5 to match ordering')
    parser.add_argument('--splits', nargs='+', default=['train'],
                        help='Which splits to process (default: train)')
    args = parser.parse_args()

    print("Extracting fMoW metadata...")
    samples = extract_metadata(args.fmow_dir, splits=args.splits)
    print(f"  Found {len(samples)} samples")

    save_metadata(samples, args.output, args.embeddings)


if __name__ == "__main__":
    main()
