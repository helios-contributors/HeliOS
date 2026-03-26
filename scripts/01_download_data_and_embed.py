#!/usr/bin/env python3
"""
Unified script to STREAM fMoW dataset from AWS S3 and generate embeddings.
STREAMS DATA INTO RAM (io.BytesIO) - NO DISK DOWNLOAD REQUIRED.
INCLUDES CHECKPOINTING FOR CRASH RECOVERY.

Dependencies:
  pip install torch torchvision numpy h5py tqdm pillow scikit-learn boto3
"""

import os
import io
import json
import boto3
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import h5py
from tqdm import tqdm

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image

from sklearn.neighbors import NearestNeighbors
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError

# ==========================================
#              CONFIGURATION
# ==========================================

# 1. AWS CREDENTIALS
# ------------------------------------------
AWS_ACCESS_KEY = ""
AWS_SECRET_KEY = ""
AWS_REGION     = "us-east-1" 

# 2. S3 DATASET DETAILS
S3_BUCKET      = "spacenet-dataset"
S3_PREFIX      = "Hosted-Datasets/fmow/fmow-rgb" 

# 3. PATHS & SETTINGS
# ------------------------------------------
OUTPUT_PATH     = "data/processed/embeddings/fmow_embeddings.h5"
CHECKPOINT_PATH = "data/checkpoints/fmow_streaming_checkpoint.pt"

BATCH_SIZE    = 32
SAVE_FREQ     = 50
K_NEIGHBORS   = 11
MAX_WORKERS   = 16    # Higher thread count helps mask S3 latency
MAX_IMAGES    = None  # Set to integer (e.g. 1000) to limit processing

# ==========================================

def get_s3_client():
    """Configures and returns the S3 client."""
    if AWS_ACCESS_KEY and AWS_SECRET_KEY:
        return boto3.client(
            's3',
            region_name=AWS_REGION,
            aws_access_key_id=AWS_ACCESS_KEY,
            aws_secret_access_key=AWS_SECRET_KEY
        )
    else:
        # Anonymous access
        return boto3.client(
            's3',
            region_name=AWS_REGION,
            config=Config(signature_version=UNSIGNED)
        )

def get_all_s3_keys(s3_client):
    """
    Lists all image keys in the bucket prefix. 
    Does NOT download files. Just gets the list of strings.
    """
    print("="*70)
    print(f"SCANNING S3 BUCKET ({S3_BUCKET})")
    print("="*70)
    
    paginator = s3_client.get_paginator('list_objects_v2')
    pages = paginator.paginate(Bucket=S3_BUCKET, Prefix=S3_PREFIX)

    image_keys = []
    print("🔎 Listing objects (this fetches metadata only)...")
    
    for page in tqdm(pages, desc="Scanning Pages"):
        if 'Contents' in page:
            for obj in page['Contents']:
                key = obj['Key']
                if key.lower().endswith('.jpg'):
                    image_keys.append(key)
    
    # Sort keys to ensure deterministic order for checkpointing
    image_keys.sort()
    
    print(f"✅ Found {len(image_keys):,} images.")
    return image_keys

def fetch_image_bytes(args):
    """
    Worker function to fetch a single image into RAM.
    Returns (index, bytes, key, error)
    """
    s3_client, bucket, key, idx = args
    try:
        response = s3_client.get_object(Bucket=bucket, Key=key)
        image_data = response['Body'].read()
        return (idx, image_data, key, None)
    except Exception as e:
        return (idx, None, key, str(e))

def setup_resnet50(device):
    print("\n" + "="*70)
    print("LOADING RESNET-50 MODEL")
    print("="*70)

    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights)
    model = nn.Sequential(*list(model.children())[:-1]) # Remove head
    model.to(device)
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    return model, preprocess

def parse_metadata_from_key(key):
    """
    Extracts category/split from the S3 Key string.
    Key format example: Hosted-Datasets/fmow/fmow-rgb/train/airport/airport_0.jpg
    """
    parts = key.split('/')
    
    # Defaults
    category = "unknown"
    split = "unknown"
    image_id = Path(key).stem

    # Attempt to parse standard fMoW structure
    # Expected: ... / split / category / filename
    if len(parts) >= 3:
        category = parts[-2]
        possible_split = parts[-3]
        if possible_split in ['train', 'val', 'test', 'seq']:
            split = possible_split
            
    return {
        'image_id': image_id,
        'category': category,
        'split': split,
        'path': key,
        'timestamp': '', # Skipped in streaming mode to save API calls
        'gsd': 0
    }

import shutil
import gc
import sys

def check_disk_usage(path, min_gb=5):
    """Returns True if there is enough space, False otherwise."""
    total, used, free = shutil.disk_usage(path)
    free_gb = free // (2**30)
    if free_gb < min_gb:
        print(f"\n⚠️  LOW DISK SPACE: {free_gb}GB remaining. Stopping to prevent corruption.")
        return False
    return True

def process_stream(model, preprocess, all_keys, device, s3_client):
    ckpt_path = Path(CHECKPOINT_PATH)
    out_path = Path(OUTPUT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Recovery & Sync Logic
    start_index = 0
    if out_path.exists():
        with h5py.File(out_path, 'r') as f_check:
            # The HDF5 file is the "Source of Truth"
            start_index = f_check['embeddings'].shape[0]
            print(f"✅ Found existing data. Resuming from index: {start_index}")
    
    total_images = len(all_keys)
    pbar = tqdm(total=total_images, initial=start_index, desc="Streaming")
    
    current_idx = start_index

    while current_idx < total_images:
        # --- DISK QUOTA CHECK ---
        if not check_disk_usage(out_path.parent):
            torch.save({'next_index': current_idx}, ckpt_path)
            break 

        end_idx = min(current_idx + BATCH_SIZE, total_images)
        batch_keys = all_keys[current_idx:end_idx]
        
        # Parallel Fetch
        work_args = [(s3_client, S3_BUCKET, key, i) for i, key in enumerate(batch_keys)]
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            results = list(executor.map(fetch_image_bytes, work_args))

        batch_tensors, batch_meta = [], []
        for i, (rel_idx, img_bytes, key, error) in enumerate(results):
            if error or img_bytes is None: continue
            try:
                img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
                batch_tensors.append(preprocess(img))
                batch_meta.append(parse_metadata_from_key(key))
            except: continue

        if batch_tensors:
            with torch.no_grad():
                batch_stack = torch.stack(batch_tensors).to(device)
                features = model(batch_stack).squeeze().cpu().numpy()
                if len(batch_tensors) == 1: features = features.reshape(1, -1)

            # --- ATOMIC WRITE BLOCK ---
            try:
                with h5py.File(out_path, 'a') as f:
                    if 'embeddings' not in f:
                        f.create_dataset('embeddings', shape=(0, 2048), maxshape=(None, 2048), chunks=(BATCH_SIZE, 2048), compression='gzip')
                        # Use variable length strings for metadata
                        dt = h5py.special_dtype(vlen=str)
                        for name in ['image_ids', 'categories', 'splits', 'paths']:
                            f.create_dataset(name, shape=(0,), maxshape=(None,), chunks=(BATCH_SIZE,), dtype=dt)

                    curr_size = f['embeddings'].shape[0]
                    n_new = len(features)
                    
                    # Resize all datasets
                    f['embeddings'].resize((curr_size + n_new, 2048))
                    for name in ['image_ids', 'categories', 'splits', 'paths']:
                        f[name].resize((curr_size + n_new,))
                    
                    # Write batch
                    f['embeddings'][curr_size:] = features
                    f['image_ids'][curr_size:] = [m['image_id'] for m in batch_meta]
                    f['categories'][curr_size:] = [m['category'] for m in batch_meta]
                    f['splits'][curr_size:] = [m['split'] for m in batch_meta]
                    f['paths'][curr_size:] = [m['path'] for m in batch_meta]
                    
            except OSError as e:
                print(f"\n❌ HDF5 Write Failed (Likely Quota/Disk Full): {e}")
                torch.save({'next_index': current_idx}, ckpt_path)
                sys.exit(1)

        current_idx = end_idx
        pbar.update(len(batch_keys))
        
        # Memory Cleanup
        del batch_tensors
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()

        # Update lightweight checkpoint
        if (current_idx // BATCH_SIZE) % SAVE_FREQ == 0:
            torch.save({'next_index': current_idx}, ckpt_path)

    pbar.close()

def calculate_entropy_and_finalize():
    """Calculates entropy on the final HDF5 file and adds it as a dataset."""
    print("\n" + "="*70)
    print("FINALIZING: CALCULATING ENTROPY")
    print("="*70)
    
    with h5py.File(OUTPUT_PATH, 'a') as f:
        embeddings = f['embeddings'][:]
        
        # k-NN Entropy Logic
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings_norm = embeddings / (norms + 1e-8)
        
        nbrs = NearestNeighbors(n_neighbors=K_NEIGHBORS, algorithm='auto', n_jobs=-1)
        nbrs.fit(embeddings_norm)
        distances, _ = nbrs.kneighbors(embeddings_norm)
        
        mean_distances = np.mean(distances[:, 1:], axis=1)
        entropy = np.log(mean_distances + 1e-8)
        
        # Normalize
        e_min, e_max = np.percentile(entropy, 1), np.percentile(entropy, 99)
        entropy = (entropy - e_min) / (e_max - e_min) * 4.0
        entropy = np.clip(entropy, 0, 4.0)

        if 'entropy' in f: del f['entropy']
        f.create_dataset('entropy', data=entropy, compression='gzip')
        f.attrs['completed_at'] = datetime.now().isoformat()

def main():
    print("="*70)
    print("fMoW STREAMING PIPELINE")
    print("="*70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # 1. Setup S3
    s3_client = get_s3_client()

    # 2. Get Work List (Keys only)
    all_keys = get_all_s3_keys(s3_client)
    
    if MAX_IMAGES:
        print(f"⚠️  Limiting to {MAX_IMAGES} images")
        all_keys = all_keys[:MAX_IMAGES]

    if not all_keys:
        print("❌ No images found in S3 bucket.")
        exit(1)

    # 3. Model
    model, preprocess = setup_resnet50(device)

    # 4. Stream & Embed
    process_stream(model, preprocess, all_keys, device, s3_client)

    # 5. Calculate Entropy on the finished file
    calculate_entropy_and_finalize()

    print("\n" + "="*70)
    print("✅ COMPLETE")
    print("="*70)

if __name__ == "__main__":
    main()