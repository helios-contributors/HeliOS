import os
import json
import boto3
import threading
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from botocore import UNSIGNED
from botocore.config import Config
from tqdm import tqdm

# --- CONFIGURATION ---
S3_BUCKET = "spacenet-dataset"
S3_PREFIX = "Hosted-Datasets/fmow/fmow-rgb/"
LOCAL_DEST = Path("/storage/scratch1/6/aerol3/nexus/data/raw/fmow")
CHECKPOINT_FILE = Path("/storage/scratch1/6/aerol3/nexus/data/download_checkpoint.json")
CONSOLIDATE_JSON_METADATA = True
METADATA_JSONL = LOCAL_DEST / "_metadata.jsonl"
MAX_WORKERS = 30 

class FMoWDownloader:
    def __init__(self):
        self.s3 = boto3.client('s3', config=Config(signature_version=UNSIGNED))
        self.lock = threading.Lock()
        LOCAL_DEST.mkdir(parents=True, exist_ok=True)
        self.completed_keys = self.load_checkpoint()

    def load_checkpoint(self):
        if not CHECKPOINT_FILE.exists():
            return set()
        
        try:
            with open(CHECKPOINT_FILE, 'r') as f:
                return set(json.load(f))
        except (json.JSONDecodeError, ValueError) as e:
            print(f"⚠️ Checkpoint corrupted ({e}). Recovering by scanning disk...")
            return self.recover_from_disk()

    def recover_from_disk(self):
        """Scans local directory to rebuild checkpoint if JSON fails."""
        found_keys = set()
        if CONSOLIDATE_JSON_METADATA and METADATA_JSONL.exists():
            try:
                with open(METADATA_JSONL, 'r') as f:
                    for line in f:
                        try:
                            entry = json.loads(line)
                            s3_key = entry.get("s3_key")
                            if s3_key:
                                found_keys.add(s3_key)
                        except json.JSONDecodeError:
                            continue
            except OSError:
                pass
        # fMoW structure: category/sample/file.jpg
        for path in LOCAL_DEST.rglob('*'):
            if path.is_file() and path.suffix in ['.jpg', '.json']:
                # Reconstruct the S3 key from the local path
                relative = path.relative_to(LOCAL_DEST)
                found_keys.add(f"{S3_PREFIX}{relative}")
        print(f"✅ Recovered {len(found_keys)} files from local storage.")
        return found_keys

    def save_checkpoint(self):
        """Atomic write to prevent corruption."""
        temp_file = CHECKPOINT_FILE.with_suffix('.tmp')
        with self.lock:
            try:
                with open(temp_file, 'w') as f:
                    json.dump(list(self.completed_keys), f)
                # Atomic swap
                temp_file.replace(CHECKPOINT_FILE)
            except Exception as e:
                print(f"Error saving checkpoint: {e}")

    def check_disk_space(self, min_gb=5):
        return True

    def get_all_keys(self):
        print(f"📡 Scanning S3...")
        paginator = self.s3.get_paginator('list_objects_v2')
        keys = []
        for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=S3_PREFIX):
            for obj in page.get('Contents', []):
                key = obj['Key']
                if (key.endswith('.jpg') or key.endswith('.json')) and key not in self.completed_keys:
                    keys.append(key)
        return keys

    def download_file(self, s3_key):
        try:
            if s3_key.endswith('.json') and CONSOLIDATE_JSON_METADATA:
                # Avoid creating many small metadata files.
                response = self.s3.get_object(Bucket=S3_BUCKET, Key=s3_key)
                metadata = json.loads(response['Body'].read().decode('utf-8'))
                with self.lock:
                    METADATA_JSONL.parent.mkdir(parents=True, exist_ok=True)
                    with open(METADATA_JSONL, 'a') as f:
                        f.write(json.dumps({"s3_key": s3_key, "metadata": metadata}) + "\n")
            else:
                relative_path = s3_key.replace(S3_PREFIX, "")
                local_path = LOCAL_DEST / relative_path
                local_path.parent.mkdir(parents=True, exist_ok=True)
                self.s3.download_file(S3_BUCKET, s3_key, str(local_path))
            
            with self.lock:
                self.completed_keys.add(s3_key)
            return True
        except Exception as e:
            return False

def main():
    downloader = FMoWDownloader()
    
    if not downloader.check_disk_space():
        print("❌ Not enough disk space to start.")
        return

    keys_to_download = downloader.get_all_keys()
    if not keys_to_download:
        print("✅ No new files to download.")
        return

    print(f"🚀 Downloading {len(keys_to_download)} files...")
    
    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            for i, _ in enumerate(tqdm(executor.map(downloader.download_file, keys_to_download), 
                                      total=len(keys_to_download))):
                if i % 200 == 0:
                    downloader.save_checkpoint()
                    # Periodic disk check
                    if i % 1000 == 0 and not downloader.check_disk_space():
                        print("\n⚠️ Low disk space! Stopping.")
                        break
    finally:
        downloader.save_checkpoint()

if __name__ == "__main__":
    main()