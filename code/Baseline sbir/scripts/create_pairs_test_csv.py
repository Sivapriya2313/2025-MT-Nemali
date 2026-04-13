import os
import csv

# CHANGE THIS to ShoeV2 or ChairV2
#DATASET_NAME = "ChairV2"
DATASET_NAME = "ShoeV2"

DATA_ROOT = f"/data/42-julia-hpc-ai-patternrec/s445541/datasets/{DATASET_NAME}"

SKETCH_DIR = os.path.join(DATA_ROOT, "testA")   # sketches
PHOTO_DIR  = os.path.join(DATA_ROOT, "testB")   # photos
OUT_CSV    = os.path.join(DATA_ROOT, "pairs_test.csv")

assert os.path.isdir(SKETCH_DIR), f"Missing {SKETCH_DIR}"
assert os.path.isdir(PHOTO_DIR), f"Missing {PHOTO_DIR}"

photo_ids = {os.path.splitext(f)[0] for f in os.listdir(PHOTO_DIR)}

pairs = []

for f in os.listdir(SKETCH_DIR):
    sketch_id = os.path.splitext(f)[0]
    base_id = sketch_id.rsplit("_", 1)[0]   # ✅ FIXED

    if base_id in photo_ids:
        pairs.append((sketch_id, base_id))

print(f"Found {len(pairs)} matching test sketch-photo pairs")

with open(OUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["sketch_id", "image_id"])
    writer.writerows(pairs)

print(f"Saved pairs_test.csv to {OUT_CSV}")
