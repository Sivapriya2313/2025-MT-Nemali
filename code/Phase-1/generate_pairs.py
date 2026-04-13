import os
import csv

DATASET_NAME = "ChairV2"  # change if needed

DATA_ROOT = f"/data/42-julia-hpc-ai-patternrec/s445541/datasets/{DATASET_NAME}"

SKETCH_DIR = os.path.join(DATA_ROOT, "testA")
PHOTO_DIR  = os.path.join(DATA_ROOT, "testB")
OUT_CSV    = os.path.join(DATA_ROOT, "pairs_test.csv")

assert os.path.isdir(SKETCH_DIR), f"Missing {SKETCH_DIR}"
assert os.path.isdir(PHOTO_DIR), f"Missing {PHOTO_DIR}"

photo_ids = {os.path.splitext(f)[0] for f in os.listdir(PHOTO_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))}

pairs = []
for f in os.listdir(SKETCH_DIR):
    if not f.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue
    sketch_id = os.path.splitext(f)[0]
    base_id = sketch_id.split("_")[0]
    if base_id in photo_ids:
        pairs.append((sketch_id, base_id))

pairs.sort()

print(f"Found {len(pairs)} matching sketch-photo pairs")

with open(OUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["sketch_id", "image_id"])
    for sk, im in pairs:
        writer.writerow([sk, im])

print(f"Saved pairs_test.csv to {OUT_CSV}")
