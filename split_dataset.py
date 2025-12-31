import os
import shutil
import random

DATASET_DIR = r"d:\Mini Project\TerraScan\soil_images"
OUTPUT_DIR = r"d:\Mini Project\TerraScan\dataset_split"

TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.20
TEST_SPLIT = 0.10

train_dir = os.path.join(OUTPUT_DIR, "train")
val_dir = os.path.join(OUTPUT_DIR, "val")
test_dir = os.path.join(OUTPUT_DIR, "test")

# Clear old directories
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

for folder in [train_dir, val_dir, test_dir]:
    os.makedirs(folder, exist_ok=True)

classes = os.listdir(DATASET_DIR)

for cls in classes:
    class_path = os.path.join(DATASET_DIR, cls)
    
    if not os.path.isdir(class_path):
        continue

    images = os.listdir(class_path)
    random.shuffle(images)

    total = len(images)
    train_end = int(TRAIN_SPLIT * total)
    val_end = train_end + int(VAL_SPLIT * total)

    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]

    os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
    os.makedirs(os.path.join(val_dir, cls), exist_ok=True)
    os.makedirs(os.path.join(test_dir, cls), exist_ok=True)

    for img in train_images:
        shutil.copy(os.path.join(class_path, img), os.path.join(train_dir, cls, img))

    for img in val_images:
        shutil.copy(os.path.join(class_path, img), os.path.join(val_dir, cls, img))

    for img in test_images:
        shutil.copy(os.path.join(class_path, img), os.path.join(test_dir, cls, img))

    print(f"{cls}: {len(train_images)} train, {len(val_images)} val, {len(test_images)} test")

print("\nDataset split completed.")
