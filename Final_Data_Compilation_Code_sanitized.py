import os
import shutil
import random
from collections import defaultdict

random.seed(1337)

# ===============================
# SETTINGS
# ===============================
# Set this to the folder that contains your dataset folders, e.g.
# Datasets/
#   data_0/
#   data_1/
#   data_2/
#   ...
DATASETS_BASE_DIR = "./Datasets"

DATASET_NAMES = [
    "data_0",
    "data_1",
    "data_2",
    "data_4",
    "data_7",
    "data_1002",
    "data_1003",
    "data_1005",
    "data_1006",
]

DATASET_ROOTS = [os.path.join(DATASETS_BASE_DIR, name) for name in DATASET_NAMES]

OUTPUT_ROOT = "./data_balanced_output"

TRAIN_OUT = os.path.join(OUTPUT_ROOT, "train")
TEST_OUT = os.path.join(OUTPUT_ROOT, "test")

TARGET_PER_ANGLE = 250
TRAIN_RATIO = 0.625

VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".gif")

# ===============================
# HELPERS
# ===============================
def ensure_folder(path):
    os.makedirs(path, exist_ok=True)


def clear_folder(folder):
    ensure_folder(folder)
    for f in os.listdir(folder):
        path = os.path.join(folder, f)
        if os.path.isfile(path):
            os.remove(path)


def extract_angle(filename):
    stem, _ = os.path.splitext(filename)

    if "_" not in stem:
        return None

    parts = stem.split("_")
    if len(parts) < 2:
        return None

    angle_part = parts[1]
    angle_str = angle_part.split("-")[0]

    try:
        angle = int(angle_str)
    except ValueError:
        return None

    if 0 <= angle <= 180:
        return angle

    return None


def collect_files_by_angle(dataset_roots):
    grouped = defaultdict(list)

    for dataset_root in dataset_roots:
        dataset_name = os.path.basename(dataset_root)

        for split in ["train", "test"]:
            split_folder = os.path.join(dataset_root, split)

            if not os.path.isdir(split_folder):
                print(f"Warning: missing folder {split_folder}")
                continue

            for fname in os.listdir(split_folder):
                if not fname.lower().endswith(VALID_EXTENSIONS):
                    continue

                full_path = os.path.join(split_folder, fname)
                if not os.path.isfile(full_path):
                    continue

                angle = extract_angle(fname)
                if angle is None:
                    continue

                grouped[angle].append((dataset_name, full_path, fname))

    return grouped


def select_up_to_target(files, target_count):
    if len(files) == 0:
        return []

    files = list(files)
    random.shuffle(files)

    if len(files) <= target_count:
        return files

    return files[:target_count]


def copy_files(file_list, out_folder, angle, split_tag):
    for i, (dataset_name, src, original_name) in enumerate(file_list):
        new_name = f"{split_tag}_angle{angle:03d}_{i:03d}_{dataset_name}_{original_name}"
        dst = os.path.join(out_folder, new_name)
        shutil.copy2(src, dst)


# ===============================
# MAIN
# ===============================
ensure_folder(OUTPUT_ROOT)
clear_folder(TRAIN_OUT)
clear_folder(TEST_OUT)

grouped = collect_files_by_angle(DATASET_ROOTS)

total_train = 0
total_test = 0

for angle in range(181):
    files = grouped.get(angle, [])

    if len(files) == 0:
        continue

    selected = select_up_to_target(files, TARGET_PER_ANGLE)

    split_idx = int(len(selected) * TRAIN_RATIO)

    train_files = selected[:split_idx]
    test_files = selected[split_idx:]

    copy_files(train_files, TRAIN_OUT, angle, "train")
    copy_files(test_files, TEST_OUT, angle, "test")

    total_train += len(train_files)
    total_test += len(test_files)

    print(f"Angle {angle:3d}: original {len(files):3d}, final {len(selected):3d}")

print("\nDone.")
print("Train:", total_train)
print("Test:", total_test)
