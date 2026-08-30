from pathlib import Path
import random
import shutil

# ============================================================
# CONFIG
# ============================================================

IMAGE_DIR = Path("images")
LABEL_DIR = Path("labels_no_taillight")

OUTPUT_DIR = Path("yolov5_dataset")

VAL_RATIO = 0.2
RANDOM_SEED = 42

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

# Original class -> new YOLO class
CLASS_MAPPING = {
    0: 0,  # engine
    1: 1,  # exhaust
    3: 2,  # handle
    6: 3,  # seat
    7: 4,  # fuel tank
    9: 5,  # wheels
}

CLASS_NAMES = [
    "engine",
    "exhaust",
    "handle",
    "seat",
    "fuel tank",
    "wheels",
]


# ============================================================
# CREATE DIRECTORIES
# ============================================================

for split in ["train", "val"]:
    (OUTPUT_DIR / "images" / split).mkdir(
        parents=True,
        exist_ok=True
    )

    (OUTPUT_DIR / "labels" / split).mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# FIND IMAGES
# ============================================================

image_files = [
    p for p in IMAGE_DIR.rglob("*")
    if p.is_file()
    and p.suffix.lower() in IMAGE_EXTENSIONS
]

print(f"Images found: {len(image_files)}")


# ============================================================
# MATCH IMAGE WITH LABEL
# ============================================================

pairs = []

for image_path in image_files:

    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    if not label_path.exists():
        print(f"WARNING: Label missing: {image_path.name}")
        continue

    pairs.append((image_path, label_path))


print(f"Valid image-label pairs: {len(pairs)}")


# ============================================================
# TRAIN / VAL SPLIT
# ============================================================

random.seed(RANDOM_SEED)
random.shuffle(pairs)

val_count = int(len(pairs) * VAL_RATIO)

val_pairs = pairs[:val_count]
train_pairs = pairs[val_count:]

print(f"Train: {len(train_pairs)}")
print(f"Val:   {len(val_pairs)}")


# ============================================================
# POLYGON -> BOUNDING BOX
# ============================================================

def polygon_to_bbox(points):
    """
    points:
        [(x1,y1), (x2,y2), ...]

    Returns:
        x_center, y_center, width, height
    """

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]

    xmin = min(xs)
    xmax = max(xs)

    ymin = min(ys)
    ymax = max(ys)

    x_center = (xmin + xmax) / 2
    y_center = (ymin + ymax) / 2

    width = xmax - xmin
    height = ymax - ymin

    return (
        x_center,
        y_center,
        width,
        height
    )


# ============================================================
# PROCESS LABEL
# ============================================================

def process_label(src_label, dst_label):

    output_lines = []

    with open(src_label, "r") as f:
        lines = f.readlines()

    for line_num, line in enumerate(lines, start=1):

        line = line.strip()

        if not line:
            continue

        parts = line.split()

        # At minimum:
        # class + 3 points = 7 values
        if len(parts) < 7:
            print(
                f"WARNING: Invalid polygon format "
                f"{src_label}:{line_num}"
            )
            continue

        try:
            old_class = int(parts[0])
        except ValueError:

            print(
                f"WARNING: Invalid class ID "
                f"{src_label}:{line_num}"
            )
            continue

        # Ignore classes not in our mapping
        if old_class not in CLASS_MAPPING:

            print(
                f"WARNING: Ignoring class {old_class} "
                f"in {src_label}:{line_num}"
            )

            continue

        # Remaining values are:
        #
        # x1 y1 x2 y2 x3 y3 ...
        coordinates = parts[1:]

        # Must have x,y pairs
        if len(coordinates) % 2 != 0:

            print(
                f"WARNING: Odd number of coordinates "
                f"{src_label}:{line_num}"
            )

            continue

        try:
            coordinates = [
                float(x)
                for x in coordinates
            ]

        except ValueError:

            print(
                f"WARNING: Non-numeric coordinates "
                f"{src_label}:{line_num}"
            )

            continue

        # Create point pairs
        points = []

        for i in range(0, len(coordinates), 2):

            x = coordinates[i]
            y = coordinates[i + 1]

            points.append((x, y))

        # Need at least 3 polygon points
        if len(points) < 3:

            print(
                f"WARNING: Polygon has fewer than 3 points "
                f"{src_label}:{line_num}"
            )

            continue

        # Convert polygon -> bounding box
        (
            x_center,
            y_center,
            width,
            height
        ) = polygon_to_bbox(points)

        # Remap class
        new_class = CLASS_MAPPING[old_class]

        # Clamp values to [0,1]
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        width = max(0.0, min(1.0, width))
        height = max(0.0, min(1.0, height))

        output_lines.append(
            f"{new_class} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{width:.6f} "
            f"{height:.6f}\n"
        )

    # Write converted label
    with open(dst_label, "w") as f:
        f.writelines(output_lines)


# ============================================================
# COPY DATA
# ============================================================

def copy_split(split_pairs, split_name):

    for image_path, label_path in split_pairs:

        destination_image = (
            OUTPUT_DIR
            / "images"
            / split_name
            / image_path.name
        )

        destination_label = (
            OUTPUT_DIR
            / "labels"
            / split_name
            / label_path.name
        )

        # Copy image
        shutil.copy2(
            image_path,
            destination_image
        )

        # Convert polygon -> bbox
        process_label(
            label_path,
            destination_label
        )


copy_split(train_pairs, "train")
copy_split(val_pairs, "val")


# ============================================================
# CREATE data.yaml
# ============================================================

yaml_path = OUTPUT_DIR / "data.yaml"

yaml_content = f"""path: {OUTPUT_DIR.resolve()}
train: images/train
val: images/val

nc: {len(CLASS_NAMES)}

names:
"""

for i, name in enumerate(CLASS_NAMES):

    yaml_content += f"  {i}: {name}\n"


with open(yaml_path, "w") as f:
    f.write(yaml_content)


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 60)
print("DATASET PREPARATION COMPLETE")
print("=" * 60)

print(f"Output: {OUTPUT_DIR.resolve()}")
print(f"YAML:   {yaml_path.resolve()}")

print()
print("Class mapping:")

for old_id, new_id in CLASS_MAPPING.items():

    print(
        f"{old_id} -> {new_id} "
        f"({CLASS_NAMES[new_id]})"
    )

print()
print(f"Train images: {len(train_pairs)}")
print(f"Val images:   {len(val_pairs)}")
