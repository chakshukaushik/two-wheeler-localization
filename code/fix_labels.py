"""
Fix YOLO-segmentation labels:
  1. Convert tilted/rotated polygons into axis-aligned (horizontal) rectangles.
  2. Remove unwanted classes.

Excluded classes (by id):
  2 -> side profile
  4 -> all
  8 -> watermark
  5 -> tail light   
"""
from pathlib import Path

SRC_LABELS = Path("/home/claude/work/visualize_extracted/visualize/labels")
DST_LABELS = Path("/home/claude/work/fixed_labels_no_taillight")
DST_LABELS.mkdir(parents=True, exist_ok=True)

EXCLUDE_CLASSES = {2, 4, 8, 5}  # side profile, all, watermark, tail light

total_in, total_out, files = 0, 0, 0
for label_path in sorted(SRC_LABELS.glob("*.txt")):
    out_lines = []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            cls_id = int(float(parts[0]))
            total_in += 1
            if cls_id in EXCLUDE_CLASSES:
                continue
            coords = [float(v) for v in parts[1:]]
            if len(coords) % 2 != 0:
                coords = coords[:-1]
            xs = coords[0::2]
            ys = coords[1::2]
            xmin, xmax = max(0.0, min(xs)), min(1.0, max(xs))
            ymin, ymax = max(0.0, min(ys)), min(1.0, max(ys))
            rect = [xmin, ymin, xmax, ymin, xmax, ymax, xmin, ymax]
            out_lines.append(" ".join([str(cls_id)] + [f"{v:.6f}" for v in rect]))
            total_out += 1
    dst = DST_LABELS / label_path.name
    with open(dst, "w") as f:
        f.write("\n".join(out_lines))
    files += 1

print(f"Processed {files} label files.")
print(f"Total polygons in: {total_in}, kept out: {total_out}, removed: {total_in - total_out}")
