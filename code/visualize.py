from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

IMAGES_DIR = Path(r"C:\Users\DELL\OneDrive\Desktop\visualize\images")
LABELS_DIR = Path(r"C:\Users\DELL\OneDrive\Desktop\visualize\labels")
OUTPUT_DIR = Path(r"C:\Users\DELL\OneDrive\Desktop\visualize\output")
ANNOTATED_DIR = OUTPUT_DIR / "annotated"

IMAGES_PER_GRID_PAGE = 20
GRID_COLS = 5

# tail light, all, watermark, side profile all excluded
CLASS_NAMES = {
    0: "engine", 1: "exhaust", 3: "handle",
    6: "seat", 7: "fuel tank", 9: "wheels",
}
CLASS_COLORS = {
    0: "#e6194B", 1: "#3cb44b", 3: "#4363d8",
    6: "#42d4f4", 7: "#f032e6", 9: "#fabed4",
}

def class_label(c): return CLASS_NAMES.get(c, f"class {c}")
def class_color(c): return CLASS_COLORS.get(c, "#000000")

def load_label(label_path, w, h):
    polys = []
    if not label_path.exists():
        return polys
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            cls_id = int(float(parts[0]))
            coords = [float(v) for v in parts[1:]]
            pts = [(coords[i]*w, coords[i+1]*h) for i in range(0, len(coords)-1, 2)]
            if len(pts) >= 3:
                polys.append((cls_id, pts))
    return polys

def draw(ax, image_path, label_path, title=None):
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    ax.imshow(img)
    polys = load_label(label_path, w, h)
    seen = set()
    for cls_id, pts in polys:
        color = class_color(cls_id)
        ax.add_patch(patches.Polygon(pts, closed=True, edgecolor=color, facecolor=color, linewidth=1.2, alpha=0.35))
        ax.add_patch(patches.Polygon(pts, closed=True, edgecolor=color, facecolor="none", linewidth=1.2))
        seen.add(cls_id)
    ax.set_title(title or image_path.name, fontsize=7)
    ax.axis("off")
    return seen

def get_images():
    exts = ("*.jpg","*.jpeg","*.png","*.bmp")
    imgs=[]
    for e in exts: imgs.extend(IMAGES_DIR.glob(e))
    return sorted(imgs)

def visualize_all_individual():
    images = get_images()
    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    ok, failed = 0, []
    for i, image_path in enumerate(images, 1):
        label_path = LABELS_DIR / f"{image_path.stem}.txt"
        try:
            fig, ax = plt.subplots(figsize=(7,7))
            seen = draw(ax, image_path, label_path)
            if seen:
                handles = [patches.Patch(color=class_color(c), label=class_label(c)) for c in sorted(seen)]
                ax.legend(handles=handles, loc="upper right", fontsize=6, framealpha=0.8)
            out = ANNOTATED_DIR / f"{image_path.stem}_annotated.png"
            fig.tight_layout()
            fig.savefig(out, dpi=130, bbox_inches="tight")
            plt.close(fig)
            ok += 1
        except Exception as e:
            plt.close("all")
            failed.append((image_path.name, str(e)))
            print(f"FAILED {image_path.name}: {e}")
    print(f"Individual done: {ok} ok, {len(failed)} failed")
    return ok, failed

def visualize_grid_pages(images_per_page=IMAGES_PER_GRID_PAGE, cols=GRID_COLS):
    images = get_images()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    num_pages = (len(images)+images_per_page-1)//images_per_page
    for page in range(num_pages):
        chunk = images[page*images_per_page:(page+1)*images_per_page]
        rows = (len(chunk)+cols-1)//cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols*3.5, rows*3.5))
        axes = axes.flatten() if hasattr(axes,"flatten") else [axes]
        all_seen=set()
        for ax, image_path in zip(axes, chunk):
            label_path = LABELS_DIR / f"{image_path.stem}.txt"
            try:
                seen = draw(ax, image_path, label_path)
                all_seen |= seen
            except Exception as e:
                ax.set_title(f"ERROR: {image_path.name}", fontsize=7, color="red")
                ax.axis("off")
        for ax in axes[len(chunk):]:
            ax.axis("off")
        if all_seen:
            handles=[patches.Patch(color=class_color(c), label=class_label(c)) for c in sorted(all_seen)]
            fig.legend(handles=handles, loc="lower center", ncol=min(len(handles),6), fontsize=8, bbox_to_anchor=(0.5,-0.01))
        out = OUTPUT_DIR / f"grid_page_{page+1:02d}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out}")

if __name__ == "__main__":
    ok, failed = visualize_all_individual()
    visualize_grid_pages()
    print("ALL DONE", ok, len(failed))
