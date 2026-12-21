from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
import json
import hashlib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "dataset"
OUTPUT_ROOT = Path(__file__).resolve().parent
GRAPHS_DIR = OUTPUT_ROOT / "graphs"

SPLITS = ["train", "test"]
CLASSES = ["African", "Asian"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

records = []
invalid_images = []
duplicate_hashes = defaultdict(list)
class_counts = Counter()
dimensions = Counter()
extensions = Counter()
rgb_values = []
samples = []

print("=" * 60)
print("ELEPHANT TYPE IDENTIFICATION - DATASET EDA")
print("=" * 60)
print("Dataset:", DATASET_ROOT)

if not DATASET_ROOT.is_dir():
    raise FileNotFoundError(f"Dataset not found: {DATASET_ROOT}")

# 1. Scan and analyze the dataset
for split in SPLITS:
    for class_name in CLASSES:
        folder = DATASET_ROOT / split / class_name

        if not folder.is_dir():
            raise FileNotFoundError(f"Required folder missing: {folder}")

        files = sorted(
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )

        class_counts[(split, class_name)] = len(files)
        print(f"\nScanning {split}/{class_name}: {len(files)} images")

        for image_path in files:
            try:
                with Image.open(image_path) as image:
                    image = image.convert("RGB")
                    image.load()
                    width, height = image.size
                    pixels = np.asarray(image, dtype=np.float32)

                digest = hashlib.md5(image_path.read_bytes()).hexdigest()
                mean = pixels.mean(axis=(0, 1))
                std = pixels.std(axis=(0, 1))

                records.append({
                    "split": split,
                    "class": class_name,
                    "filename": image_path.name,
                    "width": width,
                    "height": height,
                    "format": image_path.suffix.lower(),
                    "file_size_kb": round(image_path.stat().st_size / 1024, 2),
                    "md5": digest,
                    "red_mean": round(float(mean[0]), 2),
                    "green_mean": round(float(mean[1]), 2),
                    "blue_mean": round(float(mean[2]), 2),
                    "red_std": round(float(std[0]), 2),
                    "green_std": round(float(std[1]), 2),
                    "blue_std": round(float(std[2]), 2)
                })

                dimensions[(width, height)] += 1
                extensions[image_path.suffix.lower()] += 1
                duplicate_hashes[digest].append(
                    str(image_path.relative_to(PROJECT_ROOT))
                )
                rgb_values.append([*mean, *std])

                if len(samples) < 4:
                    samples.append((image_path, split, class_name))

            except Exception as error:
                invalid_images.append({
                    "file": str(image_path.relative_to(PROJECT_ROOT)),
                    "error": str(error)
                })

# 2. Calculate totals
total_found = sum(class_counts.values())
valid_total = len(records)
train_total = sum(class_counts[("train", c)] for c in CLASSES)
test_total = sum(class_counts[("test", c)] for c in CLASSES)

duplicate_groups = [
    paths for paths in duplicate_hashes.values() if len(paths) > 1
]

summary = {
    "project": "Elephant Type Identification",
    "total_images_found": total_found,
    "valid_images_analyzed": valid_total,
    "invalid_images": len(invalid_images),
    "training_images": train_total,
    "testing_images": test_total,
    "class_counts": {
        split: {
            name: class_counts[(split, name)]
            for name in CLASSES
        }
        for split in SPLITS
    },
    "duplicate_groups": len(duplicate_groups),
    "unique_image_dimensions": len(dimensions),
    "file_extensions": dict(extensions)
}

# 3. Save CSV
csv_path = OUTPUT_ROOT / "image_analysis.csv"

if records:
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

# 4. Save JSON report
report = {
    "summary": summary,
    "duplicate_files": duplicate_groups,
    "invalid_files": invalid_images
}

(OUTPUT_ROOT / "dataset_report.json").write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

# 5. Save readable text summary
lines = [
    "ELEPHANT TYPE IDENTIFICATION - DATASET OVERVIEW",
    "=" * 55,
    f"Total images found: {total_found}",
    f"Valid images analyzed: {valid_total}",
    f"Invalid images: {len(invalid_images)}",
    f"Training images: {train_total}",
    f"Testing images: {test_total}",
    "",
    "CLASS DISTRIBUTION"
]

for split in SPLITS:
    lines.append(f"\n{split.upper()}")
    for name in CLASSES:
        lines.append(f"{name}: {class_counts[(split, name)]}")

lines.extend([
    "",
    f"Duplicate groups: {len(duplicate_groups)}",
    f"Unique image dimensions: {len(dimensions)}",
    f"File extensions: {dict(extensions)}"
])

(OUTPUT_ROOT / "dataset_summary.txt").write_text(
    "\n".join(lines),
    encoding="utf-8"
)

# 6. Graph: class distribution
labels = [f"{s}\n{c}" for s in SPLITS for c in CLASSES]
values = [class_counts[(s, c)] for s in SPLITS for c in CLASSES]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(labels, values)
ax.bar_label(bars, padding=3)
ax.set_title("Elephant Dataset - Class Distribution")
ax.set_ylabel("Number of Images")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(GRAPHS_DIR / "class_distribution.png", dpi=200)
plt.close(fig)

# 7. Graph: train and test distribution
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(["Training", "Testing"], [train_total, test_total])
ax.bar_label(bars, padding=3)
ax.set_title("Training and Testing Dataset Distribution")
ax.set_ylabel("Number of Images")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(GRAPHS_DIR / "train_test_distribution.png", dpi=200)
plt.close(fig)

# 8. Graph: sample images
if samples:
    fig, axes = plt.subplots(
        1, len(samples), figsize=(4 * len(samples), 4)
    )
    axes = np.atleast_1d(axes)

    for ax, (path, split, name) in zip(axes, samples):
        with Image.open(path) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(f"{split} - {name}")
        ax.axis("off")

    fig.suptitle("Sample Elephant Dataset Images")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "sample_images.png", dpi=200)
    plt.close(fig)

# 9. Graph: image dimensions
if dimensions:
    common = dimensions.most_common(10)
    dim_labels = [f"{w}x{h}" for (w, h), _ in common]
    dim_values = [count for _, count in common]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(dim_labels, dim_values)
    ax.bar_label(bars, padding=3)
    ax.set_title("Most Common Image Dimensions")
    ax.set_xlabel("Width x Height")
    ax.set_ylabel("Number of Images")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "image_dimensions.png", dpi=200)
    plt.close(fig)

# 10. Graph: RGB analysis
if rgb_values:
    rgb = np.asarray(rgb_values)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    for i, name in enumerate(["Red", "Green", "Blue"]):
        axes[0].hist(rgb[:, i], bins=20, alpha=0.5, label=name)
        axes[1].hist(rgb[:, i + 3], bins=20, alpha=0.5, label=name)

    axes[0].set_title("RGB Mean Distribution")
    axes[0].set_xlabel("Mean Pixel Intensity")
    axes[0].set_ylabel("Number of Images")
    axes[0].legend()

    axes[1].set_title("RGB Standard Deviation")
    axes[1].set_xlabel("Pixel Intensity Standard Deviation")
    axes[1].set_ylabel("Number of Images")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "rgb_analysis.png", dpi=200)
    plt.close(fig)

# 11. Print final results
print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 60)
print("Total images found:", total_found)
print("Valid images analyzed:", valid_total)
print("Invalid images:", len(invalid_images))
print("Training images:", train_total)
print("Testing images:", test_total)

for split in SPLITS:
    for name in CLASSES:
        print(f"{split}/{name}: {class_counts[(split, name)]}")

print("\nDuplicate groups:", len(duplicate_groups))
print("\nGenerated files:")
for path in [
    OUTPUT_ROOT / "image_analysis.csv",
    OUTPUT_ROOT / "dataset_report.json",
    OUTPUT_ROOT / "dataset_summary.txt"
]:
    print(path)

for path in sorted(GRAPHS_DIR.glob("*.png")):
    print(path)

print("\nDataset analysis finished.")
