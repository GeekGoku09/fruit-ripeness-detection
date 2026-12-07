"""Resize and split a labeled image folder into train/validation/test sets.

Accepted source examples:
  source/apple/unripe/image.jpg
  source/train/ripe banana/image.jpg
  source/rottenapples/image.jpg

Folder names should identify both fruit and stage. Fresh maps to ripe and
rotten/spoiled maps to overripe. MobileNetV2 input normalization is applied
inside the exported model at training/inference time.
"""

import argparse
import hashlib
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FRUITS = ("apple", "banana", "tomato", "orange", "grape", "guava", "mango", "strawberry", "pomegranate")
STAGES = {
    "overripe": ("overripe", "rotten", "spoiled", "rot", "decayed"),
    "unripe": ("unripe", "underripe", "immature", "green", "raw"),
    "ripe": ("ripe", "fresh", "mature"),
}


def _clean(value):
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def infer_class(relative_path):
    """Infer a canonical fruit_stage label from directory names."""
    parts = [_clean(part) for part in relative_path.parts[:-1]]
    if any(part in {"nonfruit", "notfruit", "background", "other"} for part in parts):
        return "non_fruit"
    joined = " ".join(parts)
    fruit = next((name for name in FRUITS if name in joined), None)
    if fruit is None:
        return None
    stage = next(
        (
            canonical
            for canonical, aliases in STAGES.items()
            if any(_clean(alias) in joined for alias in aliases)
        ),
        None,
    )
    return f"{fruit}_{stage}" if stage else None


def _digest(path):
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_images(source_dir):
    source_dir = Path(source_dir).resolve()
    records, seen = [], set()
    skipped = Counter()
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = infer_class(path.relative_to(source_dir))
        if not label:
            skipped["unrecognized_folder_labels"] += 1
            continue
        try:
            fingerprint = _digest(path)
            if fingerprint in seen:
                skipped["duplicate_images"] += 1
                continue
            with Image.open(path) as image:
                image.verify()
            seen.add(fingerprint)
            records.append((path, label))
        except (OSError, UnidentifiedImageError):
            skipped["unreadable_images"] += 1
    return records, skipped


def split_records(records, seed=42):
    by_class = defaultdict(list)
    for record in records:
        by_class[record[1]].append(record)
    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for label, items in sorted(by_class.items()):
        if len(items) < 3:
            raise ValueError(
                f"Class '{label}' has {len(items)} usable image(s); at least 3 are needed "
                "to put examples in train, validation, and test."
            )
        rng.shuffle(items)
        test_count = max(1, round(len(items) * 0.10))
        val_count = max(1, round(len(items) * 0.10))
        if test_count + val_count >= len(items):
            test_count, val_count = 1, 1
        splits["test"].extend(items[:test_count])
        splits["val"].extend(items[test_count : test_count + val_count])
        splits["train"].extend(items[test_count + val_count :])
    return splits


def prepare(source_dir, output_dir, seed=42, overwrite=False):
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source dataset folder not found: {source_dir}")
    records, skipped = collect_images(source_dir)
    if not records:
        raise ValueError(
            "No labeled images were found. Folder names must contain a supported fruit "
            "and stage, e.g. apple/unripe, banana/ripe, or tomato/overripe."
        )
    splits = split_records(records, seed=seed)
    has_existing_data = output_dir.is_dir() and any(
        child.name != ".gitkeep" for child in output_dir.iterdir()
    )
    if has_existing_data:
        if not overwrite:
            raise FileExistsError(
                f"{output_dir} already exists. Choose another output folder or pass --overwrite."
            )
        shutil.rmtree(output_dir)
    for split_name, items in splits.items():
        for index, (source, label) in enumerate(items):
            destination = output_dir / split_name / label / f"{index:06d}.jpg"
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                with Image.open(source) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    image.thumbnail((224, 224), Image.Resampling.LANCZOS)
                    canvas = Image.new("RGB", (224, 224), "white")
                    canvas.paste(image, ((224 - image.width) // 2, (224 - image.height) // 2))
                    canvas.save(destination, format="JPEG", quality=92, optimize=True)
            except (OSError, UnidentifiedImageError) as exc:
                raise ValueError(f"Could not process {source}: {exc}") from exc
    print(f"Prepared {len(records)} unique images in {output_dir}")
    for split_name, items in splits.items():
        counts = Counter(label for _, label in items)
        print(f"{split_name:>5}: {len(items):>6} images | {dict(sorted(counts.items()))}")
    if skipped:
        print(f"Skipped: {dict(skipped)}")
    present = sorted({label for _, label in records})
    missing = sorted(
        f"{fruit}_{stage}"
        for fruit in ("apple", "banana", "tomato")
        for stage in ("unripe", "ripe", "overripe")
        if f"{fruit}_{stage}" not in present
    )
    if missing:
        print("Dataset does not yet cover all requested classes:")
        print("  " + ", ".join(missing))
        print("Add labeled images for these folders before calling the model complete.")
    return present


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/raw", help="Folder containing source images")
    parser.add_argument("--output", default="data/processed", help="Destination for split images")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output folder")
    args = parser.parse_args()
    prepare(args.source, args.output, seed=args.seed, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
