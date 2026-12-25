#!/usr/bin/env python3
"""Audit image files and YOLO labels before training the smoke baseline."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    default_data = Path(__file__).resolve().parent.parent / "SmokeDataset" / "data.yaml"
    parser.add_argument("--data", type=Path, default=default_data)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "dataset_audit.json")
    return parser.parse_args()


def audit_split(images_dir: Path, labels_dir: Path) -> dict:
    images = sorted(
        path for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    all_labels = set(labels_dir.rglob("*.txt")) if labels_dir.is_dir() else set()
    referenced_labels: set[Path] = set()
    class_counts: Counter[int] = Counter()
    image_sizes: Counter[str] = Counter()
    issues: list[str] = []
    empty_labels = 0
    objects = 0

    for image in images:
        relative_path = image.relative_to(images_dir)
        with image.open("rb") as file:
            if file.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX:
                issues.append(f"LFS pointer: {relative_path}")
                continue
        try:
            with Image.open(image) as source:
                image_sizes[f"{source.width}x{source.height}"] += 1
                source.verify()
        except Exception as error:
            issues.append(f"Unreadable image {relative_path}: {error}")
            continue

        label = labels_dir / relative_path.with_suffix(".txt")
        referenced_labels.add(label)
        if not label.is_file():
            issues.append(f"Missing label: {relative_path.with_suffix('.txt')}")
            continue

        lines = [line.strip() for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            empty_labels += 1
        for line_number, line in enumerate(lines, start=1):
            parts = line.split()
            try:
                if len(parts) != 5:
                    raise ValueError("expected 5 values")
                class_id = int(parts[0])
                coordinates = [float(value) for value in parts[1:]]
                if not all(0.0 <= value <= 1.0 for value in coordinates):
                    raise ValueError("coordinates must be normalized to [0, 1]")
                if coordinates[2] <= 0.0 or coordinates[3] <= 0.0:
                    raise ValueError("box width and height must be positive")
                class_counts[class_id] += 1
                objects += 1
            except ValueError as error:
                issues.append(f"Invalid label {label.name}:{line_number}: {error}")

    orphan_labels = sorted(all_labels - referenced_labels)
    return {
        "images": len(images),
        "labels": len(all_labels),
        "empty_labels": empty_labels,
        "objects": objects,
        "class_counts": dict(sorted(class_counts.items())),
        "image_sizes": dict(image_sizes.most_common()),
        "orphan_labels": [path.name for path in orphan_labels],
        "issues": issues,
    }


def main() -> None:
    args = parse_args()
    data_path = args.data.expanduser().resolve()
    with data_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    dataset_root = Path(config.get("path", data_path.parent))
    if not dataset_root.is_absolute():
        dataset_root = (data_path.parent / dataset_root).resolve()

    report: dict[str, object] = {"data": str(data_path), "splits": {}}
    fatal_issue_count = 0
    for split in ("train", "val", "test"):
        relative_images = config.get(split)
        if not relative_images:
            continue
        images_dir = dataset_root / relative_images
        labels_dir = images_dir.parent / "labels"
        result = audit_split(images_dir, labels_dir)
        report["splits"][split] = result
        fatal_issue_count += len(result["issues"])

        print(
            f"{split}: images={result['images']}, labels={result['labels']}, "
            f"objects={result['objects']}, empty_labels={result['empty_labels']}, "
            f"orphan_labels={len(result['orphan_labels'])}, issues={len(result['issues'])}"
        )
        for issue in result["issues"][:5]:
            print(f"  - {issue}")

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Audit report: {output}")

    if fatal_issue_count:
        raise SystemExit(f"Dataset audit failed with {fatal_issue_count} issue(s).")


if __name__ == "__main__":
    main()
