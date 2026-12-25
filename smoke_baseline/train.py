#!/usr/bin/env python3
"""Train and evaluate a YOLO smoking-detection baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


BASELINE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASELINE_DIR.parent
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_DIR / "SmokeDataset" / "data.yaml",
        help="Ultralytics dataset YAML path.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=BASELINE_DIR / "weights" / "yolo11s.pt",
        help="Pretrained weights, or last.pt when resuming.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="Fraction of the training set to use; useful for pipeline tests.",
    )
    parser.add_argument("--name", default="yolo11s_baseline")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Do not evaluate best.pt on the test split after training.",
    )
    return parser.parse_args()


def check_downloaded_images(data_path: Path) -> None:
    """Fail early if the repository contains Git LFS pointer files."""
    with data_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    dataset_root = Path(config.get("path", data_path.parent))
    if not dataset_root.is_absolute():
        dataset_root = (data_path.parent / dataset_root).resolve()

    pointers: list[Path] = []
    for split in ("train", "val", "test"):
        relative_images = config.get(split)
        if not relative_images:
            continue
        images_dir = dataset_root / relative_images
        if not images_dir.is_dir():
            continue
        for image in images_dir.rglob("*"):
            if image.suffix.lower() not in IMAGE_SUFFIXES or not image.is_file():
                continue
            with image.open("rb") as file:
                if file.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX:
                    pointers.append(image)

    if pointers:
        example = pointers[0].relative_to(PROJECT_DIR)
        raise RuntimeError(
            f"Found {len(pointers)} Git LFS pointer images, for example: {example}\n"
            "Download the real images first: .venv/bin/python smoke_baseline/download_images.py"
        )


def main() -> None:
    args = parse_args()
    data_path = args.data.expanduser().resolve()
    model_path = args.model.expanduser()
    if not model_path.is_absolute():
        model_path = (PROJECT_DIR / model_path).resolve()
    output_project = BASELINE_DIR / "runs"

    check_downloaded_images(data_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    output_project.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path))
    if args.resume:
        model.train(resume=True)
    else:
        model.train(
            data=str(data_path),
            epochs=args.epochs,
            patience=args.patience,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=args.device,
            fraction=args.fraction,
            pretrained=True,
            cache=False,
            amp=False,
            seed=42,
            deterministic=True,
            plots=True,
            project=str(output_project),
            name=args.name,
        )

    if args.skip_test:
        return

    best_weights = output_project / args.name / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Best weights were not created: {best_weights}")

    evaluation_model = YOLO(str(best_weights))
    metrics = evaluation_model.val(
        data=str(data_path),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        plots=True,
        project=str(output_project),
        name=f"{args.name}_test",
    )
    print(f"Best weights: {best_weights}")
    print(f"Test mAP50-95: {metrics.box.map:.4f}")
    print(f"Test mAP50: {metrics.box.map50:.4f}")
    print(f"Test mean precision: {metrics.box.mp:.4f}")
    print(f"Test mean recall: {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
