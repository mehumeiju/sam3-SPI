#!/usr/bin/env python3
"""Convert both official RIM-ONE DL partitions to clean REFUGE v3 JSON."""

from __future__ import annotations

from datasets.paths import PROJECT_ROOT, data_path, annotation_path

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image

from datasets.common import (
    append_category_record,
    load_reference_templates,
    make_nobox_document,
    new_document,
    validate_document,
    write_json_exclusive,
)


DEFAULT_SOURCE = Path(data_path('RIM_ONE_DL'))
DEFAULT_OUTPUT = Path(
    annotation_path('RIM_ONE_DL')
)
DEFAULT_REFERENCE = Path(
    annotation_path('REFUGE/prompt_ablation/sam3i_train_v3_bbox.json')
)
VARIANTS = ("partitioned_randomly", "partitioned_by_hospital")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reference-json", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=None,
        help="Convert only the first N physical images of each split for validation.",
    )
    return parser.parse_args()


def load_binary_mask(path: Path, expected_shape: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        values = np.asarray(image.convert("L"))
    unexpected = set(np.unique(values).tolist()) - {0, 255}
    if unexpected:
        raise ValueError(f"RIM-ONE DL mask is not binary: {path}: {unexpected}")
    if values.shape != expected_shape:
        raise ValueError(f"mask/image shape mismatch: {path}: {values.shape}")
    mask = values > 0
    if not mask.any():
        raise ValueError(f"empty mask: {path}")
    return mask


def build_split(
    *,
    source_root: Path,
    variant: str,
    split: str,
    templates: Dict[int, Dict[str, Any]],
    sample_limit: int | None,
) -> tuple[Dict[str, Any], Counter[str], Dict[str, Any]]:
    source_split = "training_set" if split == "train" else "test_set"
    image_dir = source_root / "RIM-ONE_DL_images" / variant / source_split
    mask_root = source_root / "RIM-ONE_DL_reference_segmentations"
    image_paths = sorted(image_dir.glob("*/*.png"))
    if sample_limit is not None:
        if sample_limit <= 0:
            raise ValueError("--sample-limit must be positive")
        image_paths = image_paths[:sample_limit]
    if not image_paths:
        raise RuntimeError(f"no RIM-ONE DL images found in {image_dir}")

    document = new_document(
        f"RIM-ONE DL {variant} {split}, category-specific clean REFUGE v3 bbox"
    )
    class_counts: Counter[str] = Counter()
    cup_outside_disc_images = 0
    cup_outside_disc_pixels = 0
    logical_id = 1
    for image_path in image_paths:
        diagnosis = image_path.parent.name
        if diagnosis not in {"normal", "glaucoma"}:
            raise ValueError(f"unexpected diagnosis directory: {image_path}")
        class_counts[diagnosis] += 1
        with Image.open(image_path) as image:
            image.load()
            width, height = image.size
        disc_path = mask_root / diagnosis / f"{image_path.stem}-1-Disc-T.png"
        cup_path = mask_root / diagnosis / f"{image_path.stem}-1-Cup-T.png"
        disc_mask = load_binary_mask(disc_path, (height, width))
        cup_mask = load_binary_mask(cup_path, (height, width))
        if int(cup_mask.sum()) >= int(disc_mask.sum()):
            raise ValueError(
                f"mask polarity/labels are implausible (Cup >= Disc): {image_path.name}"
            )
        outside = int(np.logical_and(cup_mask, ~disc_mask).sum())
        if outside:
            # Preserve official masks exactly. Some expert Cup contours cross the
            # corresponding Disc contour by a small number of pixels; clipping
            # would silently alter the ground truth.
            cup_outside_disc_images += 1
            cup_outside_disc_pixels += outside
        file_name = image_path.relative_to(source_root).as_posix()
        for category_id, mask in ((1, disc_mask), (2, cup_mask)):
            append_category_record(
                document,
                logical_id=logical_id,
                file_name=file_name,
                width=width,
                height=height,
                category_id=category_id,
                mask=mask,
                templates=templates,
            )
            logical_id += 1
    return document, class_counts, {
        "cup_outside_disc_images": cup_outside_disc_images,
        "cup_outside_disc_pixels": cup_outside_disc_pixels,
        "containment_policy": "diagnose only; preserve official masks without clipping",
    }


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    templates = load_reference_templates(args.reference_json.resolve())
    image_root = source_root / "RIM-ONE_DL_images"
    mask_root = source_root / "RIM-ONE_DL_reference_segmentations"
    if not image_root.is_dir() or not mask_root.is_dir():
        raise FileNotFoundError(f"incomplete RIM-ONE DL source under {source_root}")

    pending: Dict[Path, Dict[str, Any]] = {}
    validation: Dict[str, Any] = {
        "dataset": "RIM-ONE DL",
        "source_root": str(source_root),
        "reference_json": str(args.reference_json.resolve()),
        "reference_schema": "clean REFUGE v3 category-specific bbox/no-bbox",
        "partition_policy": "preserve both official random and hospital train/test variants",
        "sample_limit_per_split": args.sample_limit,
        "variants": {},
    }
    for variant in VARIANTS:
        validation["variants"][variant] = {}
        for split in ("train", "test"):
            bbox_doc, class_counts, mask_diagnostics = build_split(
                source_root=source_root,
                variant=variant,
                split=split,
                templates=templates,
                sample_limit=args.sample_limit,
            )
            nobox_doc = make_nobox_document(bbox_doc)
            bbox_stats = validate_document(
                bbox_doc,
                image_root=source_root,
                templates=templates,
                with_bbox_prompt=True,
            )
            nobox_stats = validate_document(
                nobox_doc,
                image_root=source_root,
                templates=templates,
                with_bbox_prompt=False,
            )
            validation["variants"][variant][split] = {
                "diagnosis_counts": dict(sorted(class_counts.items())),
                "bbox": bbox_stats,
                "mask_diagnostics": mask_diagnostics,
                "nobox": nobox_stats,
            }
            variant_dir = args.output_dir / variant
            pending[variant_dir / f"sam3i_{split}_v3_bbox.json"] = bbox_doc
            pending[variant_dir / f"sam3i_{split}_v3_nobox.json"] = nobox_doc

    pending[args.output_dir / "conversion_validation.json"] = validation
    existing = [str(path) for path in pending if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing outputs: {existing}")
    for path, payload in pending.items():
        write_json_exclusive(path, payload)
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
