#!/usr/bin/env python3
"""Convert official Drishti-GS1 train/test data to clean REFUGE v3 JSON."""

from __future__ import annotations

from datasets.paths import PROJECT_ROOT, data_path, annotation_path

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


DEFAULT_SOURCE = Path(
    data_path('Drishti-GS1/Drishti-GS1_files')
)
DEFAULT_OUTPUT = Path(
    annotation_path('Drishti_GS1')
)
DEFAULT_REFERENCE = Path(
    annotation_path('REFUGE/prompt_ablation/sam3i_train_v3_bbox.json')
)
CONSENSUS_THRESHOLD = 191  # stored 3/4 agreement; official evaluation threshold 0.75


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


def resolve_dataset_root(source_root: Path) -> Path:
    candidates = [source_root, source_root / "Drishti-GS1_files"]
    valid = [
        path
        for path in candidates
        if (path / "Training/Images").is_dir() and (path / "Test/Images").is_dir()
    ]
    if len(valid) != 1:
        raise RuntimeError(f"expected one Drishti dataset root, found: {valid}")
    return valid[0]


def split_layout(dataset_root: Path, split: str) -> Tuple[Path, Path]:
    if split == "train":
        return dataset_root / "Training/Images", dataset_root / "Training/GT"
    if split == "test":
        return dataset_root / "Test/Images", dataset_root / "Test/Test_GT"
    raise ValueError(split)


def load_consensus_mask(path: Path, expected_shape: Tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        values = np.asarray(image.convert("L"))
    allowed = {0, 64, 128, 191, 255}
    unexpected = set(np.unique(values).tolist()) - allowed
    if unexpected:
        raise ValueError(f"unexpected Drishti soft-map values {unexpected}: {path}")
    if values.shape != expected_shape:
        raise ValueError(f"mask/image shape mismatch: {path}: {values.shape}")
    mask = values >= CONSENSUS_THRESHOLD
    if not mask.any():
        raise ValueError(f"empty 3/4 consensus mask: {path}")
    return mask


def build_split(
    *,
    source_root: Path,
    dataset_root: Path,
    split: str,
    templates: Dict[int, Dict[str, Any]],
    sample_limit: int | None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    image_dir, gt_dir = split_layout(dataset_root, split)
    image_paths = sorted(image_dir.glob("drishtiGS_*.png"))
    if sample_limit is not None:
        if sample_limit <= 0:
            raise ValueError("--sample-limit must be positive")
        image_paths = image_paths[:sample_limit]
    if not image_paths:
        raise RuntimeError(f"no Drishti images found in {image_dir}")

    document = new_document(
        f"Drishti-GS1 {split} 3-of-4 expert consensus, category-specific "
        "clean REFUGE v3 bbox"
    )
    source_records: List[Dict[str, Any]] = []
    logical_id = 1
    for image_path in image_paths:
        sample_id = image_path.stem
        with Image.open(image_path) as image:
            image.load()
            width, height = image.size
        sample_gt = gt_dir / sample_id
        disc_softmap = sample_gt / "SoftMap" / f"{sample_id}_ODsegSoftmap.png"
        cup_softmap = sample_gt / "SoftMap" / f"{sample_id}_cupsegSoftmap.png"
        disc_mask = load_consensus_mask(disc_softmap, (height, width))
        cup_mask = load_consensus_mask(cup_softmap, (height, width))
        outside = int(np.logical_and(cup_mask, ~disc_mask).sum())
        if outside:
            raise ValueError(f"cup is outside disc by {outside} pixels: {sample_id}")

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

        cdr_path = sample_gt / f"{sample_id}_cdrValues.txt"
        cdr_values = [float(value) for value in cdr_path.read_text().split()]
        if len(cdr_values) != 4:
            raise ValueError(f"expected four CDR values: {cdr_path}")
        source_records.append(
            {
                "sample_id": sample_id,
                "split": split,
                "image": file_name,
                "disc_softmap": disc_softmap.relative_to(source_root).as_posix(),
                "cup_softmap": cup_softmap.relative_to(source_root).as_posix(),
                "disc_average_boundary": (
                    sample_gt / "AvgBoundary" / f"{sample_id}_ODAvgBoundary.txt"
                ).relative_to(source_root).as_posix(),
                "cup_average_boundary": (
                    sample_gt / "AvgBoundary" / f"{sample_id}_CupAvgBoundary.txt"
                ).relative_to(source_root).as_posix(),
                "disc_center": (
                    sample_gt / "AvgBoundary" / f"{sample_id}_diskCenter.txt"
                ).relative_to(source_root).as_posix(),
                "cdr_values_in_source_order": cdr_values,
            }
        )
    return document, source_records


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    dataset_root = resolve_dataset_root(source_root)
    templates = load_reference_templates(args.reference_json.resolve())

    documents: Dict[str, Dict[str, Any]] = {}
    records: List[Dict[str, Any]] = []
    validation: Dict[str, Any] = {
        "dataset": "Drishti-GS1",
        "source_root": str(source_root),
        "resolved_dataset_root": str(dataset_root),
        "reference_json": str(args.reference_json.resolve()),
        "reference_schema": "clean REFUGE v3 category-specific bbox/no-bbox",
        "expert_label_handling": {
            "experts": 4,
            "segmentation_source": "fused soft-map; individual expert masks are not distributed",
            "binary_rule": "stored grayscale value >= 191 (at least 3 of 4 experts)",
            "individual_cdr_values": "preserved in source order in source_manifest.json",
            "expert_identity_recoverable": False,
        },
        "sample_limit_per_split": args.sample_limit,
        "splits": {},
    }
    for split in ("train", "test"):
        bbox_doc, split_records = build_split(
            source_root=source_root,
            dataset_root=dataset_root,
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
        documents[f"sam3i_{split}_v3_bbox.json"] = bbox_doc
        documents[f"sam3i_{split}_v3_nobox.json"] = nobox_doc
        validation["splits"][split] = {"bbox": bbox_stats, "nobox": nobox_stats}
        records.extend(split_records)

    manifest = {
        "dataset": "Drishti-GS1",
        "source_root": str(source_root),
        "expert_count": 4,
        "segmentation_identity_note": (
            "The distributed source contains fused soft-maps, not per-expert "
            "segmentation files; individual segmentation identities cannot be recovered."
        ),
        "consensus_rule": "grayscale >= 191, representing agreement of at least 3/4 experts",
        "records": records,
    }
    outputs: Dict[str, Any] = {
        **documents,
        "source_manifest.json": manifest,
        "conversion_validation.json": validation,
    }
    existing = [str(args.output_dir / name) for name in outputs if (args.output_dir / name).exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing outputs: {existing}")
    for name, payload in outputs.items():
        write_json_exclusive(args.output_dir / name, payload)
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

