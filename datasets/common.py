#!/usr/bin/env python3
"""Shared, REFUGE-v3-locked helpers for fundus dataset conversion.

This module intentionally mirrors the category-specific JSON layout used by
the clean D4 REFUGE prompt-ablation pipeline.  It does not introduce a new
dataset API or modify the SAM3-I loader.
"""

from __future__ import annotations

from datasets.paths import PROJECT_ROOT, data_path, annotation_path

import copy
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils


CATEGORIES = ({"id": 1, "name": "disc"}, {"id": 2, "name": "cup"})
IMAGE_KEYS = {"id", "file_name", "width", "height", "text_inst_input"}
ANNOTATION_KEYS = {
    "id",
    "image_id",
    "category_id",
    "bbox",
    "area",
    "segmentation",
    "iscrowd",
}
BBOX_QUERY_KEYS = {
    "id",
    "image_id",
    "original_cat_id",
    "query_text",
    "inst_query_text",
    "object_ids_output",
    "query_processing_order",
    "ptr_x_query_id",
    "ptr_y_query_id",
    "input_box",
    "input_box_label",
    "input_points",
    "is_exhaustive",
}
NOBOX_QUERY_KEYS = BBOX_QUERY_KEYS - {
    "input_box",
    "input_box_label",
    "input_points",
}
TOP_LEVEL_KEYS = {"images", "annotations", "queries", "categories", "info"}
INFO_KEYS = {"description", "prompt_version"}


def load_reference_templates(reference_json: Path) -> Dict[int, Dict[str, Any]]:
    """Read prompt text from the canonical REFUGE JSON, never hard-code it."""
    data = json.loads(reference_json.read_text(encoding="utf-8"))
    if data.get("format") == "sam3-spi-prompts-v1":
        return {int(k): copy.deepcopy(v) for k, v in data["templates"].items()}
    if set(data) != TOP_LEVEL_KEYS:
        raise ValueError(f"unexpected REFUGE top-level schema: {set(data)}")
    if data.get("categories") != list(CATEGORIES):
        raise ValueError(f"unexpected REFUGE categories: {data.get('categories')}")

    images = {int(item["id"]): item for item in data["images"]}
    templates: Dict[int, Dict[str, Any]] = {}
    for query in data["queries"]:
        category_id = int(query["original_cat_id"])
        if category_id in templates:
            continue
        image = images[int(query["image_id"])]
        templates[category_id] = {
            "query_text": copy.deepcopy(query["query_text"]),
            "inst_query_text": copy.deepcopy(query["inst_query_text"]),
            "text_inst_input": copy.deepcopy(image["text_inst_input"]),
        }
    if set(templates) != {1, 2}:
        raise ValueError(f"REFUGE must define disc/cup templates: {templates}")
    for category_id, template in templates.items():
        if template["inst_query_text"] != template["text_inst_input"]:
            raise ValueError(
                f"REFUGE image/query prompt mismatch for category {category_id}"
            )
    return templates


def bbox_and_area(mask: np.ndarray) -> Tuple[List[float], float]:
    """Return the inclusive minimum axis-aligned COCO XYWH box and mask area."""
    binary = np.asarray(mask, dtype=bool)
    ys, xs = np.where(binary)
    if xs.size == 0:
        raise ValueError("empty mask cannot be converted")
    x_min = float(xs.min())
    y_min = float(ys.min())
    width = float(xs.max() - xs.min() + 1)
    height = float(ys.max() - ys.min() + 1)
    return [x_min, y_min, width, height], float(binary.sum())


def encode_rle(mask: np.ndarray) -> Dict[str, Any]:
    """Encode exactly as compressed COCO RLE with ASCII counts and [H, W] size."""
    encoded = mask_utils.encode(np.asfortranarray(np.asarray(mask, dtype=np.uint8)))
    encoded["counts"] = encoded["counts"].decode("ascii")
    return encoded


def normalized_xywh(bbox: Iterable[float], width: int, height: int) -> List[float]:
    x, y, box_width, box_height = bbox
    return [x / width, y / height, box_width / width, box_height / height]


def append_category_record(
    document: Dict[str, Any],
    *,
    logical_id: int,
    file_name: str,
    width: int,
    height: int,
    category_id: int,
    mask: np.ndarray,
    templates: Mapping[int, Mapping[str, Any]],
) -> None:
    """Append one category-specific image/annotation/query triplet."""
    if category_id not in (1, 2):
        raise ValueError(f"unsupported category id: {category_id}")
    if np.asarray(mask).shape != (height, width):
        raise ValueError(
            f"mask/image shape mismatch: {np.asarray(mask).shape} != {(height, width)}"
        )
    bbox, area = bbox_and_area(mask)
    template = templates[category_id]
    document["images"].append(
        {
            "id": logical_id,
            "file_name": file_name,
            "width": width,
            "height": height,
            "text_inst_input": copy.deepcopy(template["text_inst_input"]),
        }
    )
    document["annotations"].append(
        {
            "id": logical_id,
            "image_id": logical_id,
            "category_id": category_id,
            "bbox": bbox,
            "area": area,
            "segmentation": encode_rle(mask),
            "iscrowd": 0,
        }
    )
    document["queries"].append(
        {
            "id": logical_id,
            "image_id": logical_id,
            "original_cat_id": category_id,
            "query_text": template["query_text"],
            "inst_query_text": copy.deepcopy(template["inst_query_text"]),
            "object_ids_output": [logical_id],
            "query_processing_order": 0,
            "ptr_x_query_id": None,
            "ptr_y_query_id": None,
            "input_box": [normalized_xywh(bbox, width, height)],
            "input_box_label": [1],
            "input_points": None,
            "is_exhaustive": True,
        }
    )


def new_document(description: str) -> Dict[str, Any]:
    return {
        "images": [],
        "annotations": [],
        "queries": [],
        "categories": copy.deepcopy(list(CATEGORIES)),
        "info": {
            "description": description,
            "prompt_version": "v3_medical_fundus_english",
        },
    }


def make_nobox_document(bbox_document: Mapping[str, Any]) -> Dict[str, Any]:
    """Apply the exact D1 derivation used by the REFUGE prompt-ablation JSON."""
    output = copy.deepcopy(bbox_document)
    for query in output["queries"]:
        query.pop("input_box", None)
        query.pop("input_box_label", None)
        query.pop("input_points", None)
    return output


def _decode_json_rle(segmentation: Mapping[str, Any]) -> np.ndarray:
    counts = segmentation["counts"]
    if not isinstance(counts, str):
        raise TypeError("compressed RLE counts must be an ASCII string")
    encoded = {"size": segmentation["size"], "counts": counts.encode("ascii")}
    return mask_utils.decode(encoded).astype(bool)


def validate_document(
    document: Mapping[str, Any],
    *,
    image_root: Path,
    templates: Mapping[int, Mapping[str, Any]],
    with_bbox_prompt: bool,
) -> Dict[str, Any]:
    """Validate schema, files, RLE, geometry, links, prompts, and multiplicity."""
    if set(document) != TOP_LEVEL_KEYS:
        raise ValueError(f"top-level keys differ from REFUGE: {set(document)}")
    if document["categories"] != list(CATEGORIES):
        raise ValueError(f"categories differ from REFUGE: {document['categories']}")
    if set(document["info"]) != INFO_KEYS:
        raise ValueError(f"info keys differ from REFUGE: {set(document['info'])}")

    images = document["images"]
    annotations = document["annotations"]
    queries = document["queries"]
    if not images or not (len(images) == len(annotations) == len(queries)):
        raise ValueError(
            f"expected equal nonzero image/annotation/query counts, got "
            f"{len(images)}/{len(annotations)}/{len(queries)}"
        )

    expected_query_keys = BBOX_QUERY_KEYS if with_bbox_prompt else NOBOX_QUERY_KEYS
    for image in images:
        if set(image) != IMAGE_KEYS:
            raise ValueError(f"image keys differ from REFUGE: {set(image)}")
    for annotation in annotations:
        if set(annotation) != ANNOTATION_KEYS:
            raise ValueError(
                f"annotation keys differ from REFUGE: {set(annotation)}"
            )
    for query in queries:
        if set(query) != expected_query_keys:
            raise ValueError(f"query keys differ from REFUGE: {set(query)}")

    images_by_id = {int(item["id"]): item for item in images}
    annotations_by_id = {int(item["id"]): item for item in annotations}
    if len(images_by_id) != len(images) or len(annotations_by_id) != len(annotations):
        raise ValueError("duplicate logical image or annotation IDs")

    file_categories: Dict[str, set[int]] = defaultdict(set)
    category_counts: Counter[int] = Counter()
    checked_files: set[str] = set()
    for annotation in annotations:
        ann_id = int(annotation["id"])
        image_id = int(annotation["image_id"])
        if ann_id != image_id or image_id not in images_by_id:
            raise ValueError(f"non-category-specific annotation link at id {ann_id}")
        image = images_by_id[image_id]
        category_id = int(annotation["category_id"])
        category_counts[category_id] += 1
        file_categories[image["file_name"]].add(category_id)

        image_path = image_root / image["file_name"]
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        if image["file_name"] not in checked_files:
            with Image.open(image_path) as pil_image:
                pil_image.load()
                if pil_image.size != (int(image["width"]), int(image["height"])):
                    raise ValueError(f"JSON/image size mismatch: {image_path}")
            checked_files.add(image["file_name"])

        mask = _decode_json_rle(annotation["segmentation"])
        if mask.shape != (int(image["height"]), int(image["width"])):
            raise ValueError(f"RLE/image size mismatch at annotation {ann_id}")
        expected_bbox, expected_area = bbox_and_area(mask)
        if list(annotation["bbox"]) != expected_bbox:
            raise ValueError(f"bbox is not the exact minimum XYWH at annotation {ann_id}")
        if float(annotation["area"]) != expected_area:
            raise ValueError(f"area differs from decoded RLE at annotation {ann_id}")

    query_categories: Counter[int] = Counter()
    for query in queries:
        query_id = int(query["id"])
        image_id = int(query["image_id"])
        if query_id != image_id or image_id not in images_by_id:
            raise ValueError(f"non-category-specific query link at id {query_id}")
        object_ids = query["object_ids_output"]
        if object_ids != [query_id] or query_id not in annotations_by_id:
            raise ValueError(f"invalid query/object link at id {query_id}")
        annotation = annotations_by_id[query_id]
        category_id = int(query["original_cat_id"])
        query_categories[category_id] += 1
        if category_id != int(annotation["category_id"]):
            raise ValueError(f"query/annotation category mismatch at id {query_id}")
        template = templates[category_id]
        image = images_by_id[image_id]
        if query["query_text"] != template["query_text"]:
            raise ValueError(f"query_text differs from REFUGE at id {query_id}")
        if query["inst_query_text"] != template["inst_query_text"]:
            raise ValueError(f"inst_query_text differs from REFUGE at id {query_id}")
        if image["text_inst_input"] != template["text_inst_input"]:
            raise ValueError(f"image prompt differs from REFUGE at id {query_id}")
        if with_bbox_prompt:
            expected_box = [
                normalized_xywh(
                    annotation["bbox"], int(image["width"]), int(image["height"])
                )
            ]
            if query["input_box"] != expected_box:
                raise ValueError(f"input_box differs from normalized XYWH at {query_id}")
            if query["input_box_label"] != [1] or query["input_points"] is not None:
                raise ValueError(f"invalid bbox prompt payload at id {query_id}")

    invalid_multiplicity = {
        name: sorted(category_ids)
        for name, category_ids in file_categories.items()
        if category_ids != {1, 2}
    }
    if invalid_multiplicity:
        raise ValueError(
            f"physical images must have one disc and one cup record: "
            f"{list(invalid_multiplicity.items())[:3]}"
        )
    expected_per_category = len(file_categories)
    if category_counts != Counter({1: expected_per_category, 2: expected_per_category}):
        raise ValueError(f"annotation category counts are unbalanced: {category_counts}")
    if query_categories != category_counts:
        raise ValueError("query and annotation category counts differ")

    return {
        "physical_images": len(file_categories),
        "logical_images": len(images),
        "annotations": len(annotations),
        "queries": len(queries),
        "disc_instances": category_counts[1],
        "cup_instances": category_counts[2],
        "image_decode_errors": 0,
        "rle_decode_errors": 0,
        "bbox_errors": 0,
        "area_errors": 0,
        "prompt_errors": 0,
        "loader_schema": "REFUGE clean v3 bbox" if with_bbox_prompt else "REFUGE D1 v3 no-bbox",
    }


def write_json_exclusive(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a new artifact while refusing to overwrite any existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

