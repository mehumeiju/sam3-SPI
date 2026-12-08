#!/usr/bin/env python3
"""Materialize the frozen RIM-ONE DL Clean random train/validation split."""

from datasets.paths import PROJECT_ROOT, data_path, annotation_path

import argparse
import copy
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def physical_records(data):
    grouped = defaultdict(list)
    for image in data["images"]:
        grouped[str(image["file_name"])].append(image)
    return grouped


def diagnosis(file_name):
    labels = [x for x in ("normal", "glaucoma") if x in Path(file_name).parts]
    if len(labels) != 1:
        raise AssertionError(f"cannot recover diagnosis from {file_name}")
    return labels[0]


def validate(data, bbox_expected):
    if {int(x["id"]) for x in data["categories"]} != {1, 2}:
        raise AssertionError("expected category IDs 1=Disc and 2=Cup")
    images = {int(x["id"]): x for x in data["images"]}
    annotations = {int(x["id"]): x for x in data["annotations"]}
    grouped = physical_records(data)
    if any(len(items) != 2 for items in grouped.values()):
        raise AssertionError("each physical image must have two logical records")
    categories = defaultdict(set)
    for ann in data["annotations"]:
        categories[images[int(ann["image_id"])]["file_name"]].add(int(ann["category_id"]))
    if any(value != {1, 2} for value in categories.values()):
        raise AssertionError("Disc/Cup physical-image pairing failed")
    for query in data["queries"]:
        if bool(query.get("input_box")) != bbox_expected:
            raise AssertionError(f"query {query.get('id')} has incorrect BBox state")
        object_ids = {int(x) for x in query.get("object_ids_output", [])}
        if int(query["image_id"]) not in images or not object_ids or not object_ids.issubset(annotations):
            raise AssertionError(f"query {query.get('id')} has invalid links")
        prompt = query.get("inst_query_text")
        if not isinstance(prompt, dict) or any(
            not prompt.get(key) for key in ("concept", "simple_query", "complex_query")
        ):
            raise AssertionError(f"query {query.get('id')} lacks required prompts")


def subset(data, names, source, manifest, split):
    result = copy.deepcopy(data)
    result["images"] = [x for x in data["images"] if x["file_name"] in names]
    image_ids = {int(x["id"]) for x in result["images"]}
    result["annotations"] = [x for x in data["annotations"] if int(x["image_id"]) in image_ids]
    annotation_ids = {int(x["id"]) for x in result["annotations"]}
    result["queries"] = [
        x for x in data["queries"]
        if int(x["image_id"]) in image_ids
        and set(map(int, x.get("object_ids_output", []))).issubset(annotation_ids)
    ]
    result.setdefault("info", {})["fixed_split_materialization"] = {
        "source": str(source.resolve()), "source_sha256": sha256(source),
        "manifest": str(manifest.resolve()), "manifest_sha256": sha256(manifest),
        "split": split, "sample_unit": "physical file_name; Disc and Cup remain paired",
    }
    return result


def write_idempotent(path, payload):
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != rendered:
            raise FileExistsError(f"refusing to overwrite non-identical file: {path}")
        return "verified_existing"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rendered, encoding="utf-8")
    return "created"


def stratified_split(names, seed, fraction):
    by_label = defaultdict(list)
    for name in sorted(names):
        by_label[diagnosis(name)].append(name)
    val_total = math.ceil(len(names) * fraction)
    raw = {key: len(values) * fraction for key, values in by_label.items()}
    quotas = {key: math.floor(value) for key, value in raw.items()}
    remainder_order = sorted(raw, key=lambda key: (-(raw[key] - quotas[key]), key))
    for key in remainder_order[: val_total - sum(quotas.values())]:
        quotas[key] += 1
    rng = random.Random(seed)
    validation = set()
    for key in sorted(by_label):
        values = list(by_label[key])
        rng.shuffle(values)
        validation.update(values[: quotas[key]])
    return set(names) - validation, validation, quotas


def manifest_entry(name, grouped):
    return {
        "file_name": name, "image_id": Path(name).stem,
        "logical_image_ids": sorted(int(x["id"]) for x in grouped[name]),
        "label": diagnosis(name),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    args = parser.parse_args()
    variant_dir = args.dataset_dir / "partitioned_randomly"
    paths = {
        "train_bbox": variant_dir / "sam3i_train_v3_bbox.json",
        "train_nobox": variant_dir / "sam3i_train_v3_nobox.json",
        "test_bbox": variant_dir / "sam3i_test_v3_bbox.json",
        "test_nobox": variant_dir / "sam3i_test_v3_nobox.json",
    }
    data = {key: load(path) for key, path in paths.items()}
    for key, payload in data.items():
        validate(payload, key.endswith("bbox") and not key.endswith("nobox"))
    train_groups = physical_records(data["train_bbox"])
    train_names = set(train_groups)
    test_names = set(physical_records(data["test_bbox"]))
    if train_names != set(physical_records(data["train_nobox"])):
        raise AssertionError("train bbox/no-bbox identities differ")
    if test_names != set(physical_records(data["test_nobox"])):
        raise AssertionError("test bbox/no-bbox identities differ")
    if len(train_names) != 337 or len(test_names) != 143 or train_names & test_names:
        raise AssertionError("official train/test count or overlap mismatch")
    missing = [name for name in train_names | test_names if not (args.image_root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"unresolved images: {missing[:3]}")
    train_split, val_split, quotas = stratified_split(
        train_names, args.seed, args.validation_fraction
    )
    split_root = args.dataset_dir / "splits" / f"partitioned_randomly_seed{args.seed}"
    manifest_path = args.dataset_dir / "splits" / f"partitioned_randomly_seed{args.seed}.json"
    manifest = {
        "manifest_type": "official_train_fixed_validation", "manifest_version": 1,
        "dataset": "RIM_ONE_DL_clean", "variant": "partitioned_randomly",
        "seed": args.seed, "validation_fraction_requested": args.validation_fraction,
        "sample_unit": "physical image; Disc and Cup logical records stay together",
        "splitter": "deterministic diagnosis-stratified shuffle with largest-remainder allocation",
        "official_train_physical_images": len(train_names),
        "official_test_physical_images": len(test_names),
        "training_physical_images": len(train_split),
        "validation_physical_images": len(val_split),
        "official_train_label_counts": dict(sorted(Counter(diagnosis(x) for x in train_names).items())),
        "training_label_counts": dict(sorted(Counter(diagnosis(x) for x in train_split).items())),
        "validation_label_counts": dict(sorted(Counter(diagnosis(x) for x in val_split).items())),
        "validation_label_quotas": dict(sorted(quotas.items())),
        "source_master_sha256": {key: sha256(path) for key, path in paths.items()},
        "training_images": [manifest_entry(name, train_groups) for name in sorted(train_split)],
        "validation_images": [manifest_entry(name, train_groups) for name in sorted(val_split)],
        "official_test_repartitioned": False, "split_frozen_before_training": True,
    }
    manifest_status = write_idempotent(manifest_path, manifest)
    outputs = {}
    for mode in ("bbox", "nobox"):
        source = paths[f"train_{mode}"]
        for split, names in (("train", train_split), ("val", val_split)):
            output = split_root / f"{split}_v3_{mode}.json"
            payload = subset(data[f"train_{mode}"], names, source, manifest_path, split)
            validate(payload, mode == "bbox")
            status = write_idempotent(output, payload)
            outputs[f"{split}_{mode}"] = {
                "path": str(output.resolve()), "status": status, "sha256": sha256(output),
                "physical_images": len(names), "logical_records": len(payload["images"]),
            }
    validation = {
        "status": "PASS", "dataset": "RIM_ONE_DL_clean", "variant": "partitioned_randomly",
        "seed": args.seed, "manifest": str(manifest_path.resolve()),
        "manifest_status": manifest_status, "manifest_sha256": sha256(manifest_path),
        "official_train_physical_images": len(train_names),
        "training_physical_images": len(train_split), "validation_physical_images": len(val_split),
        "official_test_physical_images": len(test_names),
        "train_validation_intersection": len(train_split & val_split),
        "train_official_test_intersection": len(train_split & test_names),
        "validation_official_test_intersection": len(val_split & test_names),
        "train_validation_union_equals_official_train": train_split | val_split == train_names,
        "bbox_nobox_physical_split_identical": True, "disc_cup_pairing": True,
        "master_files_unchanged": True, "all_image_paths_resolve": True, "outputs": outputs,
    }
    validation_path = split_root / "split_validation.json"
    write_idempotent(validation_path, validation)
    print(json.dumps(validation, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
