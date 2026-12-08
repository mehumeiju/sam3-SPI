#!/usr/bin/env python3
"""Materialize SAM3-I fold JSONs from a physical-image manifest."""

from datasets.paths import PROJECT_ROOT, data_path, annotation_path

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def physical_names(data):
    return {str(image["file_name"]) for image in data["images"]}


def validate(data, bbox_expected):
    if [int(x["id"]) for x in data["categories"]] != [1, 2]:
        raise AssertionError("expected categories [1=disc, 2=cup]")
    images = {int(x["id"]): x for x in data["images"]}
    annotations = {int(x["id"]): x for x in data["annotations"]}
    counts = Counter(str(x["file_name"]) for x in data["images"])
    if set(counts.values()) != {2}:
        raise AssertionError("each physical image must have two logical records")
    categories = {}
    for ann in data["annotations"]:
        name = str(images[int(ann["image_id"])]["file_name"])
        categories.setdefault(name, set()).add(int(ann["category_id"]))
    if any(value != {1, 2} for value in categories.values()):
        raise AssertionError("each physical image must contain Disc and Cup")
    for query in data["queries"]:
        if bool(query.get("input_box")) != bbox_expected:
            raise AssertionError(f"query {query['id']} has wrong BBox state")
        object_ids = [int(x) for x in query.get("object_ids_output", [])]
        if not object_ids or any(value not in annotations for value in object_ids):
            raise AssertionError(f"query {query['id']} has invalid object links")
        text = query.get("inst_query_text")
        if not isinstance(text, dict) or any(
            not text.get(key) for key in ("concept", "simple_query", "complex_query")
        ):
            raise AssertionError(f"query {query['id']} is missing prompt fields")


def subset(data, names, source, manifest, fold, split):
    output = copy.deepcopy(data)
    output["images"] = [x for x in data["images"] if x["file_name"] in names]
    image_ids = {int(x["id"]) for x in output["images"]}
    output["annotations"] = [
        x for x in data["annotations"] if int(x["image_id"]) in image_ids
    ]
    annotation_ids = {int(x["id"]) for x in output["annotations"]}
    output["queries"] = [
        x for x in data["queries"]
        if int(x["image_id"]) in image_ids
        and set(map(int, x.get("object_ids_output", []))).issubset(annotation_ids)
    ]
    output.setdefault("info", {})["fold_materialization"] = {
        "source": str(source.resolve()),
        "source_sha256": sha256(source),
        "manifest": str(manifest.resolve()),
        "manifest_sha256": sha256(manifest),
        "fold": fold,
        "split": split,
        "sample_unit": "physical file_name; Disc and Cup remain paired",
    }
    return output


def write_idempotent(path, payload):
    rendered = json.dumps(payload, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != rendered:
            raise FileExistsError(f"refusing to overwrite non-identical file: {path}")
        return "verified_existing"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rendered, encoding="utf-8")
    return "created"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--master-bbox", type=Path, required=True)
    parser.add_argument("--master-nobox", type=Path, required=True)
    parser.add_argument("--official-test-bbox", type=Path, required=True)
    parser.add_argument("--official-test-nobox", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-path", type=Path, required=True)
    args = parser.parse_args()

    manifest = load(args.manifest)
    if int(manifest["n_folds"]) != 5 or int(manifest["seed"]) != 42:
        raise AssertionError("expected frozen 5-fold seed-42 manifest")
    masters = {"bbox": load(args.master_bbox), "nobox": load(args.master_nobox)}
    tests = {
        "bbox": load(args.official_test_bbox),
        "nobox": load(args.official_test_nobox),
    }
    for mode, data in masters.items():
        validate(data, mode == "bbox")
    for mode, data in tests.items():
        validate(data, mode == "bbox")
    train_names = physical_names(masters["bbox"])
    test_names = physical_names(tests["bbox"])
    if train_names != physical_names(masters["nobox"]) or len(train_names) != 50:
        raise AssertionError("official-train bbox/no-bbox identity mismatch")
    if test_names != physical_names(tests["nobox"]) or len(test_names) != 51:
        raise AssertionError("official-test bbox/no-bbox identity mismatch")
    if train_names & test_names:
        raise AssertionError("official train/test overlap")

    occurrences, validations = Counter(), []
    source_paths = {"bbox": args.master_bbox, "nobox": args.master_nobox}
    for record in manifest["folds"]:
        fold = int(record["fold"])
        val_names = {x["file_name"] for x in record["validation_images"]}
        fold_train = {x["file_name"] for x in record["training_images"]}
        occurrences.update(val_names)
        if fold_train & val_names or fold_train | val_names != train_names:
            raise AssertionError(f"fold {fold}: invalid train/validation partition")
        if (fold_train | val_names) & test_names:
            raise AssertionError(f"fold {fold}: official-test overlap")
        outputs = {}
        for mode, master in masters.items():
            for split, names in (("train", fold_train), ("val", val_names)):
                payload = subset(
                    master, names, source_paths[mode], args.manifest, fold, split
                )
                validate(payload, mode == "bbox")
                path = args.output_dir / f"fold_{fold}" / f"{split}_v3_{mode}.json"
                status = write_idempotent(path, payload)
                outputs[f"{split}_{mode}"] = {
                    "path": str(path.resolve()), "sha256": sha256(path),
                    "status": status, "logical_records": len(payload["images"]),
                }
        validations.append({
            "fold": fold, "train_physical_images": len(fold_train),
            "validation_physical_images": len(val_names),
            "train_validation_intersection": 0, "official_test_overlap": 0,
            "outputs": outputs,
        })
    if set(occurrences) != train_names or set(occurrences.values()) != {1}:
        raise AssertionError("validation coverage must contain all 50 images once")
    validation = {
        "dataset": manifest["dataset"], "seed": manifest["seed"],
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256(args.manifest),
        "official_train_physical_images": len(train_names),
        "official_test_physical_images": len(test_names),
        "validation_coverage_images": len(occurrences),
        "validation_occurrence_values": sorted(set(occurrences.values())),
        "official_train_test_overlap": 0, "master_files_unchanged": True,
        "folds": validations,
    }
    write_idempotent(args.validation_path, validation)
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
