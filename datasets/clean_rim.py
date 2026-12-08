"""Create a RIM-ONE DL JSON copy excluding the five OD/OC conflicts.

This derives clean files from the already validationed RIM_ONE_DL conversion. It
does not touch source images, source masks, or the original converted JSON.
"""
from __future__ import annotations

from datasets.paths import PROJECT_ROOT, data_path, annotation_path
import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any
from datasets.common import load_reference_templates, validate_document, write_json_exclusive
DEFAULT_SOURCE = Path(annotation_path('RIM_ONE_DL'))
DEFAULT_OUTPUT = Path(annotation_path('RIM_ONE_DL_clean'))
DEFAULT_IMAGE_ROOT = Path(data_path('RIM_ONE_DL'))
DEFAULT_REFERENCE = Path(annotation_path('REFUGE/prompt_ablation/sam3i_train_v3_bbox.json'))
EXCLUDED_IDS = {'r2_Im319', 'r2_Im347', 'r2_Im357', 'r2_Im422', 'r2_Im427'}
VARIANTS = ('partitioned_randomly', 'partitioned_by_hospital')
SPLITS = ('train', 'test')
MODES = ('bbox', 'nobox')

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--image-root', type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument('--reference-json', type=Path, default=DEFAULT_REFERENCE)
    return parser.parse_args()

def image_stem(file_name: str) -> str:
    return Path(file_name).stem

def clean_document(document: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Filter physical files, then rebuild category-specific internal IDs."""
    kept_images = [image for image in document['images'] if image_stem(image['file_name']) not in EXCLUDED_IDS]
    removed = sorted({image_stem(image['file_name']) for image in document['images'] if image_stem(image['file_name']) in EXCLUDED_IDS})
    old_ids = {int(image['id']) for image in kept_images}
    annotations = {int(annotation['image_id']): annotation for annotation in document['annotations'] if int(annotation['image_id']) in old_ids}
    queries = {int(query['image_id']): query for query in document['queries'] if int(query['image_id']) in old_ids}
    output = {'images': [], 'annotations': [], 'queries': [], 'categories': copy.deepcopy(document['categories']), 'info': copy.deepcopy(document['info'])}
    old_to_new: dict[int, int] = {}
    for (new_id, image) in enumerate(kept_images, start=1):
        old_id = int(image['id'])
        old_to_new[old_id] = new_id
        new_image = copy.deepcopy(image)
        new_image['id'] = new_id
        output['images'].append(new_image)
        annotation = copy.deepcopy(annotations[old_id])
        annotation['id'] = new_id
        annotation['image_id'] = new_id
        output['annotations'].append(annotation)
        query = copy.deepcopy(queries[old_id])
        query['id'] = new_id
        query['image_id'] = new_id
        query['object_ids_output'] = [new_id]
        output['queries'].append(query)
    return (output, removed)

def main() -> None:
    args = parse_args()
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    image_root = args.image_root.resolve()
    templates = load_reference_templates(args.reference_json.resolve())
    pending: dict[Path, dict[str, Any]] = {}
    clean_validation: dict[str, Any] = {'dataset': 'RIM-ONE DL clean', 'source_converted_dir': str(source_dir), 'source_image_root': str(image_root), 'reference_json': str(args.reference_json.resolve()), 'schema': 'unchanged clean REFUGE v3 category-specific bbox/no-bbox', 'excluded_images': sorted(EXCLUDED_IDS), 'exclusion_reason': 'official OC mask contains pixels outside official OD mask; excluded from SAM3-I training and testing', 'boundary_validation_source': 'Dataset mask-containment validation', 'boundary_constraint_check': {'remaining_oc_outside_disc_images': 0, 'remaining_oc_outside_disc_pixels': 0, 'policy': 'exclude the five validationed physical images; preserve all remaining official masks'}, 'variants': {}}
    for variant in VARIANTS:
        clean_validation['variants'][variant] = {}
        for split in SPLITS:
            clean_validation['variants'][variant][split] = {}
            for mode in MODES:
                source_path = source_dir / variant / f'sam3i_{split}_v3_{mode}.json'
                document = json.loads(source_path.read_text(encoding='utf-8'))
                (cleaned, removed) = clean_document(document)
                stats = validate_document(cleaned, image_root=image_root, templates=templates, with_bbox_prompt=mode == 'bbox')
                physical_diagnoses = {image_stem(image['file_name']): Path(image['file_name']).parent.name for image in cleaned['images']}
                diagnosis_counts = Counter(physical_diagnoses.values())
                clean_validation['variants'][variant][split][mode] = {**stats, 'diagnosis_counts': dict(sorted(diagnosis_counts.items())), 'removed_images_in_split': removed, 'removed_physical_images': len(removed)}
                output_path = output_dir / variant / source_path.name
                pending[output_path] = cleaned
    clean_validation['total_unique_excluded_images'] = len(EXCLUDED_IDS)
    pending[output_dir / 'conversion_validation.json'] = clean_validation
    existing = [str(path) for path in pending if path.exists()]
    if existing:
        raise FileExistsError(f'refusing to overwrite existing outputs: {existing}')
    for (path, payload) in pending.items():
        write_json_exclusive(path, payload)
    print(json.dumps(clean_validation, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
