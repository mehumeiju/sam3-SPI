"""Read and validate the category-specific annotation/query schema."""
import json,math
from pathlib import Path
from models.configuration import condition_options

def load_document(path, condition):
    data=json.loads(Path(path).read_text())
    images={int(r['id']):r for r in data['images']}
    annotations={int(r['id']):r for r in data['annotations']}
    if len(images)!=len(data['images']) or len(annotations)!=len(data['annotations']):raise ValueError('Duplicate IDs')
    options=condition_options(condition)
    for query in data['queries']:
        if int(query['image_id']) not in images:raise ValueError('Query image is missing')
        prompt=query['inst_query_text']
        if not prompt.get(options['prompt_field']):raise ValueError('Missing selected semantic prompt')
        ids=query.get('object_ids_output',[])
        if not ids or any(int(i) not in annotations for i in ids):raise ValueError('Invalid annotation reference')
        boxes=query.get('input_box')
        if options['bbox']:
            if not boxes:raise ValueError('BBox condition requires input_box')
            for x,y,w,h in boxes:
                if not all(math.isfinite(float(v)) for v in [x,y,w,h]) or not (0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1):raise ValueError('Invalid normalized box')
        elif boxes:raise ValueError('NoBBox condition must not supply input boxes')
    return data

def read_split(path):
    data=json.loads(Path(path).read_text())
    records=data['images'] if isinstance(data,dict) and 'images' in data else data
    return {r['file_name'] if isinstance(r,dict) else str(r) for r in records}

def require_disjoint(*paths):
    splits=[read_split(p) for p in paths]
    for i,a in enumerate(splits):
        for b in splits[i+1:]:
            if a & b:raise ValueError('Image overlap between supplied splits')
    return [len(s) for s in splits]
