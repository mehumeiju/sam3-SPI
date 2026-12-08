"""Evaluate user-supplied annotation and prediction files at original size."""
from pathlib import Path
from collections import defaultdict
import argparse,csv,json
import numpy as np
from evaluation.metrics import score_masks

def decode(value,shape):
    from pycocotools import mask as coco_mask
    if not value or not value.get('counts'):return np.zeros(shape,dtype=bool)
    obj=dict(value)
    if isinstance(obj['counts'],str):obj['counts']=obj['counts'].encode()
    result=coco_mask.decode(obj).astype(bool)
    if result.shape!=shape:raise ValueError('Mask dimensions disagree with original image')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gt-json',type=Path,required=True);p.add_argument('--pred-json',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();gt=json.loads(a.gt_json.read_text());pred=json.loads(a.pred_json.read_text())
    images={int(r['id']):r for r in gt['images']};lookup={int(r['annotation_id']):r for r in pred}
    metrics=[]
    for annotation in gt['annotations']:
        image=images[int(annotation['image_id'])];shape=(image['height'],image['width'])
        truth=decode(annotation['segmentation'],shape);mask=np.zeros(shape,dtype=bool)
        saved=lookup.get(int(annotation['id']),{})
        for item in saved.get('predictions',[]):mask |= decode(item.get('rle'),shape)
        target={1:'OD',2:'OC'}[int(annotation['category_id'])]
        metrics.append({'annotation_id':annotation['id'],'target':target,**score_masks(mask,truth)})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
    for target in ['OD','OC']:
        r=[x for x in metrics if x['target']==target]
        if not r:
            print(json.dumps({'target':target,'N':0,'status':'NO_ANNOTATIONS'}))
            continue
        print(json.dumps({'target':target,'N':len(r),**{k:float(np.mean([x[k] for x in r])) for k in ['Dice','IoU','BF1','HD95']}},allow_nan=False))
if __name__=='__main__':main()
