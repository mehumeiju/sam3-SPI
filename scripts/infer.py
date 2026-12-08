"""D0-D5 segmentation with original-size masks and fixed inference settings."""
from pathlib import Path
import argparse,json
from models.configuration import condition_options

def absolute_boxes(boxes,height,width):
    import torch
    if boxes is None or len(boxes)==0:return None
    values=torch.as_tensor(boxes,dtype=torch.float32).reshape(-1,4)
    xy=values[:,:2];corners=torch.cat((xy,xy+values[:,2:]),dim=1)
    corners[:,0::2].mul_(width).clamp_(0,width)
    corners[:,1::2].mul_(height).clamp_(0,height)
    return corners

def query_object(query,height,width,use_box):
    import torch
    from sam3.train.data.sam3_image_dataset import FindQueryLoaded,InferenceMetadata
    extras={}
    if use_box:
        boxes=absolute_boxes(query.get('input_box'),height,width)
        if boxes is not None:
            labels=torch.as_tensor(query.get('input_box_label',[1]),dtype=torch.long).reshape(-1)
            if labels.numel()==1:labels=labels.expand(len(boxes))
            if labels.numel()!=len(boxes):raise ValueError('Box/label count mismatch')
            extras.update(input_bbox=boxes,input_bbox_label=labels)
    if query.get('roi_box') or query.get('input_points'):raise ValueError('This entry accepts the configured semantic and box prompts only')
    return FindQueryLoaded(query_text=query['inst_query_text'],image_id=0,object_ids_output=[],
        is_exhaustive=query.get('is_exhaustive',True),query_processing_order=query.get('query_processing_order',0),
        inference_metadata=InferenceMetadata(coco_image_id=query['image_id'],original_image_id=query['image_id'],
            original_category_id=query['original_cat_id'],original_size=[height,width],object_id=0,frame_index=0),**extras)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--condition',choices=['D0','D1','D2','D3','D4','D5'],required=True)
    p.add_argument('--json-path',type=Path,required=True);p.add_argument('--image-root',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--bpe-path',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--backend-root',type=Path)
    p.add_argument('--device',default='cuda:0');p.add_argument('--execute',action='store_true')
    args=p.parse_args();options=condition_options(args.condition)
    if not args.execute:
        print(json.dumps({'condition':args.condition,**options,'resolution':1008,'score_threshold':0.5,'mask_threshold':0.5,'top1':True}));return
    import torch
    import numpy as np
    from contextlib import nullcontext
    from PIL import Image
    from pycocotools import mask as coco_mask
    from models.backend import activate_backend,build_model
    activate_backend(args.backend_root)
    from datasets.loader import load_document
    from sam3.eval.postprocessors import PostProcessImage
    from sam3.model.utils.misc import copy_data_to_device
    from sam3.train.data.collator import collate_fn_api
    from sam3.train.data.sam3_image_dataset import Datapoint,Image as SAMImage
    from sam3.train.transforms.basic_for_api import ComposeAPI,RandomResizeAPI,ToTensorAPI,NormalizeAPI
    data=load_document(args.json_path,args.condition)
    images={r['id']:r for r in data['images']};annotations={r['id']:r for r in data['annotations']}
    device=torch.device(args.device)
    if args.device.startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    model=build_model(args.checkpoint,args.bpe_path,args.condition,args.backend_root).to(device).eval()
    transform=ComposeAPI(transforms=[RandomResizeAPI(sizes=1008,max_size=1008,square=True,consistent_transform=False),
        ToTensorAPI(),NormalizeAPI(mean=[0.5]*3,std=[0.5]*3)])
    processor=PostProcessImage(max_dets_per_img=-1,iou_type='segm',use_original_sizes_box=True,
        use_original_sizes_mask=True,convert_mask_to_rle=False,detection_threshold=0.5,to_cpu=False)
    results=[]
    for query in data['queries']:
        annotation_id=query['object_ids_output'][0];record=images[query['image_id']]
        image=Image.open(args.image_root/record['file_name']).convert('RGB');width,height=image.size
        item=Datapoint(find_queries=[query_object(query,height,width,options['bbox'])],
                       images=[SAMImage(data=image,objects=[],size=[height,width])])
        batch=copy_data_to_device(collate_fn_api([transform(item)],dict_key='all',with_seg_masks=False),device)
        batch=batch['all'] if 'all' in batch else batch
        context=torch.autocast(device_type='cuda',dtype=torch.bfloat16) if args.device.startswith('cuda') else nullcontext()
        with torch.no_grad(),context:outputs=model(batch,inst_stage=options['stage'])
        metadata=batch.find_metadatas[0].coco_image_id
        key=int(metadata.item()) if isinstance(metadata,torch.Tensor) else int(metadata)
        found=processor.process_results(outputs,batch.find_metadatas).get(key)
        predictions=[]
        if found is not None and len(found['masks']):
            masks=found['masks'].detach().cpu().numpy() if isinstance(found['masks'],torch.Tensor) else found['masks']
            scores=found['scores'].float().detach().cpu().numpy() if isinstance(found['scores'],torch.Tensor) else found['scores']
            masks=masks if masks.dtype==np.bool_ else masks>0.5
            if masks.ndim==4:masks=masks.squeeze(1)
            best=int(np.argmax(scores));encoded=coco_mask.encode(np.asfortranarray(masks[best].astype(np.uint8)))
            if isinstance(encoded['counts'],bytes):encoded['counts']=encoded['counts'].decode()
            predictions=[{'rle':encoded,'score':float(scores[best])}]
        results.append({'annotation_id':annotation_id,'image_id':query['image_id'],'category_id':annotations[annotation_id]['category_id'],
                        'predictions':predictions})
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(results))
if __name__=='__main__':main()
