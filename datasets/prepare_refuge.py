"""Prepare category-specific REFUGE annotations using explicit prompt templates."""
from pathlib import Path
import argparse,json
import numpy as np
from PIL import Image
from datasets.common import load_reference_templates,new_document,append_category_record,make_nobox_document,write_json_exclusive

def foreground(path,shape):
    values=np.asarray(Image.open(path).convert('L'))
    mask=(values!=255) if 255 in np.unique(values) and len(np.unique(values))>1 else values>0
    if mask.shape!=shape:mask=np.asarray(Image.fromarray(mask.astype('uint8')*255).resize((shape[1],shape[0]),Image.Resampling.NEAREST))>0
    return mask

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-root',type=Path,required=True);ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--prompts',type=Path,default=Path(__file__).resolve().parents[1]/'prompts/refuge.json')
    args=ap.parse_args();templates=load_reference_templates(args.prompts)
    for split,label in [('Training-400','train'),('Validation-400','val')]:
        data=new_document('REFUGE '+label)
        for directory in sorted((args.source_root/split).iterdir()):
            if not directory.is_dir():continue
            image_path=directory/(directory.name+'.jpg')
            if not image_path.is_file():continue
            image=Image.open(image_path);w,h=image.size
            for cat,name in [(1,'disc'),(2,'cup')]:
                mask=foreground(directory/(directory.name+'_'+name+'.bmp'),(h,w))
                append_category_record(data,logical_id=len(data["images"])+1,file_name=str(image_path.relative_to(args.source_root)),width=w,height=h,category_id=cat,mask=mask,templates=templates)
        write_json_exclusive(args.output_dir/(label+'_bbox.json'),data)
        write_json_exclusive(args.output_dir/(label+'_nobox.json'),make_nobox_document(data))
if __name__=='__main__':main()
