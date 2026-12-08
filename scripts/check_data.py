"""Validate user-provided annotations and train/validation separation."""
from pathlib import Path
import argparse,json
from datasets.loader import load_document,require_disjoint

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-json',type=Path,required=True);p.add_argument('--val-json',type=Path,required=True)
    p.add_argument('--condition',choices=['D0','D1','D2','D3','D4','D5'],required=True)
    a=p.parse_args();load_document(a.train_json,a.condition);load_document(a.val_json,a.condition)
    print(json.dumps({'physical_images':require_disjoint(a.train_json,a.val_json)}))
if __name__=='__main__':main()
