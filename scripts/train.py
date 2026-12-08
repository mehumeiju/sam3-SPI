"""Load a D0-D5 configuration and launch the compatible native trainer."""
from pathlib import Path
import argparse,json,os
from models.configuration import load_configuration,bind_paths

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--train-json',type=Path);p.add_argument('--val-json',type=Path)
    p.add_argument('--image-root',type=Path);p.add_argument('--init-checkpoint',type=Path)
    p.add_argument('--bpe-path',type=Path);p.add_argument('--output-root',type=Path)
    p.add_argument('--backend-root',type=Path)
    p.add_argument('--num-gpus',type=int,default=1,help='Local GPU processes (recorded runs use one)')
    p.add_argument('--check-config',action='store_true');p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    if args.num_gpus < 1:p.error('--num-gpus must be positive')
    bind_paths(args.train_json,args.val_json,args.image_root,args.init_checkpoint,args.bpe_path,args.output_root)
    cfg=load_configuration(args.config,resolve=False)
    print(json.dumps({'condition':args.config.stem,'stage':cfg['trainer']['inst_stage'],
                      'epochs':cfg['trainer']['max_epochs'],'text_type':2,'action':'check' if not args.execute else 'train'}))
    if not args.execute:return
    for name in ['train_json','val_json','image_root','init_checkpoint','bpe_path','output_root']:
        if getattr(args,name) is None:p.error('--execute requires all data/checkpoint/output arguments')
    if not args.init_checkpoint.is_file() or not args.bpe_path.is_file():raise FileNotFoundError('Initialization and vocabulary files are required')
    from datasets.loader import load_document,require_disjoint
    load_document(args.train_json,args.config.stem);load_document(args.val_json,args.config.stem)
    require_disjoint(args.train_json,args.val_json)
    resolved=load_configuration(args.config,resolve=True)
    from models.backend import activate_backend
    activate_backend(args.backend_root)
    from omegaconf import OmegaConf
    from hydra import initialize_config_dir
    from sam3.train.train import register_omegaconf_resolvers,main as native_train
    from argparse import Namespace
    args.output_root.mkdir(parents=True,exist_ok=True)
    runtime=args.output_root/'configuration';runtime.mkdir(exist_ok=True)
    OmegaConf.save(OmegaConf.create(resolved),runtime/'run.yaml')
    with initialize_config_dir(config_dir=str(runtime.resolve()),version_base='1.2'):
        register_omegaconf_resolvers()
        native_train(Namespace(config='run.yaml',overrides=[],use_cluster=False,
                               num_gpus=args.num_gpus,num_nodes=1,partition=None,account=None,qos=None))
if __name__=='__main__':main()
