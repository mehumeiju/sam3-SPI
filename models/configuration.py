"""D0-D5 routing and explicit path configuration."""
import copy,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def condition_options(condition):
    options=json.loads((ROOT/'configs/conditions.json').read_text())
    if condition not in options:raise ValueError('Expected a condition from D0 to D5')
    return options[condition]

def configuration_path(dataset, condition, fold=None):
    if dataset not in ['refuge','rim','gs1']:raise ValueError('Unknown dataset')
    condition_options(condition)
    if dataset=='gs1':
        if fold is None or fold not in range(5):raise ValueError('GS1 requires fold0..4')
        result=ROOT/'configs'/dataset/f'fold_{fold}'/(condition+'.yaml')
    else:result=ROOT/'configs'/dataset/(condition+'.yaml')
    if not result.is_file():raise FileNotFoundError('No configuration is supplied for that dataset/condition/fold')
    return result

def load_configuration(path, resolve=False):
    from omegaconf import OmegaConf
    cfg=OmegaConf.load(path)
    condition=Path(path).stem
    options=condition_options(condition)
    if cfg.trainer.inst_stage!=options['stage']:raise ValueError('Condition and runtime prompt stage disagree')
    if int(cfg.trainer.max_epochs)!=50:raise ValueError('Expected the recorded50-epoch configuration')
    return OmegaConf.to_container(cfg,resolve=resolve)

def bind_paths(train_json=None,val_json=None,image_root=None,checkpoint=None,bpe=None,output=None):
    values={'SAM3_SPI_TRAIN_JSON':train_json,'SAM3_SPI_VAL_JSON':val_json,
            'SAM3_SPI_IMAGE_ROOT':image_root,'SAM3_SPI_INIT_CHECKPOINT':checkpoint,
            'SAM3_SPI_BPE_PATH':bpe,'SAM3_SPI_OUTPUT_ROOT':output}
    for name,value in values.items():
        if value is not None:os.environ[name]=str(Path(value).expanduser().resolve())
