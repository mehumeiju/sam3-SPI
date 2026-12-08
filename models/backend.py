"""Access a separately obtained compatible SAM3-I implementation."""
import importlib
import os
import sys
from pathlib import Path

def activate_backend(root=None):
    requested = root or os.environ.get('SAM3_SPI_BACKEND_ROOT')
    if requested is None:
        raise ValueError('Set SAM3_SPI_BACKEND_ROOT to a verified public compatibility installation')
    from sam3_spi_backend.install import verify_backend
    base = Path(requested).expanduser().resolve()
    verify_backend(base)
    package_parent = base / 'sam3'
    existing = sys.modules.get('sam3')
    if existing is not None and not Path(existing.__file__).resolve().is_relative_to(base):
        raise RuntimeError('A different backend was imported before the verified installation')
    if str(package_parent) not in sys.path:sys.path.insert(0,str(package_parent))
    backend = importlib.import_module('sam3')
    if not Path(backend.__file__).resolve().is_relative_to(base):
        raise RuntimeError('Backend module origin mismatch')
    return backend

def build_model(checkpoint, bpe_path, condition, backend_root=None):
    from models.configuration import condition_options
    activate_backend(backend_root)
    builder = importlib.import_module('sam3.model.prompt_ablation.model_builder_prompt_ablation')
    options = condition_options(condition)
    return builder.build_sam3_image_model_prompt_ablation(
        bpe_path=str(bpe_path), checkpoint_path=str(checkpoint), eval_mode=True,
        inst_stage=options['stage'], enable_segmentation=True,
        adapter_config={'adapter_dim':64,'adapter_heads':4,'adapter_scale':1.0},
        copy_adapter=False)
