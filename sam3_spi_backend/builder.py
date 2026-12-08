# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved.
# SAM3-I-derived fundus adaptation; see THIRD_PARTY_NOTICES.md.
"""Build the direct fundus model from the fixed public architecture helpers."""
from pathlib import Path
import torch
from sam3 import model_builder as native
from sam3.train.matcher import BinaryHungarianMatcherV2
from sam3_spi_backend.model import Sam3ImagePromptAblation, STAGES

def build_sam3_image_model_prompt_ablation(
        bpe_path, checkpoint_path, device=None, eval_mode=True,
        inst_stage='adapter_simple', enable_segmentation=True,
        adapter_config=None, copy_adapter=False, **kwargs):
    if kwargs:
        raise TypeError('Unsupported model options: ' + ', '.join(sorted(kwargs)))
    if inst_stage not in STAGES:
        raise ValueError('Only the direct D0-D5 semantic routes are supported')
    if copy_adapter:
        raise ValueError('Recorded configurations require copy_adapter=False')
    if not Path(checkpoint_path).is_file() or not Path(bpe_path).is_file():
        raise FileNotFoundError('Supply the matching initialization/selected checkpoint and vocabulary')
    adapter_config = adapter_config or {'adapter_dim':64,'adapter_heads':4,'adapter_scale':1.0}
    cfg = native.ModelConfig(
        device=device or ('cuda' if torch.cuda.is_available() else 'cpu'),
        eval_mode=eval_mode, compile=False, enable_segmentation=enable_segmentation,
        enable_inst_interactivity=False, inst_stage=inst_stage,
        adapter_config=native.AdapterConfig(**adapter_config),
        checkpoint_path=str(checkpoint_path), load_from_hf=False,
        bpe_path=str(bpe_path), strict_freeze=True, copy_adapter=False,
        share_mlp_params=False, use_margin_loss=False, use_infonce_loss=False)
    cfg.strict_freeze = cfg.need_strict_freeze
    vision = native._create_vision_backbone(compile_mode=cfg.compile_mode, enable_inst_interactivity=False)
    text = native._create_text_encoder(str(bpe_path), inst_stage, cfg.adapter_dict)
    model = Sam3ImagePromptAblation(
        backbone=native._create_vl_backbone(vision, text),
        transformer=native._create_sam3_transformer(adapter_config=cfg.adapter_dict),
        input_geometry_encoder=native._create_geometry_encoder(),
        segmentation_head=native._create_segmentation_head(cfg.compile_mode) if enable_segmentation else None,
        num_feature_levels=1, o2m_mask_predict=True,
        dot_prod_scoring=native._create_dot_product_scoring(),
        use_instance_query=False, multimask_output=True,
        inst_interactive_predictor=None, inst_stage=inst_stage,
        matcher=BinaryHungarianMatcherV2(focal=True,cost_class=2.0,cost_bbox=5.0,
            cost_giou=2.0,alpha=0.25,gamma=2,stable=False),
        share_mlp_params=False, use_margin_loss=False, use_infonce_loss=False)
    native.load_checkpoint(model, cfg)
    model.to(cfg.device)
    if eval_mode:
        model.eval()
    return model
