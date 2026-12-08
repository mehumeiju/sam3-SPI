# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved.
# SAM3-I-derived fundus adaptation, published with author permission.
# Not covered by the project MIT grant; see THIRD_PARTY_NOTICES.md.
"""Direct Adapter1 semantic selection using the pinned native image model."""
import random
from sam3.model.sam3_image import Sam3Image
from sam3.model.model_misc import SAM3Output
from sam3.model.geometry_encoders import Prompt

STAGES = {
    'adapter_concept': 'concept',
    'adapter_simple': 'simple_query',
    'adapter_complex': 'complex_query',
}

class Sam3ImagePromptAblation(Sam3Image):
    def load_state_dict(self, state_dict, strict=True, assign=False):
        # All model tensors must load, even though the upstream builder requests
        # strict=False after its name/shape filtering.
        return super().load_state_dict(state_dict, strict=True, assign=assign)

    def forward(self, input, inst_stage=None, is_two=False):
        stage = inst_stage or self.inst_stage
        if stage not in STAGES:
            raise ValueError('Expected a direct Concept, Simple or Complex stage')
        if is_two:
            raise ValueError('The direct route does not use a second branch')
        device = self.device
        backbone_out = {'img_batch_all_stages': input.img_batch}
        backbone_out.update(self.backbone.forward_image(input.img_batch))
        if len(input.find_inputs) != 1:
            raise ValueError('The image configuration expects one find stage')
        captions = [random.choice(text[STAGES[stage]]) for text in input.find_text_batch]
        backbone_out.update(self.backbone.forward_text(captions=captions, text_type=2, device=device))
        find_input = input.find_inputs[0]
        find_target = input.find_targets[0]
        if find_input.input_points is not None and find_input.input_points.numel() > 0:
            raise ValueError('Point prompts are outside the supplied D0-D5 protocol')
        geometry = Prompt(box_embeddings=find_input.input_boxes,
                          box_mask=find_input.input_boxes_mask,
                          box_labels=find_input.input_boxes_label)
        steps = 0 if self.training else self.num_interactive_steps_val
        stage_outputs = []
        for step in range(steps + 1):
            if step:
                geometry, _ = self.interactive_prompt_sampler.sample(
                    geo_prompt=geometry, find_target=find_target,
                    previous_out=stage_outputs[-1])
            stage_outputs.append(self.forward_grounding(
                backbone_out=backbone_out, find_input=find_input,
                find_target=find_target, geometric_prompt=geometry.clone(), text_type=2))
        outputs = SAM3Output(iter_mode=SAM3Output.IterMode.LAST_STEP_PER_STAGE)
        outputs.append(stage_outputs)
        return outputs
