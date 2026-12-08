# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
# SAM3-I-derived adaptation; see THIRD_PARTY_NOTICES.md and third_party/SAM_LICENSE.
import torch
import torch.nn.functional as F
from sam3.model.data_misc import interpolate
from sam3.train.loss.loss_fns import LossWithWeights

class RefugeSegmentationMetricLoss(LossWithWeights):
    """Native matched-mask OD/OC online metrics; contributes zero training loss."""

    def __init__(self, weight_dict=None, compute_aux=False, disc_category_ids=(1,), cup_category_ids=(2,), threshold=0.5, boundary_kernel=5, eps=1e-06):
        super().__init__(weight_dict or {}, compute_aux, supports_o2m_loss=True)
        self.disc_category_ids = {int(cat_id) for cat_id in disc_category_ids}
        self.cup_category_ids = {int(cat_id) for cat_id in cup_category_ids}
        self.threshold = float(threshold)
        self.boundary_kernel = int(boundary_kernel)
        self.eps = float(eps)
        self.target_keys.extend(['masks', 'is_valid_mask', 'original_category_id'])

    def _zero_losses(self, zero):
        return {'metric_refuge_disc_iou_sum': zero, 'metric_refuge_disc_dice_sum': zero, 'metric_refuge_disc_count': zero, 'metric_refuge_disc_boundary_f1_sum': zero, 'metric_refuge_disc_boundary_f1_count': zero, 'metric_refuge_cup_iou_sum': zero, 'metric_refuge_cup_dice_sum': zero, 'metric_refuge_cup_count': zero, 'metric_refuge_cup_boundary_f1_sum': zero, 'metric_refuge_cup_boundary_f1_count': zero, 'metric_refuge_mean_iou_sum': zero, 'metric_refuge_mean_dice_sum': zero, 'metric_refuge_mean_count': zero}

    def get_loss(self, outputs, targets, indices, num_boxes):
        assert 'pred_masks' in outputs
        device = outputs['pred_masks'].device
        zero = outputs['pred_masks'].sum() * 0.0
        if 'original_category_id' not in targets or targets.get('masks') is None or targets['masks'].numel() == 0:
            return self._zero_losses(zero)
        target_idx = indices[2]
        if target_idx is None:
            target_idx = torch.arange(indices[1].numel(), device=device)
        else:
            target_idx = target_idx.to(device)
        if target_idx.numel() == 0:
            return self._zero_losses(zero)
        src_masks = outputs['pred_masks'][indices[0], indices[1]]
        target_masks = targets['masks'].to(device)[target_idx].float()
        categories = targets['original_category_id'].to(device)[target_idx]
        keep = torch.ones_like(categories, dtype=torch.bool)
        if 'is_valid_mask' in targets and targets['is_valid_mask'] is not None:
            keep &= targets['is_valid_mask'].to(device)[target_idx].bool()
        if keep.sum().item() == 0:
            return self._zero_losses(zero)
        src_masks = src_masks[keep]
        target_masks = target_masks[keep]
        categories = categories[keep]
        if len(src_masks.shape) == 3:
            src_masks = src_masks[:, None]
        if src_masks.dtype == torch.bfloat16:
            src_masks = src_masks.to(dtype=torch.float32)
        logits = interpolate(src_masks.float(), size=target_masks.shape[-2:], mode='bilinear', align_corners=False)[:, 0]
        pred_bin = logits.sigmoid() >= self.threshold
        gt_bin = target_masks >= 0.5
        inter = (pred_bin & gt_bin).flatten(1).sum(dim=1).float()
        pred_area = pred_bin.flatten(1).sum(dim=1).float()
        gt_area = gt_bin.flatten(1).sum(dim=1).float()
        union = pred_area + gt_area - inter
        iou = (inter + self.eps) / (union + self.eps)
        dice = (2.0 * inter + self.eps) / (pred_area + gt_area + self.eps)
        pred_boundary = self._binary_boundary(pred_bin.float())
        gt_boundary = self._binary_boundary(gt_bin.float())
        b_inter = (pred_boundary & gt_boundary).flatten(1).sum(dim=1).float()
        b_pred_sum = pred_boundary.flatten(1).sum(dim=1).float()
        b_gt_sum = gt_boundary.flatten(1).sum(dim=1).float()
        boundary_f1 = (2.0 * b_inter + self.eps) / (b_pred_sum + b_gt_sum + self.eps)
        is_disc = torch.zeros_like(categories, dtype=torch.bool)
        is_cup = torch.zeros_like(categories, dtype=torch.bool)
        for cat_id in self.disc_category_ids:
            is_disc |= categories == cat_id
        for cat_id in self.cup_category_ids:
            is_cup |= categories == cat_id
        losses = self._zero_losses(zero)
        self._fill_category(losses, 'disc', iou, dice, boundary_f1, is_disc, zero)
        self._fill_category(losses, 'cup', iou, dice, boundary_f1, is_cup, zero)
        any_keep = is_disc | is_cup
        if any_keep.sum().item() > 0:
            losses['metric_refuge_mean_iou_sum'] = iou[any_keep].sum()
            losses['metric_refuge_mean_dice_sum'] = dice[any_keep].sum()
            losses['metric_refuge_mean_count'] = any_keep.sum().to(device=device, dtype=torch.float32)
        return losses

    def _binary_boundary(self, masks):
        """Compute binary boundary band via max-pool dilation/erosion."""
        masks = masks[:, None].float()
        kernel = max(3, self.boundary_kernel)
        if kernel % 2 == 0:
            kernel += 1
        pad = kernel // 2
        dilated = F.max_pool2d(masks, kernel_size=kernel, stride=1, padding=pad)
        eroded = 1.0 - F.max_pool2d(1.0 - masks, kernel_size=kernel, stride=1, padding=pad)
        return (dilated - eroded).clamp(0.0, 1.0)[:, 0].bool()

    @staticmethod
    def _fill_category(losses, name, iou, dice, boundary_f1, keep, zero):
        if keep.sum().item() == 0:
            return
        losses[f'metric_refuge_{name}_iou_sum'] = iou[keep].sum()
        losses[f'metric_refuge_{name}_dice_sum'] = dice[keep].sum()
        losses[f'metric_refuge_{name}_count'] = keep.sum().to(device=zero.device, dtype=torch.float32)
        losses[f'metric_refuge_{name}_boundary_f1_sum'] = boundary_f1[keep].sum()
        losses[f'metric_refuge_{name}_boundary_f1_count'] = keep.sum().to(device=zero.device, dtype=torch.float32)
