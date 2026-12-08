# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved.
# SAM3-I-derived fundus compatibility; see THIRD_PARTY_NOTICES.md.
"""Configuration/checkpoint bridge; inherit native forward, backward and AdamW."""
import json
import logging
import math
import os
from dataclasses import dataclass,field
from typing import Optional,Dict,Any
from iopath.common.file_io import g_pathmgr
from sam3.train.trainer import _UpstreamTrainer, _UpstreamCheckpointConf
from sam3.train.utils.train_utils import makedir

@dataclass
class CheckpointConf(_UpstreamCheckpointConf):
    save_best_scalars: Optional[list] = None
    save_best_scalar_modes: Dict[str,str] = field(default_factory=dict)
    primary_best_scalar: Optional[str] = None
    checkpoint_role_scalars: Dict[str,str] = field(default_factory=dict)
    checkpoint_role_audit_path: Optional[str] = None
    checkpoint_role_audit_metadata: Dict[str,Any] = field(default_factory=dict)
    validation_metrics_path: Optional[str] = None

class Trainer(_UpstreamTrainer):
    def __init__(self, *, early_stopping=None, use_amp=None,
                 save_every_n_epoch=None, keep_checkpoint_max=None,
                 save_best_only=False, log_tensorboard=None,
                 log_loss_every_step=None, **kwargs):
        if early_stopping and early_stopping.get('enabled',False):
            raise ValueError('Supplied D0-D5 configurations disable early stopping')
        if save_every_n_epoch is not None or keep_checkpoint_max is not None or save_best_only:
            raise ValueError('Unsupported checkpoint policy; use the supplied canonical configuration')
        if kwargs.get('inst_stage') not in ('adapter_concept','adapter_simple','adapter_complex'):
            raise ValueError('Expected a direct D0-D5 stage')
        # Convert the two native option aliases without changing their values.
        if use_amp is not None:
            kwargs['optim']['amp']['enabled']=bool(use_amp)
        if log_tensorboard is not None and kwargs['logging'].get('tensorboard_writer') is not None:
            kwargs['logging']['tensorboard_writer']['should_log']=bool(log_tensorboard)
        if log_loss_every_step is not None:
            kwargs['logging']['log_scalar_frequency']=log_loss_every_step
        self.checkpoint_role_records={}
        self.latest_val_outputs=None
        self.validation_event_index=0
        self.completed_training_epochs=0
        super().__init__(**kwargs)

    def run(self):
        if self.epoch >= self.max_epochs:
            logging.info('Requested training epochs are already complete')
            return
        return super().run()

    def train_epoch(self, loader):
        result=super().train_epoch(loader)
        self.completed_training_epochs=self.epoch+1
        self._add_refuge_segmentation_metric_ratios(result)
        self._save_best_scalar_ckpts(result)
        return result

    def val_epoch(self, loader, phase):
        result=super().val_epoch(loader,phase)
        self._add_refuge_segmentation_metric_ratios(result)
        result.update(self._get_trainer_state(phase))
        self.latest_val_outputs={k:self._json_scalar(v) for k,v in result.items()}
        self._append_validation_metrics(self.latest_val_outputs)
        self._save_best_scalar_ckpts(result)
        self._write_checkpoint_role_audit()
        return result

    def run_train(self):
        # Keep the native initial validation plus epochs 1..49 candidate window.
        # The original loop leaves epoch at max_epochs-1 when it finishes.
        super().run_train()
        if self.completed_training_epochs >= self.max_epochs:
            self._record_final_checkpoint()
            self.save_checkpoint(self.max_epochs,['checkpoint_final'])
            self._write_checkpoint_role_audit()

    def _get_trainer_state(self, phase):
        result=super()._get_trainer_state(phase)
        result['Trainer/completed_training_epochs']=self.completed_training_epochs
        if getattr(self,'optim',None) is not None:
            groups=self.optim.optimizer.param_groups
            if groups:result['Trainer/learning_rate']=float(groups[0]['lr'])
        return result

    def _extra_loss_meter_weight(self, key, batch_size):
        if 'metric_refuge_' in key and (key.endswith('_sum') or key.endswith('_count')):
            return 1
        return batch_size
    @staticmethod
    def _to_float_scalar(value):
        if hasattr(value, 'item'):
            value = value.item()
        return float(value)
    @classmethod
    def _json_scalar(cls, value):
        if isinstance(value, (str, bool, int)) or value is None:
            return value
        try:
            return cls._to_float_scalar(value)
        except (TypeError, ValueError):
            return value
    def _add_refuge_segmentation_metric_ratios(self, out_dict):
        for key in list(out_dict.keys()):
            if 'metric_refuge_' not in key:
                continue
            for metric_name in ('iou', 'dice', 'boundary_f1'):
                suffix = f'_{metric_name}_sum'
                if not key.endswith(suffix):
                    continue
                count_key = key[:-len('_sum')] + '_count' if metric_name == 'boundary_f1' else key[:-len(suffix)] + '_count'
                if count_key not in out_dict:
                    continue
                count = self._to_float_scalar(out_dict[count_key])
                if count <= 0:
                    continue
                out_dict[key[:-len('_sum')]] = self._to_float_scalar(out_dict[key]) / count
        for key in list(out_dict.keys()):
            marker = 'metric_refuge_mean_iou'
            if not key.endswith(marker):
                continue
            prefix = key[:-len(marker)]
            dice_key = prefix + 'metric_refuge_mean_dice'
            if dice_key not in out_dict:
                continue
            out_dict[prefix + 'metric_refuge_primary_score'] = 0.7 * self._to_float_scalar(out_dict[key]) + 0.3 * self._to_float_scalar(out_dict[dice_key])
    def _scalar_mode(self, key):
        modes = self.checkpoint_conf.save_best_scalar_modes or {}
        if key in modes:
            return modes[key]
        low_key = key.lower()
        return 'min' if low_key.endswith('loss') or '/loss' in low_key else 'max'
    def _is_better_scalar(self, value, best_value, key):
        mode = self._scalar_mode(key)
        if mode == 'min':
            return value < best_value
        if mode == 'max':
            return value > best_value
        raise ValueError(f'Unknown best scalar mode for {key}: {mode}')
    @staticmethod
    def _sanitize_checkpoint_key(key):
        sanitized = ''.join((ch if ch.isalnum() else '_' for ch in key))
        while '__' in sanitized:
            sanitized = sanitized.replace('__', '_')
        return sanitized.strip('_')[:180]
    def _save_best_scalar_ckpts(self, out_dict):
        scalar_keys = self.checkpoint_conf.save_best_scalars or []
        if not scalar_keys:
            return
        checkpoint_names = []
        role_scalars = self.checkpoint_conf.checkpoint_role_scalars or {}
        scalar_roles = {}
        for (role, scalar_key) in role_scalars.items():
            scalar_roles.setdefault(scalar_key, []).append(role)
        for key in scalar_keys:
            if key not in out_dict:
                continue
            value = self._to_float_scalar(out_dict[key])
            if not math.isfinite(value):
                logging.warning(f'Best scalar {key} is not finite: {value}')
                continue
            best_key = f'BestScalar/{key}'
            previous = self.best_meter_values.get(best_key)
            if previous is not None and (not self._is_better_scalar(value, float(previous), key)):
                continue
            self.best_meter_values[best_key] = value
            self.best_meter_values[f'{best_key}/epoch'] = self.epoch + 1
            roles = scalar_roles.get(key, [])
            if roles:
                for role in roles:
                    checkpoint_names.append(f'checkpoint_best_{role}')
                    self._record_checkpoint_role(role, key, value, out_dict)
            else:
                checkpoint_names.append('checkpoint_best_' + self._sanitize_checkpoint_key(key))
                if key == self.checkpoint_conf.primary_best_scalar:
                    checkpoint_names.append('checkpoint_best_primary')
        if checkpoint_names:
            checkpoint_names = list(dict.fromkeys(checkpoint_names))
            self.save_checkpoint(self.epoch + 1, checkpoint_names)
    def _validation_metric_snapshot(self, out_dict):
        prefix = 'Losses/val_sam3i_datasets_'
        metric_names = ('metric_refuge_disc_iou', 'metric_refuge_disc_dice', 'metric_refuge_disc_boundary_f1', 'metric_refuge_cup_iou', 'metric_refuge_cup_dice', 'metric_refuge_cup_boundary_f1', 'metric_refuge_mean_iou', 'metric_refuge_mean_dice', 'metric_refuge_primary_score')
        snapshot = {}
        for name in metric_names:
            key = prefix + name
            if key in out_dict:
                snapshot[name.removeprefix('metric_refuge_')] = self._json_scalar(out_dict[key])
        loss_key = 'Losses/val_sam3i_datasets_loss'
        if loss_key in out_dict:
            snapshot['validation_loss'] = self._json_scalar(out_dict[loss_key])
        for (key, value) in out_dict.items():
            if key == 'Trainer/learning_rate':
                snapshot[key.removeprefix('Trainer/')] = self._json_scalar(value)
        return snapshot
    def _record_checkpoint_role(self, role, scalar_key, scalar_value, out_dict):
        checkpoint_path = os.path.join(self.checkpoint_conf.save_dir, f'checkpoint_best_{role}.pt')
        self.checkpoint_role_records[role] = {'role': role, 'validation_epoch_zero_based': int(self.epoch), 'checkpoint_epoch': int(self.epoch + 1), 'completed_training_epochs': int(self.completed_training_epochs), 'selection_scalar': scalar_key, 'selection_value': float(scalar_value), 'validation_metrics': self._validation_metric_snapshot(out_dict), 'checkpoint_path': checkpoint_path}
    def _record_final_checkpoint(self, val_outs=None):
        source = val_outs or self.latest_val_outputs or {}
        self.checkpoint_role_records['final'] = {'role': 'final', 'validation_epoch_zero_based': int(self.epoch), 'checkpoint_epoch': int(self.epoch + 1), 'completed_training_epochs': int(self.completed_training_epochs), 'selection_scalar': None, 'selection_value': None, 'validation_metrics': self._validation_metric_snapshot(source), 'checkpoint_path': os.path.join(self.checkpoint_conf.save_dir, 'checkpoint_final.pt')}
    def _write_checkpoint_role_audit(self):
        audit_path = self.checkpoint_conf.checkpoint_role_audit_path
        if not audit_path or self.distributed_rank != 0:
            return
        payload = {**(self.checkpoint_conf.checkpoint_role_audit_metadata or {}), 'role_definitions': dict(self.checkpoint_conf.checkpoint_role_scalars or {}), 'roles': self.checkpoint_role_records, 'online_validation_only': True, 'official_test_used_for_selection': False}
        parent = os.path.dirname(audit_path)
        if parent:
            makedir(parent)
        tmp_path = f'{audit_path}.tmp'
        with g_pathmgr.open(tmp_path, 'w') as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + '\n')
        if g_pathmgr.exists(audit_path):
            g_pathmgr.rm(audit_path)
        success = g_pathmgr.mv(tmp_path, audit_path)
        assert success
    def _append_validation_metrics(self, out_dict):
        metrics_path = self.checkpoint_conf.validation_metrics_path
        if not metrics_path or self.distributed_rank != 0:
            return
        parent = os.path.dirname(metrics_path)
        if parent:
            makedir(parent)
        record = {'validation_event_index': int(self.validation_event_index), 'completed_training_epochs': int(self.completed_training_epochs), **out_dict}
        with g_pathmgr.open(metrics_path, 'a') as handle:
            handle.write(json.dumps(record, sort_keys=True) + '\n')
        self.validation_event_index += 1
