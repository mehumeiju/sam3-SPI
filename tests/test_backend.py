"""Small protocol/installer checks; native checks use an explicit verified backend."""
import hashlib,json,os,tempfile,unittest
from pathlib import Path
from sam3_spi_backend import UPSTREAM_COMMIT,VERSION
from sam3_spi_backend.install import apply_operations,verify_backend,_bundle_identity

class InstallationTests(unittest.TestCase):
    def test_patch_anchor_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            apply_operations('unchanged', [{'op':'replace_once','old':'missing','new':'x'}])
    def test_wrong_version_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'sam3_spi_backend.json').write_text(json.dumps({'upstream_commit':'wrong'}))
            with self.assertRaises(ValueError):verify_backend(p)
    def test_changed_file_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'module.py').write_text('changed')
            (p/'sam3_spi_backend.json').write_text(json.dumps({'upstream_commit':UPSTREAM_COMMIT,'compatibility_version':VERSION,'compatibility_sources':_bundle_identity(),'installed_files':{'module.py':hashlib.sha256(b'expected').hexdigest()}}))
            with self.assertRaises(ValueError):verify_backend(p)

@unittest.skipUnless(os.environ.get('SAM3_SPI_BACKEND_ROOT'),'Set the verified backend for native protocol checks')
class BackendProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from models.backend import activate_backend
        activate_backend()
    def test_queries_keep_prompt_and_their_own_boxes(self):
        from sam3.train.data.coco_json_loaders import COCO_FROM_JSON
        prompts={k:['sample-specific'] for k in ['concept','simple_query','complex_query']}
        fallback={k:['fallback'] for k in prompts}
        box=[[.1,.2,.3,.4]]
        data={'images':[{'id':1,'file_name':'not-opened.png','width':20,'height':20,'text_inst_input':fallback}],
              'categories':[{'id':1,'name':'OD'}],
              'annotations':[{'id':7,'image_id':1,'category_id':1,'bbox':[2,4,6,8],'area':48,'iscrowd':0,'segmentation':None}],
              'queries':[{'id':1,'image_id':1,'original_cat_id':1,'object_ids_output':[7],'input_box':box,'input_box_label':[1],'inst_query_text':prompts}]}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'input.json';path.write_text(json.dumps(data))
            q,a=COCO_FROM_JSON(str(path),include_negatives=False).loadQueriesAndAnnotationsFromDatapoint(0)
            self.assertEqual(q[0]['input_box'],box)
            self.assertEqual(q[0]['inst_query_text'],prompts)
            self.assertEqual(q[0]['object_ids_output'],[a[0]['id']])
            data['queries'][0]['input_box']=None;path.write_text(json.dumps(data))
            q,_=COCO_FROM_JSON(str(path),include_negatives=False).loadQueriesAndAnnotationsFromDatapoint(0)
            self.assertIsNone(q[0]['input_box'])
    def test_scalar_selection_strict_improvement_and_file_outputs(self):
        from sam3.train.trainer import Trainer,CheckpointConf
        t=object.__new__(Trainer);t.epoch=0;t.completed_training_epochs=0;t.best_meter_values={};t.checkpoint_role_records={};t.distributed_rank=0;t.validation_event_index=0
        saved=[];t.save_checkpoint=lambda epoch,names:saved.append((epoch,names))
        key='Losses/val_sam3i_datasets_metric_refuge_cup_dice'
        with tempfile.TemporaryDirectory() as d:
            t.checkpoint_conf=CheckpointConf(save_dir=d,save_freq=0,save_best_scalars=[key],primary_best_scalar=key,checkpoint_role_scalars={'primary':key,'cup':key},checkpoint_role_audit_path=str(Path(d)/'roles.json'),validation_metrics_path=str(Path(d)/'metrics.jsonl'))
            t._save_best_scalar_ckpts({key:.8});t._save_best_scalar_ckpts({key:.8});t._save_best_scalar_ckpts({key:.7})
            self.assertEqual(len(saved),1);self.assertEqual(saved[0][1],['checkpoint_best_primary','checkpoint_best_cup'])
            t._save_best_scalar_ckpts({key:.9});self.assertEqual(len(saved),2)
            t._write_checkpoint_role_audit();t._append_validation_metrics({key:.9})
            self.assertTrue((Path(d)/'roles.json').is_file());self.assertTrue((Path(d)/'metrics.jsonl').is_file())
            self.assertFalse(list(Path(d).glob('*.pt')))
    def test_all_config_scientific_fields_and_file_names(self):
        from models.configuration import ROOT,load_configuration
        for p in (ROOT/'configs').rglob('*.yaml'):
            cfg=load_configuration(p)['trainer'];self.assertEqual(cfg['max_epochs'],50)
            for key,suffix in [('checkpoint_role_audit_path','.json'),('validation_metrics_path','.jsonl')]:
                if cfg['checkpoint'].get(key):self.assertTrue(cfg['checkpoint'][key].endswith(suffix))
if __name__=='__main__':unittest.main()
