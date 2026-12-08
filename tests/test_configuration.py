from pathlib import Path
import unittest
from models.configuration import ROOT,condition_options,load_configuration

class ConfigurationTests(unittest.TestCase):
    def test_six_conditions(self):
        for i in range(6):
            r=condition_options('D'+str(i));self.assertEqual(r['text_type'],2);self.assertEqual(r['bbox'],i>=3)
    def test_supplied_configurations(self):
        files=[p for p in (ROOT/'configs').rglob('*.yaml')]
        self.assertEqual(len(files),32)
        for p in files:self.assertEqual(load_configuration(p)['trainer']['max_epochs'],50)
    def test_provenance_paths_match_inputs(self):
        for path in (ROOT/'configs').rglob('*.yaml'):
            cfg=load_configuration(path)['trainer'];metadata=cfg['checkpoint'].get('checkpoint_role_audit_metadata',{})
            if not metadata:continue
            self.assertEqual(metadata['train_annotation'],cfg['data']['train']['dataset']['datasets'][0]['ann_file'])
            self.assertEqual(metadata['validation_annotation'],cfg['data']['val']['dataset']['datasets'][0]['ann_file'])
            self.assertEqual(metadata['initialization_checkpoint'],cfg['model']['checkpoint_path'])
            self.assertIsNone(metadata['official_test_annotation'])
if __name__=='__main__':unittest.main()
