from pathlib import Path
import json,tempfile,unittest
import numpy as np
from datasets.common import load_reference_templates,new_document,append_category_record,make_nobox_document
from datasets.loader import load_document,require_disjoint
from models.configuration import ROOT

class DataTests(unittest.TestCase):
    def test_schema_and_prompts(self):
        for dataset in ['refuge','rim','gs1']:
            templates=load_reference_templates(ROOT/'prompts'/(dataset+'.json'))
            document=new_document('Synthetic schema check')
            mask=np.zeros((24,32),bool);mask[5:18,7:25]=True
            for cat in [1,2]:append_category_record(document,logical_id=cat,file_name='train.png',width=32,height=24,category_id=cat,mask=mask,templates=templates)
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'data.json'
                for i in range(6):
                    p.write_text(json.dumps(document if i>=3 else make_nobox_document(document)))
                    self.assertEqual(len(load_document(p,'D'+str(i))['queries']),2)
    def test_split_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/'a.json';b=Path(tmp)/'b.json'
            a.write_text(json.dumps(['synthetic.png']));b.write_text(json.dumps(['synthetic.png']))
            with self.assertRaises(ValueError):require_disjoint(a,b)
if __name__=='__main__':unittest.main()
