import unittest
import numpy as np
from evaluation.metrics import score_masks

class MetricTests(unittest.TestCase):
    def test_identical(self):
        a=np.zeros((32,48),bool);a[8:20,10:30]=True;r=score_masks(a,a)
        self.assertEqual(r,{'Dice':1.0,'IoU':1.0,'BF1':1.0,'HD95':0.0})
    def test_empty(self):
        a=np.zeros((32,48),bool);self.assertEqual(score_masks(a,a),{'Dice':0.0,'IoU':0.0,'BF1':0.0,'HD95':0.0})
        b=a.copy();b[4:9,8:15]=True;self.assertEqual(score_masks(a,b)['HD95'],float(np.hypot(31,47)))
    def test_shift(self):
        a=np.zeros((32,48),bool);a[8:20,10:30]=True;b=np.roll(a,6,axis=1);r=score_masks(a,b)
        self.assertLess(r['Dice'],1);self.assertGreater(r['HD95'],0)
    def test_shape_error(self):
        with self.assertRaises(ValueError):score_masks(np.zeros((2,3)),np.zeros((3,2)))
    def test_single_target_evaluation(self):
        import contextlib,io,json,sys,tempfile
        from pathlib import Path
        from unittest.mock import patch
        from pycocotools import mask as coco_mask
        from evaluation.evaluate import main
        mask=np.zeros((12,16),dtype=np.uint8);mask[3:8,4:10]=1
        rle=coco_mask.encode(np.asfortranarray(mask));rle['counts']=rle['counts'].decode()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);gt=root/'gt.json';pred=root/'pred.json';out=root/'metrics.csv'
            gt.write_text(json.dumps({'images':[{'id':1,'height':12,'width':16}],
                'annotations':[{'id':1,'image_id':1,'category_id':2,'segmentation':rle}]}))
            pred.write_text(json.dumps([{'annotation_id':1,'predictions':[{'rle':rle}]}]))
            stream=io.StringIO()
            with patch.object(sys,'argv',['evaluate','--gt-json',str(gt),'--pred-json',str(pred),'--output',str(out)]),contextlib.redirect_stdout(stream):main()
            result=[json.loads(line) for line in stream.getvalue().splitlines()]
            self.assertEqual(result[0],{'target':'OD','N':0,'status':'NO_ANNOTATIONS'})
            self.assertEqual(result[1]['N'],1);self.assertEqual(result[1]['Dice'],1.)
            self.assertNotIn('NaN',stream.getvalue())
if __name__=='__main__':unittest.main()
