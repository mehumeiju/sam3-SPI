import unittest
import torch
from models.adapter1 import Adapter1,DirectTextBlock

class AdapterTests(unittest.TestCase):
    def test_identity_initialization(self):
        adapter=Adapter1(32,8,4).double().eval();x=torch.randn(2,5,32,dtype=torch.float64)
        self.assertTrue(torch.equal(x,adapter(x)))
    def test_direct_block_gradients(self):
        block=DirectTextBlock(32,4,8,4).double().eval();x=torch.randn(2,5,32,dtype=torch.float64,requires_grad=True)
        y=block(x);self.assertEqual(y.shape,x.shape);y.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all());self.assertIsNotNone(block.adapter1.norm1.weight.grad)
    def test_route(self):
        with self.assertRaises(ValueError):DirectTextBlock(32,4)(torch.zeros(1,2,32),text_type=0)
if __name__=='__main__':unittest.main()
