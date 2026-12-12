import unittest
import numpy as np
import torch
from recsys.collab_v3 import graph,sample_triples,Collaborative
from recsys.eval_v3 import pick,snapshot
from recsys.seq_v3 import SessionTower
class V3Tests(unittest.TestCase):
 def test_normalized_graph(self):
    a=graph(np.array([1,1]),np.array([1,2]),2,3).to_dense();self.assertAlmostEqual(float(a[1,3]),2**-.5,places=6);self.assertEqual(float(a[1,0]),0.)
 def test_negative_availability(self):
    d={'users':np.array([1]),'items':np.array([2]),'timestamps':np.array([10]),'history':np.array([[0,1]]),'first_seen':np.array([999,1,2,3,11])};u,p,n=sample_triples(d,np.array([0]),100,np.random.default_rng(7));self.assertTrue(len(n)>0);self.assertTrue((n==3).all())
 def test_snapshot(self):
    d={'timestamps':np.array([1,2,3]),'items':np.array([1,2,2]),'first_seen':np.array([99,1,2])};np.testing.assert_array_equal(snapshot(d,3)['train_pop'],[0,1,1])
 def test_pick_exclusions(self):
    d={'timestamps':np.array([1,2,3,4]),'users':np.array([1,1,2,3]),'items':np.array([1,2,1,1]),'first_seen':np.array([99,0,0])};self.assertEqual(pick(d,1,5,[1,3],10,'x').tolist(),[2])
 def test_content_cold_embedding(self):
    m=SessionTower(5,3,2).eval();x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]);seen=torch.tensor([False,True,False,False,False]);a=m.item(torch.tensor([2,3]),x,seen);self.assertEqual(a.shape,(2,32));self.assertFalse(torch.allclose(a[0],a[1]))
if __name__=='__main__':unittest.main()
