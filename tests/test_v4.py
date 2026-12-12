import unittest,numpy as np,torch
from recsys.model_v4 import SASRec,full_loss
from recsys.standard_v4 import split,rank
from recsys.fair_v4 import observed
class V4Test(unittest.TestCase):
 def test_finite_loss_and_padding(self):
    m=SASRec(8,4,32,0);h=torch.tensor([[0,0,1,2],[0,0,0,3]]);s=torch.tensor([False,True,True,True,True,True,False,False]);loss=full_loss(m,h,torch.tensor([4,5]),s);loss.backward();self.assertTrue(torch.isfinite(loss));self.assertGreater(float(m.items.weight.grad.norm()),0)
 def test_split_timestamp_ties(self):
    d={'users':np.ones(7,dtype=int),'timestamps':np.array([1,2,3,4,5,5,6])};tr,v,t=split(d);self.assertEqual(v.tolist(),[4]);self.assertEqual(t.tolist(),[6]);self.assertEqual(tr.tolist(),[True,True,True,True,False,False,False])
 def test_observed_history(self):
    d={'users':np.array([1,1,1,1]),'timestamps':np.array([1,2,2,3]),'items':np.array([1,2,3,4])};self.assertEqual(observed(d,np.array([2]),5).indices.tolist(),[1]);self.assertEqual(observed(d,np.array([3]),5).indices.tolist(),[1,2,3])
 def test_rank_excludes_seen_history(self):
    d={'users':np.array([1,1]),'timestamps':np.array([1,2]),'items':np.array([1,2])};p=rank(d,np.array([1]),lambda ix:np.array([[10.,9.,8.,7.]]),np.array([False,True,True,True]),2);self.assertEqual(p.tolist(),[[2,3]])
if __name__=='__main__':unittest.main()
