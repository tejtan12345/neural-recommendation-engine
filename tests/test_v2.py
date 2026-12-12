import unittest
import numpy as np
import torch
from recsys.model_v2 import SequentialTower,loss
from recsys.eval_v2 import ci_pair,score_rank

class V2Tests(unittest.TestCase):
    def test_causal_attention_prefix(self):
        torch.manual_seed(5);m=SequentialTower(10,20,4,sequence=True).eval();a=torch.randn(2,10,64);b=a.clone();b[:,7:]+=10
        with torch.no_grad():x=m.encoder(a,mask=m.causal);y=m.encoder(b,mask=m.causal)
        torch.testing.assert_close(x[:,:7],y[:,:7]);self.assertFalse(torch.allclose(x[:,7:],y[:,7:]))
    def test_cold_user_embedding_and_output(self):
        m=SequentialTower(10,20,4).eval();h=torch.tensor([[0,0,0,0,0,0,1,2,3,4],[0,0,0,0,0,0,1,2,3,4]]);q=m.user(torch.zeros(2,dtype=torch.long),h,torch.zeros(2,10,384),h.bool(),torch.tensor([4,4]));self.assertTrue(torch.isfinite(q).all());torch.testing.assert_close(q.norm(dim=1),torch.ones(2));torch.testing.assert_close(q[0],q[1])
    def test_hard_negatives_masked(self):
        u=torch.eye(2);target=torch.tensor([1,2]);h=torch.tensor([[2],[1]]);v=u.clone();hard=torch.stack([u,u]);invalid=torch.zeros(2,2,dtype=torch.bool);valid=~invalid
        self.assertAlmostEqual(float(loss(u,v,target,h,hard,invalid)),0.0);self.assertGreater(float(loss(u,v,target,h,hard,valid)),0.1)
    def test_duplicate_targets_masked(self):
        u=torch.ones(3,2);t=torch.tensor([1,1,1]);h=torch.zeros(3,10,dtype=torch.long);self.assertAlmostEqual(float(loss(u,u,t,h)),0.)
    def test_bootstrap_paired_identity(self):
        p=np.tile(np.arange(1,11),(10,1));t=np.arange(1,11);out=ci_pair(p,p,t);self.assertEqual(out['delta_ndcg10'],0.);self.assertEqual(out['paired_bootstrap95'],[0.,0.])
    def test_item_dropout_unknown_is_metadata_only(self):
        m=SequentialTower(5,10,4,id_dropout=1.).train();m.item_net.eval();q=m.item(torch.tensor([1,2]),torch.tensor([1,1]),torch.zeros(2,384),torch.zeros(2,2));torch.testing.assert_close(q[0],q[1])
if __name__=='__main__':unittest.main()
