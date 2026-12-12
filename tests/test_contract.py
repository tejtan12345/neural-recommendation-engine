import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient
from recsys.data import build_history,cutoffs,stable_selection
from recsys.evaluate import top_candidates,metrics
from recsys.model import TwoTower,contrastive_loss
from recsys.ranking import rrf,rolling,DAY
from recsys.feature_store import TemporalIndex
from recsys.api import app

class Contract(unittest.TestCase):
    def setUp(self):
        self.events=pd.DataFrame({'user':[1,1,1,1,2,2],'item':[1,2,3,4,5,6],'timestamp':[1,2,2,3,2,5]})
    def test_history_strict_ties(self):
        h,c=build_history(self.events,3);self.assertEqual(h[1].tolist(),[0,0,1]);self.assertEqual(h[2].tolist(),[0,0,1]);self.assertEqual(h[3].tolist(),[1,2,3]);self.assertEqual(c.tolist(),[0,1,1,3,0,1])
    def test_global_windows(self):
        t=np.arange(100);c=cutoffs(t);s=np.searchsorted(c,t,side='right');self.assertEqual(c,[70,80,90]);self.assertTrue(all(t[s==i].max()<t[s==i+1].min() for i in range(3)))
    def test_hash_selection(self):
        u=np.arange(20);i=u+50;t=u+100;idx=np.arange(20);a=stable_selection(idx,u,i,t,4,'fixed');b=stable_selection(idx[::-1],u,i,t,4,'fixed');np.testing.assert_array_equal(a,b)
    def test_future_and_seen_filter(self):
        d={'users':np.array([1,1]),'items':np.array([1,2]),'timestamps':np.array([1,3]),'first_seen':np.array([999,1,2,3,1])};ids,_=top_candidates([[99,98,3,97,1]],np.array([1]),d,4);self.assertEqual(ids.tolist(),[[2,4,0,0]])
    def test_metrics(self):
        m=metrics([[1,2,3],[2,5,4],[3,4,5]],[1,5,6],np.array([False,True,True]));self.assertAlmostEqual(m['all']['recall@10'],2/3);self.assertAlmostEqual(m['all']['mrr@10'],.5);self.assertEqual(m['cold_items']['n'],2)
    def test_rrf(self):
        a=np.array([[1,2,3,0]]);b=np.array([[2,4,1,0]]);p=rrf(a,b,limit=4);self.assertEqual(p[0,0],2);self.assertEqual(set(p[0]),{1,2,3,4})
    def test_duplicate_negative_mask(self):
        u=torch.tensor([[1.,0.],[1.,0.]]);v=u.clone();t=torch.tensor([7,7]);h=torch.zeros((2,3),dtype=torch.long);loss=contrastive_loss(u,v,t,h,torch.zeros(2));self.assertAlmostEqual(float(loss),0.)
    def test_known_positive_mask(self):
        u=torch.eye(2);t=torch.tensor([1,2]);h=torch.tensor([[2],[1]]);self.assertAlmostEqual(float(contrastive_loss(u,u,t,h,torch.zeros(2))),0.)
    def test_two_tower_norm(self):
        m=TwoTower(8,9,3).eval();h=torch.ones((2,10),dtype=torch.long);u=m.user(torch.tensor([1,2]),h,torch.zeros((2,10,384)),h.bool(),torch.tensor([10,10]));v=m.item(torch.tensor([1,2]),torch.tensor([1,2]),torch.zeros((2,384)),torch.zeros((2,2)));self.assertEqual(u.shape,(2,64));torch.testing.assert_close(u.norm(dim=1),torch.ones(2));torch.testing.assert_close(v.norm(dim=1),torch.ones(2))
    def test_id_dropout_metadata(self):
        m=TwoTower(5,8,3,id_dropout=1.).train();m.item_net.eval();cat=torch.tensor([1,1]);text=torch.zeros((2,384));price=torch.zeros((2,2));v=m.item(torch.tensor([1,2]),cat,text,price);torch.testing.assert_close(v[0],v[1]);
    def test_rolling_strict(self):
        d={'timestamps':np.array([DAY,2*DAY,2*DAY,3*DAY]),'items':np.array([2,2,3,2]),'users':np.array([1,1,2,2]),'first_seen':np.full(120,0,dtype=np.int64),'train_pop':np.zeros(120)};rows=np.array([1,2,3]);ids=np.array([[2,3],[2,3],[2,3]]);counts=rolling(d,rows,ids);np.testing.assert_allclose(counts[:,:,0],np.log1p([[1,0],[1,0],[2,1]]));index=TemporalIndex(d,rows);np.testing.assert_allclose(index.counts(ids[0],2*DAY),counts[0]);
    def test_api_contract(self):
        class Stub:
            titles=['','demo'];allowed={1}
            def recommend(self,row,k):return {'recommendations':[{'item_id':3,'title':'demo'}]}
        with patch('recsys.api.resources',return_value=Stub()):
            c=TestClient(app);self.assertEqual(c.get('/health').status_code,200);self.assertEqual(c.post('/recommend',json={'event_index':1}).status_code,200);self.assertEqual(c.post('/recommend',json={'event_index':99}).status_code,404);self.assertEqual(c.post('/recommend',json={'event_index':1,'k':99}).status_code,422)
if __name__=='__main__':unittest.main()
