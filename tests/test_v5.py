import unittest,numpy as np
from recsys.api_v5 import Engine
from recsys.cold_v5 import select
class V5Tests(unittest.TestCase):
 def setUp(self):
    self.e=Engine.__new__(Engine);self.e.seen=np.array([False,True,True,True,False]);self.e.pop=np.array([0,1,5,3,100],dtype='float32');self.e.titles=['','A','B','C','D'];self.e.session=type('S',(),{'run':lambda *args:[np.array([[0,9,8,7,100]],dtype='float32')]})()
 def test_empty_history_fallback(self):
    r=self.e.recommend([],3);self.assertEqual(r['mode'],'popularity');self.assertEqual([x['movie_id'] for x in r['recommendations']],[2,3,1])
 def test_neural_excludes_consumed_and_unseen(self):
    r=self.e.recommend([1,4,500],5);self.assertEqual(r['mode'],'sasrec');self.assertEqual(r['ignored_ids'],[4,500]);self.assertEqual([x['movie_id'] for x in r['recommendations']],[2,3])
 def test_cold_selection_strict(self):
    d={'users':np.array([1,1,2,3]),'items':np.array([1,2,2,3]),'timestamps':np.array([1,3,4,5]),'first_seen':np.array([99,1,2,5]),'counts':np.array([0,1,1,1])};out=select(d,2,6,np.array([False,False,True,True]),[2],10,'x');self.assertEqual(out.tolist(),[1])
if __name__=='__main__':unittest.main()
