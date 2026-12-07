import unittest
import numpy as np
from scipy.spatial.distance import cdist
from vector_distances import pairwise,nearest,distance_blocks
class Tests(unittest.TestCase):
    def test_reference(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(31,7));y=rng.normal(size=(11,7))
        for a,b in [("euclidean","euclidean"),("manhattan","cityblock"),("cosine","cosine")]:
            np.testing.assert_allclose(pairwise(x,y,metric=a,block_size=3),cdist(x,y,b),atol=1e-12)
    def test_self_and_ties(self):
        x=np.array([[1,0],[0,1],[0,-1],[1,0]])
        d,i=nearest(x,k=3,block_size=1)
        self.assertEqual(i[0].tolist(),[3,1,2]);self.assertEqual(d[0,0],0)
        self.assertTrue(all(a not in row for a,row in enumerate(i)))
    def test_large_offset(self):
        x=np.array([[1e12,1e12],[1e12+1,1e12]])
        np.testing.assert_allclose(pairwise(x),[[0,1],[1,0]])
    def test_guards(self):
        for x in [[],[[np.nan]],[[np.inf]]]:
            with self.assertRaises(ValueError):pairwise(x)
        with self.assertRaises(MemoryError):pairwise([[1],[2]],max_output_bytes=8)
        with self.assertRaises(ValueError):pairwise([[0]],metric="cosine")
    def test_block_coverage(self):
        x=np.arange(21).reshape(7,3);parts=list(distance_blocks(x,block_size=3))
        self.assertEqual([d.shape[0] for _,d in parts],[3,3,1])
if __name__=="__main__":unittest.main()
