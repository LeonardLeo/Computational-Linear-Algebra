import unittest
import numpy as np
from scipy.spatial.distance import cdist
from vector_distances import pairwise,nearest,distance_blocks,distance_tiles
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
    def test_tiles_rectangular(self):
        rng=np.random.default_rng(12);x=rng.normal(size=(13,5));y=rng.normal(size=(19,5))
        for metric,ref in [("euclidean","euclidean"),("manhattan","cityblock"),("cosine","cosine")]:
            result=np.empty((13,19));seen=np.zeros((13,19),dtype=int)
            for rs,cs,d in distance_tiles(x,y,metric=metric,block_size=4,reference_block_size=6):
                self.assertLessEqual(d.size,24);result[rs,cs]=d;seen[rs,cs]+=1
            np.testing.assert_array_equal(seen,1)
            np.testing.assert_allclose(result,cdist(x,y,ref),atol=1e-12)
            for k in (1,7,19):
                distances,indices=nearest(x,y,k=k,metric=metric,block_size=4,reference_block_size=3)
                expected=np.argsort(cdist(x,y,ref),axis=1,kind="stable")[:,:k]
                np.testing.assert_array_equal(indices,expected)
                np.testing.assert_allclose(distances,np.take_along_axis(result,indices,axis=1),atol=1e-12)
    def test_ties_across_tiles(self):
        x=np.array([[0.,0.],[1,0],[-1,0],[0,1],[0,-1],[0,0]])
        for b in (1,2,3,20):
            d,i=nearest(x,k=5,block_size=b,reference_block_size=2)
            self.assertEqual(i[0].tolist(),[5,1,2,3,4])
            self.assertTrue(all(j not in row for j,row in enumerate(i)))
            self.assertTrue(np.all(np.diff(d,axis=1)>=0))
    def test_extreme_magnitudes(self):
        for scale in (1e-200,1e200):
            x=np.array([[scale,0],[0,scale]])
            d=pairwise(x)
            np.testing.assert_allclose(d[0,1]/scale,np.sqrt(2),rtol=1e-14)
            np.testing.assert_allclose(pairwise(x,metric="cosine"),[[0,1],[1,0]],atol=1e-14)
        with self.assertRaises(ValueError):pairwise([[1e308],[-1e308]])
        with self.assertRaises(ValueError):pairwise([[0,0],[1,1]],metric="cosine")
    def test_parameter_validation(self):
        for kw in [{"k":True},{"k":0},{"reference_block_size":0},{"block_size":1.5},{"metric":"unknown"}]:
            with self.assertRaises(ValueError):nearest([[1],[2]],**kw)
        with self.assertRaises(ValueError):pairwise([[1]],[[1,2]])
        with self.assertRaises(ValueError):pairwise([[1]],max_output_bytes=0)
        with self.assertRaises(ValueError):nearest([[1]])
    def test_noncontiguous_and_explicit_self(self):
        rng=np.random.default_rng(7)
        x=rng.normal(size=(15,8))[::2,::2]
        original=x.copy()
        for metric,ref in [("euclidean","euclidean"),("manhattan","cityblock"),("cosine","cosine")]:
            expected=cdist(x,x,ref)
            for b,c in [(1,1),(3,5),(30,30)]:
                actual=pairwise(x,metric=metric,block_size=b,reference_block_size=c)
                np.testing.assert_allclose(actual,expected,atol=1e-12)
                np.testing.assert_array_equal(actual.diagonal(),0)
                d,i=nearest(x,x,k=len(x),metric=metric,block_size=b,reference_block_size=c)
                np.testing.assert_array_equal(i[:,0],np.arange(len(x)))
                np.testing.assert_allclose(d,np.take_along_axis(expected,i,axis=1),atol=1e-12)
        np.testing.assert_array_equal(x,original)
    def test_cosine_extremes_and_antipodes(self):
        for scale in [1e-300,1e300]:
            x=np.array([[scale,scale],[-scale,-scale],[scale,-scale]])
            expected=[[0,2,1],[2,0,1],[1,1,0]]
            np.testing.assert_allclose(pairwise(x,metric="cosine",reference_block_size=1),expected,atol=1e-14)
        np.testing.assert_allclose(pairwise([[1e308,1e308],[0,0]])[0,1]/1e308,np.sqrt(2))
if __name__=="__main__":unittest.main()
