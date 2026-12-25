import unittest
import numpy as np
from verify_model import threshold,head_motion,stats,scores
from verify_judge import prefix
from readout import kernel,regress


class CheckVerification(unittest.TestCase):
    def test_history(self):
        ticks=np.arange(10,120,10)
        np.testing.assert_array_equal(prefix(ticks,ticks,80),np.arange(10,80,10))
        self.assertEqual(prefix(ticks,ticks,81)[-1],80)
        with self.assertRaises(ValueError):
            prefix(ticks,ticks,10)

    def test_threshold(self):
        y=np.arange(22)<20
        x=np.arange(22)
        self.assertEqual(threshold(x,y,"retain95"),1)
        self.assertEqual(threshold(x,y,"balanced"),0)
        self.assertEqual(threshold(np.array([1.,0.]),np.array([True,False]),"balanced"),1)
        self.assertEqual(threshold(np.ones(22),y,"balanced"),1)

    def test_local_motion(self):
        x=np.ones((2,3,3,32,32))*4.
        x[0,1,0,:2,:2]+=50.
        x[1,2,0,:2,:2]+=100.
        v=head_motion(x)
        np.testing.assert_array_equal(v["head_late"],[-50,0])
        np.testing.assert_array_equal(v["head_growth"],[-4,0])

    def test_categories(self):
        s=stats(np.array([0,0,0,1],bool),np.array([0,1,0,1],bool),np.array([1,0,0,1],bool))
        self.assertTrue(all(s[k]==1 for k in ("caught_loss","caught_incomplete","rejected_settled")))

    def test_no_label_or_time_leak(self):
        rng=np.random.default_rng(7)
        n=12
        obs=rng.normal(size=(4,n,15))
        y=rng.random(n)>.5
        fit=np.arange(n)<6
        motion=rng.random((n,3,3,32,32))
        def get():
            x=obs.reshape(n*4,-1)
            return scores((x@x.T).reshape(4,n,4,n),motion,None,np.ones(n),fit,y)
        s=get()
        k=kernel(np.vstack([obs[0],obs[2]]),np.r_[fit,np.zeros(n,bool)])
        ref=regress(k,np.r_[fit,np.zeros(n,bool)],y[fit].astype(float))
        np.testing.assert_allclose(s["fixed_10"],ref[n:])
        y[~fit]=~y[~fit]
        for k,v in get().items():
            np.testing.assert_array_equal(v,s[k])
        obs[3]+=100.
        motion[:,2]+=100.
        for k,v in get().items():
            if not k.endswith("_20"):
                np.testing.assert_array_equal(v,s[k])


if __name__=="__main__":
    unittest.main()
