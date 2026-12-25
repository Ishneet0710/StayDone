import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from camera_verifier import CameraVerifier
from camera_eval import project
from stream_eval import trigger
from cross_report import summarize
from cases import HERE


class TestCamera(unittest.TestCase):
    def setUp(self):
        self.generator=np.random.default_rng(12)
        self.before=self.generator.normal(size=(50,256,3))
        self.after=self.generator.normal(size=(50,256,3))
        self.ref=np.arange(5)
        self.cal=self.after[5:14]

    def train(self):
        return CameraVerifier.fit(self.before[self.ref],self.after[self.ref],self.cal)

    def test_equivalent_fit(self):
        detector=self.train()
        x=np.vstack([self.before,self.after]).transpose(1,0,2)
        s,chosen=project(x@x.transpose(0,2,1),self.ref)
        np.testing.assert_array_equal(detector.patches,chosen)
        np.testing.assert_allclose(detector.score(self.before),s["final"][1],atol=1.e-11)
        np.testing.assert_allclose(detector.score(self.after),s["final"][0],atol=1.e-11)
        self.assertEqual(len(detector.patches),12)
        self.assertAlmostEqual(detector.cutoff,s["final"][0][5:14].min())

    def test_no_test_dependence(self):
        d=self.train()
        self.after[14:]+=50
        d2=self.train()
        np.testing.assert_array_equal(d.patches,d2.patches)
        np.testing.assert_array_equal(d.weights,d2.weights)
        self.assertEqual(d.cutoff,d2.cutoff)

    def test_stream(self):
        d=self.train()
        x=self.after[[1,25,3,22,38,2,3,19]]
        v=d.score(x)
        out=[d.step(t)[1] for t in x]
        self.assertFalse(out[0])
        self.assertEqual(out[1:],list((v[1:]>=d.cutoff)&(v[:-1]>=d.cutoff)))
        self.assertEqual(trigger(v,d.cutoff,2)[0],out.index(True) if any(out) else None)
        d.reset()
        self.assertFalse(d.step(self.after[5])[1])

    def test_stop_and_reversal(self):
        self.assertEqual(trigger([.1,.4,.5,.1,.5,.7],.4,2),(2,False))
        self.assertEqual(trigger([.1,.5,.7],.4,2),(2,True))
        self.assertEqual(trigger([.6,.5],.4,3),(None,False))
        self.assertEqual(trigger([.9,.2,.6],.4,2),(None,False))

    def test_save_load(self):
        d=self.train()
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"model.npz"
            d.save(f)
            z=CameraVerifier.load(f)
            np.testing.assert_allclose(d.score(self.after),z.score(self.after))
            self.assertEqual(d.cutoff,z.cutoff)

    def test_nonfinite(self):
        d=self.train()
        with self.assertRaises(ValueError):
            d.step(np.full_like(self.before[0],np.nan))
        self.assertEqual(d.streak,0)

    def test_fresh_decisions(self):
        a=summarize(HERE/"evidence")
        for v in a["groups"]["all"].values():
            self.assertEqual(v["good"],56)
            self.assertEqual(v["bad"],8)
            self.assertEqual(v["caught_loss"]+v["caught_incomplete"]+v["bad_approved"],8)
        self.assertTrue(all("86000" in r["tag"] for r in a["decisions"]))


if __name__=="__main__":
    unittest.main()
