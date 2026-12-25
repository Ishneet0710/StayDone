import unittest
import numpy as np

from evaluate import choose, calibrate, paired, logit
from holds import grid
from scores import clip_at
from study import split_masks, motor
from fewshot import choices
from sensitivity import consecutive
from adapt import calibrate_subsets
from acceptance import threshold, stats
from transfer_rule import TENTHS, source_cap, stops


class StudyTest(unittest.TestCase):
    def test_first_signal(self):
        odds = stops(120,79,"StackTwoBlocks",400,4)
        self.assertEqual((odds["first"],odds["first_delayed"],odds["first_half"]),(79,80,79))
        late = stops(160,200,"LiftTray",200,6)
        self.assertEqual((late["first"],late["first_delayed"],late["first_half"]),(160,160,100))

    def test_cap_excludes_target_and_development(self):
        def example(task,split,winners):
            return dict(task=task,split=split,
                        outcomes={f"cap_{k}":dict(steps=k,end=k in winners) for k in TENTHS})
        records=[example("source","train",{4,5}),example("target","train",{6}),
                 example("source","fresh",{6}),example("target","fresh",{6})]
        self.assertEqual(source_cap(records,"target"),4)
        self.assertEqual(source_cap(records,"source"),6)

    def test_acceptance_calibration(self):
        # Both .3 and .8 have the same balanced accuracy. Prefer the higher cut.
        y = np.array([False,True,False,True])
        x = np.array([.1,.3,.7,.8])
        self.assertEqual(threshold(x,y),.8)
        self.assertRaises(ValueError,threshold,x,np.ones(4,bool))

    def test_tied_judgment(self):
        y = np.array([False,True,True])
        result = stats(np.array([1.,1.,2.]),y,1.)
        self.assertEqual(result["auc"],.75)
        self.assertEqual(result["wrong_keeps"],1)
        self.assertEqual(result["rejected_successes"],0)
        self.assertEqual(result["hindsight_max_good_zero_wrong"],1)

    def test_no_future_information(self):
        a = [[0,0]]*4 + [[1,0]]*10
        np.testing.assert_array_equal(motor(a,10,300),motor(a[:10]+[[0,1]]*4,10,300))
        frames = np.arange(10*3*2*2).reshape((10,3,2,2))
        steps = np.arange(10,101,10)
        clip = clip_at(frames,steps,40)
        frames[4:] = 0
        np.testing.assert_array_equal(clip,clip_at(frames,steps,40))
        np.testing.assert_array_equal(clip[-1],frames[3].transpose(1,2,0))
        self.assertRaises(ValueError,clip_at,frames,steps,41)

    def test_choice(self):
        row = dict(tag="a", timeline=[20,40,100],limit=100)
        self.assertEqual(choose(row,{},1.),100)
        scores = {("a",20):.55, ("a",40):.9}
        self.assertEqual(choose(row,scores,.55),20)
        row["holds"] = {str(t):dict(steps=t,end=(t==40)) for t in row["timeline"]}
        self.assertEqual(calibrate([row],scores | {("a",100):0.}),(.9,.9))

    def test_candidate(self):
        self.assertEqual(grid(400,61),[70,80,120,160,200,240,320,400])
        self.assertEqual(grid(400,400),grid(400,80))

    def test_heldout(self):
        x = [dict(task=t,split=s,grid=True) for t in ("a","b") for s in ("train","calibration","fresh")]
        train,cal,ev = split_masks(x,"b")
        self.assertEqual((np.where(train)[0].tolist(),np.where(cal)[0].tolist(),
                          np.where(ev)[0].tolist()),([0],[1],[5]))
        features = np.arange(12,dtype=float).reshape(6,2)
        labels = np.array([0,0,1,1,0,1])
        use = np.arange(6)<4
        prediction = logit(features,labels,use)
        labels[4:] = 1-labels[4:]
        np.testing.assert_array_equal(logit(features,labels,use),prediction)
        features[-1] = 1e6
        np.testing.assert_array_equal(logit(features,labels,use)[:-1],prediction[:-1])

    def test_paired(self):
        rows = [dict(tag=f"f{i:02d}",method=k,success=(k=="a")) for i in range(64) for k in ("a","b")]
        self.assertEqual(paired(rows,"a","b")["wins"],64)
        self.assertEqual(paired(rows,"a","b")["interval_pp"],[100.,100.])
        self.assertEqual(paired(rows,"b","b")["sign_test"],1.)

    def test_subset_ties_and_speed(self):
        y = np.array([[1,0],[0,1]])
        steps = np.array([[90,20],[90,25]])
        np.testing.assert_allclose(choices(y,steps,1),[.5,.5])
        np.testing.assert_array_equal(choices(y,steps,2),[0,1])
        np.testing.assert_array_equal(choices(y,steps,2,True),[1,0])

    def test_no_future_thresholds(self):
        def row(tag):
            return dict(tag=tag, timeline=[10,20],limit=20,
                        holds={"10":dict(steps=10,end=True),"20":dict(steps=20,end=False)})
        scores = {("a",10):3.,("a",20):5.,("b",10):2.,("b",20):4.}
        self.assertEqual(consecutive([row("a"),row("b")],scores), {("a",20):3.,("b",20):2.})
        # A threshold of 2 would win on b. A alone can choose only 3, 5 or never.
        self.assertEqual(calibrate_subsets([row("a")],[row("b")],scores,1)["success"],0.)


if __name__ == "__main__":
    unittest.main()
