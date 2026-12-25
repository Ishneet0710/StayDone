import unittest
import numpy as np
import compare
import readout
import recorded_report
from cases import rules,times,decision_steps
from visual import frame_pair,clip


class TestAnalysis(unittest.TestCase):
    def test_proposal(self):
        c=[[0,0]]*10+[[1,0]]*5+[[0,0]]*14+[[1,0]]*4+[[0,0]]*367
        opt=rules("PackBox",c)
        self.assertEqual(opt["first_guard_or_120"],16)
        self.assertEqual(opt["second_guard"],34)
        self.assertEqual(opt["always_wait"],56)
        for t in decision_steps(opt):
            self.assertIn(t+40,times(opt))
        self.assertEqual(rules("PackBox",[[0,0]]*400)["first_guard_or_120"],120)

    def test_causal(self):
        self.assertEqual(frame_pair(59),(20,50))
        self.assertEqual(frame_pair(12),(10,10))
        x=np.arange(7).reshape(-1,1,1,1)
        self.assertEqual(clip(x,np.arange(10,71,10),50).max(),4)
        a=[[1,0]]*10
        np.testing.assert_array_equal(readout.commands_at(a,10,100),
                                     readout.commands_at(a+[[0,1]]*50,10,100))

    def test_training(self):
        def point(t,v,s="train"):
            return dict(tag=t,task=t,goal="goal",split=s,target=[v]*3,
                        now=[v],motor=[v],delta=[v],prob=[v])
        data=[point("A",1),point("B",2),point("held",3),point("C",4,"calibration"),
              point("held",5,"fresh")]
        result=readout.fit(data,"held")
        self.assertEqual(result["source"],["A","B"])
        data[2]=point("held",99)
        data[4]["target"]=[65536]*3
        self.assertEqual(readout.fit(data,"held")["predicted"],result["predicted"])

    def test_ties(self):
        s=dict(end=True,steps=1)
        w=dict(end=True,steps=41)
        self.assertEqual(compare.calibrate([(.2,s,w),(.8,s,w)]),.8)
        self.assertLess(compare.calibrate([(.3,dict(end=False,steps=1),w)]),.3)
        y=np.array([False,True])
        self.assertEqual(recorded_report.evaluate(y,~y,np.ones(2))["auc"],.5)
        self.assertIsNone(recorded_report.evaluate(y[:1],y[:1],np.zeros(1))["auc"])
        self.assertGreater(recorded_report.calibrate(np.ones(2),y),1)


if __name__=="__main__":
    unittest.main()
