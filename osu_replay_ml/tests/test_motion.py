import numpy as np
import torch
from osu_replay_ml.data import Beatmap,HitObject
from osu_replay_ml.motion import MotionGRU, MotionPlan, curve


def test_curve_matches_training_and_stops_at_anchors():
    d = np.array([300.,80.])
    n = np.array([-80.,300.])
    shape = np.array([-.7,.45])
    for u in (0.,.4,1.):
        xy = curve(u,shape,d,n)
        actual = curve(torch.tensor([u]),torch.tensor(shape),torch.tensor(d),torch.tensor(n))
        np.testing.assert_allclose(actual.numpy(),xy,atol=.0001)
    for u in (0.,1.):
        np.testing.assert_allclose(curve(u,shape,d,n),d*u)
        assert np.linalg.norm(curve(u+.00001,shape,d,n)-d*u)<.00001


def test_close_slider_and_circle_are_continuous():
    chart = Beatmap('test','1',(5,4,7,5),(
        HitObject(100,300,30,50,1,1,200,120),
        HitObject(300,300,420,240,0,1,420,240)))
    plan = MotionPlan(MotionGRU(),chart)
    t = plan.starts[1]
    assert np.linalg.norm(plan.sample(t-.01)[0]-plan.sample(t)[0])<.001
    assert sum(plan.sample(t)[1]) == 1
    assert not any(plan.sample(t+500)[1])
