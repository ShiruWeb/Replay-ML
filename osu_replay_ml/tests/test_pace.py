import torch
import numpy as np
from osu_replay_ml.pace import PaceGRU,PacePlan
from osu_replay_ml.motion import pace_loss
from osu_replay_ml.data import Beatmap,HitObject


def test_rush_and_idle_cost_more_than_steady_progress():
    d = torch.tensor([[120.,0.]])
    u = torch.linspace(0,1,17)[None,:,None]
    ms = torch.tensor([280.])
    steady = pace_loss(u*d,d,ms)
    assert pace_loss((2*u).clamp_max(1)*d,d,ms)>steady
    assert pace_loss((2*u-1).relu()*d,d,ms)>steady
    assert pace_loss((2*u).clamp_max(1)*d,d,ms/4)==0


def test_wait_returns_without_extra_press():
    m = PaceGRU()
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        m.wait_radius.fill_(12)
    chart = Beatmap('test','1',(5,4,7,5),tuple(
        HitObject(t,t,256,192,0,1,256,192) for t in (100,600,2600)))
    p = PacePlan(m,chart)
    assert np.linalg.norm(p.sample(350)[0]-.5)>.02
    assert not any(p.sample(350)[1])
    for t in (100,600,1600,2600):
        np.testing.assert_allclose(p.sample(t)[0],[.5,.5])


def test_replay_bend_preserves_forward_motion():
    model = PaceGRU().eval()
    chart = Beatmap('test', '1', (5,4,7,5), tuple(
        HitObject(t,t,x,192,0,1,x,192) for t,x in [(100,96),(260,416),(600,96)]))
    baseline = PacePlan(model, chart)
    model.replay_curves = np.ones((48,11))
    plan = PacePlan(model, chart)
    assert len(plan.curves) == 2
    for i, delta in enumerate(plan.delta):
        phases = np.linspace(0,1,101)
        before = np.array([baseline.travel(i,t) for t in phases])
        after = np.array([plan.travel(i,t) for t in phases])
        np.testing.assert_allclose(after @ delta, before @ delta, atol=1e-6)
        np.testing.assert_allclose(after[[0,-1]], before[[0,-1]], atol=1e-6)
        lateral = after @ plan.normal[i] / (delta @ delta)
        assert 0 < np.max(np.abs(lateral)) <= .131


def test_asymmetric_arcs_and_reversals():
    from osu_replay_ml.replay_curves import arc_parameters, smooth_path
    controls = np.zeros((3,5,2))
    controls[0,0,1] = controls[1,-1,1] = .2
    controls[2] = controls[0]-controls[1]
    early, late, reverse = arc_parameters(controls)
    t = np.linspace(0,1,101)
    np.testing.assert_allclose(smooth_path(t,early), smooth_path(1-t,late), atol=1e-12)
    assert smooth_path(.25,early) > smooth_path(.75,early)
    assert smooth_path(.25,reverse) > 0 > smooth_path(.75,reverse)
    assert arc_parameters(controls[:0]).shape == (0,2)
