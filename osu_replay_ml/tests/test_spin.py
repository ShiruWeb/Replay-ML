import numpy as np
import torch
from osu_replay_ml.data import Beatmap,HitObject
from osu_replay_ml.spin import SpinGRU,SpinPlan,observations,CENTER,SCALE


def chart_with_spin(*after):
    return Beatmap('test','1',(5,4,7,5),(
        HitObject(100,1100,256,192,2,1,256,192),*after))


def model():
    m = SpinGRU()
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        m.spin[-1].bias.copy_(torch.tensor([1.,.75,-1.]))
    return m


def test_recover_orbit_and_reject_unheld():
    t = np.arange(100,1100,8)
    a = -2*np.pi*6*t/1000
    data = dict(raw_time_ms=t,raw_xy=CENTER+60*np.stack([np.cos(a),np.sin(a)],axis=1),
                raw_key_state=np.ones((len(t),2),bool))
    [(x,y)] = observations(chart_with_spin(),data)
    np.testing.assert_allclose(y,[1,.75,0],atol=1e-5)
    data['raw_key_state'][:]=False
    assert not list(observations(chart_with_spin(),data))


def test_final_spinner_held_and_released():
    plan = SpinPlan(model(),chart_with_spin())
    for step in (8,16,24):
        samples = [plan.sample(t) for t in range(100,1100,step)]
        assert all(sum(keys)==1 for _,keys in samples)
        p = np.array([xy for xy,_ in samples])*SCALE-CENTER
        phase = np.unwrap(np.arctan2(p[1:,1],p[1:,0]))
        assert (phase[-1]-phase[0])/(2*np.pi)<-5.5
    assert not any(plan.sample(1100)[1])
    np.testing.assert_allclose(plan.sample(1100)[0],[.5,.5])


def test_exit_to_next_note():
    plan = SpinPlan(model(),chart_with_spin(HitObject(1200,1200,80,40,0,1,80,40)))
    assert not any(plan.sample(1150)[1])
    xy,keys = plan.sample(1200)
    assert sum(keys)==1
    np.testing.assert_allclose(xy*SCALE,[80,40])
    for ms in (100,1100,1200):
        assert np.linalg.norm(plan.sample(ms-.01)[0]-plan.sample(ms)[0])<.001
