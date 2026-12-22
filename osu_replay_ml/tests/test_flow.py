import numpy as np
import torch
from osu_replay_ml.data import parse_beatmap
from osu_replay_ml.notes import SCALE
from osu_replay_ml.pace import PaceGRU,PacePlan


def plan(tmp_path, rows, impacts=False):
    path = tmp_path/'flow.osu'
    path.write_text("""osu file format v14
[General]
Mode:0
[Difficulty]
CircleSize:4
OverallDifficulty:6
ApproachRate:10
SliderMultiplier:1
[TimingPoints]
0,500,4,0,0,100,1,0
[HitObjects]
""" + rows)
    model = PaceGRU().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    if impacts:
        model.impact_samples = np.zeros((1,3))
    return PacePlan(model,parse_beatmap(path))


def test_even_slider_traces_full_path(tmp_path):
    p = plan(tmp_path,'100,100,1000,2,0,L|200:100|200:200,2,200')
    for ms,point in [(1000,[100,100]),(1500,[200,100]),(2000,[200,200]),
                     (2500,[200,100]),(2999,[100.2,100]),(3000,[100,100])]:
        xy,held = p.sample(ms)
        np.testing.assert_allclose(xy*SCALE,point,atol=.001)
        assert sum(held)==int(ms<3000)


def test_three_spans_curved(tmp_path):
    p = plan(tmp_path,'100,100,1000,2,0,B|150:200|200:100,3,100')
    assert p.sample(1250)[0][1]*384>125
    np.testing.assert_allclose(p.sample(1250)[0],p.sample(1750)[0])
    np.testing.assert_allclose(p.sample(1500)[0],p.sample(2500)[0])
    np.testing.assert_allclose(p.sample(2000)[0]*SCALE,[100,100])


def test_intro_and_long_wait(tmp_path):
    p = plan(tmp_path,'80,100,4000,1,0\n420,160,11000,1,0')
    assert p.visible[0]==3550
    assert p.intro_start==3680
    for t in [0,3549,3550,3679,3680]:
        np.testing.assert_allclose(p.sample(t)[0],[.5,.5])
        assert not any(p.sample(t)[1])
    np.testing.assert_allclose(p.sample(4000)[0]*SCALE,[80,100])
    for t in range(4100,10200,250):
        points = np.array([p.sample(ms)[0] for ms in range(t,t+250,8)])*SCALE
        assert np.linalg.norm(np.ptp(points,axis=0))>1
        assert points[:,0].max()<120
    np.testing.assert_allclose(p.sample(11000)[0]*SCALE,[420,160])


def test_intro_after_late_clock_sync(tmp_path):
    p = plan(tmp_path,'80,100,4000,1,0\n420,160,11000,1,0')
    p.begin_intro(3820,[.1,.8])
    np.testing.assert_allclose(p.sample(3820)[0],[.1,.8])
    assert not any(p.sample(3999)[1])
    np.testing.assert_allclose(p.sample(4000)[0]*SCALE,[80,100])
    assert sum(p.sample(4000)[1])==1



def test_short_reverse_follows_distinct_return_arc(tmp_path):
    p = plan(tmp_path,'100,100,1000,2,0,L|130:100,4,30',impacts=True)
    for i in range(1,5):
        ms = 1000+i*150
        np.testing.assert_allclose(p.sample(ms)[0]*SCALE,[100+30*(i%2),100],atol=1e-6)
    before,center,after = [p.sample(t)[0]*SCALE for t in (1134,1150,1166)]
    assert (before[1]-center[1])*(after[1]-center[1])<0
    assert np.linalg.norm(before-after)>3


def test_dense_vertical_run_preserves_direction_and_speed(tmp_path):
    rows = '\n'.join(f'128,{232-8*i},{3323+83*i},1,0' for i in range(5))
    path = tmp_path/'flow.osu'
    plan(tmp_path,rows)
    chart = parse_beatmap(path)
    model = PaceGRU().eval()
    model.impact_samples = np.array([[20.,-15.,18.],[-20.,13.,-20.],[6.,10.,8.]])
    p = PacePlan(model,chart)
    assert len(p.stream_tangents)==4
    assert np.all(np.diff(p.xy[:,1])<0)
    assert np.abs(np.diff(p.xy[:,0])*512).max()<=1.121
    for t in p.starts[1:-1]:
        left,mid,right = [p.sample(t+dt)[0]*SCALE for dt in (-.01,0,.01)]
        np.testing.assert_allclose(mid-left,right-mid,atol=1e-6)
        assert (right-left)[1]<0
    assert p.starts[0]==3309


def test_correlated_motion_is_bounded_and_preserves_press_windows(tmp_path):
    rows = '100,100,1000,1,0\n300,200,1500,1,0\n310,200,1580,1,0'
    p = plan(tmp_path,rows,impacts=True)
    times = np.arange(p.starts[0],p.starts[-1]+1,4)
    samples = [p.sample(t) for t in times]
    for i in reversed(range(len(times))):
        np.testing.assert_array_equal(p.sample(times[i])[0],samples[i][0])
    p.noise = None
    baseline = [p.sample(t) for t in times]
    assert [k for _,k in samples]==[k for _,k in baseline]
    delta = np.array([a[0]-b[0] for a,b in zip(samples,baseline)])*SCALE
    assert .1 < np.abs(delta).max() <= 2.
    np.testing.assert_allclose(delta[(times<=p.starts[0]+16)|(times>=p.starts[1]-16)],0.)


def test_slider_noise_fades_at_reversals(tmp_path):
    p = plan(tmp_path,'100,100,1000,2,0,L|200:100,2,100',impacts=True)
    assert p.noise_gain(0,1250)>0
    for t in [1000,1490,1500,1510,1999,2000]:
        assert p.noise_gain(0,t)==0



def test_stack_keeps_one_position_and_separate_presses(tmp_path):
    times = [1000,1083,1208,1375,1625,2025]
    rows = '\n'.join(f'{128+i%2},192,{t},1,0' for i,t in enumerate(times))
    plan(tmp_path,rows+'\n128,192,2525,1,0')
    chart = parse_beatmap(tmp_path/'flow.osu')
    model = PaceGRU().eval()
    model.impact_samples = np.array([[20.,-15.,18.],[-20.,13.,-20.],[6.,10.,8.]])
    p = PacePlan(model,chart)
    assert p.stack_steps==set(range(5))
    assert not p.stack_steps.intersection(p.waits)
    for t in np.arange(p.starts[0],p.starts[5],4):
        np.testing.assert_array_equal(p.sample(t)[0],p.xy[0])
    for i in range(6):
        np.testing.assert_allclose(p.sample(p.starts[i])[0],p.xy[0])
        assert sum(p.sample(p.starts[i])[1])==1
        assert not any(p.sample(p.starts[i]-1)[1])
    assert 5 in p.waits


def test_stack_stops_at_slider_and_moving_notes(tmp_path):
    p = plan(tmp_path,'100,100,1000,1,0\n100,100,1125,1,0\n100,100,1250,2,0,L|200:100,1,100\n200,100,1900,1,0\n208,100,1983,1,0',impacts=True)
    assert p.stack_steps=={0}
    assert p.sample(1500)[0][0]*512>130
