"""Learn angular speed, orbit radius and direction from held replay frames."""
import math
import numpy as np
import torch
from torch import nn
from .motion import MotionGRU, MotionPlan
from .notes import SCALE

KIND = 'note_spin_v3'
CENTER = SCALE/2


class SpinGRU(MotionGRU):
    def __init__(self):
        super().__init__()
        self.spin = nn.Sequential(nn.Linear(2,12), nn.SiLU(), nn.Linear(12,3))


def features(chart,o):
    return [min(5.,(o.end-o.start)/1000),chart.difficulty[2]/10]


def observations(chart,data):
    times = data['raw_time_ms']
    pos = data['raw_xy']-CENTER
    held = data['raw_key_state'].any(1)
    for o in chart.objects:
        if o.kind!=2 or o.end-o.start<300:
            continue
        pick = (times>=o.start+40)&(times<=o.end-40)&held
        p = pos[pick]
        if len(p)<10:
            continue
        r = np.linalg.norm(p,axis=1)
        dt = np.diff(times[pick])
        da = np.diff(np.unwrap(np.arctan2(p[:,1],p[:,0])))
        ok = (dt>0)&(dt<=40)&(r[:-1]>5)&(r[1:]>5)
        if dt[ok].sum() < .55*(o.end-o.start-80):
            continue
        turns = da[ok].sum()/(2*math.pi)
        speed = turns*1000/dt[ok].sum()
        if 1.5<=abs(speed)<=10 and 10<=np.median(r)<=175:
            yield features(chart,o),[abs(speed)/6,np.median(r)/80,float(speed>0)]


class SpinPlan(MotionPlan):
    def __init__(self,model,chart):
        super().__init__(model,chart)
        # Allow one input sample on the preceding note before leaving for centre.
        for i in self.orbits:
            if i:
                available = self.starts[i]-self.starts[i-1]-self.follow[i-1]
                self.span[i-1] = min(self.span[i-1],max(available*.8,available-16))

    def configure(self, model, chart):
        self.orbits = {}
        for i,o in enumerate(chart.objects):
            if o.kind!=2 or o.end<=o.start:
                continue
            with torch.inference_mode():
                speed,radius,direction = model.spin(torch.tensor(features(chart,o))).tolist()
            start = max(o.start,self.starts[i-1]+16) if i else o.start
            end = o.end
            if i+1<len(self.starts):
                end = min(end,self.starts[i+1]-16)
            if end<=start:
                continue
            if i:
                self.ends[i-1] = min(self.ends[i-1],start-8)
            self.starts[i],self.ends[i] = start,end
            self.duration[i] = end-start
            self.xy[i] = self.tails[i] = .5
            omega = math.copysign(np.clip(speed*6,1.5,10)*math.tau/1000,direction)
            self.orbits[i] = (omega,np.clip(radius*80,10,160))

    def sample(self,ms):
        i = self.starts.searchsorted(ms,side='right')-1
        if i not in self.orbits or ms>=self.ends[i]:
            return super().sample(ms)
        omega,radius = self.orbits[i]
        elapsed = ms-self.starts[i]
        follow = self.follow[i] if i<len(self.follow) else self.duration[i]
        ramp = min(60.,follow/4)
        fraction = min(1.,elapsed/ramp,max(0.,follow-elapsed)/ramp)
        radius *= fraction*fraction*(3-2*fraction)
        angle = omega*elapsed
        if self.impacts is not None:
            phase = self.impacts[i,0]*.1
            radius *= 1+.095*math.sin(2*angle+phase)+.075*math.sin(elapsed*.011+phase)
            angle += .09*math.sin(elapsed*.015+phase)
        xy = .5+radius*np.array([math.cos(angle),math.sin(angle)])/SCALE
        held = [False,False]
        held[self.keys[i]] = True
        if elapsed>=follow:
            xy,_ = super().sample(ms)
        return xy,held
