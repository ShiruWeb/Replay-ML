import numpy as np
import torch
from .notes import SCALE
from torch import nn
from .spin import SpinGRU,SpinPlan
from .replay_curves import plan_curves, smooth_path

KIND = 'note_pace_v4'


class CursorNoise:
    """Time-indexed, correlated offsets in playfield coordinates."""
    step = 8.

    def __init__(self, chart):
        self.origin = chart.objects[0].start-500.
        count = int((chart.objects[-1].end-self.origin)/self.step)+4
        rng = np.random.default_rng(int(chart.md5[-8:],16))
        self.values = np.zeros((count,2))
        for sigma,amplitude in ((12.,.42),(42.,.85)):
            half = int(np.ceil(3*sigma/self.step))
            grid = np.arange(-half,half+1)*self.step
            kernel = np.exp(-.5*(grid/sigma)**2)
            kernel *= amplitude/np.linalg.norm(kernel)
            for axis in range(2):
                white = rng.normal(size=count+2*half)
                self.values[:,axis] += np.convolve(white,kernel,mode='valid')
        self.values = 2.*np.tanh(self.values/2.)/SCALE

    def at(self,ms):
        index = (ms-self.origin)/self.step
        j = int(index)
        if index<0 or j+1>=len(self.values):
            return np.zeros(2)
        return self.values[j]+(index-j)*(self.values[j+1]-self.values[j])


class PacedMotion(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base = base
        self.adjust = nn.Sequential(nn.Linear(6,24),nn.SiLU(),nn.Linear(24,2))

    def forward(self,x):
        shape = self.base(x)
        shift,flat = self.adjust(x).split(1,-1)
        # Keep tight streams and stacked notes on their original curves.
        gate = ((x[:,4:5]*340-100)/60).clamp(0,1)
        gate = gate*((x[:,:2].norm(dim=1,keepdim=True)*400-32)/32).clamp(0,1)
        warp = (shape[:,:1]+gate*shift.tanh()).clamp(-1,1)
        return torch.cat((warp,shape[:,1:],gate*1.9*flat.sigmoid()),dim=1)


class PaceGRU(SpinGRU):
    def __init__(self):
        super().__init__()
        self.motion = PacedMotion(self.motion)
        self.register_buffer('wait_radius',torch.zeros(4))


class PacePlan(SpinPlan):
    window = 460.

    def __init__(self,model,chart):
        super().__init__(model,chart)
        bank = getattr(model, 'replay_curves', None)
        self.curves = {} if bank is None else plan_curves(self, chart, bank)
        self.noise = CursorNoise(chart) if self.impacts is not None else None
        self.waits = {}
        for i,(a,b) in enumerate(zip(chart.objects,chart.objects[1:])):
            if i in self.stack_steps:
                continue
            begin = self.starts[i]+self.follow[i]
            gap = self.starts[i+1]-begin
            stacked = a.kind!=2 and b.kind!=2 and np.hypot(a.end_x-b.x,a.end_y-b.y)<=32
            duration = gap if stacked else gap-self.span[i]
            if duration<(180 if stacked else 64):
                continue
            # Before appearance, only the previous movement informs the drift.
            axis = self.delta[i-1] if i else np.array([1.,0.])
            normal = np.array([-axis[1],axis[0]])
            length = np.linalg.norm(normal)
            normal = normal/length if length>1 else np.array([0.,1.])
            if normal @ (self.src[i]-SCALE/2)>0:
                normal = -normal
            radius = float(model.wait_radius[np.searchsorted([300,460,750],duration,side='right')])
            cycles = int(np.ceil(duration/1050.))
            period = duration/cycles
            radius = min(max(radius,period*.018),period*.05,24.)
            self.waits[i] = begin,duration,period,normal*radius/SCALE

    def travel(self, i, u):
        if i not in self.curves:
            return super().travel(i, u)
        base = super().travel(i, u)
        d = self.delta[i]
        progress = (base @ d) / (d @ d)
        return progress*d + smooth_path(progress, self.curves[i])*self.normal[i]

    def noise_gain(self,i,ms):
        if i<0 or i in self.orbits or i in self.stream_tangents:
            return 0.
        elapsed = ms-self.starts[i]
        last = i+1==len(self.starts)
        follow = self.duration[i] if last else self.follow[i]
        if i in self.sliders and elapsed<follow:
            obj = self.sliders[i]
            span = (obj.end-obj.start)/obj.repeats
            if span<120:
                return 0.
            phase = (ms-obj.start)%span
            margin = min(phase,span-phase,follow-elapsed,elapsed)
            gain = .65
        elif not last:
            margin = min(elapsed-follow,self.starts[i+1]-ms)
            gain = 1.
        else:
            return 0.
        # Fade through the press window, tails and reversals.
        t = min(1.,max(0.,(margin-16.)/40.))
        return gain*t*t*(3-2*t)

    def sample(self,ms):
        xy,keys = super().sample(ms)
        i = self.starts.searchsorted(ms,side='right')-1
        if i in self.stack_steps:
            # Keep press/release timing independent of the shared cursor position.
            return self.xy[i].copy(),keys
        if i in self.waits:
            begin,duration,period,offset = self.waits[i]
            if begin<ms<begin+duration:
                t = ((ms-begin)/period)%1
                side = np.array([-offset[1],offset[0]])
                drift = (offset + .45*side*np.sin(2*np.pi*t))*16*t*t*(1-t)*(1-t)
                xy = np.clip(xy+drift,0,1)
        if self.noise is not None:
            gain = self.noise_gain(i,ms)
            if gain:
                xy = np.clip(xy+gain*self.noise.at(ms),0,1)
        return xy,keys
