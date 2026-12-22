"""Learn movement curves independently of the frozen note/timing GRU."""
import numpy as np
import torch
from torch import nn
from .notes import NoteGRU, Plan, SCALE

KIND = 'note_motion_v2'
POINTS = 17


class MotionGRU(NoteGRU):
    def __init__(self):
        super().__init__()
        self.motion = nn.Sequential(nn.Linear(6,32), nn.SiLU(), nn.Linear(32,2), nn.Tanh())


def segments(plan, window=340.):
    gap = np.diff(plan.starts)
    # Reserve travel time even if a slider ends at the next head.
    follow = np.minimum(plan.duration[:-1], np.maximum(0.,gap-np.minimum(72.,gap*.42)))
    for i in getattr(plan, 'sliders', {}):
        if i < len(gap):
            follow[i] = min(plan.duration[i], gap[i]-min(32.,gap[i]*.25))
    src = np.where((follow>0)[:,None],plan.tails[:-1],plan.xy[:-1])*SCALE
    delta = plan.xy[1:]*SCALE-src
    span = np.minimum(window, gap-follow)
    direction = delta[:,::-1]*[-1,1]
    prev = np.vstack([np.zeros((1,2)),delta])[:-1]
    x = np.column_stack((delta/400,prev/400,span/340,follow>0))
    return follow,src,delta,direction,span,x


def curve(u, shape, delta, normal):
    # Zero velocity at the anchors. Warp the phase and learn lateral curvature.
    t = u + .65*shape[...,0:1]*u*(1-u)
    s = t*t*(3-2*t)
    if shape.shape[-1] == 3:
        # Redistribute speed from the peak without changing endpoint tangents.
        s = s + shape[...,2:3]*t*t*(1-t)*(1-t)*(1-2*t)
    bend = 1.6*shape[...,1:2]*s*(1-s)
    return s*delta + bend*normal


class MotionPlan(Plan):
    window = 340.

    def __init__(self,model,chart):
        super().__init__(model,chart)
        self.sliders = {i:o for i,o in enumerate(chart.objects) if o.path is not None}
        self.turn_normals = {}
        for i,o in self.sliders.items():
            if self.impacts is not None:
                points = o.path[1]
                if len(points)>1:
                    tangent = points[[1,-1]]-points[[0,-2]]
                    normal = tangent[:,::-1]*[-1.,1.]
                    normal /= np.maximum(1e-8,np.linalg.norm(normal,axis=1,keepdims=True))
                    self.turn_normals[i] = normal
            self.duration[i] = max(0., o.end-self.starts[i])
            limit = self.starts[i+1]-8 if i+1<len(self.starts) else np.inf
            self.ends[i] = min(limit, max(self.ends[i],o.end))
        self.configure(model,chart)
        ar = chart.difficulty[0]
        preempt = 1200 + (5-ar)*(120 if ar<5 else 150)
        self.visible = np.array([o.start-preempt for o in chart.objects])
        self.intro_start = max(self.visible[0]+100.,self.starts[0]-min(self.window,320.))
        self.intro_from = self.intro_start
        self.intro_origin = np.array([.5,.5])
        self.follow,self.src,self.delta,self.normal,self.span,x = segments(self,self.window)
        self.span = np.minimum(self.span, np.maximum(1.,self.starts[1:]-self.visible[1:]))
        x[:,4] = self.span/340
        with torch.inference_mode():
            self.shape = model.motion(torch.tensor(x,dtype=torch.float32)).numpy()
        self.lead = np.zeros_like(self.span)
        self.stream_tangents = {}
        if self.impacts is not None:
            speed = np.linalg.norm(self.delta,axis=1)/self.span
            self.lead = np.minimum(16.,.15*self.span)*np.clip((speed-.8)/.8,0,1)
            for run in self.streams:
                steps = slice(run.start,run.stop-1)
                self.lead[steps] = 0.
                velocity = self.delta[steps]/self.span[steps,None]
                tangents = np.zeros((len(velocity)+1,2))
                for j,(a,b) in enumerate(zip(velocity,velocity[1:]),1):
                    if a@b>0:
                        tangents[j] = (a+b)*min(.5,min(np.linalg.norm(a),np.linalg.norm(b))/np.linalg.norm(a+b))
                for j,i in enumerate(range(run.start,run.stop-1)):
                    self.stream_tangents[i] = tangents[j:j+2]*self.span[i]

    def configure(self, model, chart):
        """Adjust object anchors before building inter-object curves."""

    def begin_intro(self,ms,origin):
        self.intro_origin = np.clip(origin,0,1)
        self.intro_from = max(self.intro_start,min(ms,self.starts[0]-1.))

    def travel(self, i, u):
        if i in self.stream_tangents:
            # Cubic Hermite segments share velocity through interior notes.
            a,b = self.stream_tangents[i]
            return self.delta[i]*u*u*(3-2*u) + u*(1-u)*((1-u)*a-u*b)
        return curve(u,self.shape[i],self.delta[i],self.normal[i])

    def slider_position(self,i,ms,follow):
        obj = self.sliders[i]
        # Keep repeat times on the map clock, even when the press was early.
        stop = self.starts[i]+follow
        duration = max(.001, obj.end-obj.start)
        span = duration/obj.repeats
        last_turn = obj.end-span
        if stop <= last_turn:
            phase = (ms-self.starts[i])/follow*obj.repeats
        elif ms>last_turn:
            phase = obj.repeats-1+(ms-last_turn)/(stop-last_turn)
        else:
            phase = max(0.,ms-obj.start)/span
        fraction = 1-abs(phase%2-1)
        dist,points = obj.path
        turn_offset = 0.
        if i in self.turn_normals:
            # Round the reversal in the local tangent frame. Keep every
            # scheduled repeat and the final endpoint on the map's path.
            turn = int(phase+.5)
            width = min(.5, 52./span)
            q = (phase-turn)/width
            if turn and abs(q)<1.:
                z = abs(q)
                eased = width*z*z*(2-z)
                if turn==obj.repeats:
                    eased *= z*(2-z)
                fraction = 1-eased if turn%2 else eased
                side = self.turn_normals[i][turn%2]
                amplitude = min(6.,span*width*.25)
                if turn==obj.repeats:
                    # Leave the tail tangentially at zero speed.
                    bend = 8*z*z*(1-z)**2
                else:
                    bend = 3.49*q*(1-q*q)**2
                turn_offset = side*amplitude*bend/SCALE
            if span<90 and obj.repeats>1:
                # On short repeated spans connect consecutive turns with a
                # continuous oval, rather than resetting lateral speed halfway.
                weight = min(1.,(90-span)/30)
                taper = min(1.,phase*3,(obj.repeats-phase)*3)
                arc = self.turn_normals[i][0]*6.
                arc = arc*np.sin(np.pi*phase)*taper/SCALE
                turn_offset = (1-weight)*turn_offset+weight*arc
        pos = np.array([np.interp(fraction,dist,axis) for axis in points.T])/SCALE
        # Blend out the learned press offset near the head only.
        mix = min(1.,(ms-self.starts[i])/min(32.,follow,span))
        if self.impacts is not None:
            if obj.repeats>1:
                mix = min(1.,(ms-self.starts[i])/max(.001,min(32.,follow,span*.4)))
            # A smooth per-span deviation that vanishes at every reversal.
            offset = np.clip(self.impacts[i,:2]*.32,-6.,6.)/SCALE
            pos += offset*np.sin(np.pi*fraction)**2*np.cos(phase*1.7)
            pos += turn_offset
        return self.xy[i]+mix*(pos-self.xy[i])

    def sample(self,ms):
        i = self.starts.searchsorted(ms,side='right')-1
        held = [False,False]
        if i<0:
            t = max(0.,(ms-self.intro_from)/(self.starts[0]-self.intro_from))
            return self.intro_origin+(self.xy[0]-self.intro_origin)*t*t*(3-2*t),held
        if ms<self.ends[i]:
            held[self.keys[i]] = True
        last = i+1 == len(self.starts)
        follow = self.duration[i] if last else self.follow[i]
        elapsed = ms-self.starts[i]
        if follow and elapsed<follow:
            if i in self.sliders:
                return np.clip(self.slider_position(i,ms,follow),0,1),held
            t = elapsed/follow
            xy = self.xy[i]+(self.tails[i]-self.xy[i])*t*t*(3-2*t)
        elif last:
            xy = self.tails[i] if follow else self.xy[i]
        else:
            elapsed = self.span[i]-(self.starts[i+1]-ms)
            travel_ms = self.span[i]-self.lead[i]
            if self.lead[i] and elapsed>0:
                # Keep the press inside the hit circle during a delayed input poll.
                ramp = min(36.,travel_ms*.62)
                if elapsed<ramp:
                    t = elapsed/ramp
                    elapsed *= t*(2-t)
            u = min(1.,max(0.,elapsed/travel_ms))
            xy = (self.src[i]+self.travel(i,u))/SCALE
        return np.clip(xy,0,1), held


def examples(plan,data,chart,window=340.):
    follow,src,d,n,span,x = segments(plan,window)
    ms = plan.starts[1:,None]-span[:,None]*np.linspace(1,0,POINTS)
    idx = np.searchsorted(data['time_ms'],ms).clip(0,len(data['mask'])-1)
    xy = data['xy'][idx]*SCALE
    keep = (data['mask'][idx].all(1) & (span>=64)
            & (np.linalg.norm(xy[:,0]-src,axis=1)<60)
            & (np.linalg.norm(xy[:,-1]-src-d,axis=1)<45)
            & np.array([a.kind!=2 and b.kind!=2 for a,b in zip(chart.objects,chart.objects[1:])],bool))
    return tuple(torch.tensor(a[keep],dtype=torch.float32) for a in (x,d,n,xy-src[:,None]))


def motion_loss(model,x,d,n,target,*,pace=False):
    u = torch.linspace(0,1,POINTS,device=x.device)[None,:,None]
    pred = curve(u,model.motion(x)[:,None],d[:,None],n[:,None])
    fit = nn.functional.smooth_l1_loss(pred/100,target/100,beta=.12)
    # Derivatives in phase units relative to jump length: fast required jumps
    # cost no more than the same shape played slowly.
    dist = d.norm(dim=1).clamp_min(40)[:,None,None]
    velocity = pred.diff(dim=1)*(POINTS-1)/dist
    accel = velocity.diff(dim=1)*(POINTS-1)
    jerk = accel.diff(dim=1)*(POINTS-1)
    excess = (velocity.norm(dim=2).mean(1)-1.04).relu()
    loss = fit + .003*(jerk/12).square().mean() + .04*excess.mean()
    if pace:
        loss = loss + pace_loss(pred,d,x[:,4]*340)
    return loss


def pace_loss(pred,d,ms):
    """Measure progress along the jump, so sideways jitter cannot hide a stop."""
    length = d.norm(dim=1).clamp_min(1.)
    active = (length>=40) & (ms>=112)
    progress = (pred*d[:,None]).sum(-1)/length[:,None].square()
    speed = pred.diff(dim=1).norm(dim=-1)*(POINTS-1)/length[:,None]
    idle = (.75-progress.diff(dim=1)[:,2:-2]*(POINTS-1)).relu().square().mean(1)
    rush = (speed-1.32).relu().square().mean(1)
    early = (progress[:,12]-.80).relu().square()
    arrival = (progress[:,14]-.94).relu().square()
    return ((1.2*idle+2*rush+18*early+12*arrival)*active).sum()/active.sum().clamp_min(1)
