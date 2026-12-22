"""Object-relative GRU. Train on replay presses, decode one interval per object."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .data import parse_beatmap

SCALE = np.array([512., 384.])
KIND = 'note_gru_v1'


class NoteGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(9, 32, batch_first=True)
        self.head = nn.Linear(32, 5)

    @staticmethod
    def features(chart):
        rows = []
        prev = chart.objects[0]
        for o in chart.objects:
            rows.append([o.x/512, o.y/384, (o.x-prev.end_x)/512, (o.y-prev.end_y)/384,
                         min(2, (o.start-prev.end)/500), min(3, (o.end-o.start)/500),
                         o.kind == 1, o.kind == 2, chart.difficulty[2]/10])
            prev = o
        return torch.tensor(rows, dtype=torch.float32)

    def forward(self, chart):
        return self.head(self.gru(self.features(chart))[0])


def targets(chart, data):
    edges = data['raw_edges']
    times, xy, valid = data['time_ms'], data['xy'], data['mask']
    presses = edges[edges[:, 2] == 1]
    releases = [edges[(edges[:, 2] == 2) & (edges[:, 1] == k), 0] for k in range(2)]
    ids, labels = [], []
    last = -1
    for i, o in enumerate(chart.objects):
        if o.kind == 2:
            continue
        j = int(np.argmin(abs(presses[:, 0] - o.start)))
        t, k, _ = presses[j]
        ix = np.searchsorted(times, t)
        up = releases[k]
        end = np.searchsorted(up, t, side='right')
        if j <= last or abs(t-o.start)>80 or end == len(up) or ix >= len(times) or not valid[ix]:
            continue
        delta = xy[ix]*SCALE - [o.x, o.y]
        if np.linalg.norm(delta)>55:
            continue
        last = j
        ids.append(i)
        labels.append([* (delta/32), (t-o.start)/48, np.clip((up[end]-o.end)/100,-2,2), k])
    if not ids:
        raise ValueError('no matched presses')
    return ids, torch.tensor(labels, dtype=torch.float32)


STACK_GAP_MS = 400
STACK_DISTANCE = 4.


def circle_stacks(objects):
    """Use the first centre as reference so a moving stream cannot chain into a stack."""
    start = 0
    for i in range(1,len(objects)):
        first,prev,current = objects[start],objects[i-1],objects[i]
        if (first.kind==current.kind==0 and 0<current.start-prev.start<=STACK_GAP_MS
                and np.hypot(current.x-first.x,current.y-first.y)<=STACK_DISTANCE):
            continue
        if i-start>=2:
            yield slice(start,i)
        start = i
    if len(objects)-start>=2:
        yield slice(start,len(objects))


def stream_runs(objects):
    """Group adjacent short steps using chart positions before adding offsets."""
    start = 0
    for i,(a,b) in enumerate(zip(objects,objects[1:])):
        if (a.kind==0 and b.kind!=2 and 0<b.start-a.start<=110
                and np.hypot(b.x-a.x,b.y-a.y)<=42):
            continue
        if i>start:
            yield slice(start,i+1)
        start = i+1
    if len(objects)-start>=2:
        yield slice(start,len(objects))


class Plan:
    def __init__(self, model, chart):
        with torch.inference_mode():
            p = model(chart).numpy()
        objects = chart.objects
        self.impacts = None
        self.streams = []
        bank = getattr(model,'impact_samples',None)
        if bank is not None:
            rng = np.random.default_rng(int(chart.md5[:8],16))
            self.impacts = bank[rng.integers(len(bank),size=len(objects))]
            radius = 54.4-4.48*chart.difficulty[1]
            ordinary = np.array([o.kind!=2 for o in objects])
            offsets = p[:,:2]*32 + 1.05*self.impacts[:,:2]
            length = np.linalg.norm(offsets,axis=1)
            # Compress the tail smoothly instead of piling hits on a hard ring.
            limit = .62*radius
            offsets *= (1+(length/limit)**4)[:,None]**(-.25)
            # Partial compensation for the measured input delay on this setup.
            timing = p[:,2]*48 - 9 + .72*self.impacts[:,2]
            self.streams = list(stream_runs(objects))
            for run in self.streams:
                # Carry a shared error through the run. Only allow slow drift
                # between adjacent notes so small steps retain their direction.
                part = offsets[run]
                bias = .6*part[0]+.4*part.mean(axis=0)
                part[0] = bias
                for j in range(1,len(part)):
                    a,b = objects[run.start+j-1:run.start+j+1]
                    step = np.hypot(b.x-a.x,b.y-a.y)
                    change = .14*(part[j]-part[j-1])
                    part[j] = part[j-1]+change*min(1.,.14*step/max(.001,np.linalg.norm(change)))
                timing[run] = .8*np.median(timing[run])+.2*timing[run]
            p[ordinary,:2] = offsets[ordinary]/32
            # The first press has no preceding input to anchor its timing.
            timing[0] = -14.
            p[ordinary,2] = np.clip(timing[ordinary],-25,7)/48
        self.starts = np.array([o.start for o in objects]) + np.clip(p[:,2]*48,-40,40)
        # Keep adjacent press windows ordered even on dense patterns.
        for i in range(1,len(objects)):
            self.starts[i] = max(self.starts[i], self.starts[i-1]+16)
        self.ends = np.maximum(self.starts+32, [o.end for o in objects]+np.clip(p[:,3]*100,-80,140))
        self.ends[:-1] = np.minimum(self.ends[:-1], self.starts[1:]-8)
        self.keys = (p[:,4]>0).astype(int)
        for i in range(1,len(objects)):
            if self.starts[i]-self.ends[i-1] < 40:
                self.keys[i] = 1-self.keys[i-1]
        self.xy = (np.array([(o.x,o.y) for o in objects])+p[:,:2]*32)/SCALE
        if self.impacts is not None:
            self.xy = np.clip(self.xy,0,1)
        self.stack_steps = set()
        for run in circle_stacks(objects):
            self.xy[run] = self.xy[run].mean(axis=0)
            self.stack_steps.update(range(run.start,run.stop-1))
        self.tails = np.array([(o.end_x,o.end_y) for o in objects])/SCALE
        self.duration = np.array([o.end-o.start for o in objects])

    def sample(self, ms):
        i = self.starts.searchsorted(ms, side='right')-1
        held = [False,False]
        if i < 0:
            return self.xy[0], held
        if ms < self.ends[i]:
            held[self.keys[i]] = True
        elapsed = ms-self.starts[i]
        follow = max(0., self.duration[i]-32)
        tail = self.tails[i] if follow else self.xy[i]
        if elapsed <= 32:
            return self.xy[i], held
        if follow and elapsed < self.duration[i]:
            return self.xy[i]+(tail-self.xy[i])*((elapsed-32)/follow), held
        if i+1 == len(self.starts):
            return tail, held
        remaining = self.starts[i+1]-ms
        fraction = min(1., remaining/max(1., min(180.,self.starts[i+1]-self.starts[i]-32-follow)))
        return tail+(self.xy[i+1]-tail)*(1-fraction), held


def episode(path):
    with np.load(path,allow_pickle=False) as data:
        chart = parse_beatmap(Path('dataset-download/maps')/(str(data['beatmap_md5'])+'.osu'))
        assert chart.md5 == str(data['beatmap_md5'])
        return chart, *targets(chart,data)


def train():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = NoteGRU()
    opt = torch.optim.AdamW(model.parameters(),lr=.006)
    samples = [episode(Path(f'work/episodes/{n}.npz')) for n in (4123708,4123726)]
    print('matched presses', [len(ids) for _,ids,_ in samples])
    for epoch in range(25):
        for chart, ids, y in samples:
            pred = model(chart)[ids]
            loss = nn.functional.smooth_l1_loss(pred[:,:4],y[:,:4],beta=.2)
            loss += .1*nn.functional.binary_cross_entropy_with_logits(pred[:,4], y[:,4])
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.save(dict(model_kind=KIND,model_state=model.state_dict(),epoch=epoch+1,
                    train_maps=[c.md5 for c,_,_ in samples]),'work/gru-notes.pt')


if __name__ == '__main__':
    train()
