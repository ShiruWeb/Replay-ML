"""Local-only .osu/.osr conversion and offline episode datasets.

Pilot accepts legacy-format standard NoMod, integer frame deltas, and maps v6+.
It does not promise parity with every stable/lazer version or judge gameplay.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import lzma
import math
import random
import re
import struct
import numpy as np

HZ = 125
FEATURE_DIM = 37
MAX_FILE = 32 * 1024**2
MAX_DECODED = 64 * 1024**2
MAX_DURATION_MS = 30 * 60 * 1000


class FormatError(ValueError):
    pass


@dataclass(frozen=True)
class HitObject:
    start: float
    end: float
    x: float
    y: float
    kind: int  # circle / slider / spinner
    repeats: int
    end_x: float
    end_y: float
    path: tuple | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Beatmap:
    md5: str
    beatmapset_id: str | None
    difficulty: tuple[float, float, float, float]  # AR, CS, OD, HP
    objects: tuple[HitObject, ...]


@dataclass(frozen=True)
class Replay:
    time_ms: np.ndarray
    xy: np.ndarray
    key_state: np.ndarray
    client_version: int


def _read(path):
    with open(path, "rb") as f:
        data = f.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:
        raise FormatError("input file exceeds size limit")
    return data


def _require(ok, msg):
    if not ok:
        raise FormatError(msg)


def _finite(*items):
    _require(all(math.isfinite(x) for x in items), "non-finite numeric field")


def _bezier(points, u):
    pts = np.array(points, dtype=np.float64)
    while len(pts) > 1:
        pts = (1 - u) * pts[:-1] + u * pts[1:]
    return pts[0]


def _slider_path(kind, control, length):
    _require(kind in ("L", "B", "P", "C"), "unsupported slider curve")
    _require(2 <= len(control) <= 64, "invalid or excessively complex slider")
    pts = np.asarray(control, dtype=np.float64)
    if kind == "L":
        path = pts
    elif kind == "P" and len(pts) == 3:
        a, b, c = pts
        A = 2 * np.stack((b - a, c - a))
        if abs(np.linalg.det(A)) < 1e-8:
            path = pts
        else:
            center = np.linalg.solve(A, np.array([b @ b - a @ a, c @ c - a @ a]))
            angles = np.arctan2(*(pts - center)[:, ::-1].T)
            start, mid, stop = angles
            sweep = (stop - start) % (2 * np.pi)
            if (mid - start) % (2 * np.pi) > sweep:
                sweep -= 2 * np.pi
            t = start + sweep * np.linspace(0, 1, 257)
            path = center + np.linalg.norm(a - center) * np.stack((np.cos(t), np.sin(t)), axis=-1)
    elif kind == "C":
        chunks = []
        u = np.linspace(0, 1, 65)[:, None]
        for i in range(len(pts) - 1):
            a, b, c, d = pts[max(0, i-1)], pts[i], pts[i+1], (
                pts[i+2] if i+2 < len(pts) else 2 * pts[i+1] - pts[i])
            chunks.append(.5 * (2*b + (-a+c)*u + (2*a-5*b+4*c-d)*u**2 + (-a+3*b-3*c+d)*u**3))
        path = np.concatenate(chunks)
    else:
        segments, begin = [], 0
        for i in range(1, len(pts)):
            if np.array_equal(pts[i], pts[i-1]):
                segments.append(pts[begin:i])
                begin = i
        segments.append(pts[begin:])
        path = np.array([_bezier(s, t) for s in segments if len(s) >= 1
                         for t in np.linspace(0, 1, 65)])
    dist = np.linalg.norm(np.diff(path, axis=0), axis=1)
    keep = np.r_[True, dist > 1e-9]
    path = path[keep]
    if len(path) == 1 or length == 0:
        return np.zeros(1), path[:1]
    dist = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(dist)]
    j = min(len(path) - 2, int(np.searchsorted(cum, length, side="right")) - 1)
    tail = path[j] + ((length - cum[j]) / dist[j]) * (path[j+1]-path[j])
    stop = int(np.searchsorted(cum, length))
    return np.r_[cum[:stop]/length, 1.], np.vstack((path[:stop],tail))


def _slider_end(kind, control, length):
    return tuple(_slider_path(kind, control, length)[1][-1])


def parse_beatmap(path) -> Beatmap:
    raw = _read(path)
    try:
        sections = {}
        section = ""
        lines = raw.decode("utf-8-sig").splitlines()
        version = re.fullmatch(r"osu file format v(\d+)", lines[0].strip())
        _require(version and 6 <= int(version[1]) <= 14, "expected .osu format v6–v14")
        for line in lines[1:]:
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1]
                _require(section not in sections, "duplicate beatmap section")
                sections[section] = []
            elif section:
                sections[section].append(line)
        def fields(section):
            return dict(tuple(p.strip() for p in line.split(":", 1))
                        for line in sections.get(section, []) if ":" in line)
        _require(fields("General").get("Mode", "0") == "0", "only osu!standard is supported")
        d = fields("Difficulty")
        od = float(d.get("OverallDifficulty", 5))
        difficulty = (float(d.get("ApproachRate", od)), float(d.get("CircleSize", 5)), od,
                      float(d.get("HPDrainRate", 5)))
        sv = float(d.get("SliderMultiplier", 1.4))
        _finite(*difficulty, sv)
        _require(all(0 <= z <= 10 for z in difficulty) and 0 < sv <= 10, "invalid difficulty")
        tempo = []
        for point in sections.get("TimingPoints", []):
            row = point.split(",")
            t, length = map(float, row[:2])
            _finite(t, length)
            inherit = row[6] == "0" if len(row) > 6 else length < 0
            _require((inherit and length < 0) or (not inherit and length > 0),
                     "unsupported timing point")
            tempo.append((t, length, inherit))
        tempo.sort(key=lambda t: t[0])
        objects = []
        last_t = -math.inf
        # Like lazer TimingPointAt, extend the first red point backwards.
        # Inherited speed changes still apply only from their own timestamps.
        bpm_ms = next((length for _,length,inherit in tempo if not inherit), None)
        pi, local_sv = 0, 1.
        for line in sections.get("HitObjects", []):
            row = line.split(",")
            x, y, start = map(float, row[:3])
            _finite(x, y, start)
            _require(-10000 <= start <= MAX_DURATION_MS and start >= last_t,
                     "beatmap times must be sorted and in range")
            last_t = start
            flags = int(row[3])
            kinds = flags & (1 | 2 | 8 | 128)
            _require(kinds in (1, 2, 8), "unsupported hit-object type")
            end, repeats, end_x, end_y = start, 1, x, y
            slider_path = None
            while pi < len(tempo) and tempo[pi][0] <= start:
                _, length, inherit = tempo[pi]
                if inherit:
                    local_sv = max(.1, min(10., -100. / length))
                else:
                    bpm_ms, local_sv = length, 1.
                pi += 1
            if kinds == 2:
                points = row[5].split("|")
                curve = points[0]
                control = [(x, y)] + [tuple(map(float, s.split(":"))) for s in points[1:]]
                for p in control:
                    _require(len(p) == 2, "invalid slider control point")
                    _finite(*p)
                repeats, distance = int(row[6]), float(row[7])
                _finite(distance)
                _require(1 <= repeats <= 100, f"slider at {start:g} ms: invalid repeats {repeats}")
                _require(0 <= distance <= 100000, f"slider at {start:g} ms: invalid distance {distance:g}")
                _require(bpm_ms is not None, f"slider at {start:g} ms: no red timing point in map")
                end = start + repeats * bpm_ms * distance / (sv * local_sv * 100.)
                slider_path = _slider_path(curve, control, distance)
                tail = slider_path[1][-1]
                if repeats % 2:
                    end_x, end_y = tail
            elif kinds == 8:
                end = float(row[5])
            _require(start <= end <= MAX_DURATION_MS, "object end out of range")
            objects.append(HitObject(start, end, x, y, {1:0, 2:1, 8:2}[kinds],
                                     repeats, end_x, end_y, slider_path))
        _require(bool(objects), "beatmap has no playable hit objects")
        sid = fields("Metadata").get("BeatmapSetID")
        sid = sid if sid is not None and sid.isdigit() and int(sid) > 0 else None
        return Beatmap(hashlib.md5(raw, usedforsecurity=False).hexdigest(),
                       sid, difficulty, tuple(objects))
    except FormatError:
        raise
    except (IndexError, ValueError, UnicodeError) as e:
        raise FormatError("malformed .osu file") from e


class _Reader:
    def __init__(self, data):
        self.data = data
        self.i = 0

    def take(self, n):
        _require(n >= 0 and self.i + n <= len(self.data), "truncated replay")
        data = self.data[self.i:self.i+n]
        self.i += n
        return data

    def n(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]

    def string(self):
        flag = self.n("B")
        if flag == 0:
            return b""
        _require(flag == 11, "invalid replay string marker")
        length = 0
        for i in range(4):
            byte = self.n("B")
            length |= (byte & 127) << (7*i)
            if byte < 128:
                _require(length <= 1_000_000, "replay string too large")
                return self.take(length)
        raise FormatError("invalid replay string length")


def parse_replay(path, beatmap: Beatmap) -> Replay:
    r = _Reader(_read(path))
    _require(r.n("B") == 0, "only osu!standard replays are supported")
    version = r.n("i")
    _require(20130319 <= version < 30_000_000, "only legacy clients dated 2013+ are supported")
    checksum = r.string().lower()
    _require(checksum == beatmap.md5.encode(), "replay/map MD5 mismatch")
    r.string()  # do not retain player name
    r.string()
    r.take(6*2 + 4 + 2 + 1)  # score header
    _require(r.n("I") == 0, "only NoMod replays are supported")
    r.string()  # life bar
    r.take(8)  # played-at ticks
    compressed = r.take(r.n("i"))
    r.take(8 if version >= 20140721 else 4)  # legacy online ID
    try:
        dec = lzma.LZMADecompressor(format=lzma.FORMAT_ALONE, memlimit=128*1024**2)
        decoded = dec.decompress(compressed, max_length=MAX_DECODED + 1)
        _require(len(decoded) <= MAX_DECODED and dec.eof and not dec.unused_data,
                 "truncated, oversized or concatenated replay stream")
        decoded = decoded.decode("ascii")
        ts, xy, keys = [], [], []
        now, seeded = 0, False
        for frame in decoded.split(","):
            if not frame:
                continue
            _require(not seeded, "unexpected frame after RNG seed")
            a, b, c, d = frame.split("|")
            delta = int(a)
            if delta == -12345:
                int(d)
                seeded = True
                continue
            now += delta
            _require(-10000 <= now <= MAX_DURATION_MS, "replay timestamp out of range")
            x, y, bits = float(b), float(c), int(d)
            _finite(x, y)
            _require(0 <= bits <= 31 and abs(x) <= 16384 and abs(y) <= 16384,
                     "implausible replay coordinates or key flags")
            ts.append(now)
            xy.append((x, y))
            keys.append((bool(bits & 5), bool(bits & 10)))
        # Stable preroll sentinels and time correction follow ppy/osu LegacyScoreDecoder.
        if len(ts) >= 2 and ts[1] < ts[0]:
            ts[0], ts[1] = 0, ts[0]
        if len(ts) >= 3 and ts[0] > ts[2]:
            ts[0] = ts[1] = ts[2]
        out = []
        for i, t in enumerate(ts):
            if i < 2 and xy[i] == (256., -500.):
                continue
            if out and t < ts[out[-1]]:
                raise FormatError("backwards replay timing outside preroll is unsupported")
            out.append(i)
        ts, xy, keys = ([values[i] for i in out] for values in (ts,xy,keys))
        _require(len(ts) >= 2 and ts[-1] > ts[0], "replay has too few frames")
        return Replay(np.asarray(ts, np.int32), np.asarray(xy, np.float32),
                      np.asarray(keys, bool), version)
    except FormatError:
        raise
    except (lzma.LZMAError, UnicodeError, ValueError) as e:
        raise FormatError("malformed .osr replay (fractional legacy deltas unsupported)") from e


def _episode_features(beatmap, time_ms):
    objects = beatmap.objects
    starts = np.array([obj.start for obj in objects])
    f = np.zeros((len(time_ms), FEATURE_DIM), dtype=np.float32)
    f[:, -4:] = np.asarray(beatmap.difficulty, np.float32) / 10
    current = np.searchsorted(starts, time_ms, side="right") - 1
    for slot in range(3):
        for i, index in enumerate(current+slot):
            if index < 0 or index >= len(objects):
                continue
            o = objects[index]
            a = 11*slot
            f[i, a:a+11] = (1, np.clip((o.start-time_ms[i])/1000, -4, 4),
                            np.clip((o.end-time_ms[i])/1000, -4, 4), o.x/512, o.y/384,
                            o.kind == 0, o.kind == 1, o.kind == 2,
                            min(o.repeats,20)/20, o.end_x/512, o.end_y/384)
    return f


def make_episode(beatmap: Beatmap, replay: Replay, hz: int = HZ, max_gap_ms: int = 100):
    _require(hz == HZ, "pilot only supports 125 Hz")
    ts = replay.time_ms
    key_state = replay.key_state
    _require(ts[0] <= beatmap.objects[0].start + 200, "replay starts too late")
    _require(ts[-1] >= max(o.end for o in beatmap.objects)-200, "incomplete replay")
    step = 1000 // hz
    t = np.arange((int(ts[0]) // step)*step,
                  (int(ts[-1]) // step + 2)*step, step, dtype=np.int32)
    next_index = np.searchsorted(ts, t, side="left")
    prev_index = np.searchsorted(ts, t, side="right") - 1
    prev = ts[np.clip(prev_index, 0, len(ts)-1)]
    following = ts[np.clip(next_index, 0, len(ts)-1)]
    gap = (prev_index >= 0) & (next_index < len(ts)) & ((following-prev) <= max_gap_ms)
    # An observed tick after a long gap does not recover the preceding unknown interval.
    cursor = np.searchsorted(ts, t-step, side="right") - 1
    gap &= (cursor < 0) | ((following-ts[np.clip(cursor,0,len(ts)-1)]) <= max_gap_ms)
    mask = gap.copy()
    # Use last frame on duplicate timestamps; preserve all original input edges below.
    unique = np.r_[ts[1:] != ts[:-1], True]
    xy = np.column_stack([np.interp(t, ts[unique], p[unique])
                          for p in replay.xy.T]).astype(np.float32)
    xy /= np.asarray([512,384], dtype=np.float32)
    keys = np.zeros((len(t), 2), dtype=np.int64)
    offsets = np.zeros((len(t), 2), dtype=np.float32)
    collisions = np.zeros((len(t), 2), dtype=bool)
    raw_events = []
    changes = np.diff(key_state, axis=0, prepend=np.zeros((1,2), dtype=bool))
    for k, side in zip(*np.nonzero(changes)):
        stamp = int(ts[k])
        action = 1 if key_state[k,side] else 2
        # Bucket (t-step,t], fractional position measured from its left boundary.
        index = (stamp - int(t[0]) + step - 1) // step
        if keys[index,side]:
            collisions[index,side] = True
        keys[index,side] = action
        offsets[index,side] = (stamp-t[index]+step)/step
        raw_events.append((stamp, side, action))
    mask &= ~np.any(collisions, axis=1)
    return dict(features=_episode_features(beatmap, t), xy=xy, keys=keys, mask=mask,
                time_ms=t, raw_time_ms=ts, raw_xy=replay.xy, raw_key_state=key_state,
                raw_edges=np.asarray(raw_events, dtype=np.int32).reshape(-1,3),
                edge_offset=offsets, edge_collision=collisions, hz=np.int64(hz),
                beatmap_md5=np.str_(beatmap.md5), beatmapset_id=np.str_(beatmap.beatmapset_id or ''), client_version=np.int32(replay.client_version))


def grouped_split(records, seed=7, fractions=(.7,.15,.15)):
    """Strict two-axis split; records at mixed intersections are quarantined.

    Input dicts have player_id, and either beatmapset_id or beatmap_md5
    (prefer map_family_id including near-duplicates when available).
    Returns index lists; empty usable splits are possible for sparse corpora.
    """
    names = ("train","validation","test")
    _require(len(fractions) == 3 and all(f >= 0 for f in fractions) and
             math.isclose(sum(fractions), 1.), "invalid split fractions")
    def group(r):
        if r.get("map_family_id") not in (None, "", 0, "0", -1, "-1"):
            return "family:" + str(r["map_family_id"])
        if r.get("beatmapset_id") not in (None, "", 0, "0", -1, "-1"):
            return "set:" + str(r["beatmapset_id"])
        return "map:" + str(r["beatmap_md5"])
    records = list(records)
    for r in records:
        _require(r.get("player_id") not in (None, ""), "missing pseudonymous player_id")
    def partition(values, salt):
        g = sorted(set(map(str, values)))
        random.Random(f"{seed}:{salt}").shuffle(g)
        expected = [len(g)*f for f in fractions]
        counts = [int(x) for x in expected]
        if len(g) >= sum(f > 0 for f in fractions):
            counts = [max(1,c) if f > 0 else 0 for c,f in zip(counts,fractions)]
        while sum(counts) > len(g):
            i = max((i for i in range(3) if counts[i] > 1), key=lambda i: counts[i]-expected[i])
            counts[i] -= 1
        while sum(counts) < len(g):
            i = max(range(3), key=lambda i: expected[i]-counts[i])
            counts[i] += 1
        labels = [n for n,c in zip(names,counts) for _ in range(c)]
        return dict(zip(g,labels))
    maps = partition((group(r) for r in records), "maps")
    players = partition((r["player_id"] for r in records), "players")
    out = {k: [] for k in (*names, "quarantine")}
    for i,r in enumerate(records):
        m, p = maps[group(r)], players[str(r["player_id"])]
        out[m if m == p else "quarantine"].append(i)
    return out


class EpisodeDataset:
    """Lazy .npz episodes; select split paths before constructing training dataset."""
    def __init__(self, paths):
        self.paths = tuple(Path(p) for p in paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with np.load(self.paths[i], allow_pickle=False) as z:
            fields = {k: z[k] for k in z.files}
        f, xy, keys = (fields[k] for k in ("features","xy","keys"))
        _require(f.ndim == 2 and xy.shape == keys.shape == (len(f),2), "invalid episode shapes")
        return fields


def synthetic_episode(seed=7):
    """Smoketest: toy cursor/keys sampled independently of map objects."""
    _require(seed >= 0, 'synthetic seed must be non-negative')
    tm, tr = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    objs = tuple(HitObject(t,t,float(x),float(y),0,1,float(x),float(y))
                 for t,(x,y) in zip([256,704,1152], tm.uniform([64,48],[448,336],(3,2))))
    bm = Beatmap(f"synthetic-{seed}", f"synthetic-map-{seed}", (5,4,5,5), objs)
    t = np.arange(0,1441,8,dtype=np.int32)
    anchors = np.arange(0,1441,160)
    target = tr.uniform([32,24],[480,360],(len(anchors),2))
    xy = np.column_stack([np.interp(t,anchors,p) for p in target.T]).astype(np.float32)
    keys = np.zeros((len(t),2),dtype=bool)
    for i, index in enumerate(tr.choice(np.arange(8,len(t)-8,6), size=12, replace=False)):
        keys[index:index+3,i%2] = True
    out = make_episode(bm,Replay(t,xy,keys,20240101))
    out.update(is_synthetic=np.bool_(True), player_id=np.str_(f"synthetic-player-{seed}"),
               map_family_id=np.str_(f"synthetic-family-{seed}"))
    return out


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    opt = sub.add_parser("convert")
    opt.add_argument("beatmap",type=Path)
    opt.add_argument("replay",type=Path)
    opt.add_argument("out",type=Path)
    opt.add_argument("--player-id", default="", help="user-supplied pseudonym (not account name)")
    opt.add_argument("--map-family-id", default="", help="group near-duplicate maps across sets")
    opt = sub.add_parser("synthetic")
    opt.add_argument("out",type=Path)
    opt.add_argument("--seed", type=int, default=7)
    args = cli.parse_args(argv)
    try:
        if args.action == "convert":
            bm = parse_beatmap(args.beatmap)
            episode = make_episode(bm,parse_replay(args.replay,bm))
            episode.update(is_synthetic=np.bool_(False), player_id=np.str_(args.player_id),
                           map_family_id=np.str_(args.map_family_id))
        else:
            episode = synthetic_episode(args.seed)
        # Exclusive output creation; never clobber inputs or outputs.
        with args.out.open("xb") as f:
            np.savez_compressed(f, **episode)
    except (FormatError, OSError) as exc:
        cli.error(str(exc))
    print(f"{args.out}: {sum(episode['mask'])}/{len(episode['mask'])} valid ticks; "
          f"{np.count_nonzero(episode['edge_collision'])} key collisions")


if __name__ == "__main__":
    main()
