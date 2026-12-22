"""Read lazer state through a local tosu instance and run the GRU."""
import argparse
import ctypes
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from .data import _episode_features, parse_beatmap
from .model import DenseOccupancyGRUPolicy, GRUPolicy
from .notes import NoteGRU, Plan, KIND
from .motion import MotionGRU, MotionPlan, KIND as MOTION
from .spin import SpinGRU, SpinPlan, KIND as SPIN
from .pace import PaceGRU, PacePlan, KIND as PACE
from .large import LargeGRU, KIND as LARGE

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
user32.SetProcessDPIAware()
user32.GetForegroundWindow.restype = ctypes.c_void_p
user32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
user32.GetClientRect.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
user32.ClientToScreen.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
kernel32.OpenProcess.restype = ctypes.c_void_p
kernel32.QueryFullProcessImageNameW.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_ulong)]
kernel32.CloseHandle.argtypes = [ctypes.c_void_p]


class Point(ctypes.Structure):
    _fields_ = [('x', ctypes.c_long), ('y', ctypes.c_long)]


class Rect(ctypes.Structure):
    _fields_ = [('left', ctypes.c_long), ('top', ctypes.c_long),
                ('right', ctypes.c_long), ('bottom', ctypes.c_long)]


def playfield_bounds(left, top, width, height):
    """Default lazer osu!standard playfield in physical client pixels."""
    if width <= 0 or height <= 0:
        raise ValueError('empty game window')
    field_width = 0.8 * min(width, height * 4 / 3)
    field_height = field_width * 3 / 4
    x = left + (width - field_width) / 2
    y = top + (height - field_height) / 2 + field_width * 8 / 512
    return (x, y), (x + field_width, y + field_height)


def game_window(expected_exe):
    hwnd = user32.GetForegroundWindow()
    pid = ctypes.c_ulong()
    if not hwnd or not user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)):
        return None
    process = kernel32.OpenProcess(0x1000, False, pid.value)
    if not process:
        return None
    try:
        path = ctypes.create_unicode_buffer(32768)
        size = ctypes.c_ulong(len(path))
        if not kernel32.QueryFullProcessImageNameW(process, 0, path, ctypes.byref(size)):
            return None
        return hwnd if os.path.normcase(os.path.normpath(path.value)) == os.path.normcase(os.path.normpath(str(expected_exe))) else None
    finally:
        kernel32.CloseHandle(process)


def current_playfield(hwnd):
    ini = Path(os.environ['APPDATA']) / 'osu' / 'game.ini'
    settings = {}
    for line in ini.read_text(encoding='utf-8-sig').splitlines():
        name, sep, value = line.partition('=')
        if sep:
            settings[name.strip()] = value.strip()
    if settings.get('Scaling', 'Off').lower() != 'off':
        raise ValueError('automatic calibration requires screen scaling Off')
    rect, origin = Rect(), Point()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)) or not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
        raise OSError('could not read osu! window geometry')
    return playfield_bounds(origin.x, origin.y, rect.right - rect.left, rect.bottom - rect.top)


class Controls:
    def __init__(self):
        self.corners = [None, None]
        self.held = [False, False]
        self.held_since = [None, None]
        self.timed_out = [False, False]
        self.enabled = False
        self.previous = {}

    def pressed(self, vk):
        down = bool(user32.GetAsyncKeyState(vk) & 0x8000)
        event = down and not self.previous.get(vk, False)
        self.previous[vk] = down
        return event

    def poll(self):
        if self.pressed(0x77):  # F8
            self.enabled = not self.enabled
            self.release()
            print('control:', 'on' if self.enabled else 'off', flush=True)
        return self.pressed(0x78)  # F9

    def release(self):
        self.keys([False, False])

    def keys(self, desired):
        if all(desired):
            desired = self.held.copy() if any(self.held) else [True, False]
        # Release before pressing, including X -> Z.
        for i in sorted(range(2), key=lambda k: desired[k]):
            vk = (0x5A, 0x58)[i]
            if desired[i] != self.held[i]:
                scan = user32.MapVirtualKeyW(vk, 0)
                user32.keybd_event(vk, scan, 0 if desired[i] else 2, 0)
                self.held[i] = desired[i]
                self.held_since[i] = time.monotonic() if desired[i] else None

    def apply(self, xy, held, *, active_hold, max_hold_ms):
        a, b = self.corners
        x = round(a[0] + max(0., min(1., xy[0])) * (b[0] - a[0]))
        y = round(a[1] + max(0., min(1., xy[1])) * (b[1] - a[1]))
        user32.SetCursorPos(x, y)
        now = time.monotonic()
        desired = []
        for i,requested in enumerate(held):
            since = self.held_since[i]
            if not requested:
                self.timed_out[i] = False
            elif since is not None and not active_hold and (now-since)*1000 >= max_hold_ms:
                # A timeout must not re-trigger the same hold on the next poll.
                self.timed_out[i] = True
            desired.append(requested and not self.timed_out[i])
        self.keys(desired)


def get_state(base):
    with urllib.request.urlopen(base + '/json/v2', timeout=1) as response:
        return json.load(response)


def supported_mods(mods):
    # No Fail changes failure handling but not the chart or playback speed.
    return all(mod.get('acronym') == 'NF' for mod in mods)


class PlaybackClock:
    """Filter the song preview still reported during lazer's loading screen."""
    def __init__(self):
        self.last = None
        self.ready = False
        self.was_playing = False
        self.advanced_at = None

    def update(self, playing, paused, ms, first, scored, now):
        prev = self.last
        entered = playing and not self.was_playing
        self.was_playing = playing
        self.last = ms
        if not playing:
            self.ready = False
            self.advanced_at = None
            return False

        rewind = prev is not None and ms < prev-32
        if rewind or entered:
            self.ready = False
            self.advanced_at = None
        moving = prev is not None and ms>prev
        # A preview can run for seconds in state 2. Wait for the actual
        # countdown, the audio clock reset, or a confirmed ongoing play.
        reset = rewind and ms <= max(150,first)
        audio_start = not entered and moving and (prev<=0 or 0<ms<=150)
        if reset or ms<0 or scored or audio_start:
            self.ready = True
        if not self.ready:
            return False
        if moving or (reset and ms>0):
            self.advanced_at = now
        if self.advanced_at is None:
            return False
        # tosu derives paused by comparing slower snapshots. A changing
        # clock near audio start outranks that stale flag, never a frozen one.
        age = now-self.advanced_at
        if paused:
            return ms<=min(150,first+80) and age<.025
        return age<.100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('work/gru-large-impact.pt'))
    parser.add_argument('--url', default='http://127.0.0.1:24050')
    parser.add_argument('--max-hold-ms', type=int, default=500,
                        help='release a stuck key after this many milliseconds outside sliders/spinners')
    args = parser.parse_args()
    if args.max_hold_ms <= 0:
        parser.error('--max-hold-ms must be positive')
    torch.set_num_threads(1)
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    kind = ck.get('model_kind')
    if kind in (PACE, LARGE):
        model = (LargeGRU() if kind == LARGE else PaceGRU()).eval()
        if 'replay_curves' in ck:
            model.replay_curves = ck['replay_curves'].numpy()
        if 'impact_samples' in ck:
            model.impact_samples = ck['impact_samples'].numpy()
    elif kind == SPIN:
        model = SpinGRU().eval()
    elif kind == MOTION:
        model = MotionGRU().eval()
    elif kind == KIND:
        model = NoteGRU().eval()
    elif kind not in ('gru_dense_occupancy_v1', 'gru') or ck.get('input_dim') != 37:
        raise ValueError('unsupported checkpoint')
    else:
        factory = DenseOccupancyGRUPolicy if kind == 'gru_dense_occupancy_v1' else GRUPolicy
        model = factory(ck['input_dim'], ck['hidden_dim']).eval()
    model.load_state_dict(ck['model_state'], strict=True)
    beatmap = hidden = None
    checksum = None
    previous_tick = None
    controls = Controls()
    clock = PlaybackClock()
    last_error = None
    print('automatic playfield; F8: toggle, F9: exit; keys Z/X', flush=True)
    try:
      with torch.inference_mode():
        while not controls.poll():
            poll_delay = .008
            try:
                state = get_state(args.url)
                info = state['beatmap']
                current = info['checksum']
                if current != checksum:
                    controls.release()
                    path = Path(state['folders']['songs']) / state['directPath']['beatmapFile']
                    beatmap = parse_beatmap(path)
                    if beatmap.md5 != current:
                        raise ValueError('beatmap checksum mismatch')
                    plan_type = {KIND: Plan, MOTION: MotionPlan, SPIN: SpinPlan, PACE: PacePlan, LARGE: PacePlan}.get(kind)
                    plan = plan_type(model, beatmap) if plan_type else None
                    checksum, hidden, previous_tick = current, None, None
                    clock = PlaybackClock()
                    print(f'map: {info["artist"]} - {info["title"]} [{info["version"]}]', flush=True)
                    # Parsing and inference may have taken several game frames.
                    continue
                ms = info['time']['live']
                tick = int(ms) // 8
                first = beatmap.objects[0].start
                playing = state['state']['number'] == 2
                running = clock.update(playing, state['game']['paused'], ms, first,
                                       bool(state['play'].get('hitErrorArray')), time.monotonic())
                if playing and (not clock.ready or first-100 <= ms <= first+40):
                    poll_delay = .002
                hwnd = game_window(Path(state['folders']['game']) / 'osu!.exe')
                mods_ok = supported_mods(state['play']['mods']['array'])
                if not hwnd or not mods_ok or info['mode']['number'] != 0:
                    controls.release()
                if not running:
                    controls.release()
                    hidden, previous_tick = None, None
                elif plan is not None:
                    if controls.enabled and hwnd and mods_ok and info['mode']['number'] == 0:
                        if previous_tick is not None and (tick < previous_tick or tick-previous_tick > 16):
                            controls.release()
                            previous_tick = None
                        if isinstance(plan,MotionPlan) and ms < plan.intro_start:
                            # Leave the real cursor untouched during the lead-in.
                            controls.release()
                            previous_tick = None
                        elif user32.GetForegroundWindow() == hwnd:
                            controls.corners = current_playfield(hwnd)
                            if previous_tick is None and isinstance(plan,MotionPlan) and ms<plan.starts[0]:
                                point = Point()
                                if not user32.GetCursorPos(ctypes.byref(point)):
                                    raise OSError('could not read initial cursor position')
                                a,b = np.asarray(controls.corners)
                                plan.begin_intro(ms, ([point.x,point.y]-a)/(b-a))
                            # A very early first note can already be held on
                            # the first usable clock sample. Send its head,
                            # not a point partway to the following object.
                            sample_ms = ms
                            if (previous_tick is None and plan.starts[0] <= ms < plan.ends[0]
                                    and ms <= first+32 and beatmap.objects[0].kind != 2):
                                sample_ms = plan.starts[0]
                            xy, desired = plan.sample(sample_ms)
                            previous_tick = tick
                            controls.apply(xy, desired, active_hold=any(
                                o.kind and o.start <= ms <= o.end for o in beatmap.objects),
                                max_hold_ms=args.max_hold_ms)
                        else:
                            controls.release()
                    else:
                        controls.release()
                        previous_tick = None
                elif tick != previous_tick:
                    if previous_tick is not None and (tick <= previous_tick or tick - previous_tick > 16):
                        controls.release()
                        hidden = None
                        previous_tick = None
                    start_tick = tick if previous_tick is None else previous_tick + 1
                    features = _episode_features(beatmap, np.arange(start_tick, tick + 1) * 8)
                    result = model(torch.from_numpy(features).unsqueeze(0), hidden)
                    if kind == 'gru_dense_occupancy_v1':
                        out, occupancy = result
                    else:
                        out = result
                    hidden, previous_tick = out.hidden, tick
                    if controls.enabled and hwnd and mods_ok and info['mode']['number'] == 0:
                        controls.corners = current_playfield(hwnd)
                        for index, frame_tick in enumerate(range(start_tick, tick + 1)):
                            if kind == 'gru_dense_occupancy_v1':
                                desired = [p >= ck['dense_state_threshold'] for p in occupancy[0, index].sigmoid().tolist()]
                            else:
                                logits = out.key_logits[0, index]
                                desired = []
                                for key, held in enumerate(controls.held):
                                    transition = 2 if held else 1
                                    desired.append(not held if logits[key, transition] > logits[key, 0] else held)
                            frame_ms = frame_tick * 8
                            active_hold = any(obj.kind in (1, 2) and obj.start <= frame_ms <= obj.end
                                              for obj in beatmap.objects)
                            controls.apply(out.xy[0, index].tolist(), desired,
                                           active_hold=active_hold, max_hold_ms=args.max_hold_ms)
                    else:
                        controls.release()
                last_error = None
            except (OSError, KeyError, ValueError) as exc:
                controls.release()
                if str(exc) != last_error:
                    print(f'waiting: {exc}', flush=True)
                    last_error = str(exc)
                checksum = beatmap = hidden = previous_tick = None
                time.sleep(.1)
            time.sleep(poll_delay)
    except KeyboardInterrupt:
        pass
    finally:
        controls.release()


if __name__ == '__main__':
    main()
