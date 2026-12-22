import sys
import unittest
from unittest.mock import patch, Mock

if sys.platform != 'win32':
    raise unittest.SkipTest('Windows input')
from osu_replay_ml import live


class InputTests(unittest.TestCase):
    def test_exclusive_switch(self):
        with patch.object(live, 'user32') as win:
            ctrl = live.Controls()
            ctrl.keys([False, True])
            ctrl.keys([True, True])
            ctrl.keys([True, False])
            ctrl.release()
            self.assertEqual([(c.args[0], c.args[2]) for c in win.keybd_event.call_args_list],
                             [(88,0),(88,2),(90,0),(90,2)])

    def test_paused_or_unfocused(self):
        with patch.object(live,'user32') as win:
            ctrl = live.Controls()
            ctrl.keys([True,False])
            ctrl.release()
            ctrl.release()
            self.assertEqual(win.keybd_event.call_count,2)
            self.assertFalse(any(ctrl.held))

    def test_timeout_waits_for_release_before_rearming(self):
        with patch.object(live,'user32') as win, patch.object(live.time,'monotonic') as now:
            ctrl = live.Controls()
            ctrl.corners = [(0,0),(512,384)]
            for ms,held,active in [(0,True,True),(510,True,False),(523,True,False),
                                   (536,True,False),(600,False,False),(900,True,False)]:
                now.return_value = ms/1000
                ctrl.apply([.5,.5],[held,False],active_hold=active,max_hold_ms=500)
            self.assertEqual([(c.args[0], c.args[2]) for c in win.keybd_event.call_args_list],
                             [(90,0),(90,2),(90,0)])

class PlaybackClockTests(unittest.TestCase):
    def test_preview_reset_and_stale_pause(self):
        clock = live.PlaybackClock()
        def ready(ms, now, paused=False, playing=True):
            return clock.update(playing,paused,ms,13,False,now)
        self.assertFalse(ready(124957,0,playing=False))
        self.assertFalse(ready(129760,4.8))
        self.assertFalse(ready(132028,7.2,True))
        self.assertTrue(ready(27,7.34,True))
        self.assertTrue(ready(50,7.36,True))
        self.assertFalse(ready(50,7.40,True))
        self.assertFalse(ready(50,7.41,playing=False))

    def test_zero_clock_must_move_before_input(self):
        clock = live.PlaybackClock()
        self.assertFalse(clock.update(True,False,65000,13,False,0))
        self.assertFalse(clock.update(True,True,0,13,False,1))
        self.assertFalse(clock.update(True,False,0,13,False,2))
        self.assertTrue(clock.update(True,True,4,13,False,2.004))

    def test_negative_preroll_and_pause(self):
        clock = live.PlaybackClock()
        self.assertFalse(clock.update(True,False,-1500,13,False,0))
        self.assertTrue(clock.update(True,False,-1480,13,False,.020))
        self.assertTrue(clock.update(True,False,500,13,True,2.))
        self.assertFalse(clock.update(True,True,500,13,True,2.001))
