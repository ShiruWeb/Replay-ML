import hashlib
import lzma
import struct
import unittest
from pathlib import Path
import tempfile

import numpy as np
from osu_replay_ml.data import (FEATURE_DIM, EpisodeDataset, FormatError, grouped_split,
                                 main, make_episode, parse_beatmap, parse_replay)

MAP = b"""osu file format v14

[General]
Mode:0
[Metadata]
BeatmapSetID:5
[Difficulty]
CircleSize:4
OverallDifficulty:6
SliderMultiplier:1
[TimingPoints]
0,500,4,0,0,100,1,0
120,-50,4,0,0,100,0,0
[HitObjects]
90,80,40,1,0,0:0:0:0:
100,100,120,2,0,L|180:100,2,80
256,192,560,8,0,640,0:0:0:0:
"""

def build(frames, md5=None, mods=0):
    def s(value):
        if not value:
            return b"\x00"
        return b"\x0b" + bytes([len(value)]) + value
    comp = lzma.compress(frames.encode(), format=lzma.FORMAT_ALONE)
    return (struct.pack("<Bi",0,20240101)
            + s(md5 or hashlib.md5(MAP, usedforsecurity=False).hexdigest().encode())
            + s(b"fixture") + s(b"unused") + bytes(19) + struct.pack("<I",mods)
            + s(b"") + bytes(8) + struct.pack("<i",len(comp)) + comp + bytes(8))


class DataTests(unittest.TestCase):
    def test_slider_before_first_timing_point(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"early.osu"
            path.write_bytes(MAP.replace(b"0,500,4", b"121,500,4"))
            # The green point at 120 still doubles the slider velocity.
            self.assertAlmostEqual(parse_beatmap(path).objects[1].end,520.)
            path.write_bytes(MAP.replace(b"0,500,4", b"121,500,4")
                             .replace(b"120,-50",b"122,-50"))
            self.assertAlmostEqual(parse_beatmap(path).objects[1].end,920.)
            path.write_bytes(MAP.replace(b"0,500,4,0,0,100,1,0",b""))
            with self.assertRaisesRegex(FormatError,"no red timing point"):
                parse_beatmap(path)

    def test_map_replay_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root/"test.osu"
            path.write_bytes(MAP)
            bm = parse_beatmap(path)
            self.assertEqual(bm.beatmapset_id,"5")
            self.assertEqual(bm.difficulty,(6,4,6,5))
            self.assertEqual(bm.objects[1].end,520)
            self.assertEqual(bm.objects[1].end_x,100) # reverse repeat
            self.assertEqual(bm.objects[2].end,640)
            r = root/"test.osr"
            r.write_bytes(build("0|256|-500|0,-5|256|-500|0,5|0|0|0,9|90|80|5,"
                                "2|91|80|0,5|92|80|0,34|90|80|2,"
                                "600|256|192|0,-12345|0|0|11,"))
            replay = parse_replay(r,bm)
            self.assertEqual(replay.time_ms.tolist(),[0,9,11,16,50,650])
            episode = make_episode(bm,replay)
            self.assertEqual(episode["features"].shape[1], FEATURE_DIM)
            self.assertTrue(episode["edge_collision"][2,0])
            self.assertFalse(episode["mask"][2])
            self.assertFalse(episode["mask"][10])
            self.assertAlmostEqual(float(episode["edge_offset"][7,1]),.25)
            self.assertEqual(episode["raw_edges"].tolist()[:2],[[9,0,1],[11,0,2]])
            out = root/"converted.npz"
            main(["convert",str(path),str(r),str(out)])
            np.testing.assert_equal(EpisodeDataset([out])[0]["raw_edges"],episode["raw_edges"])

    def test_reject_bad_id_mod_and_fractional(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"m.osu"
            p.write_bytes(MAP)
            bm=parse_beatmap(p)
            r = Path(tmp)/"r.osr"
            for data in [build("0|0|0|0,1|0|0|0", b"nope"), build("0|0|0|0",mods=64),
                         build("0|0|0|0,0.5|0|0|0"), build("0|0|0|0")[:-10]]:
                r.write_bytes(data)
                with self.assertRaises(FormatError):
                    parse_replay(r,bm)

    def test_deterministic_double_holdout(self):
        records=[dict(beatmapset_id=m,player_id=p) for m in range(1,11) for p in range(10)]
        split = grouped_split(records)
        self.assertEqual(split,grouped_split(iter(records)))
        self.assertEqual(sum(map(len,split.values())),100)
        fields=("player_id","beatmapset_id")
        sets={k:[{records[i][f] for i in split[k]} for f in fields]
              for k in ("train","validation","test")}
        self.assertTrue(all(split[k] for k in sets))
        for field in range(2):
            self.assertFalse(sets["train"][field]&sets["test"][field])
            self.assertFalse(sets["validation"][field]&sets["test"][field])
            self.assertFalse(sets["train"][field]&sets["validation"][field])
