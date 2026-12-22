import unittest

from osu_replay_ml.benchmark import create_parser, measure, summarize_ms


class BenchmarkTests(unittest.TestCase):
    def test_summary(self):
        self.assertEqual(summarize_ms([2]), {"p50": 2, "p95": 2, "p99": 2, "n": 1})
        values = summarize_ms(list(range(101)))
        self.assertEqual(values, {"p50": 50, "p95": 95, "p99": 99, "n": 101})

    def test_warmups_are_excluded_and_steps_repeated(self):
        calls = []

        def gen(limit=None):
            if limit is None:
                while True:
                    calls.append("warmup")
                    yield None, None, 1000, 1000
            else:
                calls.append("reset")
                for _ in range(limit):
                    yield None, None, 1, 2

        result = measure(gen, warmup=3, steps=4, repeat=2)
        self.assertEqual(calls, ["warmup", "warmup", "warmup", "reset", "reset"])
        self.assertEqual(result["model_ms"]["p99"], 1)
        self.assertEqual(result["full_step_ms"]["p99"], 2)
        self.assertEqual(result["full_step_ms"]["n"], 8)

    def test_parser_defaults(self):
        self.assertEqual(create_parser().parse_args(["--synthetic"]).chunk, 1)

    def test_synthetic_smoke_if_torch_installed(self):
        import importlib.util
        if importlib.util.find_spec("torch") is None or importlib.util.find_spec("numpy") is None:
            self.skipTest("PyTorch and NumPy are required for an actual inference smoke")
        from osu_replay_ml.benchmark import run

        opts = ["--synthetic", "--warmup", "1", "--steps", "2", "--repeat", "1"]
        for kind in ("mlp", "gru"):
            with self.subTest(kind=kind):
                result = run(create_parser().parse_args(opts + ["--model", kind]))
                self.assertEqual(result["scope"], "synthetic smoke only")
                self.assertEqual(result["pytorch"]["model_ms"]["n"], 2)
                self.assertGreater(result["pytorch"]["full_step_ms"]["p99"], 0)

    def test_decoding_blocks_invalid_repeated_presses_and_releases(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is required for decoding")
        from osu_replay_ml.benchmark import decode_edges

        logits = np.array([[[[0, 5, -1], [1, 0, 10]],
                            [[1, 10, 0], [1, 0, 10]],
                            [[0, 1, 5], [1, 10, 0]]]], dtype=np.float32)
        held = np.zeros(2, dtype=bool)
        np.testing.assert_array_equal(decode_edges(logits, held, np), [[1, 0], [0, 0], [2, 1]])
        np.testing.assert_array_equal(held, [False, True])
