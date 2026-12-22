import unittest
from osu_replay_ml.state import GameState, iter_offline_ticks

try:
    import torch
except ModuleNotFoundError:
    torch = None


class ClockTests(unittest.TestCase):
    def test_lead_in_is_not_map_zero(self):
        events = list(iter_offline_ticks((-8, 0, 8), attempt_id="r", first_object_ms=8))
        self.assertEqual([x.phase for x in events], ["start", "tick", "tick", "tick", "end"])
        self.assertEqual([x.seq for x in events], list(range(5)))
        self.assertEqual(events[0].map_time_ms, -8)
        self.assertEqual(events[2].map_time_ms, 0)
        self.assertEqual(events[3].map_time_ms, events[3].first_object_ms)
        self.assertEqual(list(iter_offline_ticks([], attempt_id="empty")), [])

    def test_bad_clock(self):
        with self.assertRaises(ValueError):
            list(iter_offline_ticks([0, -8], attempt_id="r"))
        with self.assertRaises(ValueError):
            GameState("r", 0, "start", float("nan"))


@unittest.skipIf(torch is None, "PyTorch not installed")
class ModelTests(unittest.TestCase):
    def test_shapes_gradient_and_stream_equivalence(self):
        from osu_replay_ml.model import GRUPolicy, MLPPolicy
        torch.manual_seed(7)
        x = torch.randn(2, 6, 9)
        for policy in (GRUPolicy(9), MLPPolicy(9)):
            policy.eval()
            full = policy(x)
            first = policy(x[:, :3])
            second = policy(x[:, 3:], first.hidden)
            self.assertEqual(full.xy.shape, (2, 6, 2))
            self.assertEqual(full.key_logits.shape, (2, 6, 2, 3))
            self.assertEqual(full.edge_offsets.shape, (2, 6, 2))
            self.assertEqual(full.hidden is None, isinstance(policy, MLPPolicy))
            for expected, a, b in zip(full[:3], first[:3], second[:3]):
                torch.testing.assert_close(expected, torch.cat([a, b], 1))
            (full.xy.mean() + full.key_logits.mean() + full.edge_offsets.mean()).backward()
            self.assertTrue(all(x.grad is not None for x in policy.parameters()))

    def test_transition_mask(self):
        from osu_replay_ml.model import mask_key_logits
        logits = torch.zeros(1, 2, 3)
        output = mask_key_logits(logits, torch.tensor([[False, True]]))
        self.assertTrue(torch.isneginf(output[0, 0, 2]))
        self.assertTrue(torch.isneginf(output[0, 1, 1]))
        self.assertEqual(output[0, 0, 1].item(), 0)
        self.assertEqual(output[0, 1, 2].item(), 0)


if __name__ == "__main__":
    unittest.main()
