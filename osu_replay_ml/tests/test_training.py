import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from osu_replay_ml.model import GRUPolicy
from osu_replay_ml.train import Windows, class_weights, losses, main, read_episode, synthetic_episodes


class TrainingTests(unittest.TestCase):
    def test_padding_burn_in_and_edge_mask(self):
        episodes, _ = synthetic_episodes()
        windows = Windows(episodes, length=50, burn_in=7)
        features, xy, keys, valid, mask, offset = windows[1]
        self.assertEqual(features.shape, (57, 8))
        self.assertEqual(valid.sum(), 21)
        self.assertEqual(mask.sum(), 14)
        self.assertFalse(mask[:7].any())
        feature_tensor = torch.from_numpy(features)[None]
        output = GRUPolicy(8, hidden_dim=8)(feature_tensor)
        batched = [torch.as_tensor(v)[None] for v in (xy, keys, valid, mask, offset)]
        loss = losses(output, *batched, class_weights(episodes))
        self.assertTrue(loss.isfinite())
        batched[4][~batched[3]] = 200
        torch.testing.assert_close(loss, losses(output, *batched, class_weights(episodes)))
        loss.backward()

    def test_optional_npz_fields(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "episode.npz"
            np.savez(path, features=np.ones((3, 5)), xy=np.full((3, 2), 0.5), keys=np.zeros((3, 2)))
            episode = read_episode(path)
            self.assertTrue(episode.mask.all())
            self.assertTrue(np.isnan(episode.offset).all())
            np.savez(path, features=np.ones((3, 5)), xy=np.zeros((3, 2)), keys=np.full((3, 2), 1.5))
            with self.assertRaises(ValueError):
                read_episode(path)

    def test_synthetic_checkpoint(self):
        with TemporaryDirectory() as d:
            out = Path(d) / "checkpoint.pt"
            main(["--synthetic", "--out", str(out), "--epochs", "1", "--hidden-dim", "8", "--length", "32", "--burn-in", "8"])
            state = torch.load(out, map_location="cpu", weights_only=True)
            self.assertEqual(state["dataset_label"], "synthetic_non_gameplay")
            self.assertEqual(state["epoch"], 1)
            self.assertTrue(np.isfinite(state["val_loss"]))
            model = GRUPolicy(state["input_dim"], hidden_dim=state["hidden_dim"])
            model.load_state_dict(state["model_state"])


if __name__ == "__main__":
    unittest.main()
