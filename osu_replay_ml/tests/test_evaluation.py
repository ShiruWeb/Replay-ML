import numpy as np
import pytest

from osu_replay_ml.metrics.evaluation import evaluate_heldout, rollout, score_episode


def example(value=.5):
    return {"features": np.ones((4, 3)), "xy": np.full((4, 2), value),
            "keys": np.array([[0, 0], [1, 0], [2, 0], [0, 0]]),
            "mask": np.array([True, True, True, False]),
            "edge_offset": np.array([[np.nan, np.nan], [.25, np.nan],
                                     [.75, np.nan], [np.nan, np.nan]])}


def row(i, split, **kw):
    return {**{"split": split, "source_type": "synthetic", "mapset_id": i,
               "player_id": i, "replay_id": i, "episode": example(.1*i)}, **kw}


def test_perfect_and_masked_frame():
    ep = example()
    pred = {key: ep[key].copy() for key in ("xy", "keys", "edge_offset")}
    pred["keys"][3, 0] = 2
    pred["xy"][3] = 9
    pred["edge_offset"][1, 0] = .5
    info = score_episode(ep, pred, initial_keys=[0, 0])
    assert info["cursor_distance_mean"] == 0
    assert info["press_exact_frame"]["f1"] == 1
    assert info["release_exact_frame"]["f1"] == 1
    assert info["matched_edges"] == 2
    assert info["matched_edge_offset_mae"] == .125
    assert info["invalid_transitions"] == 0


def test_empty_mask_and_invalid_transitions():
    ep = example()
    pred = {**ep, "keys": np.array([[2, 0], [1, 0], [1, 0], [0, 0]])}
    assert score_episode(ep, pred, initial_keys=[0, 0])["invalid_transitions"] == 2
    with pytest.raises(ValueError, match="empty"):
        score_episode({**ep, "mask": [0]*4}, pred)
    quiet = {**ep, "keys": np.zeros_like(ep["keys"])}
    assert score_episode(quiet, quiet)["press_exact_frame"]["f1"] is None


@pytest.mark.parametrize("collision", [
    {"mapset_id": 1}, {"player_id": 1}, {"replay_id": 1}, {"episode": example(.1)},
])
def test_leakage_fails_closed(collision):
    with pytest.raises(ValueError, match="leakage"):
        evaluate_heldout([row(1, "train"), row(2, "test", **collision)], lambda _: {} ,
                         mode="synthetic")


def test_synthetic_never_passes_for_human_and_test_only():
    def predict(model_inputs):
        assert set(model_inputs) == {"features"}
        return example(.2)

    rows = [row(1, "train"), row(2, "test")]
    with pytest.raises(ValueError, match="provenance"):
        evaluate_heldout(rows, predict)
    report = evaluate_heldout(rows, predict, mode="synthetic")
    assert report["status"] == "synthetic_smoke_only"
    assert report["gameplay_score"] is None
    assert report["test_episodes"] == 1
    assert report["macro_mapset_cursor_distance"] == 0


def test_rollout_requires_explicit_feature_contract():
    with pytest.raises(ValueError, match="map-only"):
        rollout(None, example())


def test_rollout_preserves_recurrent_state_no_targets():
    torch = pytest.importorskip("torch")
    from typing import NamedTuple

    class P(NamedTuple):
        xy: object
        key_logits: object
        edge_offsets: object
        hidden: object

    class Counter(torch.nn.Module):
        def forward(self, x, hidden):
            next_value = 1 if hidden is None else hidden + 1
            aim = (x[..., :2] * 0 + next_value) / 5
            logits = torch.zeros((1, 1, 2, 3), device=x.device)
            return P(aim, logits, aim, next_value)

    model = Counter()
    result = rollout(model, {"features": example()["features"]}, map_only=True)
    assert np.allclose(result["xy"][:, 0], [.2, .4, .6, .8])
    assert model.training
