import torch
from osu_replay_ml.data import Beatmap, HitObject
from osu_replay_ml.large import LargeGRU
from osu_replay_ml.pace import PacePlan
from osu_replay_ml.notes import NoteGRU


def test_large_decoder_consistent_with_batched_prediction():
    model = LargeGRU().eval()
    chart = Beatmap('test', '1', (5,4,7,5), tuple(
        HitObject(t,t,x,192,0,1,x,192) for t,x in [(100,96),(260,416),(600,96)]))
    with torch.inference_mode():
        predicted = model(chart)
        assert predicted.shape == (3,5)
        torch.testing.assert_close(predicted,model.predict(NoteGRU.features(chart)[None])[0])
        plan = PacePlan(model,chart)
        assert len(plan.starts)==3
        assert all(plan.starts[1:]>plan.starts[:-1])
        assert all(sum(plan.sample(t)[1])==1 for t in plan.starts)
