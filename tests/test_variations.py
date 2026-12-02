import mlx.core as mx
import numpy as np
import pytest
from yue2.protocol import CODEC_SIZE, MUSIC_END, Sampling

from lyra.sampling import distribution
from lyra import variations


@pytest.mark.parametrize("temperature", [0., 0.8])
def test_per_row_filtering_matches_independent_histories(temperature):
    sampling = Sampling(temperature=temperature)
    logits = mx.random.normal((2, CODEC_SIZE + 1)).astype(mx.bfloat16)
    histories = [[1, 1, 5], [17, 5, 17]]
    actual = variations._scores(logits, [mx.array(col) for col in zip(*histories)], 3, sampling)
    expected = mx.concatenate([distribution(logits[i:i+1], sampling,
                               [v + MUSIC_END for v in h], 3, "semantic")
                               for i, h in enumerate(histories)])
    np.testing.assert_array_equal(np.array(actual), np.array(expected))


def test_each_lane_stops_at_its_own_eos_across_read_boundary(monkeypatch):
    class Model:
        step = 0

        def model(self, ids, cache):
            self.step += 1
            return ids[..., None]

    model = Model()

    def scores(logits, recent, step, sampling):
        # Lane zero ends before first host read; lane one outlives it.
        return mx.array([[0, 1] if step != 2 else [1, 0],
                         [0, 1] if step != 9 else [1, 0]])

    monkeypatch.setattr(variations, "_scores", scores)
    monkeypatch.setattr(variations, "project_logits", lambda *args: mx.zeros((2, 2)))
    ids, ended = variations._decode_group(model, mx.zeros((1, 2)), [], [3, 4],
                                          Sampling(temperature=0, min_tokens=1, max_tokens=10),
                                          lambda: None)
    assert ids == [[0] * 2, [0] * 9]
    assert ended == [True, True]
