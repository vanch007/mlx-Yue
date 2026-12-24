import mlx.core as mx
import numpy as np
import pytest
from yue2.protocol import CODEC_SIZE, MUSIC_END, Sampling

from lyra.sampling import distribution
from lyra import variations
from lyra.acoustic_groups import groups


@pytest.mark.parametrize("lengths,expected", [
    ([110, 100, 105, 101, 90], [[0, 2, 3, 1], [4]]),
    ([111, 100, 105, 101], [[0, 2], [3, 1]]),
    ([200, 50, 100, 40, 150, 20], [[0, 4], [2, 1], [3, 5]]),
    ([50, 50, 50], [[0, 1, 2]]),
])
def test_length_scheduler(lengths, expected):
    assert list(groups(lengths)) == expected


def test_mixed_acoustic_padding_matches_independent_solves():
    from lyra.ar import build_ar
    from lyra.nar import AcousticModel, CachedNAR, Chunk
    from lyra.acoustic_groups import _Group

    config = dict(hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                  num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                  rms_norm_eps=1e-6, rope_theta=1e6, vocab_size=128,
                  max_position_embeddings=128, max_latent_frames=64,
                  latent_dim=64, timestep_shift=1.)
    model = AcousticModel(config, build_ar(config))
    model.set_dtype(mx.bfloat16)
    rng = np.random.default_rng(104)
    rows = [CachedNAR(model, Chunk(list(range(n+3)), rng.standard_normal((n, 64)).astype("f")),
                      query_chunk_size=8) for n in (9, 21)]
    refs = [row.solve(3) for row in rows]
    batched = _Group(rows).solve(3)
    for lane, ref in enumerate(refs):
        assert np.corrcoef(batched[lane, :len(ref)].ravel(), ref.ravel())[0, 1] > .998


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
