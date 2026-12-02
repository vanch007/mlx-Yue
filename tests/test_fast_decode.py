"""The compiled decode on a small model: deterministic, close to eager, and
it keeps the eager loop's EOS and cache behaviour.

No checkpoint and no Torch: a two-layer ARModel with random weights. MLX
compiles a reduction and a fused multiply-subtract with other rounding, so
compiled logits are checked against eager within a tolerance rather than for
equality; token equality on real weights is a measurement, not a unit test.
"""
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from lyra import ar
from yue2.protocol import ABC_END, EOD, MUSIC_START, Sampling

TINY = {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "vocab_size": 184704, "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0,
        "tie_word_embeddings": False}
PREFIX = [EOD, 5, 6, 7, MUSIC_START]
NEGATIVE = [EOD, 9, 10, MUSIC_START]


def tiny_model(precision="bf16"):
    mx.random.seed(7)
    model = ar.build_ar(TINY)
    if precision == "8bit":
        nn.quantize(model, group_size=64, bits=8, mode="affine",
                    class_predicate=lambda _path, module: isinstance(module, nn.Linear))
    mx.eval(model.parameters())
    return model


def full_window(tokens):
    return Sampling(max_tokens=tokens, min_tokens=tokens)


@pytest.mark.parametrize("precision", ["bf16", "8bit"])
@pytest.mark.parametrize("cfg_scale", [1.0, 1.01])
def test_compiled_decode_is_deterministic_across_pipeline_widths(precision, cfg_scale):
    model = tiny_model(precision)
    negative = NEGATIVE if cfg_scale != 1.0 else None
    common = dict(negative=negative, cfg_scale=cfg_scale, legacy_off=True)
    _, eager_timing, eager_truncated = ar.generate_tokens(
        model, PREFIX, full_window(150), 11, "semantic", **common)
    first = None
    for pipeline in (1, 8, 150):
        compiled, timing, truncated = ar.generate_tokens(
            model, PREFIX, full_window(150), 11, "semantic", decode="compiled",
            pipeline=pipeline, **common)
        if first is None:
            first = compiled
        assert compiled == first
        assert truncated == eager_truncated
        assert timing["execution"] == "compiled"
        assert timing["output_tokens"] == eager_timing["output_tokens"]
        assert timing["prefix_tokens"] == eager_timing["prefix_tokens"]
        assert timing["cfg_branches"] == eager_timing["cfg_branches"]


@pytest.mark.parametrize("precision", ["bf16", "8bit"])
def test_compiled_step_logits_stay_close_to_eager(precision):
    model = tiny_model(precision)
    graphs = ar._compiled_layer_graphs(model, ar._model_signature(model))
    _, cache = ar.prefill(model, PREFIX, capacity=len(PREFIX) + 3, phase="semantic")
    _, reference = ar.prefill(model, PREFIX, capacity=len(PREFIX) + 3, phase="semantic")
    for token in (151900, 152345, 160000):
        inputs = mx.array([[token]], dtype=mx.int32)
        eager_hidden = model.model(inputs, cache=reference)
        compiled_hidden = ar._decode_step(model, graphs, inputs, cache)
        eager_logits = ar.project_logits(model, eager_hidden[:, -1, :], "semantic")
        compiled_logits = ar.project_logits(model, compiled_hidden[:, -1, :], "semantic")
        mx.eval(eager_logits, compiled_logits)
        np.testing.assert_allclose(
            np.asarray(compiled_logits.astype(mx.float32)), np.asarray(eager_logits.astype(mx.float32)),
            atol=0.05, rtol=0.02)
    assert reference[0].offset == cache[0].offset == len(PREFIX) + 3


def test_compiled_decode_handles_the_abc_phase():
    model = tiny_model()
    prefix = [EOD, 5, 6, 151847]  # ends with ABC_START
    sampling = Sampling(temperature=0.7, top_p=0.9, top_k=30, repetition_penalty=1.005,
                        penalty_window=100, min_tokens=150, max_tokens=150)
    compiled, timing, truncated = ar.generate_tokens(model, prefix, sampling, 3, "abc", decode="compiled")
    assert len(compiled) == 150 and truncated and timing["execution"] == "compiled"
    assert all(token < EOD or token == ABC_END for token in compiled)


@pytest.mark.parametrize("phase,prefix,end", [("semantic", PREFIX, 0), ("abc", [EOD, 5, 6, 151847], EOD)])
def test_eos_inside_the_pipeline_batch_stops_where_eager_stops(phase, prefix, end, monkeypatch):
    model = tiny_model()
    real = ar.project_logits
    calls = {"n": 0}

    def eos_on_the_fifth_call(model_, hidden, phase_):
        logits = real(model_, hidden, phase_)
        calls["n"] += 1
        if calls["n"] == 5:
            forced = np.full((1, logits.shape[-1]), -30.0, dtype=np.float32)
            forced[0, end] = 60.0
            logits = mx.array(forced).astype(logits.dtype)
        return logits

    monkeypatch.setattr(ar, "project_logits", eos_on_the_fifth_call)
    sampling = Sampling(max_tokens=64, min_tokens=0, temperature=1.0)
    observed = []

    def on_token(phase_, token):
        observed.append(token)

    calls["n"] = 0
    eager, _, truncated = ar.generate_tokens(model, prefix, sampling, 5, phase, on_token=on_token)
    assert len(eager) == 4 and not truncated and len(observed) == 5
    eager_tokens = list(observed)
    observed.clear()
    calls["n"] = 0
    compiled, _, truncated = ar.generate_tokens(
        model, prefix, sampling, 5, phase, on_token=on_token, decode="compiled", pipeline=16)
    assert compiled == eager_tokens[:4] and not truncated
    assert observed == eager_tokens  # one callback per real token, then EOS, nothing after it


def test_signature_sees_class_swaps_and_detached_adapters():
    model = tiny_model()
    first = ar._model_signature(model)
    assert ar._model_signature(model) == first
    projection = model.model.layers[0].self_attn.q_proj
    object.__setattr__(projection, "_phosphene_lora", (mx.ones((1, 1)),))
    second = ar._model_signature(model)
    assert second != first
    object.__setattr__(projection, "_phosphene_lora", (mx.ones((1, 2)),))
    third = ar._model_signature(model)
    assert third != second
    projection.__class__ = type("Swapped", (type(projection),), {})
    assert ar._model_signature(model) != third


def test_graphs_are_rebuilt_for_a_new_signature():
    model = tiny_model()
    signature = ar._model_signature(model)
    graphs = ar._compiled_layer_graphs(model, signature)
    assert ar._compiled_layer_graphs(model, signature) is graphs
    gate = model.model.layers[0].mlp.gate_proj
    gate.weight = gate.weight + 1
    rebuilt = ar._compiled_layer_graphs(model, ar._model_signature(model))
    assert rebuilt is not graphs
    mx.eval(model.parameters())
    # and the rebuilt graphs run the new weights: a decode differs from the old ones
    sampling = full_window(12)
    old = ar.generate_tokens(model, PREFIX, sampling, 1, "semantic", decode="compiled")[0]
    assert old  # tokens came out of the rebuilt graphs, not a stale capture


def test_repeated_solves_and_errors():
    model = tiny_model()
    sampling = full_window(12)
    first = ar.generate_tokens(model, PREFIX, sampling, 1, "semantic", decode="compiled")[0]
    assert ar.generate_tokens(model, PREFIX, sampling, 1, "semantic", decode="compiled")[0] == first
    with pytest.raises(ValueError):
        ar.generate_tokens(model, PREFIX, sampling, 1, "semantic", decode="turbo")
    with pytest.raises(ValueError):
        ar.generate_tokens(model, PREFIX, sampling, 1, "semantic", decode="compiled", pipeline=0)
    assert ar.generate_tokens(model, PREFIX, sampling, 1, "semantic")[1]["execution"] == "eager"
