from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from lyra.nar import CachedNAR
from lyra.acoustic_groups import variation_policy


def test_alternating_predictor_retains_every_midpoint_and_resets_history():
    from lyra.nar import _logit
    from lyra.acoustic_groups import alternating_predictor

    calls = []

    class RecordingFlow(CachedNAR):
        def __init__(self, initial):
            self._closed = False
            self._initial_state = mx.array(initial, dtype=mx.bfloat16)
            self.nar_length = len(initial) + 2

        def velocity(self, state, raw_t):
            calls.append(raw_t)
            return state

    flow = RecordingFlow(np.ones((2, 64), dtype=np.float32))
    expected = []
    for i in range(32):
        if i < 2 or i == 31 or i % 2 == 0:
            expected.append(_logit(1 - i / 32))
        expected.append(_logit(1 - (i + 0.5) / 32))
    result = flow.solve(velocity_policy=alternating_predictor)
    assert calls == expected and len(calls) == 50
    calls.clear()
    np.testing.assert_array_equal(flow.solve(velocity_policy=alternating_predictor), result)
    assert calls == expected


def test_explicit_policy_replaces_default_variation_predictor():
    chosen = object()
    pipe = SimpleNamespace(acoustic_velocity_policy=chosen, generation_config=SimpleNamespace(ode_steps=32))
    assert variation_policy(pipe) is chosen
