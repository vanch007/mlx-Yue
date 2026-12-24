"""Cosine-spaced acoustic preview policy; history is local to one solve."""
import math

import mlx.core as mx


def cosine_preview(velocity, steps, *, acoustic_evaluations):
    schedule_size = 10 if acoustic_evaluations == 8 else acoustic_evaluations
    if 2 * steps <= schedule_size:
        return velocity
    # Cosine-spaced refreshes concentrate exact evaluations near both
    # endpoints. History belongs to this solve, never to the model.
    last = 2 * steps - 1
    knots = sorted({
        round(last * (1 - math.cos(i * math.pi / (schedule_size - 1))) / 2)
        for i in range(schedule_size)
    })
    # Keep the first eight cosine10 refreshes; do not redistribute
    # eight points across the interval. Extrapolate through the tail.
    if acoustic_evaluations == 8:
        knots = knots[:-2]
    position = -1
    previous = latest = None

    def velocity_at(x, raw_t):
        nonlocal position, previous, latest
        position += 1
        if position in knots:
            value = velocity(x, raw_t)
            previous, latest = latest, (position, value)
            return value
        index, value = latest
        if previous is None:
            return value
        old_index, old_value = previous
        scale = min(1., (position - index) / (index - old_index))
        value = value.astype(mx.float32)
        return (value + scale * (value - old_value.astype(mx.float32))).astype(mx.bfloat16)
    return velocity_at
