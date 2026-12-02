"""Acoustic microbatches for variations. Lengths are codec frames, not seconds."""
from contextlib import ExitStack
import time

import mlx.core as mx
import numpy as np

from .ar import _source_sdpa
from .nar import CachedNAR, _chunks_with_supplied_noise


def groups(lengths):
    """Stable length buckets; include exactly 10% in the four-lane band."""
    order = sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True)
    while order:
        candidates = order[:4]
        close = 10 * lengths[candidates[0]] <= 11 * lengths[candidates[-1]]
        size = 4 if close else 2
        yield order[:size]
        order = order[size:]


def _pad(x, axis, size):
    padding = [(0, 0)] * x.ndim
    padding[axis] = (0, size - x.shape[axis])
    return mx.pad(x, padding) if padding[axis][1] else x


class _Group(CachedNAR):
    """Share velocity evaluations, retaining per-row RoPE and attention visibility."""

    def __init__(self, rows):
        longest = max(rows, key=lambda r: r.nar_length)
        self.model, self._cancelled = longest.model, longest._cancelled
        self._closed = False
        self.nar_length, self.query_chunk_size = longest.nar_length, longest.query_chunk_size
        self.pos_emb = longest.pos_emb
        k = max(r.visible_length for r in rows)
        n = self.nar_length
        self._initial_state = mx.stack([_pad(r._initial_state, 0, n-2) for r in rows])
        self.cos = mx.concatenate([_pad(r.cos, 2, n) for r in rows])
        self.sin = mx.concatenate([_pad(r.sin, 2, n) for r in rows])
        self.cache = [tuple(mx.concatenate([_pad(x, 2, k) for x in kv]) for kv in zip(*layer))
                      for layer in zip(*(r.cache for r in rows))]
        self.mask = self.active = None
        if any(r.nar_length != n or r.visible_length != k for r in rows):
            lens = mx.array([r.nar_length for r in rows])
            self.active = mx.arange(n-2)[None, :, None] < (lens-2)[:, None, None]
            self.mask = mx.concatenate([
                mx.arange(k)[None, :] < mx.array([r.visible_length for r in rows])[:, None],
                mx.arange(n)[None, :] < lens[:, None],
            ], axis=1)[:, None, None, :]
        mx.eval(self._initial_state, self.cos, self.sin, self.cache)

    def velocity(self, state, raw_t):
        # The first padding slot of a short row becomes its right boundary.
        if self.active is not None:
            state = mx.where(self.active, state, 0)
        return self._velocity_batch(state, raw_t)

    def _attend(self, q, k, v, *, causal=False):
        if self.mask is None:
            return super()._attend(q, k, v, causal=causal)
        block = self.query_chunk_size or q.shape[2]
        tiles = [_source_sdpa(q[:, :, i:i+block], k, v, scale=q.shape[-1]**-0.5, mask=self.mask)
                 for i in range(0, q.shape[2], block)]
        return tiles[0] if len(tiles) == 1 else mx.concatenate(tiles, axis=2)


def alternating_predictor(velocity, steps):
    """Extrapolate 14 predictor calls, always recomputing midpoint corrections."""
    if steps != 32:
        raise ValueError("Alternating prediction requires 32 midpoint steps")
    position = -1
    older = last = None

    def evaluate(state, raw_t):
        nonlocal position, older, last
        position += 1
        step, midpoint = divmod(position, 2)
        if not midpoint and 2 < step < steps - 1 and step % 2:
            a, b = last.astype(mx.float32), older.astype(mx.float32)
            return (a + 0.5 * (a - b)).astype(mx.bfloat16)
        value = velocity(state, raw_t)
        if midpoint:
            older, last = last, value
        return value

    return evaluate


def variation_policy(pipe):
    preview = getattr(pipe, "acoustic_velocity_policy", None)
    if preview is not None:
        return preview
    return alternating_predictor if pipe.generation_config.ode_steps == 32 else None


def synthesize_takes(pipe, sems, noises, cancelled):
    """Return latents in request order; keep the reference chunk cuts and RNG."""
    chunks = [_chunks_with_supplied_noise(s.plan.prefix, s.tokens, s.plan.request.seed,
                                          pipe.generation_config.context, n)
              for s, n in zip(sems, noises)]
    parts = [[] for _ in sems]
    stats = [[] for _ in sems]
    model = pipe._load_model(for_nar=True)
    for round_idx in range(max(map(len, chunks))):
        active = [i for i, cs in enumerate(chunks) if round_idx < len(cs)]
        for indices in groups([len(chunks[i][round_idx].noise) for i in active]):
            lanes = [active[j] for j in indices]
            start = time.perf_counter()
            with ExitStack() as cleanup:
                rows = []
                for i in lanes:
                    row = CachedNAR(model, chunks[i][round_idx], query_chunk_size=pipe.query_chunk_size,
                                    cancelled=cancelled)
                    cleanup.callback(row.close)
                    rows.append(row)
                engine = rows[0]
                if len(rows) > 1:
                    engine = _Group(rows)
                    cleanup.callback(engine.close)
                    for row in rows:
                        row.close()
                steps = pipe.generation_config.ode_steps
                z = engine.solve(steps, cancelled, velocity_policy=variation_policy(pipe))
            elapsed = time.perf_counter() - start
            for j, i in enumerate(lanes):
                n = len(chunks[i][round_idx].noise)
                parts[i].append(z if len(lanes) == 1 else z[j, :n].copy())
                stats[i].append({"width": len(lanes), "frames": n, "group_seconds": elapsed})
    return [np.concatenate(p) for p in parts], stats
