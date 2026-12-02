"""Same-score BF16 variations with independent RNGs and batched semantic decode."""
from dataclasses import replace
import time

import mlx.core as mx
from mlx_lm.models.cache import KVCache
from yue2.pipeline import SemanticResult
from yue2.protocol import CONTEXT, MUSIC_END, SongRequest, resolve_sampling
from yue2.storage import identity

from .ar import prefill, project_logits
from .acoustic_groups import synthesize_takes
from .sampling import RequestRNG, _filter_scores


def _scores(logits, recent, step, sampling):
    scores = logits.astype(mx.float32)
    if step < sampling.min_tokens:
        scores = mx.where(mx.arange(scores.shape[-1]) == 0, -float("inf"), scores)
    if recent and sampling.repetition_penalty != 1:
        indices = mx.stack(recent, axis=1)
        rows = mx.arange(scores.shape[0])[:, None]
        freq = mx.zeros_like(scores).at[rows, indices].add(mx.ones(indices.shape))
        alpha = mx.power(mx.array(sampling.repetition_penalty, mx.float32), freq)
        scores = mx.where(scores < 0, scores * alpha, scores / alpha)
    return _filter_scores(scores, sampling)


def _decode_group(model, first, prefix_state, seeds, sampling, check):
    width = len(seeds)
    cache = []
    for k, v in prefix_state:
        c = KVCache()
        c.state = tuple(mx.broadcast_to(x, (width, *x.shape[1:])) for x in (k, v))
        cache.append(c)
    rng = [RequestRNG(seed) for seed in seeds]
    logits = mx.broadcast_to(first, (width, first.shape[-1]))
    recent, pending = [], []
    tokens = [[] for _ in seeds]
    ended = [False] * width
    for step in range(sampling.max_tokens):
        check()
        scores = _scores(logits, recent, step, sampling)
        local = (mx.argmax(scores, axis=-1) if sampling.temperature == 0 else
                 mx.concatenate([r.categorical(scores[i:i+1]) for i, r in enumerate(rng)]))
        recent = (recent + [local])[-sampling.penalty_window:]
        pending.append(local)
        # Amortize device-to-host reads. Ignore the suffix after each row's
        # first EOS; no finished lane can affect another lane's KV or RNG.
        if len(pending) == 8 or step + 1 == sampling.max_tokens:
            for column in mx.stack(pending).tolist():
                for i, token in enumerate(column):
                    if token == 0:
                        ended[i] = True
                    elif not ended[i]:
                        tokens[i].append(token - 1)  # local 0 is MUSIC_END
            pending.clear()
            if all(ended):
                break
        if step + 1 < sampling.max_tokens:
            hidden = model.model((local + MUSIC_END)[:, None], cache=cache)
            logits = project_logits(model, hidden[:, -1, :], "semantic")
            mx.async_eval(logits)
    return tokens, ended


def generate_variations(pipe, request, *, count, batch_size=5, semantic_sampling=None,
                        abc_sampling=None, cancelled=None):
    """Yield complete SongResults in ascending seed order, retaining replay artifacts."""
    from .pipeline import SongResult, initial_noise

    if not isinstance(request, SongRequest):
        raise TypeError("Pass a SongRequest")
    if type(count) is not int or type(batch_size) is not int or min(count, batch_size) < 1:
        raise ValueError("count and batch_size must be positive integers")
    if request.seed + count > 2**63:
        raise ValueError("Variation seeds exceed the supported range")
    if pipe.precision != "bf16" or request.cot == "off" or request.guidance != 1:
        raise ValueError("Variations require BF16, full/melody score mode and CFG=1")
    sampling = resolve_sampling(semantic_sampling, pipe.generation_config.semantic)
    start = time.perf_counter()
    plan = pipe.plan(request=request, abc_sampling=abc_sampling, cancelled=cancelled)
    if len(plan.prefix) + sampling.max_tokens > CONTEXT:
        raise ValueError("Score prefix plus semantic token budget exceeds context")
    guard = pipe._guarded_cancelled(cancelled)

    def check():
        if guard():
            raise InterruptedError("Cancelled during variations")

    model = pipe._load_model()
    first, caches = prefill(model, plan.prefix, capacity=len(plan.prefix),
                            phase="semantic", cancelled=guard)
    prefix_state = [c.state for c in caches]
    mx.eval(first, prefix_state)
    del caches
    setup_seconds = time.perf_counter() - start
    for offset in range(0, count, batch_size):
        seeds = range(request.seed + offset, request.seed + min(count, offset + batch_size))
        group_start = time.perf_counter()
        ids, ended = _decode_group(model, first, prefix_state, seeds, sampling, check)
        batch_seconds = time.perf_counter() - group_start
        sems, noises = [], []
        for seed, seq, eos in zip(seeds, ids, ended):
            check()
            if not seq:
                raise ValueError(f"Seed {seed} ended without generating music frames")
            take = replace(request, seed=seed)
            sem = SemanticResult(replace(plan, request=take), seq,
                                 {"batch_seconds": batch_seconds, "content_tokens": len(seq)}, not eos)
            noise = initial_noise(len(seq), seed)
            sems.append(sem)
            noises.append(noise)
        latents, acoustic_stats = synthesize_takes(pipe, sems, noises, guard)
        for lane, (sem, noise, latent, stats) in enumerate(zip(sems, noises, latents, acoustic_stats)):
            check()
            take = sem.plan.request
            vae_start = time.perf_counter()
            audio = pipe.decode(latent, cancelled=cancelled)
            end = time.perf_counter()
            config = pipe.effective_config(take, abc_sampling, sampling)
            config["variations"] = {"version": 3, "score_seed": request.seed, "width": len(seeds),
                                    "predictor": config.get("acoustic_solver",
                                        "alternating_v1" if pipe.generation_config.ode_steps == 32 else "reference"),
                                    "lane": lane, "first_seed_in_group": seeds.start,
                                    "acoustic_widths": [r["width"] for r in stats]}
            stamp = identity({"request": take.to_dict(), "config": config, "weights": pipe.weights})
            timing = {"abc": plan.timing, "semantic": sem.timing, "load": dict(pipe.load_timing),
                      "shared_setup_seconds": setup_seconds, "acoustic_groups": stats,
                      "nar_seconds": sum(r["group_seconds"] for r in stats),
                      "vae_seconds": end - vae_start, "e2e_seconds": end - start}
            yield SongResult(audio, 48000, sem, latent, config, pipe.weights, timing, stamp, noise)
