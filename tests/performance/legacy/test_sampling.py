"""Sampling performance cases ported from the legacy perf suite.

Legacy source: ``mojo_opset/tests/perf/test_sampling.py`` (branch
``hw/950-perf``). ``MojoTopKSampling``/``MojoTopPFilter``/
``MojoRejectSampling``/``MojoJoinProbRejectSampling`` map onto
``functions.top_k_sampling``/``top_p_filter``/``reject_sampling``/
``join_prob_reject_sampling``. The legacy first argument of reject sampling is
named ``target_probs`` in the new API.
"""

import pytest
import torch

from mojo_opset import functions

TOPK_CASES = [
    # (rows, vocab, top_k, min_tokens_to_keep)
    (120, 151936, 20, 1),
    (15, 155136, 50, 1),
    (18, 155136, 100, 1),
]

TOPP_CASES = [
    # (rows, vocab, top_k, top_p, min_tokens_to_keep)
    (120, 151936, 1000, 0.7, 1),
    (15, 155136, 100, 0.7, 1),
    (18, 155136, 100, 0.7, 1),
]


@pytest.mark.api("functions.top_k_sampling")
@pytest.mark.parametrize("rows,vocab,top_k,min_tokens_to_keep", TOPK_CASES)
def test_topk_sampling(benchmark, perf_environment, rows, vocab, top_k, min_tokens_to_keep):
    _, device, _, implementation = perf_environment

    def factory():
        logits = torch.randn(rows, vocab, device=device)
        return lambda: functions.top_k_sampling(
            logits, top_k=top_k, min_tokens_to_keep=min_tokens_to_keep, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="top_k_sampling",
        rows=rows,
        vocab=vocab,
        top_k=top_k,
        min_tokens_to_keep=min_tokens_to_keep,
        dtype="float32",
        phase="forward",
    )


@pytest.mark.api("functions.top_p_filter")
@pytest.mark.parametrize("rows,vocab,rand_top_k,top_p,min_tokens_to_keep", TOPP_CASES)
def test_topp_filter(benchmark, perf_environment, rows, vocab, rand_top_k, top_p, min_tokens_to_keep):
    _, device, _, implementation = perf_environment

    def factory():
        logits = torch.randn(rows, vocab, device=device)
        return lambda: functions.top_p_filter(
            logits, top_p=top_p, min_tokens_to_keep=min_tokens_to_keep, rand_top_k=rand_top_k,
            implementation=implementation,
        )

    benchmark(
        factory=factory,
        op="top_p_filter",
        rows=rows,
        vocab=vocab,
        top_p=top_p,
        rand_top_k=rand_top_k,
        min_tokens_to_keep=min_tokens_to_keep,
        dtype="float32",
        phase="forward",
    )


@pytest.mark.api("functions.reject_sampling")
@pytest.mark.parametrize("rows,spec_steps,vocab", [(15, 3, 155136)])
def test_reject_sampling(benchmark, perf_environment, rows, spec_steps, vocab):
    _, device, _, implementation = perf_environment

    def factory():
        torch.manual_seed(42)
        target_logits = torch.randn(rows, spec_steps + 1, vocab, dtype=torch.float32, device=device)
        draft_tokens = torch.randint(0, vocab, (rows, spec_steps), device=device)
        draft_probs = torch.ones(rows, spec_steps, dtype=torch.float32, device=device)
        return lambda: functions.reject_sampling(
            target_logits, draft_tokens, draft_probs, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="reject_sampling",
        rows=rows,
        spec_steps=spec_steps,
        vocab=vocab,
        dtype="float32",
        phase="forward",
    )


@pytest.mark.api("functions.join_prob_reject_sampling")
@pytest.mark.parametrize("rows,spec_steps,vocab,top_p,rand_top_k", [(15, 3, 155136, 0.7, 100)])
def test_magic_reject_sampling(benchmark, perf_environment, rows, spec_steps, vocab, top_p, rand_top_k):
    _, device, _, implementation = perf_environment

    def factory():
        torch.manual_seed(42)
        target_probs = torch.rand(rows, spec_steps + 1, vocab, dtype=torch.float32, device=device)
        draft_tokens = torch.randint(0, vocab, (rows, spec_steps), device=device)
        draft_probs = torch.rand(rows, spec_steps, dtype=torch.float32, device=device)
        return lambda: functions.join_prob_reject_sampling(
            target_probs, draft_tokens, draft_probs, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="join_prob_reject_sampling",
        rows=rows,
        spec_steps=spec_steps,
        vocab=vocab,
        top_p=top_p,
        rand_top_k=rand_top_k,
        dtype="float32",
        phase="forward",
    )
