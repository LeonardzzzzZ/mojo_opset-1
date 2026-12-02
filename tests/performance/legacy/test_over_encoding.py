"""Over-encoding n-gram performance cases ported from the legacy perf suite.

Legacy source: ``mojo_opset/tests/perf/test_over_encoding.py`` (branch
``hw/950-perf``). The ``MojoOverEncodingNGram`` cases map onto
``functions.n_gram_prefill``/``functions.n_gram_decode`` (seq_lens present ->
prefill, None -> decode). The embedding-module cases (``MojoOverEncoding`` with
internal NF4 weights) are not ported; see the legacy README.
"""

import pytest
import torch

from mojo_opset import functions

N_GRAM_CASES = [
    pytest.param(
        # (ids, seq_lens, history, vocab, sizes, grams, case_id)
        torch.arange(1, 129, dtype=torch.long),
        torch.tensor([64, 64], dtype=torch.int),
        torch.ones(2, 6, dtype=torch.int),
        10086,
        torch.tensor([10086 + 2**i for i in range(12)], dtype=torch.int),
        torch.tensor([i for i in range(2, 8) for _ in range(2)], dtype=torch.int),
        "prefill-b2-len64",
    ),
    pytest.param(
        torch.arange(1, 129, dtype=torch.long).view(128, 1),
        None,
        torch.ones(128, 6, dtype=torch.int),
        10086,
        torch.tensor([10086 + 2**i for i in range(12)], dtype=torch.int),
        torch.tensor([i for i in range(2, 8) for _ in range(2)], dtype=torch.int),
        "decode-b128-s1",
    ),
    pytest.param(
        torch.tensor(
            [11, 13, 15, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89],
            dtype=torch.long,
        ),
        torch.tensor([5, 7, 9], dtype=torch.int),
        torch.tensor([[3, 5, 7, 9], [2, 4, 6, 8], [11, 13, 17, 19]], dtype=torch.int),
        257,
        torch.tensor([263, 269, 271, 277, 281, 283, 293, 307], dtype=torch.int),
        torch.tensor([2, 2, 3, 3, 4, 4, 5, 5], dtype=torch.int),
        "prefill-b3-len5-7-9",
    ),
    pytest.param(
        (torch.arange(1, 49, dtype=torch.long) % 257).view(48, 1),
        None,
        (torch.arange(48 * 4, dtype=torch.int).view(48, 4) % 17),
        257,
        torch.tensor([263, 269, 271, 277, 281, 283, 293, 307], dtype=torch.int),
        torch.tensor([2, 2, 3, 3, 4, 4, 5, 5], dtype=torch.int),
        "decode-b48-s1",
    ),
]


def _n_gram_call(case, device):
    ids, seq_lens, history, vocab, sizes, grams = case[:-1]
    ids = ids.to(device)
    history = history.to(device)
    sizes = sizes.to(device)
    grams = grams.to(device)
    offsets = torch.cat((sizes.new_zeros(1), sizes[:-1].cumsum(0)))
    if seq_lens is None:
        return functions.n_gram_decode, (ids, history, sizes, offsets, grams), vocab
    seq_lens = seq_lens.to(device)
    return functions.n_gram_prefill, (ids, seq_lens, history, sizes, offsets, grams), vocab


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            case,
            marks=pytest.mark.api("functions.n_gram_decode" if case[1] is None else "functions.n_gram_prefill"),
        )
        for case in N_GRAM_CASES
    ],
)
def test_n_gram(benchmark, perf_environment, case):
    _, device, _, implementation = perf_environment
    case_id = case[-1]
    function, inputs, vocab = _n_gram_call(case, device)

    def factory():
        return lambda: function(*inputs, vocab_size=vocab, implementation=implementation)

    benchmark(
        factory=factory,
        op=function.__name__,
        case=case_id,
        vocab_size=vocab,
        oe_tables=len(case[4]),
        phase="forward",
    )
