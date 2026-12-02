"""Convolution performance cases ported from the legacy perf suite.

Legacy source: ``mojo_opset/tests/perf/test_convolution.py`` (branch
``hw/950-perf``). ``MojoCausalConv1dUpdateState`` maps onto
``functions.causal_conv1d_update_state_infer``. The legacy test also measured
the torch reference; the new benchmark harness measures the dispatch-selected
implementation instead.
"""

import pytest
import torch

from mojo_opset import functions

# (batch, tokens, dim, width, activation)
CONV_CASES = [
    (1, 12291, 8192, 4, "swish"),
    (1, 5000, 2048, 4, "swish"),
    (2, 64, 128, 3, "swish"),
    (2, 128, 128, 4, "swish"),
    (2, 64, 128, 3, None),
    (3, 1446, 256, 4, None),
    (1, 32, 32, 4, None),
]


@pytest.mark.api("functions.causal_conv1d_update_state_infer")
@pytest.mark.parametrize("batch,tokens,dim,width,activation", CONV_CASES)
def test_causal_conv1d_update_state(benchmark, perf_environment, batch, tokens, dim, width, activation):
    _, device, _, implementation = perf_environment

    def factory():
        hidden_states = torch.randn(batch, dim, tokens, dtype=torch.float16, device=device)
        conv_state = torch.randn(batch, dim, width, dtype=torch.float16, device=device)
        weight = torch.randn(dim, width, dtype=torch.float16, device=device)
        return lambda: functions.causal_conv1d_update_state_infer(
            hidden_states, conv_state, weight, None, activation, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="causal_conv1d_update_state_infer",
        batch=batch,
        tokens=tokens,
        dim=dim,
        width=width,
        activation=activation,
        dtype="float16",
        phase="forward",
    )
