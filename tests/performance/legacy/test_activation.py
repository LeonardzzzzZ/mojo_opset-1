"""Activation performance cases ported from the legacy perf suite.

Legacy source: ``mojo_opset/tests/perf/test_activation.py`` (branch
``hw/950-perf``). ``MojoGelu``/``MojoSilu``/``MojoSwiGLU`` operator calls map
onto ``functions.gelu``/``silu``/``swiglu``; the legacy
``test_silu_forward_backward_diff`` forward/backward split is expressed
through the benchmark harness training phases.
"""

import pytest
import torch

from mojo_opset import functions
from tests.performance._workload import training

GELU_SHAPES = [(128, 128), (1024, 10240)]
SILU_SHAPES = [(128, 128), (256, 128), (1024, 10240), (999, 9999)]
SWIGLU_SHAPES = [(256, 128), (1024, 10240), (999, 9999)]


@pytest.mark.api("functions.gelu")
@pytest.mark.parametrize("shape", GELU_SHAPES)
def test_gelu(benchmark, perf_environment, shape):
    _, device, _, implementation = perf_environment

    def factory():
        x = torch.rand(*shape, device=device)
        return lambda: functions.gelu(x, implementation=implementation)

    benchmark(factory=factory, op="gelu", shape=shape, dtype="float32", phase="forward")


@pytest.mark.api("functions.silu")
@pytest.mark.parametrize("shape", SILU_SHAPES)
@pytest.mark.parametrize("phase", ["forward", "backward", "forward_backward"])
def test_silu(benchmark, perf_environment, shape, phase):
    _, device, _, implementation = perf_environment

    def factory():
        x = torch.rand(*shape, device=device, requires_grad=True)
        call = lambda: functions.silu(x, implementation=implementation)
        return training(call, (x,), phase)

    benchmark(factory=factory, op="silu", shape=shape, dtype="float32", phase=phase)


@pytest.mark.api("functions.swiglu")
@pytest.mark.parametrize("shape", SWIGLU_SHAPES)
def test_swiglu(benchmark, perf_environment, shape):
    _, device, _, implementation = perf_environment

    def factory():
        gate_out = torch.rand(*shape, device=device, dtype=torch.bfloat16)
        up_out = torch.rand(*shape, device=device, dtype=torch.bfloat16)
        return lambda: functions.swiglu(gate_out, up_out, implementation=implementation)

    benchmark(factory=factory, op="swiglu", shape=shape, dtype="bfloat16", phase="forward")
