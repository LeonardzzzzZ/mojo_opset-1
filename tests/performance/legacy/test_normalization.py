"""Normalization performance cases ported from the legacy perf suite.

Legacy source: ``mojo_opset/tests/perf/test_normalization.py`` (branch
``hw/950-perf``). ``MojoRMSNorm``/``MojoLayerNorm``/``MojoGroupRMSNorm``/
``MojoResidualAddRMSNorm``/``MojoResidualAddLayerNorm`` modules map onto the
``functions.*_infer`` family; the legacy ``MojoRMSNormFunction`` forward and
backward measurements are expressed through training phases of
``functions.rms_norm``. The legacy modules held FP32 weights; the ported
cases create weights in the input dtype, matching the new function API.
"""

import pytest
import torch

from mojo_opset import functions
from tests.performance._workload import training

RESIDUAL_SHAPES = [(128, 128), (32, 1024), (64, 8192), (57, 7338), (2, 256)]
RMS_SHAPES = [
    (1, 32, 2048),
    (1, 32, 1024),
    (1, 64, 8192),
    (1, 57, 7338),
    (1, 77, 489),
    (1, 2, 256),
    (1, 763, 8777),
    (1, 7762, 18778),
    (32, 1024),
    (64, 8192),
    (57, 7338),
    (2, 256),
    (7762, 18778),
]
DTYPES = [torch.float32, torch.float16, torch.bfloat16]

# (batch, group_dims, hidden)
GROUP_CASES = [
    (1024, (16, 4), 96),
    (798, (16, 4, 8, 2), 128),
    (8000, (48, 8, 16, 4), 128),
    (17, (3, 5), 128),
    (33, (2, 7, 1), 128),
    (65, (4, 4, 4, 4), 128),
    (129, (1, 3, 5, 7), 128),
    (257, (6, 2), 192),
    (513, (8, 8, 8), 256),
    (1025, (12, 6, 3, 1), 128),
    (2049, (5, 9, 7, 3), 64),
]

LAYER_SHAPES = [(32, 1024), (64, 8192), (57, 7338), (2, 256), (7762, 18778), (256, 128)]


@pytest.mark.api("functions.residual_add_rms_norm_infer")
@pytest.mark.parametrize("shape", RESIDUAL_SHAPES)
@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("norm_pos", ["pre", "post"])
def test_residual_add_rmsnorm(benchmark, perf_environment, shape, dtype, norm_pos):
    _, device, _, implementation = perf_environment

    def factory():
        torch.manual_seed(43)
        x = torch.randn(shape, dtype=dtype, device=device)
        residual = torch.randn(shape, dtype=dtype, device=device)
        weight = torch.randn(shape[-1], dtype=dtype, device=device)
        return lambda: functions.residual_add_rms_norm_infer(
            x, residual, weight, 1e-5, norm_pos=norm_pos, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="residual_add_rms_norm_infer",
        shape=shape,
        norm_pos=norm_pos,
        eps=1e-5,
        dtype=str(dtype).replace("torch.", ""),
        phase="forward",
    )


@pytest.mark.api("functions.residual_add_layer_norm_infer")
@pytest.mark.parametrize("shape", [(128, 128)])
@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("norm_pos", ["pre", "post"])
def test_residual_add_layernorm(benchmark, perf_environment, shape, dtype, norm_pos):
    _, device, _, implementation = perf_environment

    def factory():
        x = torch.randn(shape, dtype=dtype, device=device)
        residual = torch.randn(shape, dtype=dtype, device=device)
        weight = torch.randn(shape[-1], dtype=dtype, device=device)
        bias = torch.randn(shape[-1], dtype=dtype, device=device)
        return lambda: functions.residual_add_layer_norm_infer(
            x, residual, weight, bias, 1e-5, norm_pos=norm_pos, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="residual_add_layer_norm_infer",
        shape=shape,
        norm_pos=norm_pos,
        eps=1e-5,
        dtype=str(dtype).replace("torch.", ""),
        phase="forward",
    )


@pytest.mark.api("functions.rms_norm_infer")
@pytest.mark.parametrize("shape", RMS_SHAPES)
@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "fp16", "bf16"])
def test_rmsnorm(benchmark, perf_environment, shape, dtype):
    _, device, _, implementation = perf_environment

    def factory():
        x = torch.randn(shape, dtype=dtype, device=device)
        weight = torch.randn(shape[-1], dtype=dtype, device=device)
        return lambda: functions.rms_norm_infer(x, weight, 1e-5, implementation=implementation)

    benchmark(
        factory=factory,
        op="rms_norm_infer",
        shape=shape,
        eps=1e-5,
        dtype=str(dtype).replace("torch.", ""),
        phase="forward",
    )


@pytest.mark.api("functions.group_rms_norm_infer")
@pytest.mark.parametrize("batch,group_dims,hidden", GROUP_CASES)
@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "fp16", "bf16"])
def test_grouprmsnorm(benchmark, perf_environment, batch, group_dims, hidden, dtype):
    _, device, _, implementation = perf_environment

    def factory():
        x = torch.randn(batch, sum(group_dims), hidden, dtype=dtype, device=device)
        weight = torch.randn(len(group_dims), hidden, dtype=dtype, device=device)
        x_groups = tuple(torch.split(x, group_dims, dim=1))
        return lambda: functions.group_rms_norm_infer(x_groups, weight, 1e-5, implementation=implementation)

    benchmark(
        factory=factory,
        op="group_rms_norm_infer",
        batch=batch,
        group_dims=list(group_dims),
        hidden=hidden,
        eps=1e-5,
        dtype=str(dtype).replace("torch.", ""),
        phase="forward",
    )


@pytest.mark.api("functions.layer_norm_infer")
@pytest.mark.parametrize("shape", LAYER_SHAPES)
@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "fp16", "bf16"])
def test_layernorm(benchmark, perf_environment, shape, dtype):
    _, device, _, implementation = perf_environment

    def factory():
        x = torch.randn(shape, dtype=dtype, device=device)
        weight = torch.randn(shape[-1], dtype=dtype, device=device)
        bias = torch.randn(shape[-1], dtype=dtype, device=device)
        return lambda: functions.layer_norm_infer(x, weight, bias, 1e-5, implementation=implementation)

    benchmark(
        factory=factory,
        op="layer_norm_infer",
        shape=shape,
        eps=1e-5,
        dtype=str(dtype).replace("torch.", ""),
        phase="forward",
    )


RMS_TRAINING_SHAPES = [(32, 1024), (64, 8192), (57, 7338), (77, 489), (763, 8777), (7762, 18778)]


@pytest.mark.api("functions.rms_norm")
@pytest.mark.parametrize("shape", RMS_TRAINING_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("phase", ["forward", "backward", "forward_backward"])
def test_rmsnorm_forward_backward(benchmark, perf_environment, shape, dtype, phase):
    _, device, _, implementation = perf_environment

    def factory():
        x = torch.randn(shape, dtype=dtype, device=device, requires_grad=True)
        weight = torch.randn(shape[-1], dtype=dtype, device=device)
        call = lambda: functions.rms_norm(x, weight, 1e-6, implementation=implementation)
        return training(call, (x,), phase)

    benchmark(
        factory=factory,
        op="rms_norm",
        shape=shape,
        eps=1e-6,
        phase=phase,
        dtype=str(dtype).replace("torch.", ""),
    )
