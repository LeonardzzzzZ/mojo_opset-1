"""Linear-layer GEMM performance cases ported from the legacy perf suite.

Legacy source: ``mojo_opset/tests/perf/test_linear.py`` (branch
``hw/950-perf``). ``MojoGroupGemm`` maps onto ``functions.group_gemm`` and
``MojoQuantBatchGemmReduceSum`` onto ``functions.quant_batch_gemm_reduce_sum``.
"""

import random

import pytest
import torch

from mojo_opset import functions


def generate_random_list(length, total_sum):
    avg = total_sum // length
    values = [random.randint(0, 2 * int(avg)) for _ in range(length)]
    total = sum(values)
    ratio = total_sum / total if total else 1.0
    values = [int(x * ratio) for x in values]
    values[-1] += total_sum - sum(values)
    return torch.tensor(values, dtype=torch.int32)


@pytest.mark.api("functions.group_gemm")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_group_gemm(benchmark, perf_environment, dtype):
    _, device, _, implementation = perf_environment

    def factory():
        input_tensor = torch.randn(8 * 2560, 4096, dtype=dtype, device=device)
        weight = torch.randn(8, 4096, 4096, dtype=dtype, device=device)
        group_list = generate_random_list(8, 8 * 2560).to(device)
        return lambda: functions.group_gemm(input_tensor, weight, group_list, implementation=implementation)

    benchmark(
        factory=factory,
        op="group_gemm",
        rows=8 * 2560,
        k=4096,
        n=4096,
        groups=8,
        dtype=str(dtype).replace("torch.", ""),
        phase="forward",
    )


def generate_quant_group_gemm_reduce_sum_perf_data(batch, rows, k, n, device):
    x1 = torch.randint(-128, 128, (batch, rows, k), dtype=torch.int8, device=device)
    weight = torch.randint(-128, 128, (batch, k, n), dtype=torch.int8, device=device)
    x1_scale = torch.rand(batch, rows, dtype=torch.float32, device=device)
    x2_scale = torch.rand(n, dtype=torch.bfloat16, device=device)
    return x1, weight, x1_scale, x2_scale


@pytest.mark.api("functions.quant_batch_gemm_reduce_sum")
@pytest.mark.parametrize("batch,rows,k,n", [(8, 512, 128, 256), (4, 1024, 128, 512)])
def test_quant_batch_gemm_reduce_sum_perf(benchmark, perf_environment, batch, rows, k, n):
    _, device, _, implementation = perf_environment

    def factory():
        x1, weight, x1_scale, x2_scale = generate_quant_group_gemm_reduce_sum_perf_data(batch, rows, k, n, device)
        return lambda: functions.quant_batch_gemm_reduce_sum(
            x1, weight, x1_scale, x2_scale, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="quant_batch_gemm_reduce_sum",
        batch=batch,
        rows=rows,
        k=k,
        n=n,
        dtype="int8",
        phase="forward",
    )
