"""Group-GEMM performance cases ported from the legacy perf suite.

Legacy source: ``mojo_opset/tests/perf/test_gemm.py`` (branch ``hw/950-perf``).
The legacy ``MojoGroupGemm(trans_weight=..., weight=...)`` module call maps
onto ``functions.group_gemm(input, weight, group_list, trans_weight=...)``.
Case tables and the random group-split helper are preserved.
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


# (rows, k, groups, n, trans_weight, dtype, case_id)
GROUP_GEMM_CASES = [
    (8 * 2560, 4096, 8, 4096, False, torch.float16, "8x2560_4096x4096_fp16"),
    (8 * 2560, 4096, 8, 4096, False, torch.bfloat16, "8x2560_4096x4096_bf16"),
    (4 * 1024, 2048, 4, 1024, False, torch.float16, "4x1024_2048x1024_fp16"),
    (4 * 1024, 2048, 4, 1024, False, torch.bfloat16, "4x1024_2048x1024_bf16"),
    (6 * 512, 1024, 6, 2048, True, torch.float16, "6x512_1024x2048_trans_fp16"),
    (6 * 512, 1024, 6, 2048, True, torch.bfloat16, "6x512_1024x2048_trans_bf16"),
    (256, 128, 1, 64, False, torch.float16, "single_group_fp16"),
    (256, 128, 1, 64, False, torch.bfloat16, "single_group_bf16"),
    (192, 64, 4, 96, False, torch.float16, "uneven_groups_fp16"),
    (192, 64, 4, 96, False, torch.bfloat16, "uneven_groups_bf16"),
    (256, 128, 4, 96, True, torch.float16, "trans_weight_uneven_fp16"),
    (256, 128, 4, 96, True, torch.bfloat16, "trans_weight_uneven_bf16"),
]


@pytest.mark.api("functions.group_gemm")
@pytest.mark.parametrize("rows,k,groups,n,trans_weight,dtype,case_id", GROUP_GEMM_CASES)
def test_group_gemm(benchmark, perf_environment, rows, k, groups, n, trans_weight, dtype, case_id):
    _, device, _, implementation = perf_environment

    def factory():
        group_list = generate_random_list(groups, rows).to(device)
        weight_shape = (groups, n, k) if trans_weight else (groups, k, n)
        weight = torch.randn(weight_shape, dtype=dtype, device=device)
        input_tensor = torch.randn(rows, k, dtype=dtype, device=device)
        return lambda: functions.group_gemm(
            input_tensor, weight, group_list, trans_weight=trans_weight, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="group_gemm",
        rows=rows,
        k=k,
        groups=groups,
        n=n,
        trans_weight=trans_weight,
        dtype=str(dtype).replace("torch.", ""),
        phase="forward",
    )
