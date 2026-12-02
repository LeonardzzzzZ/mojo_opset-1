"""INT8 dequant-GEMM performance cases ported from the legacy perf suite.

Legacy source: ``mojo_opset/tests/perf/test_gemm_dequant.py`` (branch
``hw/950-perf``). The legacy ``MojoQuantGemm`` module (weight loaded via
``load_state_dict``) maps onto the stateless ``functions.quant_gemm`` call.
The quantization helper is preserved verbatim.
"""

import pytest
import torch

from mojo_opset import functions

# (rows, k, n)
GEMM_DEQUANT_CASES = [
    (1, 4096, 4096),
    (32, 4096, 4096),
    (128, 4096, 4096),
    (256, 4096, 4096),
    (512, 4096, 4096),
    (1024, 4096, 4096),
    (2048, 4096, 4096),
    (4096, 4096, 4096),
    (128, 4096, 11008),
    (1024, 8192, 4096),
    (4096, 8192, 4096),
]


def _make_gemm_dequant_perf_data(rows, k, n, device):
    x_fp = torch.randn(rows, k, device=device)
    x_scale = (x_fp.abs().amax(dim=-1) / 127).clamp(min=1e-12)
    x_i8 = torch.clamp(torch.round(x_fp / x_scale.unsqueeze(-1)), -128, 127).to(torch.int8)

    w_fp_nk = torch.randn(n, k, device=device)
    w_scale = (w_fp_nk.abs().amax(dim=-1) / 127).clamp(min=1e-12).to(torch.bfloat16)
    w_i8_nk = torch.clamp(torch.round(w_fp_nk / w_scale.unsqueeze(-1)), -128, 127).to(torch.int8)

    # trans_weight=False expects the [K, N] layout.
    w_i8 = w_i8_nk.t().contiguous()
    return x_i8, w_i8, x_scale, w_scale


@pytest.mark.api("functions.quant_gemm")
@pytest.mark.parametrize("rows,k,n", GEMM_DEQUANT_CASES)
def test_quant_gemm_perf(benchmark, perf_environment, rows, k, n):
    _, device, _, implementation = perf_environment

    def factory():
        x_i8, w_i8, x_scale, w_scale = _make_gemm_dequant_perf_data(rows, k, n, device)
        return lambda: functions.quant_gemm(
            x_i8, w_i8, x_scale, w_scale, output_dtype=torch.bfloat16, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="quant_gemm",
        rows=rows,
        k=k,
        n=n,
        trans_weight=False,
        output_dtype="bfloat16",
        phase="forward",
    )
