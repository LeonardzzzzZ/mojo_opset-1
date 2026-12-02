"""Per-kernel sliding-window attention MFU measurement on Ascend NPU.

Ported from the legacy repository's ``mojo_opset/tests/perf/test_attention_swa_mfu.py``
(branch ``hw/950-perf``). The legacy ``MojoSWAFunction`` call maps onto
``functions.swa``; the NPU-profiler-driven MFU analysis is preserved because
the new performance harness measures latency only, not per-kernel utilization.

Run on an NPU target, e.g.::

    pytest tests/performance/legacy/test_swa_mfu.py -k M_BF16_4096
"""

import csv
import math
import os
import time

import pytest
import torch

from mojo_opset import functions

from tests.performance.legacy._npu_profiling import latest_profiling_dir
from tests.performance.legacy._npu_profiling import write_profile_caseid

# Peak matmul throughput of the measured device, in TFLOP/s.
PEAK_TFLOPS = 378.0  # 950-PR

# Matmuls executed per kernel invocation (legacy analysis assumptions).
KERNEL_NUM_MATMULS = {
    "_swa_fwd_kernel": 2,
    "_swa_bwd_dkdv_kernel": 4,
    "_swa_bwd_dq_kernel": 3,
}

# (batch, q_heads, kv_heads, head_dim, q_len, kv_computed_len, case_id)
SWA_MFU_CASES = [
    (1, 12, 4, 128, 1024, 0, "M_BF16_1024"),
    (1, 12, 4, 128, 2048, 0, "M_BF16_2048"),
    (1, 12, 4, 128, 4096, 0, "M_BF16_4096"),
    (1, 12, 4, 128, 8192, 0, "M_BF16_8192"),
    (1, 12, 4, 128, 16384, 0, "M_BF16_16384"),
    (1, 12, 4, 128, 32768, 0, "M_BF16_32768"),
    (1, 12, 4, 128, 65536, 0, "M_BF16_65536"),
    (1, 12, 4, 128, 131072, 0, "M_BF16_131072"),  # 128K
    # (1, 12, 4, 128, 131072 * 2, 0, "M_BF16_131072_2"),  # 256K
    # (1, 12, 4, 128, 131072 * 4, 0, "M_BF16_131072_4"),  # 512K
    # (1, 12, 4, 128, 131072 * 8, 0, "M_BF16_131072_8"),  # 1M
]

PROFILE_DIR = "./npu_profiling"


def generate_swa_data(
    batch_size,
    num_q_heads,
    num_kv_heads,
    head_dim,
    max_q_len,
    max_kv_computed_len,
    dtype,
    device,
):
    torch.manual_seed(43)
    q_lens = torch.randint(max_q_len, max_q_len + 1, (batch_size,), dtype=torch.int32)
    q_lens = torch.clamp(q_lens, min=1)
    cu_q_lens = torch.cat([torch.zeros(1, dtype=torch.int32), torch.cumsum(q_lens, 0).to(torch.int32)])

    if max_kv_computed_len <= 0:
        kv_lens = q_lens
    else:
        kv_cache_lens = torch.randint(max_kv_computed_len // 2, max_kv_computed_len, (batch_size,), dtype=torch.int32)
        kv_lens = q_lens + kv_cache_lens
    cu_total_seq_lens = torch.cat([torch.zeros(1, dtype=torch.int32), torch.cumsum(kv_lens, 0).to(torch.int32)])

    query = torch.randn(int(cu_q_lens[-1]), num_q_heads, head_dim, dtype=dtype, device=device)
    key = torch.randn(int(cu_total_seq_lens[-1]), num_kv_heads, head_dim, dtype=dtype, device=device)
    value = torch.randn(int(cu_total_seq_lens[-1]), num_kv_heads, head_dim, dtype=dtype, device=device)
    grad_out = torch.randn(int(cu_q_lens[-1]), num_q_heads, head_dim, dtype=dtype, device=device)
    return query, key, value, grad_out, cu_q_lens.to(device), cu_total_seq_lens.to(device)


def report_swa_mfu(
    profiling_dir,
    *,
    batch,
    q_heads,
    kv_heads,
    head_dim,
    q_len,
    kv_len,
    gqa_interleave,
    global_window,
    local_window,
    peak_tflops=PEAK_TFLOPS,
):
    """Read the NPU op_statistic CSV and print per-kernel MFU."""
    if not os.path.exists(profiling_dir):
        print(f"[SWA MFU] Profiling directory not found at: {profiling_dir}")
        return
    csv_file_path = os.path.join(latest_profiling_dir(profiling_dir), "ASCEND_PROFILER_OUTPUT", "op_statistic.csv")
    if not os.path.exists(csv_file_path):
        print(f"[SWA MFU] op_statistic.csv not found at: {csv_file_path}")
        return

    kernel_times = {}
    with open(csv_file_path, mode="r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            kernel_name = row["OP Type"]
            for target_kernel in KERNEL_NUM_MATMULS:
                if target_kernel in kernel_name:
                    kernel_times[target_kernel] = float(row["Avg Time(us)"])
                    break

    # FLOPs of the QK^T + PV matmuls over the causal windowed region. The
    # legacy formula treats the packed token count as a single sequence,
    # which holds for the batch=1 sweep below.
    base_flops = (
        batch
        * q_heads
        * (q_len**2 / 2 - (q_len - global_window - local_window) ** 2 / 2)
        * head_dim
        * 2
    )

    print(f"\n{'=' * 60}")
    print(f"[SWA MFU] B={batch}, Q_H={q_heads}, KV_H={kv_heads}, D={head_dim}, q_len={q_len}, kv_len={kv_len}")
    print(f"[SWA MFU] global_window={global_window}, local_window={local_window}, gqa_interleave={gqa_interleave}")
    print(f"[SWA MFU] Peak={peak_tflops} TFLOPs")
    print(f"{'=' * 60}")
    for kernel_name in ("_swa_fwd_kernel", "_swa_bwd_dq_kernel", "_swa_bwd_dkdv_kernel"):
        if kernel_name not in kernel_times:
            print(f"[SWA MFU] {kernel_name}: not found in op_statistic.csv")
            continue
        avg_time_us = kernel_times[kernel_name]
        effective_flops_t = base_flops * KERNEL_NUM_MATMULS[kernel_name] / 1e12
        mfu = effective_flops_t / (avg_time_us / 1e6) / peak_tflops
        print(
            f"[SWA MFU] {kernel_name}: "
            f"Avg Time={avg_time_us:.2f} us, "
            f"num_matmuls={KERNEL_NUM_MATMULS[kernel_name]}, "
            f"FLOPs={effective_flops_t:.4f} T, "
            f"MFU={mfu:.4f} ({mfu * 100:.2f}%)"
        )
    print(f"{'=' * 60}\n")


@pytest.mark.api("functions.swa")
@pytest.mark.parametrize(
    "batch,q_heads,kv_heads,head_dim,q_len,kv_computed_len",
    [pytest.param(*case[:-1], id=case[-1]) for case in SWA_MFU_CASES],
)
@pytest.mark.parametrize(
    "gqa_interleave,global_window,local_window",
    [
        (False, 4, 1023),
        # (False, 4, 2048),
        # (False, 4, 4096),
    ],
)
def test_swa_mfu(
    perf_environment,
    batch,
    q_heads,
    kv_heads,
    head_dim,
    q_len,
    kv_computed_len,
    gqa_interleave,
    global_window,
    local_window,
):
    """Measure per-kernel MFU of functions.swa under the Ascend profiler."""
    _, device, target, implementation = perf_environment
    if not target.startswith("npu."):
        pytest.skip("SWA MFU analysis requires the Ascend NPU profiler")
    import torch_npu

    query, key, value, grad_out, cu_q_lens, cu_total_seq_lens = generate_swa_data(
        batch, q_heads, kv_heads, head_dim, q_len, kv_computed_len, torch.bfloat16, device
    )
    softmax_scale = 1.0 / math.sqrt(head_dim)

    experimental_config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level2,
        l2_cache=False,
        data_simplification=False,
    )
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
        schedule=torch_npu.profiler.schedule(wait=0, warmup=5, active=5, repeat=1, skip_first=0),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(PROFILE_DIR),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        with_flops=False,
        with_modules=False,
        experimental_config=experimental_config,
    ) as prof:
        for _ in range(10):
            q = query.clone().detach().requires_grad_(True)
            k = key.clone().detach().requires_grad_(True)
            v = value.clone().detach().requires_grad_(True)
            output = functions.swa(
                q,
                k,
                v,
                cu_q_lens,
                cu_total_seq_lens,
                is_causal=True,
                local_window_size=local_window,
                global_window_size=global_window,
                softmax_scale=softmax_scale,
                gqa_interleave=gqa_interleave,
                output_f32=True,
                implementation=implementation,
            )
            output.backward(grad_out)
            prof.step()
            torch.npu.synchronize()
            time.sleep(0.5)  # sleep for the NPU to calm down

    write_profile_caseid(prof)
    report_swa_mfu(
        PROFILE_DIR,
        batch=batch,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        q_len=q_len,
        kv_len=int(cu_total_seq_lens[-1]),
        gqa_interleave=gqa_interleave,
        global_window=global_window,
        local_window=local_window,
    )
