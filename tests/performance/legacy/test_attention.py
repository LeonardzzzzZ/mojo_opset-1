"""Paged/varlen attention performance cases ported from the legacy perf suite.

Legacy source: ``mojo_opset/tests/perf/test_attention.py`` (branch
``hw/950-perf``). ``MojoPagedDecodeGQA``/``MojoPagedPrefillGQA``/
``MojoPagedPrefillSWA``/``MojoPagedDecodeSWA``/``MojoSdpa``/``MojoSWA`` map
onto the ``functions.paged_*_infer`` family, ``functions.sdpa_infer`` and
``functions.swa_infer``. Case tables (including the hw/950-perf additions
such as the 4096 decode, the 65535 SWA prefill and the M_BF16-1..6 prefill
cases) and the data generators are preserved verbatim, only moved onto the
benchmark harness with on-device construction. The legacy NPU
``prepare_metadata``/thermal-sleep special casing is covered by the new
harness (``scheduler_metadata`` keyword) and is not needed here.
"""

import math
from typing import Optional

import pytest
import torch

from mojo_opset import functions

# ============================================================================
# Data generators (verbatim from the legacy suite, plus a device argument)
# ============================================================================


def generate_paged_decode_data(
    batch_size, num_q_heads, num_kv_heads, head_dim, max_seq_len, block_size, dtype, device
):
    torch.manual_seed(43)
    query = torch.randn(batch_size, num_q_heads, head_dim, dtype=dtype, device=device)
    if max_seq_len > 0:
        total_seq_lens = torch.randint(0, max_seq_len, (batch_size,), dtype=torch.int32)
        total_seq_lens = torch.clamp(total_seq_lens, min=1)
    else:
        total_seq_lens = torch.randperm(batch_size, dtype=torch.int32)

    max_num_blocks_per_seq = (total_seq_lens.max().item() + block_size - 1) // block_size
    total_blocks_needed = int(
        torch.div(total_seq_lens + block_size - 1, block_size, rounding_mode="floor").sum().item()
    )

    if total_blocks_needed == 0:
        total_blocks_needed = batch_size * max_num_blocks_per_seq

    num_total_blocks = total_blocks_needed + 10

    k_cache = torch.randn(num_total_blocks, num_kv_heads, block_size, head_dim, dtype=dtype, device=device)
    v_cache = torch.randn(num_total_blocks, num_kv_heads, block_size, head_dim, dtype=dtype, device=device)

    block_tables = torch.full((batch_size, max_num_blocks_per_seq), -1, dtype=torch.int32, device=device)
    free_blocks = torch.randperm(num_total_blocks, dtype=torch.int32)

    current_block_offset = 0
    for i in range(batch_size):
        seq_len = total_seq_lens[i].item()
        num_blocks_for_seq = (seq_len + block_size - 1) // block_size

        if current_block_offset + num_blocks_for_seq > num_total_blocks:
            raise ValueError("Not enough blocks to generate test data.")

        assigned_blocks = free_blocks[current_block_offset : current_block_offset + num_blocks_for_seq]
        block_tables[i, :num_blocks_for_seq] = assigned_blocks
        current_block_offset += num_blocks_for_seq

    return query, k_cache, v_cache, total_seq_lens.to(device), block_tables


def generate_paged_decode_data_swa(
    batch_size, num_q_heads, num_kv_heads, head_dim, max_seq_len, block_size, dtype, device
):
    torch.manual_seed(43)
    query = torch.randn(batch_size, num_q_heads, head_dim, dtype=dtype, device=device)

    if max_seq_len > 0:
        total_seq_lens = torch.randint(0, max_seq_len, (batch_size,), dtype=torch.int32)
        total_seq_lens = torch.clamp(total_seq_lens, min=1)
    else:
        total_seq_lens = torch.randperm(batch_size, dtype=torch.int32)

    max_total_seq_len = total_seq_lens.max().item()
    max_num_blocks_per_seq = (max_total_seq_len + block_size - 1) // block_size
    total_blocks_needed = int(
        torch.div(total_seq_lens + block_size - 1, block_size, rounding_mode="floor").sum().item()
    )

    if total_blocks_needed == 0:
        total_blocks_needed = batch_size * max_num_blocks_per_seq

    num_total_blocks = total_blocks_needed + 10

    k_cache = torch.randn(num_total_blocks, num_kv_heads, block_size, head_dim, dtype=dtype, device=device)
    v_cache = torch.randn(num_total_blocks, num_kv_heads, block_size, head_dim, dtype=dtype, device=device)

    block_tables = torch.full((batch_size, max_num_blocks_per_seq), -1, dtype=torch.int32, device=device)
    free_blocks = torch.randperm(num_total_blocks, dtype=torch.int32)

    current_block_offset = 0
    for i in range(batch_size):
        seq_len = total_seq_lens[i].item()
        num_blocks_for_seq = (seq_len + block_size - 1) // block_size

        if current_block_offset + num_blocks_for_seq > num_total_blocks:
            raise ValueError("Not enough blocks to generate test data.")

        assigned_blocks = free_blocks[current_block_offset : current_block_offset + num_blocks_for_seq]
        block_tables[i, :num_blocks_for_seq] = assigned_blocks
        current_block_offset += num_blocks_for_seq

    return query, k_cache, v_cache, total_seq_lens.to(device), block_tables


def generate_paged_prefill_data_swa(
    batch_size, num_q_heads, num_kv_heads, head_dim, max_q_len, max_kv_computed_len, block_size, dtype, device
):
    torch.manual_seed(43)
    if max_q_len > 0:
        q_lens = torch.randint(max_q_len // 2, max_q_len, (batch_size,), dtype=torch.int32)
        q_lens = torch.clamp(q_lens, min=1)
    else:
        # max_q_len = 0 for testing padding logic, use randperm to generate a list with 0
        q_lens = torch.randperm(batch_size, dtype=torch.int32)
    cu_q_lens = torch.cat([torch.tensor([0], dtype=torch.int32), torch.cumsum(q_lens, 0, dtype=torch.int32)])

    if max_kv_computed_len <= 0:
        kv_cache_lens = None
        kv_lens = q_lens
    else:
        kv_cache_lens = torch.randint(max_kv_computed_len // 2, max_kv_computed_len, (batch_size,), dtype=torch.int32)
        kv_lens = q_lens + kv_cache_lens
        kv_lens = torch.where(q_lens > 0, kv_lens, torch.zeros_like(kv_lens))
    cu_total_seq_lens = torch.cat([torch.tensor([0], dtype=torch.int32), torch.cumsum(kv_lens, 0, dtype=torch.int32)])

    total_q_tokens = cu_q_lens[-1].item()
    total_kv_tokens = cu_total_seq_lens[-1].item()

    query = torch.randn(total_q_tokens, num_q_heads, head_dim, dtype=dtype, device=device)
    k_unpadded = torch.randn(total_kv_tokens, num_kv_heads, head_dim, dtype=dtype, device=device)
    v_unpadded = torch.randn(total_kv_tokens, num_kv_heads, head_dim, dtype=dtype, device=device)

    max_num_blocks_per_seq = (kv_lens.max().item() + block_size - 1) // block_size
    total_blocks_needed = int(torch.div(kv_lens + block_size - 1, block_size, rounding_mode="floor").sum().item())

    if total_blocks_needed == 0:
        total_blocks_needed = batch_size * max_num_blocks_per_seq

    num_total_blocks = total_blocks_needed + 10

    k_cache = torch.zeros(num_total_blocks, num_kv_heads, block_size, head_dim, dtype=dtype, device=device)
    v_cache = torch.zeros(num_total_blocks, num_kv_heads, block_size, head_dim, dtype=dtype, device=device)

    block_tables = torch.full((batch_size, max_num_blocks_per_seq), -1, dtype=torch.int32, device=device)
    free_blocks = torch.randperm(num_total_blocks, dtype=torch.int32)

    current_block_offset = 0
    for i in range(batch_size):
        seq_len = kv_lens[i].item()
        start_loc = cu_total_seq_lens[i].item()

        num_blocks_for_seq = (seq_len + block_size - 1) // block_size
        assigned_blocks = free_blocks[current_block_offset : current_block_offset + num_blocks_for_seq]
        block_tables[i, :num_blocks_for_seq] = assigned_blocks
        current_block_offset += num_blocks_for_seq

        k_seq = k_unpadded[start_loc : start_loc + seq_len]
        v_seq = v_unpadded[start_loc : start_loc + seq_len]
        for j in range(num_blocks_for_seq):
            physical_block_id = assigned_blocks[j]
            start_pos_in_seq = j * block_size
            tokens_in_block = min(block_size, seq_len - start_pos_in_seq)

            k_slice = k_seq[start_pos_in_seq : start_pos_in_seq + tokens_in_block].permute(1, 0, 2)
            v_slice = v_seq[start_pos_in_seq : start_pos_in_seq + tokens_in_block].permute(1, 0, 2)

            k_cache[physical_block_id, :, :tokens_in_block, :] = k_slice
            v_cache[physical_block_id, :, :tokens_in_block, :] = v_slice

    cu_total_seq_lens = None if kv_cache_lens is None else cu_total_seq_lens.to(device)
    max_q_len = int((cu_q_lens[1:] - cu_q_lens[:-1]).max().item()) if cu_q_lens.numel() > 1 else 0
    max_total_seq_len = int(kv_lens.max().item()) if kv_lens.numel() > 0 else 0
    return (
        query,
        k_cache,
        v_cache,
        cu_q_lens.to(device),
        block_tables,
        cu_total_seq_lens,
        max_q_len,
        max_total_seq_len,
    )


def generate_paged_prefill_data(
    batch_size, num_q_heads, num_kv_heads, head_dim, max_q_len, max_kv_computed_len, block_size, dtype, device,
    case_id: Optional[str] = None,
):
    torch.manual_seed(43)
    if max_q_len > 0:
        if case_id == "M_BF16_128K_FULL":
            q_lens = torch.tensor([max_q_len] * batch_size, dtype=torch.int32)
        else:
            q_lens = torch.randint(max_q_len // 2, max_q_len, (batch_size,), dtype=torch.int32)
            q_lens = torch.clamp(q_lens, min=1)
    else:
        # max_q_len = 0 for testing padding logic, use randperm to generate a list with 0
        q_lens = torch.randperm(batch_size, dtype=torch.int32)
    q_lens = torch.clamp(q_lens, min=1)
    cu_q_lens = torch.cat([torch.tensor([0], dtype=torch.int32), torch.cumsum(q_lens, 0, dtype=torch.int32)])

    if max_kv_computed_len <= 0:
        kv_cache_lens = None
        kv_lens = q_lens
    else:
        kv_cache_lens = torch.randint(max_kv_computed_len // 2, max_kv_computed_len, (batch_size,), dtype=torch.int32)
        kv_lens = q_lens + kv_cache_lens
    cu_total_seq_lens = torch.cat([torch.tensor([0], dtype=torch.int32), torch.cumsum(kv_lens, 0, dtype=torch.int32)])

    total_q_tokens = cu_q_lens[-1].item()
    total_kv_tokens = cu_total_seq_lens[-1].item()

    query = torch.randn(total_q_tokens, num_q_heads, head_dim, dtype=dtype, device=device)
    k_unpadded = torch.randn(total_kv_tokens, num_kv_heads, head_dim, dtype=dtype, device=device)
    v_unpadded = torch.randn(total_kv_tokens, num_kv_heads, head_dim, dtype=dtype, device=device)

    max_num_blocks_per_seq = (kv_lens.max().item() + block_size - 1) // block_size
    total_blocks_needed = int(torch.div(kv_lens + block_size - 1, block_size, rounding_mode="floor").sum().item())

    if total_blocks_needed == 0:
        total_blocks_needed = batch_size * max_num_blocks_per_seq

    num_total_blocks = total_blocks_needed + 10

    k_cache = torch.zeros(num_total_blocks, num_kv_heads, block_size, head_dim, dtype=dtype, device=device)
    v_cache = torch.zeros(num_total_blocks, num_kv_heads, block_size, head_dim, dtype=dtype, device=device)

    block_tables = torch.full((batch_size, max_num_blocks_per_seq), -1, dtype=torch.int32, device=device)
    free_blocks = torch.randperm(num_total_blocks, dtype=torch.int32)

    current_block_offset = 0
    for i in range(batch_size):
        seq_len = kv_lens[i].item()
        start_loc = cu_total_seq_lens[i].item()

        num_blocks_for_seq = (seq_len + block_size - 1) // block_size
        assigned_blocks = free_blocks[current_block_offset : current_block_offset + num_blocks_for_seq]
        block_tables[i, :num_blocks_for_seq] = assigned_blocks
        current_block_offset += num_blocks_for_seq

        k_seq = k_unpadded[start_loc : start_loc + seq_len]
        v_seq = v_unpadded[start_loc : start_loc + seq_len]
        for j in range(num_blocks_for_seq):
            physical_block_id = assigned_blocks[j]
            start_pos_in_seq = j * block_size
            tokens_in_block = min(block_size, seq_len - start_pos_in_seq)

            k_slice = k_seq[start_pos_in_seq : start_pos_in_seq + tokens_in_block].permute(1, 0, 2)
            v_slice = v_seq[start_pos_in_seq : start_pos_in_seq + tokens_in_block].permute(1, 0, 2)

            k_cache[physical_block_id, :, :tokens_in_block, :] = k_slice
            v_cache[physical_block_id, :, :tokens_in_block, :] = v_slice

    cu_total_seq_lens = None if kv_cache_lens is None else torch.cat(
        [torch.tensor([0], dtype=torch.int32), torch.cumsum(kv_lens, 0).to(torch.int32)]
    ).to(device)
    return query, k_cache, v_cache, cu_q_lens.to(device), block_tables, cu_total_seq_lens


def generate_sdpa_data(batch_size, num_q_heads, num_kv_heads, head_dim, max_q_len, max_kv_computed_len, dtype, device):
    q_lens = torch.randint(max_q_len // 2, max_q_len, (batch_size,), dtype=torch.int32)
    q_lens = torch.clamp(q_lens, min=1)
    cu_q_lens = torch.cat([torch.tensor([0], dtype=torch.int32), torch.cumsum(q_lens, 0, dtype=torch.int32)])

    if max_kv_computed_len <= 0:
        kv_cache_lens = None
        kv_lens = q_lens
    else:
        kv_cache_lens = torch.randint(max_kv_computed_len // 2, max_kv_computed_len, (batch_size,), dtype=torch.int32)
        kv_lens = q_lens + kv_cache_lens
    cu_total_seq_lens = torch.cat([torch.tensor([0], dtype=torch.int32), torch.cumsum(kv_lens, 0, dtype=torch.int32)])

    total_q_tokens = cu_q_lens[-1].item()
    total_kv_tokens = cu_total_seq_lens[-1].item()

    query = torch.randn(total_q_tokens, num_q_heads, head_dim, dtype=dtype, device=device)
    key = torch.randn(total_kv_tokens, num_kv_heads, head_dim, dtype=dtype, device=device)
    value = torch.randn(total_kv_tokens, num_kv_heads, head_dim, dtype=dtype, device=device)

    return query, key, value, cu_q_lens.to(device), cu_total_seq_lens.to(device)


def generate_test_data(batch_size, q_head_num, kv_head_num, head_dim, seq_length, device):
    query = torch.randn(batch_size, q_head_num, seq_length * 2, head_dim, dtype=torch.bfloat16, device=device)
    key = torch.randn(batch_size, kv_head_num, seq_length * 2, head_dim, dtype=torch.bfloat16, device=device)
    value = torch.randn(batch_size, kv_head_num, seq_length * 2, head_dim, dtype=torch.bfloat16, device=device)
    blockwise_diffusion_attn_mask = torch.ones(seq_length * 2, seq_length * 2, dtype=torch.bool, device=device)
    return query, key, value, blockwise_diffusion_attn_mask, q_head_num != kv_head_num


# ============================================================================
# Case tables (verbatim from the legacy suite, including hw/950-perf commits)
# ============================================================================

# (batch, q_heads, kv_heads, head_dim, max_seq_len, block_size, case_id)
DECODE_CONFIGS = [
    (8, 16, 4, 128, 1024, 32, "M_BF16"),
    (8, 16, 4, 128, 1024, 128, "M_BF16_PADDIM"),
    (8, 8, 1, 128, 8192, 1024, "M_BF16_LONG"),
    (8, 8, 1, 128, 2048, 1024, "M_BF16_BIGPAGE"),
    (8, 8, 1, 128, 0, 1024, "M_BF16_PADSEQ"),
    (8, 8, 1, 128, 4096, 1024, "M_BF16_4096"),
    (8, 8, 1, 128, 16384, 128, "M_BF16_LONG_16384"),
    (8, 8, 1, 128, 32768, 128, "M_BF16_LONG_32768"),
]

# (batch, q_heads, kv_heads, head_dim, max_q_len, max_kv_computed_len, block_size, case_id)
PREFILL_CONFIGS = [
    (2, 16, 4, 128, 1024, 0, 32, "M_BF16"),
    (2, 16, 4, 128, 1024, 0, 128, "M_BF16_PADDIM"),
    (2, 8, 1, 128, 4096, 8192, 128, "M_BF16_WITH_CACHE"),
    (2, 8, 1, 128, 1024, 2048, 1024, "M_BF16_BIGPAGE"),
    (2, 8, 1, 128, 0, 0, 1024, "M_BF16_PADSEQ"),
    (2, 8, 1, 128, 16384, 8192, 128, "M_BF16_WITH_CACHE_16384"),
    (2, 8, 1, 128, 32768, 10240, 128, "M_BF16_WITH_CACHE_32768"),
    (1, 12, 4, 128, 131072, 0, 128, "M_BF16_128K_FULL"),
    (2, 16, 4, 128, 32768, 0, 32, "M_BF16-1"),
    (2, 16, 4, 128, 8192, 0, 32, "M_BF16-2"),
    (2, 16, 4, 128, 1024, 0, 32, "M_BF16-3"),
    (2, 8, 1, 128, 8192, 0, 128, "M_BF16-4"),
    (2, 8, 1, 128, 32768, 10240, 128, "M_BF16-5"),
    (2, 8, 1, 128, 16384, 8192, 128, "M_BF16-6"),
]

# (batch, q_heads, kv_heads, head_dim, max_q_len, max_kv_computed_len, block_size, case_id)
SWA_PREFILL_CONFIGS = [
    (2, 16, 4, 128, 1024, 0, 32, "M_BF16"),
    (2, 16, 4, 128, 65535, 0, 32, "M_BF16_1"),
    (2, 16, 4, 128, 4096, 0, 32, "M_BF16_2"),
    (2, 16, 4, 128, 512, 0, 32, "M_BF16_3"),
    (2, 16, 4, 128, 2048, 0, 128, "M_BF16_4"),
    (2, 8, 1, 128, 16348, 1024, 128, "M_BF16_5"),
    (2, 8, 1, 128, 32768, 1024, 128, "M_BF16_6"),
    (2, 16, 4, 128, 2048, 0, 128, "M_BF16_PADDIM"),
    (2, 8, 1, 128, 256, 1024, 128, "M_BF16_WITH_CACHE"),
    (2, 8, 1, 128, 1024, 2048, 1024, "M_BF16_BIGPAGE"),
    (2, 8, 1, 128, 0, 0, 1024, "M_BF16_PADSEQ"),
    (2, 8, 2, 128, 2048, 0, 1024, "M_BF16_GROUP1"),
    (2, 24, 8, 128, 1024, 1024, 1024, "M_BF16_GROUP2"),
    (2, 8, 1, 128, 16348, 1024, 128, "M_BF16_WITH_CACHE_16348"),
    (2, 8, 1, 128, 32768, 1024, 128, "M_BF16_WITH_CACHE_32768"),
]

# (batch, q_heads, kv_heads, head_dim, max_seq_len, block_size, case_id)
SWA_DECODE_CONFIGS = [
    (8, 16, 4, 128, 1024, 32, "M_BF16"),
    (8, 16, 4, 128, 1024, 128, "M_BF16_PADDIM"),
    (8, 16, 4, 128, 8192, 128, "M_BF16_LONG"),
    (4, 16, 4, 128, 1024, 512, "M_BF16"),
    (8, 16, 4, 128, 2048, 128, "M_BF16_PADDIM"),
    (8, 8, 1, 128, 4096, 128, "M_BF16_LONG"),
    (2, 8, 1, 128, 2048, 1024, "M_BF16_BIGPAGE"),
    (2, 8, 1, 128, 0, 1024, "M_BF16_PADSEQ"),
    (2, 8, 2, 128, 2048, 1024, "M_BF16_GROUP1"),
    (2, 24, 8, 128, 2048, 1024, "M_BF16_GROUP2"),
    (8, 16, 4, 128, 16384, 128, "M_BF16_LONG_16384"),
    (8, 16, 4, 128, 32768, 128, "M_BF16_LONG_32768"),
]

# (batch, q_heads, kv_heads, head_dim, max_q_len, max_kv_computed_len, case_id)
SWA_INFER_CONFIGS = [
    (2, 16, 4, 128, 1024, 0, "M_BF16"),
    (2, 16, 4, 96, 1024, 0, "M_BF16_PADDIM"),
    (2, 16, 4, 128, 1024, 8192, "M_BF16_WITH_CACHE"),
]


# ============================================================================
# Tests
# ============================================================================


@pytest.mark.api("functions.paged_decode_gqa_infer")
@pytest.mark.parametrize(
    "batch,q_heads,kv_heads,head_dim,max_seq_len,block_size",
    [pytest.param(*case[:-1], id=case[-1]) for case in DECODE_CONFIGS],
)
@pytest.mark.parametrize("gqa_layout", ["AABB"])
def test_paged_decode_gqa(benchmark, perf_environment, batch, q_heads, kv_heads, head_dim, max_seq_len, block_size, gqa_layout):
    _, device, _, implementation = perf_environment

    def factory():
        query, k_cache, v_cache, total_seq_lens, block_tables = generate_paged_decode_data(
            batch, q_heads, kv_heads, head_dim, max_seq_len, block_size, torch.bfloat16, device
        )
        softmax_scale = 1.0 / math.sqrt(head_dim)
        return lambda: functions.paged_decode_gqa_infer(
            query, k_cache, v_cache, total_seq_lens, block_tables, softmax_scale,
            gqa_layout=gqa_layout, implementation=implementation,
        )

    benchmark(
        factory=factory,
        op="paged_decode_gqa_infer",
        batch=batch,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        max_seq_len=max_seq_len,
        block_size=block_size,
        gqa_layout=gqa_layout,
        dtype="bfloat16",
        phase="forward",
    )


@pytest.mark.api("functions.paged_prefill_gqa_infer")
@pytest.mark.parametrize(
    "batch,q_heads,kv_heads,head_dim,max_q_len,max_kv_computed_len,block_size,case_id",
    [pytest.param(*case, id=case[-1]) for case in PREFILL_CONFIGS],
)
@pytest.mark.parametrize("gqa_layout", ["AABB"])
def test_paged_prefill_gqa(benchmark, perf_environment, batch, q_heads, kv_heads, head_dim, max_q_len, max_kv_computed_len, block_size, case_id, gqa_layout):
    _, device, _, implementation = perf_environment
    # The 128K full prefill case runs long, high-density computation that can
    # trigger NPU thermal throttling; the legacy suite slept before it, the
    # new harness rotates independent instances instead.

    def factory():
        query, k_cache, v_cache, cu_q_lens, block_tables, cu_total_seq_lens = generate_paged_prefill_data(
            batch, q_heads, kv_heads, head_dim, max_q_len, max_kv_computed_len, block_size,
            torch.bfloat16, device, case_id,
        )
        softmax_scale = 1.0 / math.sqrt(head_dim)
        return lambda: functions.paged_prefill_gqa_infer(
            query, k_cache, v_cache, cu_q_lens, block_tables, softmax_scale,
            cu_total_seq_lens=cu_total_seq_lens, gqa_layout=gqa_layout, implementation=implementation,
        )

    benchmark(
        factory=factory,
        op="paged_prefill_gqa_infer",
        batch=batch,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        max_q_len=max_q_len,
        max_kv_computed_len=max_kv_computed_len,
        block_size=block_size,
        gqa_layout=gqa_layout,
        dtype="bfloat16",
        phase="forward",
    )


@pytest.mark.api("functions.sdpa_infer")
@pytest.mark.parametrize("batch,q_heads,kv_heads,head_dim,seq_length", [(1, 8, 2, 128, 8192)])
def test_sdpa(benchmark, perf_environment, batch, q_heads, kv_heads, head_dim, seq_length):
    _, device, _, implementation = perf_environment

    def factory():
        query, key, value, blockwise_diffusion_attn_mask, enable_gqa = generate_test_data(
            batch, q_heads, kv_heads, head_dim, seq_length, device
        )
        return lambda: functions.sdpa_infer(
            query, key, value, blockwise_diffusion_attn_mask,
            scale=1.0 / math.sqrt(head_dim), enable_gqa=enable_gqa, implementation=implementation,
        )

    benchmark(
        factory=factory,
        op="sdpa_infer",
        batch=batch,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        seq_length=seq_length * 2,
        enable_gqa=q_heads != kv_heads,
        dtype="bfloat16",
        phase="forward",
    )


@pytest.mark.api("functions.paged_prefill_swa_infer")
@pytest.mark.parametrize(
    "batch,q_heads,kv_heads,head_dim,max_q_len,max_kv_computed_len,block_size",
    [pytest.param(*case[:-1], id=case[-1]) for case in SWA_PREFILL_CONFIGS],
)
@pytest.mark.parametrize("gqa_layout,global_window,local_window", [("AABB", 4, 1023)])
def test_paged_prefill_swa(benchmark, perf_environment, batch, q_heads, kv_heads, head_dim, max_q_len, max_kv_computed_len, block_size, gqa_layout, global_window, local_window):
    _, device, _, implementation = perf_environment

    def factory():
        query, k_cache, v_cache, cu_q_lens, block_tables, cu_total_seq_lens, max_q_len_actual, max_total_seq_len = generate_paged_prefill_data_swa(
            batch, q_heads, kv_heads, head_dim, max_q_len, max_kv_computed_len, block_size,
            torch.bfloat16, device,
        )
        softmax_scale = 1.0 / math.sqrt(head_dim)
        return lambda: functions.paged_prefill_swa_infer(
            query, k_cache, v_cache, cu_q_lens, block_tables, softmax_scale,
            cu_total_seq_lens=cu_total_seq_lens, max_q_len=max_q_len_actual,
            max_total_seq_len=max_total_seq_len, gqa_layout=gqa_layout,
            global_window_size=global_window, local_window_size=local_window,
            implementation=implementation,
        )

    benchmark(
        factory=factory,
        op="paged_prefill_swa_infer",
        batch=batch,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        max_q_len=max_q_len,
        max_kv_computed_len=max_kv_computed_len,
        block_size=block_size,
        gqa_layout=gqa_layout,
        global_window=global_window,
        local_window=local_window,
        dtype="bfloat16",
        phase="forward",
    )


@pytest.mark.api("functions.paged_decode_swa_infer")
@pytest.mark.parametrize(
    "batch,q_heads,kv_heads,head_dim,max_seq_len,block_size",
    [pytest.param(*case[:-1], id=case[-1]) for case in SWA_DECODE_CONFIGS],
)
@pytest.mark.parametrize("gqa_layout,global_window,local_window", [("AABB", 4, 1023)])
def test_paged_decode_swa(benchmark, perf_environment, batch, q_heads, kv_heads, head_dim, max_seq_len, block_size, gqa_layout, global_window, local_window):
    _, device, _, implementation = perf_environment

    def factory():
        query, k_cache, v_cache, total_seq_lens, block_tables = generate_paged_decode_data_swa(
            batch, q_heads, kv_heads, head_dim, max_seq_len, block_size, torch.bfloat16, device
        )
        softmax_scale = 1.0 / math.sqrt(head_dim)
        return lambda: functions.paged_decode_swa_infer(
            query, k_cache, v_cache, total_seq_lens, block_tables, softmax_scale,
            gqa_layout=gqa_layout, global_window_size=global_window, local_window_size=local_window,
            implementation=implementation,
        )

    benchmark(
        factory=factory,
        op="paged_decode_swa_infer",
        batch=batch,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        max_seq_len=max_seq_len,
        block_size=block_size,
        gqa_layout=gqa_layout,
        global_window=global_window,
        local_window=local_window,
        dtype="bfloat16",
        phase="forward",
    )


@pytest.mark.api("functions.swa_infer")
@pytest.mark.parametrize(
    "batch,q_heads,kv_heads,head_dim,max_q_len,max_kv_computed_len",
    [pytest.param(*case[:-1], id=case[-1]) for case in SWA_INFER_CONFIGS],
)
@pytest.mark.parametrize("global_window,local_window", [(4, 1023)])
def test_swa_infer(benchmark, perf_environment, batch, q_heads, kv_heads, head_dim, max_q_len, max_kv_computed_len, global_window, local_window):
    _, device, _, implementation = perf_environment

    def factory():
        query, key, value, cu_q_lens, cu_total_seq_lens = generate_sdpa_data(
            batch, q_heads, kv_heads, head_dim, max_q_len, max_kv_computed_len, torch.bfloat16, device
        )
        softmax_scale = 1.0 / math.sqrt(head_dim)
        # The legacy gqa_layout="AABB" corresponds to the new API's default
        # non-interleaved GQA (gqa_interleave=False).
        return lambda: functions.swa_infer(
            query, key, value, cu_q_lens, cu_total_seq_lens,
            is_causal=True, local_window_size=local_window, global_window_size=global_window,
            softmax_scale=softmax_scale, implementation=implementation,
        )

    benchmark(
        factory=factory,
        op="swa_infer",
        batch=batch,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        max_q_len=max_q_len,
        max_kv_computed_len=max_kv_computed_len,
        global_window=global_window,
        local_window=local_window,
        dtype="bfloat16",
        phase="forward",
    )
