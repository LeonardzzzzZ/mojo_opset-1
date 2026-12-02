"""FlexAttention per-kernel MFU measurement on Ascend NPU.

Ported from the legacy repository's
``mojo_opset/tests/perf/test_flex_attention_mfu.py`` (branch ``hw/950-perf``).
The legacy ``mojo_flex_attention`` call plus the ttx block-mask helpers map
onto ``functions.flex_attention`` with a ``BlockMask`` built through
``torch.nn.attention.flex_attention.create_block_mask``; the mask_mod closures
are preserved verbatim from the legacy accuracy suite. The per-kernel MFU
analysis is preserved, and the tracked Triton kernel names are unchanged in
the new package. The legacy "ascendc" comparison path (ttx SDPA with a dense
mask) is not ported; see the legacy README.
"""

import gc
import os

import pytest
import torch

from mojo_opset import functions

from tests.performance.legacy._npu_profiling import kernel_avg_times
from tests.performance.legacy._npu_profiling import write_profile_caseid

# NPU device validation monkey-patch (same workaround as the legacy test).
try:
    from torch.nn.attention import flex_attention as _fa_module

    _fa_module._validate_device = lambda q, k, v: None
except Exception:
    pass

# Peak matmul throughput of the measured device, in TFLOP/s.
PEAK_TFLOPS = 378.0  # 950-PR

# Matmul-equivalent element factors per kernel (legacy analysis assumptions).
KERNEL_NUM_ELEMENTS = {
    "flex_attention_backward_dkdv_kernel_tasklist": 8,
    "flex_attention_backward_dkdv_kernel": 8,
    "flex_attention_backward_dq_kernel": 6,
    "flex_attention_kernel": 4,
}

SEED = 0
FULL_MASK_MODALITIES = ("image_gen", "image_vae")


# ============================================================================
# Problem builders (ported verbatim from the legacy accuracy helpers)
# ============================================================================


def _build_modality_indicators(data_length, data_input_type, image_modalities):
    indicator = []
    iidx = 1
    for sample_types, sample_lens in zip(data_input_type, data_length):
        for sample_type, sample_len in zip(sample_types, sample_lens):
            if sample_type in image_modalities:
                indicator.append(torch.full((sample_len,), iidx, dtype=torch.long))
                iidx += 1
            else:
                indicator.append(torch.full((sample_len,), -1, dtype=torch.long))
    return torch.cat(indicator)


def _build_video_indicators(frame_lens):
    segment_ids, doc_start, video_ids, frame_ids, modality = [], [], [], [], []
    sample_start = 0
    next_video_id = 0
    for sample_id, sample_videos in enumerate(frame_lens):
        for video_frames in sample_videos:
            cur_video_id = next_video_id
            next_video_id += 1
            for frame_id, frame_len in enumerate(video_frames):
                segment_ids.append(torch.full((frame_len,), sample_id, dtype=torch.long))
                doc_start.append(torch.full((frame_len,), sample_start, dtype=torch.long))
                video_ids.append(torch.full((frame_len,), cur_video_id, dtype=torch.long))
                frame_ids.append(torch.full((frame_len,), frame_id, dtype=torch.long))
                modality.append(torch.full((frame_len,), cur_video_id + 1, dtype=torch.long))
        sample_start += sum(sum(fl) for fl in sample_videos)
    return {
        "segment_ids": torch.cat(segment_ids),
        "doc_start": torch.cat(doc_start),
        "video_ids": torch.cat(video_ids),
        "frame_ids": torch.cat(frame_ids),
        "modality": torch.cat(modality),
    }


def build_problem(batch, q_heads, kv_heads, head_dim, data_lens, data_types, sliding_window, global_window, dtype, mask_type, device):
    torch.manual_seed(SEED)
    sample_lens = [sum(s) for s in data_lens]
    cu_seqlens = torch.tensor([0, *torch.tensor(sample_lens).cumsum(0).tolist()], dtype=torch.int32)
    total_s = int(cu_seqlens[-1].item())
    segment_ids = torch.repeat_interleave(
        torch.arange(len(sample_lens), dtype=torch.int32), torch.tensor(sample_lens)
    )
    doc_start = torch.repeat_interleave(cu_seqlens[:-1], cu_seqlens.diff()).to(torch.long)

    q = torch.rand(batch, q_heads, total_s, head_dim, dtype=dtype)
    k = torch.rand(batch, kv_heads, total_s, head_dim, dtype=dtype)
    v = torch.rand(batch, kv_heads, total_s, head_dim, dtype=dtype)

    if mask_type in ("video_stair", "stair"):
        meta = _build_video_indicators(data_types)
        problem = {"segment_ids": meta["segment_ids"].to(device), "doc_start": meta["doc_start"].to(device),
                   "video_ids": meta["video_ids"].to(device), "frame_ids": meta["frame_ids"].to(device),
                   "modality": meta["modality"].to(device)}
    else:
        modality = _build_modality_indicators(data_lens, data_types, FULL_MASK_MODALITIES)
        problem = {"segment_ids": segment_ids.long().to(device), "modality": modality.to(device),
                   "doc_start": doc_start.to(device)}
    problem.update(
        {
            "q": q.to(device), "k": k.to(device), "v": v.to(device),
            "cu_seqlens": cu_seqlens.to(device), "total_s": total_s,
            "sliding_window": sliding_window, "global_window": global_window,
            "num_q_heads": q_heads, "num_kv_heads": kv_heads, "head_dim": head_dim,
        }
    )
    return problem


# ============================================================================
# Mask functions (verbatim from the legacy accuracy suite)
# ============================================================================


def make_mask_mod(mask_type, problem):
    segment_ids = problem["segment_ids"]
    modality = problem["modality"]
    doc_start = problem["doc_start"]
    window = problem["sliding_window"]
    global_window = problem["global_window"]

    if mask_type == "sparse":
        def mask_mod(b, h, q_idx, kv_idx):
            same_doc = segment_ids[q_idx] == segment_ids[kv_idx]
            causal = q_idx >= kv_idx
            local = causal & ((q_idx - kv_idx) <= window)
            glob = causal & (kv_idx >= doc_start[q_idx]) & (kv_idx < doc_start[q_idx] + global_window)
            return same_doc & (local | glob)

    elif mask_type == "full":
        def mask_mod(b, h, q_idx, kv_idx):
            same_doc = segment_ids[q_idx] == segment_ids[kv_idx]
            causal = q_idx >= kv_idx
            samedoc_causal = same_doc & causal
            is_img = modality[q_idx] > 0
            same_img = is_img & (modality[q_idx] == modality[kv_idx])
            return samedoc_causal | same_img

    elif mask_type == "cross":
        def mask_mod(b, h, q_idx, kv_idx):
            causal = q_idx >= kv_idx
            is_video = modality[q_idx] > 0
            same_video = is_video & (modality[q_idx] == modality[kv_idx])
            return causal | same_video

    elif mask_type == "video_stair":
        video_ids = problem["video_ids"]
        frame_ids = problem["frame_ids"]

        def mask_mod(b, h, q_idx, kv_idx):
            same_video = video_ids[q_idx] == video_ids[kv_idx]
            same_frame = frame_ids[q_idx] == frame_ids[kv_idx]
            prev_frame = frame_ids[q_idx] > frame_ids[kv_idx]
            return same_video & (same_frame | prev_frame)

    elif mask_type == "stair":
        video_ids = problem["video_ids"]
        frame_ids = problem["frame_ids"]

        def mask_mod(b, h, q_idx, kv_idx):
            same_doc = video_ids[q_idx] == video_ids[kv_idx]
            frame_causal = frame_ids[q_idx] >= frame_ids[kv_idx]
            return same_doc & frame_causal

    else:
        raise ValueError(f"Unknown mask type: {mask_type}")
    return mask_mod


def dense_mask_from(mask_mod, total_s):
    """Evaluate the mask over the full index grid (legacy n_element source)."""
    idx = torch.arange(total_s)
    return mask_mod(None, None, idx[:, None], idx[None, :])


# ============================================================================
# MFU benchmark
# ============================================================================

FLEX_CASES = [
    pytest.param(
        1, 16, 8, 128, [[2000, 22000, 2000], [2000, 22000, 2000]],
        [["text", "image_gen", "text"], ["text", "image_gen", "text"]],
        1024, 4, "sparse", id="sparse_2000_22000",
    ),
    pytest.param(
        1, 16, 8, 128, [[2000, 22000, 2000], [2000, 22000, 2000]],
        [["text", "image_gen", "text"], ["text", "image_gen", "text"]],
        1024, 4, "full", id="full_2000_22000",
    ),
    pytest.param(
        1, 16, 8, 128, [[2000, 22000, 2000], [2000, 22000, 2000]],
        [["text", "image_gen", "text"], ["text", "image_gen", "text"]],
        1024, 4, "cross", id="cross_2000_22000",
    ),
    pytest.param(
        1, 16, 8, 128, [[6500, 6500, 6500, 6500], [6500, 6500, 6500, 6500]],
        [
            [[3000, 2000, 1500], [4000, 2500], [1500, 1500, 1500, 2000], [6500]],
            [[3500, 3000], [1000, 2000, 1500, 2000], [2000, 2500, 2000], [6500]],
        ],
        1024, 4, "video_stair", id="video_stair_6500",
    ),
    pytest.param(
        1, 16, 8, 128, [[6500, 6500, 6500, 6500], [6500, 6500, 6500, 6500]],
        [
            [[3000, 2000, 1500], [4000, 2500], [1500, 1500, 1500, 2000], [6500]],
            [[3500, 3000], [1000, 2000, 1500, 2000], [2000, 2500, 2000], [6500]],
        ],
        1024, 4, "stair", id="stair_6500",
    ),
]


@pytest.mark.api("functions.flex_attention")
@pytest.mark.parametrize(
    "batch,q_heads,kv_heads,head_dim,data_lens,data_types,sliding_window,global_window,mask_type",
    FLEX_CASES,
)
def test_flex_attention_mfu(
    benchmark,
    perf_environment,
    batch,
    q_heads,
    kv_heads,
    head_dim,
    data_lens,
    data_types,
    sliding_window,
    global_window,
    mask_type,
):
    """Measure per-kernel MFU of functions.flex_attention under the Ascend profiler."""
    _, device, target, implementation = perf_environment
    if not target.startswith("npu."):
        pytest.skip("FlexAttention MFU analysis requires the Ascend NPU profiler")
    import torch_npu

    problem = build_problem(
        batch, q_heads, kv_heads, head_dim, data_lens, data_types,
        sliding_window, global_window, torch.bfloat16, mask_type, device,
    )
    mask_mod = make_mask_mod(mask_type, problem)
    total_s = problem["total_s"]
    n_element = int(dense_mask_from(mask_mod, total_s).sum().item())
    print(f"[Flex MFU] mask={mask_type}, n_element={n_element}")

    gc.collect()
    torch.npu.empty_cache()

    q = problem["q"].detach().requires_grad_(True)
    k = problem["k"].detach().requires_grad_(True)
    v = problem["v"].detach().requires_grad_(True)
    # Legacy backward gradient scale for the mean-reduced output.
    return_grid = torch.tensor(520000, dtype=q.dtype, device=device)

    block_mask = torch.nn.attention.flex_attention.create_block_mask(
        mask_mod, B=batch, H=None, Q_LEN=total_s, KV_LEN=total_s, device=device
    )
    _sync = torch.npu.synchronize

    def forward():
        return functions.flex_attention(q, k, v, block_mask, head_dim**-0.5, implementation=implementation)

    prof_dir = os.path.join("./npu_profiling", f"flex_{mask_type}")
    os.makedirs(prof_dir, exist_ok=True)
    experimental_config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        l2_cache=False,
    )
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        with_stack=False,
        record_shapes=False,
        profile_memory=False,
        schedule=torch_npu.profiler.schedule(wait=1, warmup=1, active=10, repeat=1, skip_first=1),
        experimental_config=experimental_config,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(prof_dir),
    ) as prof:
        for _ in range(12):
            out = forward()
            _sync()
            # Flush L2 with unrelated traffic (2 x ~112MB), simulating whole-network calls.
            for _ in range(5):
                a = torch.randn(19573419, dtype=torch.float32, device="cpu").to(q.device)
                b = torch.randn(19573419, dtype=torch.float32, device="cpu").to(q.device)
                c = a + b
                del a, b, c
            _sync()
            out.float().mean().backward(return_grid)
            _sync()
            prof.step()

    write_profile_caseid(prof)

    kernel_times = kernel_avg_times(prof_dir, list(KERNEL_NUM_ELEMENTS))
    if kernel_times:
        effective_qk_flops = q_heads * n_element * head_dim
        print(f"\n{'=' * 70}")
        print(f"[Flex MFU] Hq={q_heads}, Hkv={kv_heads}, total_s={total_s}, D={head_dim}")
        print(f"[Flex MFU] Peak={PEAK_TFLOPS} TFLOPs")
        print(f"{'=' * 70}")
        for kernel_name, num_n_elements in KERNEL_NUM_ELEMENTS.items():
            if kernel_name not in kernel_times:
                print(f"[Flex MFU] {kernel_name}: not found in op_statistic.csv")
                continue
            avg_time_us = kernel_times[kernel_name]
            total_flops_t = effective_qk_flops * num_n_elements / 1e12
            mfu = total_flops_t / (avg_time_us / 1e6) / PEAK_TFLOPS
            print(
                f"[Flex MFU] {kernel_name}: "
                f"Avg Time={avg_time_us:.2f} us, "
                f"num_n_element={num_n_elements}, "
                f"FLOPs={total_flops_t:.4f} T, "
                f"MFU={mfu:.4f} ({mfu * 100:.2f}%)"
            )
        print(f"{'=' * 70}\n")

    q.grad = k.grad = v.grad = None
    del q, k, v, block_mask
    torch.npu.empty_cache()
