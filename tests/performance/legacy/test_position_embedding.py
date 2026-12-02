"""Position-embedding performance cases ported from the legacy perf suite.

Legacy source: ``mojo_opset/tests/perf/test_position_embedding.py`` (branch
``hw/950-perf``). ``MojoRotaryEmbedding``+``MojoApplyRoPE`` map onto
plain-torch cos/sin tables plus ``functions.rope`` (head-first layout, as in
the legacy ``head_first=True`` call); ``MojoVisionRotaryEmbedding2D``+
``MojoApplyVisionRoPE2D`` map onto ``functions.vision_rope_cos_sin_2d`` +
``functions.vision_rope_2d_infer``.
"""

import pytest
import torch

from mojo_opset import functions

VISION_VIT_CONFIG = {
    "img_size": 448,
    "patch_size": 14,
    "embed_dim": 1280,
    "depth": 27,
    "num_heads": 20,
    "head_dim": 64,
    "mlp_ratio": 4,
    "mlp_intermediate_dim": 5120,
    "rope_theta": 10000.0,
    "adapooling_factor": 2,
}


@pytest.mark.api("functions.rope")
@pytest.mark.parametrize("q_heads,k_heads", [(32, 32), (32, 8), (16, 1), (1, 1)])
@pytest.mark.parametrize("head_dim", [128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=["fp32", "fp16", "bf16"])
def test_pos_emb(benchmark, perf_environment, q_heads, k_heads, head_dim, dtype):
    _, device, _, implementation = perf_environment
    batch, seq_len = 32, 8192

    def factory():
        # cos/sin tables for positions [0, seq_len); the legacy test built them
        # with MojoRotaryEmbedding outside the measured region.
        inv_freq = 1.0 / (VISION_VIT_CONFIG["rope_theta"] ** (torch.arange(0, head_dim, 2).float() / head_dim))
        inv_freq = inv_freq.to(device)
        angles = torch.outer(torch.arange(seq_len, device=device).float(), inv_freq)
        angles = torch.cat((angles, angles), dim=-1)
        cos, sin = angles.cos(), angles.sin()
        q = torch.randn(batch, q_heads, seq_len, head_dim, device=device, dtype=dtype)
        k = torch.randn(batch, k_heads, seq_len, head_dim, device=device, dtype=dtype)
        return lambda: functions.rope(q, k, cos, sin, unsqueeze_dim=1, implementation=implementation)

    benchmark(
        factory=factory,
        op="rope",
        batch=batch,
        seq_len=seq_len,
        q_heads=q_heads,
        k_heads=k_heads,
        head_dim=head_dim,
        dtype=str(dtype).replace("torch.", ""),
        phase="forward",
    )


@pytest.mark.api("functions.vision_rope_2d_infer")
@pytest.mark.api("functions.vision_rope_cos_sin_2d")
@pytest.mark.parametrize(
    "grid",
    [
        ((4, 4),),
        ((8, 6),),
        ((8, 8), (4, 6)),
    ],
)
@pytest.mark.parametrize(
    "vision_config",
    [pytest.param(VISION_VIT_CONFIG, id="vision_448_27l_20h_h64")],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_apply_vision_rope_2d(benchmark, perf_environment, grid, vision_config, dtype):
    _, device, _, implementation = perf_environment
    rope_theta = vision_config["rope_theta"]
    q_heads = vision_config["num_heads"]
    head_dim = vision_config["head_dim"]
    adapooling_factor = vision_config["adapooling_factor"]

    def factory():
        grid_hw = torch.tensor(grid, device=device, dtype=torch.int32)
        total_tokens = int(grid_hw.to(dtype=torch.int64).prod(dim=-1).sum().item())
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        inv_freq = inv_freq.to(device)
        cos, sin = functions.vision_rope_cos_sin_2d(inv_freq, grid_hw, head_dim, adapooling_factor)
        q = torch.randn(total_tokens, q_heads, head_dim, device=device, dtype=dtype)
        k = torch.randn(total_tokens, q_heads, head_dim, device=device, dtype=dtype)
        return lambda: functions.vision_rope_2d_infer(q, k, cos, sin, implementation=implementation)

    benchmark(
        factory=factory,
        op="vision_rope_2d_infer",
        grid=list(grid),
        q_heads=q_heads,
        head_dim=head_dim,
        adapooling_factor=adapooling_factor,
        dtype=str(dtype).replace("torch.", ""),
        phase="forward",
    )
