"""Store-lowrank performance cases ported from the legacy perf suite.

Legacy source: ``mojo_opset/tests/perf/test_store_lowrank.py`` (branch
``hw/950-perf``). ``MojoStoreLowrank`` maps onto ``functions.store_lowrank``.
"""

import pytest
import torch

from mojo_opset import functions

KV_LENS = [1024, 2048, 4096, 8192, 13312]
CACHE_SHAPES = [
    # (cache_heads, lowrank_heads)
    (1, 1),
    (8, 8),
]


@pytest.mark.api("functions.store_lowrank")
@pytest.mark.parametrize("cache_heads,lowrank_heads", CACHE_SHAPES)
@pytest.mark.parametrize("kv_len", KV_LENS)
def test_store_lowrank(benchmark, perf_environment, cache_heads, lowrank_heads, kv_len):
    _, device, _, implementation = perf_environment

    def factory():
        slot_mapping = torch.randperm(kv_len, device=device)
        label_cache = torch.zeros(256, cache_heads, 512, 128, dtype=torch.bfloat16, device=device)
        key_lr = torch.randn(slot_mapping.shape[0], lowrank_heads, 128, dtype=torch.bfloat16, device=device)
        block_idxs = (slot_mapping // 512).to(torch.int32)
        token_idxs = (slot_mapping % 512).to(torch.int32)
        token_num = slot_mapping.shape[0]
        return lambda: functions.store_lowrank(
            label_cache, key_lr, block_idxs, token_idxs, token_num, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="store_lowrank",
        cache_heads=cache_heads,
        lowrank_heads=lowrank_heads,
        kv_len=kv_len,
        block_size=512,
        head_dim=128,
        dtype="bfloat16",
        phase="forward",
    )
