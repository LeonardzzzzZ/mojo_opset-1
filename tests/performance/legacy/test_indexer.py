"""Lightning-indexer performance cases ported from the legacy perf suite.

Legacy source: ``mojo_opset/tests/perf/test_indexer.py`` (branch
``hw/950-perf``). ``MojoLightningIndexer`` maps onto
``functions.lightning_indexer``.
"""

import pytest
import torch

from mojo_opset import functions

# (batch, query_tokens, key_tokens, heads, dim)
TEST_SHAPES = [
    (128, 256, 256, 64, 128),
    (24, 1024, 1024, 128, 128),
    (24, 1, 16384, 128, 128),
]
TEST_DTYPES = [torch.bfloat16, torch.float16, torch.float32]


@pytest.mark.api("functions.lightning_indexer")
@pytest.mark.parametrize("batch,query_tokens,key_tokens,heads,dim", TEST_SHAPES)
@pytest.mark.parametrize("dtype", TEST_DTYPES, ids=["bf16", "fp16", "fp32"])
def test_lightning_index(benchmark, perf_environment, batch, query_tokens, key_tokens, heads, dim, dtype):
    _, device, _, implementation = perf_environment

    def factory():
        query = torch.randn(batch, query_tokens, heads, dim, dtype=dtype, device=device)
        query_scale = torch.randn(batch, query_tokens, heads, dtype=torch.float32, device=device)
        key = torch.randn(batch, key_tokens, dim, dtype=dtype, device=device)
        key_scale = torch.randn(batch, key_tokens, dtype=torch.float32, device=device)
        return lambda: functions.lightning_indexer(
            query, query_scale, key, key_scale, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="lightning_indexer",
        batch=batch,
        query_tokens=query_tokens,
        key_tokens=key_tokens,
        heads=heads,
        dim=dim,
        dtype=str(dtype).replace("torch.", ""),
        phase="forward",
    )
