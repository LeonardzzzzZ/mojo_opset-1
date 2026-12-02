# Legacy performance suite (ported)

Operator performance cases ported from the legacy repository
`LeonardzzzzZ/mojo_opset`, branch `hw/950-perf`, directory
`mojo_opset/tests/perf/` (preserved verbatim as `mojo_opset/tests/` in this
repository for reference).

Each legacy `perf(lambda: op(...))` measurement was rewritten onto the new
benchmark harness (`benchmark` + `perf_environment` fixtures), with the legacy
operator classes replaced by the new function API:

| Legacy call                                     | New call                              |
| ----------------------------------------------- | ------------------------------------- |
| `MojoGelu()` / `MojoSilu()` / `MojoSwiGLU()`    | `functions.gelu` / `silu` / `swiglu`  |
| `MojoSiluFunction.forward/backward`             | `functions.silu` + training phases    |
| `MojoCausalConv1dUpdateState()`                 | `functions.causal_conv1d_update_state_infer` |
| `MojoGroupGemm(trans_weight, weight)`           | `functions.group_gemm`                |
| `MojoQuantGemm(...)` (module + state_dict)      | `functions.quant_gemm`                |
| `MojoQuantBatchGemmReduceSum(...)`              | `functions.quant_batch_gemm_reduce_sum` |
| `MojoLightningIndexer()`                        | `functions.lightning_indexer`         |
| `MojoStoreLowrank()`                            | `functions.store_lowrank`             |
| `MojoTopKSampling` / `MojoTopPFilter` / `MojoRejectSampling` / `MojoJoinProbRejectSampling` | `functions.top_k_sampling` / `top_p_filter` / `reject_sampling` / `join_prob_reject_sampling` |
| `MojoRotaryEmbedding` + `MojoApplyRoPE`         | plain-torch cos/sin + `functions.rope` |
| `MojoVisionRotaryEmbedding2D` + `MojoApplyVisionRoPE2D` | `functions.vision_rope_cos_sin_2d` + `functions.vision_rope_2d_infer` |
| `MojoRMSNorm` / `MojoLayerNorm` / `MojoGroupRMSNorm` / `MojoResidualAdd*` | `functions.rms_norm(_infer)` / `layer_norm_infer` / `group_rms_norm_infer` / `residual_add_*_infer` |
| `MojoStorePagedKVCache()`                       | `functions.store_paged_kv_cache`      |
| `MojoPagedDecodeGQA` / `MojoPagedPrefillGQA`    | `functions.paged_decode_gqa_infer` / `paged_prefill_gqa_infer` |
| `MojoPagedDecodeSWA` / `MojoPagedPrefillSWA`    | `functions.paged_decode_swa_infer` / `paged_prefill_swa_infer` |
| `MojoSdpa`                                      | `functions.sdpa_infer`                |
| `MojoSWA` (infer)                               | `functions.swa_infer`                 |
| `MojoOverEncodingNGram`                         | `functions.n_gram_prefill` / `n_gram_decode` |
| `mojo_flex_attention` + ttx block-mask helpers  | `functions.flex_attention` (BlockMask built with `torch.nn.attention`) |

The MFU-style tests (`test_attention_swa_mfu.py`, `test_flex_attention_mfu.py`)
keep their Ascend-profiler per-kernel analysis (peak 378 TFLOP/s for 950-PR);
the tracked Triton kernel names are unchanged in the new package.

## Not ported

* `perf/test_sdpa_impl.py` — measures the legacy ttx backend kernels
  (`mojo_opset.backends.ttx.kernels.sdpa_fwd/sdpa_bwd`), which no longer exist;
  the public path is `functions.sdpa_infer`.
* `perf/test_over_encoding.py` embedding-module cases (`MojoOverEncoding` with
  internal NF4 weights) — the n-gram logic is covered through
  `functions.n_gram_prefill`/`n_gram_decode`; the quantized-embedding path maps
  to `functions.over_encoding_decode` and still needs its weight layout
  validated on target hardware.
* `perf/conftest.py` + `benchmark.md` — replaced by the JSON report of the new
  harness (`--perf-output`).
* `perf_new/`, `accuracy/`, `base/`, `distributed/`, `test_ttx_graph/` — legacy
  suites that depend on removed package APIs (`mojo_opset.core`, `backends`,
  `experimental`, `benchmark`, `distributed`); left in `mojo_opset/tests/` as
  reference material.

## Running

```bash
pytest tests/performance/legacy/                       # full legacy sweep
pytest tests/performance/legacy/test_attention.py -k M_BF16_4096
pytest tests/performance/legacy/test_swa_mfu.py -k 4096   # NPU MFU analysis
```

Validation on NPU hardware is still pending: the ports are syntax-checked and
follow the new API signatures, but shapes, dtypes and kernel coverage need a
run on the target machine.
