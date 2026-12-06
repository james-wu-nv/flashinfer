# vLLM: paged prefill via the unified API

Target: `vllm/v1/attention/backends/flashinfer.py` (plain `:N` anchors are its lines) and
`vllm/utils/flashinfer.py`, at engine commit 6311f4474f (2026-11-27). Other engine paths
are shortened: `worker/gpu/` is `vllm/v1/worker/gpu/`, `backends/utils.py` sits beside the
target, `utils/`, `distributed/` and `platforms/` are under `vllm/`. Other vLLM callers of
FlashInfer's non-MLA paged-KV attention are not migrated: the last row of "What stays"
(MLA, ragged-KV and ViT cuDNN callers are outside this note).
FlashInfer pin: `flashinfer-python==0.7.4` (`requirements/cuda.txt:13`), coupled to two
kernel packages (first row of "Costs").
`flashinfer.prefill.PagedAttention` is experimental and in no release: its facade
`flashinfer/_paged_attention.py` is absent from the 0.7.4 version-bump commit (119cf05be)
and from upstream `main` as fetched (a0b040ea9, 0.7.5); the wheel was not inspected.
Adoption needs a FlashInfer build that contains `flashinfer/experimental/paged_attention/`
(`PA/` below; read at dd1e21bd6, identical to PR head 0b6751a92), kernel packages that
match it or a JIT toolchain in the image, and `nvidia-cudnn-frontend>=1.32.0` (FlashInfer
`requirements.txt:49`; vLLM allows `>=1.31.0,<1.33`, `requirements/cuda.txt:20`).
This sketches the **prefill half** and was not run against vLLM; see "Verification
status". `T/` is `tests/experimental/paged_attention/`.

## Scope

Engine-side clauses, evaluated once per metadata builder at init (a KV-cache group has one
builder per microbatch, `worker/gpu/attn_utils.py:290-299`):

```python
# FlashInferMetadataBuilder.__init__, after self.has_sinks (:1256)
plan_axes = {(p.window_left, p.logits_soft_cap or None, p.has_sinks)
             for p in per_layer_parameters.values()}        # :1233-1235
engine_ok = (
    not self.use_dcp                                    # :1094
    and vllm_config.diffusion_config is None            # causal is a bool (:1791-1793)
    and self.q_data_type_prefill in (torch.float16, torch.bfloat16)   # :1151
    and not self.is_kvcache_nvfp4                       # :1112
    and len(plan_axes) == 1                             # plan-time axes: one value per group
    and not (self.has_sinks and self.logits_soft_cap)   # fa2 / fa3 decline the pair in plan()
)
```

Per batch: `causal is True`, or `causal is False` with `self.window_left == -1` and
`self.page_size < 128`; and the batch is not one a FULL graph captures or replays, which
`build()` cannot tell today (section 4). The prefill Q is FP8 by default for an fp8 KV
cache on SM90 and the SM100 family (`:1379-1389`). Fused output quantization asserts an
FP8 Q (`:2609-2614`), so the Q clause also gives `output.dtype == q.dtype`, which `run()`
requires of a 16-bit Q (its only output dtype); the FP8-Q groups the clause leaves out are
in "What stays". `window_left`, `logits_soft_cap` and `use_sinks` are `plan()` arguments, hence
`plan_axes`; `sm_scale`, `k_scale`, `v_scale` and the sink tensor are `run()` arguments
and may differ per layer.

Library-side part: `resolve_paged_attention(...)` (section 1) raises
`PagedAttentionUnsupportedError` (a `ValueError` subclass) when nothing can run,
with the reason of each backend it evaluated (all under `"auto"`, one
when a backend is named), while argument and contract mistakes stay plain `ValueError`.
What it admits (`PA/_backends/_capabilities.py`; `cake` runs only
when named):

| axis | admitted |
| --- | --- |
| compute capability major | 8, 12: fa2, cuDNN. 9: fa3, fa2, cuDNN. 10: trtllm-gen, cuDNN, fa2. 11: none (vLLM admits 8.0 to 12.1, `:834-843`) |
| Q / KV dtype | Q and KV of the same dtype, fp16 or bf16: every backend. fp8 e4m3 / e5m2 KV under an fp16 / bf16 Q: fa2 only. An fp8 e4m3 Q over an e4m3 KV cache with `output_dtype` (bf16, fp16 or e4m3) named in the plan: trtllm-gen only |
| head dim (qk = vo) | 64: fa2, fa3, trtllm-gen. 128: all. 256: fa2, fa3. 512: fa2 |
| page size (dense table: >= 8) | fa2, fa3, cuDNN: any. trtllm-gen: 16, 32, ..., 1024 |
| `window_left >= 0` | causal: fa2, fa3, trtllm-gen. With `causal=False`: none (without a window every backend runs `causal=False`) |
| `logits_soft_cap` | fa2, fa3 |
| sinks | fa2 (head dim <= 256), fa3, trtllm-gen. With a soft cap fa2 / fa3 still resolve and decline in `plan()` (`PA/_backends/fa_backend.py:403-412`) |
| `disable_split_kv` | fa2 |
| LSE, HND / NHD, CUDA-graph mode | every backend |

Engine paths covered: the TRTLLM prefill with an fp16 / bf16 Q, and the native prefill:
causal, sink, and non-causal without a window. The mock-cache configuration (an fp16 /
bf16 Q over an fp8 cache) moves only where section 1 does not name `"trtllm-gen"`.

## 1. Init: resolve once per causal flag

```python
+from flashinfer.prefill import (            # module level, beside :13-23
+    GraphCapacity, PagedAttention, PagedAttentionMetadata,
+    PagedAttentionUnsupportedError, resolve_paged_attention)
+self._prefill_cfg = dict(                   # __init__; shared by resolve and plan()
+    num_qo_heads=self.num_qo_heads, num_kv_heads=self.num_kv_heads, head_dim_qk=self.head_dim,  # :1100-1105
+    q_data_type=self.q_data_type_prefill, kv_data_type=self.kv_cache_dtype,      # :1151, :1137-1145
+    kv_layout=get_flashinfer_layout_string(self.kv_cache_layout),
+    window_left=self.window_left, logits_soft_cap=self.logits_soft_cap,  # :1241-1242
+    disable_split_kv=self.disable_split_kv)  # VLLM_BATCH_INVARIANT (:1046-1053); see "Costs"
+sm100 = current_platform.is_device_capability_family(100)
+trtllm_ok = supports_trtllm_attention(is_prefill=True)       # utils/flashinfer.py:885-907
+force = True if self.page_size >= 128 else self.attention_config.use_trtllm_attention  # as :1858-1861
+def backend_for(causal):                     # the table below
+    if causal and force and trtllm_ok:
+        return "trtllm-gen"
+    return "fa2" if sm100 and (not causal or force is False or not trtllm_ok) else "auto"
+self._prefill_res = {}   # causal flag -> Resolution: pins the device and every argument here
+# non-causal: no backend with a window; pages >= 128 stay on the legacy path
+causals = (True, False) if self.window_left < 0 and self.page_size < 128 else (True,)
+for causal in causals if engine_ok else ():
+    try:
+        self._prefill_res[causal] = resolve_paged_attention(
+            device=self.device, page_size=self.page_size, causal=causal, lse_mode="none",
+            use_sinks=self.has_sinks, backend=backend_for(causal), **self._prefill_cfg)
+    except PagedAttentionUnsupportedError as e:   # carries each evaluated backend's reason
+        logger.info_once("unified prefill off (causal=%s): %s", causal, e)
+self._prefill_attn, self._prefill_attn_cudagraph = None, {}   # eager instance (lazy); FULL-graph buckets
```

| `backend_for` | when | effect |
| --- | --- | --- |
| `"trtllm-gen"` | causal, and the engine forces the TRTLLM prefill today: `use_trtllm_attention=True` or `page_size >= 128` (`:1858-1861`) | Those pages are asserted only on the SM100 family with trtllm decode and GQA (`:1160-1166`) and documented as running only on the trtllm-gen dynamic kernel (`:647-649`). The name resolves only for an fp16 / bf16 KV cache, head dim 64 / 128, no soft cap and no `disable_split_kv`; for the rest, the fp8-KV mock-cache configuration included, resolve raises and the group stays on the legacy path. That configuration moves only under `"auto"` or `"fa2"` |
| `"fa2"` | SM100 family, and the engine keeps trtllm-gen out: `use_trtllm_attention=False`; no cubins or `VLLM_BATCH_INVARIANT` (`supports_trtllm_attention`, `utils/flashinfer.py:885-907`; in that mode vLLM does not select this backend today, see "Costs"); a bool `causal=False`, which never takes the TRTLLM prefill (`:1862`) | `resolve_paged_attention` has no documented way to drop one candidate from `"auto"`, and a named backend is the only one evaluated (`PA/_selection.py:296-302`): the Resolution holds fa2 alone, so the name drops cuDNN as well as trtllm-gen. Where the legacy wrapper's `auto` runs cuDNN for a causal prefill, the kernel changes to fa2 ("Costs", kernel choice). The library does not probe cubin availability (`PA/_selection.py:64-69`): the artifactory gate stays |
| `"auto"` | otherwise | ranked on every `plan()` of the eager instance, once per bucket in graph mode (section 4). The plan of section 2 passes `avoid_shape_builds=True`: an engine's prefill shapes change from step to step, and cuDNN builds once per declared shape (batch size, query bound, KV bound) inside the first `run()` of that shape ("Costs", eager cuDNN plan). The eager order is then the README's SM100 order with cuDNN moved to the end, taken only when the others decline the batch: rules 2 and 3, except that a small-kernel batch of rule 1 keeps trtllm-gen first. Without the argument cuDNN ranks first inside its region and each new shape pays the build, as it does under the legacy wrapper's `auto` where that promotes to cuDNN. With it, a batch cuDNN led goes to trtllm-gen or fa2, which costs `run()` time once the shapes are built ("Costs", eager cuDNN plan). A graph bucket ignores the argument: it declares one shape and builds it before the capture |

`plan(backend=res)` raises on drift from a Resolution; `Resolution.explain()` lists each
exclusion reason. Build the instance lazily, `PagedAttention(self._get_workspace_buffer())`:
it binds the workspace at construction, and `set_workspace_buffer()` (`:1495-1496`) may
replace the buffer after `__init__` (the shared workspace: last row of section 4).

## 2. build(): one metadata object and one plan

```python
+res = None if dynamic_causal else self._prefill_res.get(bool(causal))   # before :1859-1874
+use_unified = res is not None and num_prefills > 0 and not full_graph_batch   # see the table
+needs_seq_lens_cpu = needs_seq_lens_cpu or use_unified   # after :1945: exact host lengths
 if num_prefills > 0:                                           # :2017
     prefill_start = num_decodes
     qo_indptr_prefill_cpu = qo_indptr_cpu[prefill_start:] - qo_indptr_cpu[prefill_start]
+    if use_unified:
+        qo_indptr_prefill_gpu = self.qo_indptr_prefill[: num_reqs + 1 - prefill_start]
+        torch.sub(qo_indptr[prefill_start : num_reqs + 1], qo_indptr[prefill_start],
+                  out=qo_indptr_prefill_gpu)                    # as :2030-2037
+        kv_lens_cpu = seq_lens_cpu[prefill_start:]
+        md = PagedAttentionMetadata.dense(
+            qo_indptr_prefill_gpu, seq_lens[prefill_start:],
+            block_table_tensor[prefill_start:], page_size=page_size,   # full-width table
+            max_q_len=int((qo_indptr_prefill_cpu[1:] - qo_indptr_prefill_cpu[:-1]).max()),
+            max_kv_len=max(int(kv_lens_cpu.max()), 1),
+            qo_indptr_cpu=qo_indptr_prefill_cpu, kv_seq_lens_cpu=kv_lens_cpu)
+        attn = self._get_prefill_attn(...)        # the eager instance, or section 4
+        attn.plan(md, causal=bool(causal), lse_mode="none", use_sinks=self.has_sinks,
+                  backend=res, avoid_shape_builds=True,   # "auto" row of section 1
+                  **self._prefill_cfg)
+        attn_metadata.prefill = UnifiedPrefill(attn)   # new, beside FIPrefill (:881-885)
-    if prefill_use_trtllm:      # TRTLLM :2025-2106, native :2107-2139 and :2162-2193 stay
+    elif prefill_use_trtllm:
```

| input or rule | at this commit |
| --- | --- |
| `full_graph_batch`: the batch is one a FULL graph captures or replays | Does not exist; needs new plumbing from the runner (section 4). Without the clause such a batch reaches the eager instance and the capture fails: `forward()` runs for a FULL bucket only on the capture dummy (`worker/gpu/input_batch.py:156-162`, `worker/gpu/cudagraph_utils.py:500-540`). Its warm-up run passes, and the run inside the capture raises `RuntimeError`, because `run()` of an instance that is not in graph mode refuses a capturing stream. Before that check existed, a one-off probe (one shape, fa2; not a validated result) showed such a capture running and its replays (`worker/gpu/model_runner.py:2172-2180`) not following the next eager `plan()` |
| int32 for every index tensor | Met: `query_start_loc` and `seq_lens` on the device (`worker/gpu/input_batch.py:32-35`), the two CPU arrays (`worker/gpu/model_runner.py:1569`, `model_runner.py:1642`), and the block tables a builder receives, the gathered full-width `input_block_tables` (`worker/gpu/block_table.py:99-103`, `block_table.py:176-222`). In them a sliding-window group's leading entries are the null block, and entries past a request's block count keep earlier contents (`block_table.py:330-348`) |
| Host mirrors equal the device tensors | Trusted, not compared. `seq_lens_cpu` is exact on both branches of `:1946-1955`. Under adaptive verification the device query offsets of decode rows differ from the CPU ones (`:2259-2267`); whether a prefill-tail row can be affected was not verified |
| FULL-graph padding rows | Legal input: `kv_len == 0` (`worker/gpu/input_batch.py:400-403`) and `q_len == 0` (`worker/gpu/model_runner.py:1574`) |
| `all_uses_trtllm` (`:1895-1899`) | Gates the uniformity asserts (`:1901-1920`, `sm_scale` included), which this branch does not need |
| `needs_native_paged_prefill` (`:1994-1996`) | Its `not prefill_use_trtllm` term must exclude this branch, so `_compute_flashinfer_kv_metadata` is skipped as on the TRTLLM path. The `or use_mm_prefix` term stays: the mm-prefix plan made beside the causal one reads `paged_kv_indices` and the host indptr / last-page-len buffers that only that function fills (`:2203-2223`) |

## 3. forward(): one run

```python
-            elif not prefill_use_trtllm:                        # :2778
+            elif isinstance(attn_metadata.prefill, UnifiedPrefill):
+                prefill_query = canonicalize_singleton_dim_strides(
+                    prefill_query.contiguous())                 # as :2874-2875
+                quantized_kv = is_quantized_kv_cache(self.kv_cache_dtype)
+                attn_metadata.prefill.attn.run(
+                    prefill_query, kv_cache_tuple,      # the K / V views of :2709
+                    out=output[num_decode_tokens:], sm_scale=self.scale,   # scale: per layer
+                    k_scale=layer._k_scale_float if quantized_kv else None,   # as :2582-2591
+                    v_scale=layer._v_scale_float if quantized_kv else None,   # None: no scaling
+                    sinks=self.sinks)                   # fp32 (num_heads,) or None
+            elif not prefill_use_trtllm:   # native :2809-2867, then TRTLLM :2868-3014, stay
```

| `run()` requires | in vLLM |
| --- | --- |
| `q`: a unit inner stride, token-major storage, 16-byte aligned strides and data pointer (`PA/_controller.py:1016-1054`) | The `.contiguous()` copy is kept from the TRTLLM path and is not an API requirement: the native path passes the query without it (`:2843-2862`); whether vLLM's query is ever non-contiguous there was not verified. `canonicalize_singleton_dim_strides` stays |
| K and V: a unit inner stride and, on fa3 / trtllm-gen, equal strides | the two halves of vLLM's fused pool have them. For an fp8 cache the view of `:2654-2661` carries the planned KV dtype and fa2 dequantizes in the kernel |
| `k_scale` / `v_scale` are applied whatever the cache dtype: dequantization scales for an fp8 cache, plain factors on K and V for an fp16 / bf16 one (`flashinfer/_paged_attention.py:831-840`) | The engine gates them on a quantized cache, which is the TRTLLM path's rule (`:2582-2591`); the native path passes the layer scales always (`:2849-2850`, `:2858-2859`). The two rules agree while an unquantized cache has unit scales: the default (`vllm/model_executor/layers/attention/attention.py:177-178`), which the base scheme replaces for a quantized cache only (`vllm/model_executor/layers/quantization/kv_cache.py:106-110`). They differ for a layer that carries other values over an unquantized cache, as the mock layer of `tests/v1/attention/test_trtllm_attention_integration.py:51-55` does (3.0 / 4.0): ungated, `run()` scales the bf16 cache by them and the TRTLLM path does not |
| arguments that differ per layer are `run()` arguments | `plan_axes` replaces the asserts on wrapper privates (`:2813-2818`); `sm_scale` is passed per call |

## 4. CUDA graphs

PIECEWISE graphs and eager steps use unpadded sizes and run `forward()` eagerly
(`:2640-2647`): the eager instance serves them. A FULL graph pads requests and tokens
(`worker/gpu/model_states/default.py:237-240`), so `q` can have more rows than
`qo_indptr[-1]`; only a graph-mode instance accepts that, up to its capacity. The code is
the target shape. Until the two engine-side blockers in the table are lifted, the
FULL-graph prefill stays on the trtllm one-shot and its persistent buffers (`:1306-1312`).

```python
# build(), full_graph_batch only; bucket: the engine's graph descriptor (not passed today)
+attn = self._prefill_attn_cudagraph.get(bucket)
+if attn is None:
+    width = block_table_tensor.shape[1]
+    attn = self._prefill_attn_cudagraph[bucket] = PagedAttention(
+        self._get_workspace_buffer(), graph_capacity=GraphCapacity(
+            batch_size=num_prefills,              # exact on every re-plan
+            total_q_tokens=num_prefill_tokens,    # padded: the rows of q and out
+            max_q_len=bucket_max_query_len,       # bounds every batch of the bucket
+            max_kv_len=width * page_size,         # required pairing with table_width
+            page_size=page_size, table_width=width))
+attn.plan(md, ...)                                # as in section 2, on every step
```

| item | facts at this commit (engine side read, not run) |
| --- | --- |
| Per-step re-plan | `plan()` again with the same arguments. The first successful graph-mode plan freezes the backend and every semantic argument; later ones stage the batch into reserved storage, transactionally. A changed argument or a batch above the capacity raises before anything is written. Kernels are planned with the capacity's maxes; the three scales are baked into the capture |
| Capture | `plan()` raises `RuntimeError` while the current stream is capturing, and so does `run()` of an instance built without `graph_capacity` / `use_cuda_graph=True`: a captured `run()` needs a graph instance (the sketch above). vLLM builds metadata outside the capture: build, eager warm-up, build again, capture (`worker/gpu/cudagraph_utils.py:502-540`); the warm-up is the eager `run()` the package README asks for before a capture |
| Blocker: no `full_graph_batch` signal and no bucket key | `build()` takes `(common_prefix_len, common_attn_metadata, fast_build)` (`:1783-1788`). Only capture goes through `build_for_cudagraph_capture` (`vllm/v1/attention/backend.py:737-746`, `worker/gpu/attn_utils.py:574-577`), which this builder does not override; replay-time metadata comes from plain `build()` (`worker/gpu/model_states/default.py:253-293`, `worker/gpu/spec_decode/speculator.py:548-571`). The path is real: a draft-model prefill captured by a FULL graph (`:1306-1309`; `worker/gpu/spec_decode/standalone_ar/speculator.py`, lines 63-71 and 409-424). The decode-side guess (`:2283-2287`) has no prefill counterpart: "uniform batch" also matches every single-request prefill. The only builder-level signal, `self.enable_cuda_graph` (`:1073-1075`), is true in the default FULL_AND_PIECEWISE mode (`vllm/config/compilation.py:758`), so gating on it turns the unified branch off there. Lifted by a `CommonAttentionMetadata` field or a build argument set by the runner |
| Streams (`test_replan_on_another_stream_orders_and_replays` in `T/test_paged_attention_cuda_graph.py`) | On the main path capture and serving streams differ: `graph_capture()` creates a `torch.cuda.Stream` (`distributed/parallel_state.py:1764`, `parallel_state.py:717-728`) before `create_forward_fn(desc, warmup=True)` builds the first metadata (`cudagraph_utils.py:477-502`), while serving runs and replays on the default stream (`worker/gpu/model_runner.py:667-670`, `cudagraph_utils.py:620`). A cross-stream re-plan now orders after the previous plan's stream via `stream.wait_stream(gb.stream)` before staging and rebinds `gb.stream`, so this is no longer a blocker (each re-plan and its `graph.replay()` still belong on one stream, or the caller orders them) |
| `"auto"` on a bucket | The backend a bucket freezes is ranked once, on the capacity's bounds (`total_q_tokens`, `max_q_len`, `max_kv_len`) and the host lengths of the first planned batch (`PA/_controller.py:600-630`, `PA/_auto_policy.py:270-286`, `_auto_policy.py:538-544`). In vLLM that batch is the capture dummy: an even token split with `seq_len == q_len` (`worker/gpu/input_batch.py:152-166`) over zeroed block tables (`worker/gpu/block_table.py:226-238`), and `max_q_len=bucket_max_query_len` enters the SM100 fill test, so the choice does not reflect the batches the bucket serves. Name the backend per bucket, or plan a representative batch first (README, "Backend selection and the `max_q_len` hint"). Performance effect not measured |
| Workspace | All builders of all groups share one buffer (`worker/gpu/attn_utils.py:301-309`, `backends/composite.py:345-358`); the package allows one buffer for every instance, bucket instances included, as long as instances that share it do not run concurrently on different streams (`PA/_controller.py:72-80`) |

## Decode-shaped batches

A decode step is expressible: rows with `q_len == 1` are ordinary rows. They run on the
prefill kernels (the fa2 / fa3 batch-prefill module, the trtllm-gen paged context kernel,
cuDNN); the package has no adapter for `trtllm_batch_decode_with_kv_cache`, XQA or
`fast_decode_plan`. Recommendation: keep the decode half (`:2236-2346`, `:3016-3251`) on
the legacy entries on every architecture. Decode-shaped rows already in the prefill tail
(`require_uniform`, `backends/utils.py:975-985`) move with it; they run on a prefill
kernel today.

| cost of moving the decode half | measured |
| --- | --- |
| SM100 family, SM90, SM12x: the trtllm-gen decode kernel or XQA is replaced. The package compares its own backends only (B200, batch 32, kv 4096, q 1: fa2 92 us, cuDNN 143 us, trtllm-gen context 513 us, `PA/_selection.py:153-164`) | not against the decode kernels |
| Native decode (`:1689-1739`): same kernel family on fa2 (the tensor-core decode wrapper loads the batch-prefill module, `flashinfer/decode.py:2055`, also at the 0.7.4 bump commit), but its planner hints `uniform_q_len` / `fixed_uniform_q_len` (`decode.py:2094-2095`) are not forwarded, and a graph-mode fa2 plan always splits the KV range unless `disable_split_kv` (`PA/_backends/fa_backend.py:149-152`) | no |
| No `fast_decode_plan` (`:3379-3403`): every step is a full `plan()`, in graph mode with a snapshot and copy of each staged buffer | no |
| Device-only query offsets: varlen decode reads them on the device because the CPU placeholders may underestimate (`:2259-2267`). Plannable without that mirror: the metadata constructor reads it back, one D2H per `build()` (`PA/_contracts.py:628-636`; a sync the engine has to allow, as `:1954`), given host bounds for `max_q_len` / `max_kv_len` (the engine has them: `:2262-2264`, `max_seq_len`) | not timed |
| Lengths that advance inside a captured graph (fused draft steps, `:1207-1213`): no `plan()` can follow them, it raises `RuntimeError` during capture (`PA/_controller.py:538`) | blocker, not a cost |

## What the engine can delete, and what it cannot

Nothing is deletable while the paths of "What stays" remain; the unified branch bypasses:

| piece | still needed by |
| --- | --- |
| The fp8-KV mock cache: the Triton dequant kernel and its caller (`:307-430`), the table trim (`:2059-2079`), the forward branch (`:2916-2947`) | Every TRTLLM prefill with a non-FP8 Q over an fp8 cache. The pair arises with `disable_flashinfer_q_quantization` (`:1356-1357`) and reaches the TRTLLM prefill only through the CLI flag, sinks or `page_size >= 128` (`utils/flashinfer.py:949-951`, `utils/flashinfer.py:988-1024`, `:1858-1861`). Paths this note keeps on the one-shot run in the same branch: mixed-causal batches (`:2080-2096`, `:2952-3009`), groups with per-layer `window_left`, sinks with a soft cap, FULL-graph prefill, and every group for which section 1 names `"trtllm-gen"`. Deletable only if the engine rejects an fp16 / bf16 Q over fp8 KV on those paths or routes it to fa2; `tests/kernels/attention/test_trtllm_kvfp8_dequant.py` and `tests/v1/attention/test_trtllm_attention_integration.py` import the dequant function and go with it |
| `use_trtllm_attention()` and the artifactory probe; `TRTLLMPrefill`, `FIPrefill`, `_get_prefill_wrapper` (`:1592-1667`) | the legacy prefill paths |
| `_compute_flashinfer_kv_metadata`, `_copy_page_indices_kernel`, `get_seq_lens`, the pinned staging and the `_plan_copied` event | native decode, mm-prefix, DCP, legacy prefill |
| `get_q_data_type`, `maybe_quant_query`, the trtllm workspace and the multi-CTA counter buffer (`:191-215`) | decode and FP8-Q prefill |

## Costs on a migrated path

| cost | measured |
| --- | --- |
| Adoption. vLLM couples three packages: besides the `flashinfer-python` pin, the image installs the precompiled kernels with `flashinfer download-kernels` (`docker/Dockerfile:924-928`), vLLM warns when `flashinfer-cubin` or `flashinfer-jit-cache` differ in version from `flashinfer-python` (`utils/flashinfer.py:131-160`) and treats FlashInfer as unavailable without the cubin package unless `nvcc` and `ninja` are found (`utils/flashinfer.py:95-114`). A build from an unmerged branch needs matching kernel packages or a JIT toolchain in the image | whether the package needs a JIT module that the 0.7.4 jit-cache lacks: not verified |
| Kernel choice. On the SM100 family vLLM runs the trtllm-gen context kernel for every causal prefill over an unquantized cache (`utils/flashinfer.py:1001-1003`), and for an FP8 Q or sinks whatever the cache dtype (`utils/flashinfer.py:988-997`), when FlashInfer is the selected backend (first priority only on compute capability 10 and for causal models, `platforms/cuda.py:158-180`), cubins are reachable, `VLLM_BATCH_INVARIANT` and DCP are off (`utils/flashinfer.py:892-907`, `utils/flashinfer.py:957-961`) and the CLI flag is not 0. `auto` ranks cuDNN / trtllm-gen / fa2 per batch (on the eager plan, which passes `avoid_shape_builds=True`, trtllm-gen / fa2 with cuDNN last), e.g. batch 32, q 16, kv 4096, graph: fa2 224 us, trtllm-gen 392 us (package README, "Measurements"). Where the engine keeps trtllm-gen out of a causal prefill (`use_trtllm_attention=False` or no cubins, `utils/flashinfer.py:949-951`, `utils/flashinfer.py:963-971`), the legacy path is the native wrapper built with `backend="auto"` (`:1657-1665`, planned at `:2173-2192`). At the 0.7.4 bump commit that `auto` is fa2, promoted to cuDNN (FlashInfer `flashinfer/prefill.py:4044-4090`, `prefill.py:2525-2591`) on compute capability 10.0 for a causal plan with bf16 Q / KV / output, HND, head dim 128, page 16, 8 to 64 query heads in a ratio of 1, 2, 4, 8 or 16 to the KV heads, at most four requests, `num_qo_heads * sum(q_len * kv_len)` of at least 8 Mi, no window, soft cap or split-KV control, and either a prefix shape (longest query 64 to 1024, longest KV 2048 to 32768 and at least four times that query) or a full prefill (every `q_len == kv_len`, the longest 1024 to 8192), when cudnn-frontend >= 1.32.0 runs over cuDNN >= 9.27 (`flashinfer/cudnn/prefill.py:83-102`). Section 1 names `"fa2"` there, so those batches move from cuDNN to fa2; package rows inside that region, CUDA-graph `run()` medians: cuDNN 52 / 133 us, fa2 115 / 431 us (`PA/_auto_policy.py:419-420`). vLLM allows frontend 1.32 (`requirements/cuda.txt:20`) and pins no cuDNN runtime in that file; its test lock has `nvidia-cudnn-cu13==9.24.0.43` (`requirements/test/cuda.txt:4022`), below that floor. A plan with `disable_split_kv` (what `VLLM_BATCH_INVARIANT` would pass, `:2191`; not reachable today) and `causal=False` plans are not promoted | on GB200 through this API; not in vLLM. The 0.7.4 promotion: read at the bump commit, wheel not inspected. Which cuDNN a vLLM install loads: not verified |
| Head dim 256 / 512 on the SM100 family. By reading, these groups take the TRTLLM prefill today: `use_trtllm_attention` has no head-dim test (`utils/flashinfer.py:934-1024`), large pages are advertised for head dim 256 (`:656-657`), and the engine names Gemma 4 as having head-dim-512 groups (`:1173-1178`). Here they always get fa2; where section 1 names `"trtllm-gen"` they fail at resolve and stay legacy | not measured |
| Soft cap on the SM100 family. By reading, a soft-cap model reaches the TRTLLM prefill, whose call passes no cap (`:2973-2992`): Gemma 2 passes `attn_logit_softcapping` to the layer (`vllm/model_executor/models/gemma2.py:165`, `gemma2.py:202`), `use_trtllm_attention` has no soft-cap argument and `supports_combination` no soft-cap clause (`:800-827`); the engine guards the cap only on the DCP trtllm context (`:1245-1253`) and on mm-prefix (`:1276-1279`). The sketch passes `logits_soft_cap`, which only fa2 / fa3 admit: such a group moves from trtllm-gen without the cap to fa2 with it, so kernel and numbers change; where section 1 names `"trtllm-gen"` it fails at resolve and stays legacy | not run; not measured |
| Non-causal prefill on the SM100 family. Today the native wrapper with its own `auto` (`:1623-1630`), never the TRTLLM prefill (`:1862`); at the 0.7.4 bump commit that `auto` is fa2 on compute capability 10.x, and its cuDNN promotion requires `causal` (FlashInfer `flashinfer/prefill.py:4052`; read, wheel not inspected). Section 1 names `"fa2"`; under `"auto"` the SM100 rule would rank trtllm-gen / fa2 with thresholds fitted on causal shapes (`PA/_auto_policy.py:414-416`, `_auto_policy.py:517-581`). Sinks: the non-causal wrapper there is the plain one (the sink wrapper is built on SM90 / SM12x only, `:1607-1630`) and `forward()` passes sinks only to the sink wrapper (`:2839-2862`), so a sink group planned non-causal starts applying sinks under the sketch (existence of such a group in a supported model not verified). The engine prefers FlashAttention for non-causal on SM100 because FlashInfer's path there "is known to have problems" (`platforms/cuda.py:155-158`); FlashInfer is second in that list | not measured |
| First use. Under `auto` the first use of each resolved candidate falls in whatever step first ranks it: the backend is built at the first plan that walks it (`PA/_controller.py:697-714`), the fa2 / fa3 module is built or loaded inside the wrapper's `plan()` (`PA/_backends/fa_backend.py:808`), trtllm-gen loads its cubins at its first run. cuDNN builds once per declared shape, not once per process: a warm-up covers only the shapes it declares, which is why the eager plan passes `avoid_shape_builds=True`. Warm each of the other candidates at startup | not measured; whether vLLM's startup runs reach the unified branch not verified |
| Other architectures use fixed orders (SM90: fa3, fa2 first up to 64 query tokens; SM8x / SM12x: fa2, cuDNN; other SM10x: trtllm-gen, fa2 first up to 16) | not through this API (README: only the SM100 rule is fitted) |
| An eager cuDNN plan builds its own page table (five small kernels) and one cuDNN plan per shape class, inside the first `run()` of the class: 0.77 to 0.89 s on GB200 with cuDNN 9.27 (1.3 to 1.6 s for the first of a process) and about 54 ms on B200 with cuDNN 9.24, against 0.1 to 0.4 ms once built; the cuDNN frontend keeps the 256 graphs built last. Over 20 engine-shaped steps on GB200 a named cuDNN builds on 13, `auto` on 10 of the 16 steps it gives cuDNN (8.8 and 9.3 s over the first pass in two runs), the legacy wrapper's `auto` on 12 of 19 (README, "Backend selection"). With `avoid_shape_builds=True` an eager `auto` plan ranks cuDNN last and builds nothing on those steps (5 ms over the first pass); once the shapes are built, the four ragged multi-request steps that go from cuDNN to fa2 take 0.38 to 0.47 ms a `run()` (one per layer) against 0.19 to 0.27 ms, and the twelve that go to trtllm-gen 0.13 to 0.20 ms against 0.16 to 0.24 ms. An eager fa2 plan derives the flat page list by a scatter over the full table width (`PA/_planning.py:455-471`) | not in vLLM |
| Batch-invariant mode. Not reachable today: `FlashInferBackend` (`:666`) does not override `supports_batch_invariance` (default `False`, `vllm/v1/attention/backend.py:221-223`), so with `VLLM_BATCH_INVARIANT` set `validate_configuration` reports it invalid (`backend.py:358-359`): automatic selection skips the backend and an explicit one raises (`platforms/cuda.py:440-453`, `cuda.py:472-488`), a backend that reaches a layer another way is refused when the attention groups are built (`worker/gpu/attn_utils.py:242-250`), and the builder's split-KV settings (`:1046-1053`, passed at `:2190-2191`) are not exercised. If the engine declares the mode: pass `disable_split_kv=True` alone; together with `fixed_split_size`, which the legacy call also passes, it is a `ValueError`. Only fa2 declares split-KV control (`PA/_backends/_capabilities.py:128`, `_capabilities.py:302`), so the mode would run fa2 on every architecture. On SM90 that changes the kernel for longer queries: at the 0.7.4 bump commit the legacy wrapper's `auto` there is fa3, or fa2 when the longest query has at most 64 tokens and the Q is not FP8, and the two controls reach the planner only on fa2 (FlashInfer `flashinfer/prefill.py:3276-3314`, `prefill.py:4413-4422`). Rows are bitwise equal only among batches the fa2 planner gives the same query tile (README, "Limitations"); the stable wrapper's `batch_invariant=True` class has no counterpart here | contract; the 0.7.4 behaviour read at the bump commit, wheel not inspected; not measured |
| No decode-kernel adapter; planner hints not forwarded (see "Decode-shaped batches") | no |
| Graph storage per bucket: two int32 arrays of `batch * table_width` (`PA/_graph.py:228-247`); on fa2 / fa3 one more for the wrapper (`PA/_backends/fa_backend.py:290-305`), plus its 8 MiB device int workspace and 8 MiB pinned host mirror (`flashinfer/prefill.py:3401-3409`). The instance builds the wrapper of the plans it makes when the first one needs it (the default wrapper, `fa_backend.py:357-361`; the AttentionSink wrapper for a sink plan, `fa_backend.py:759-764`; the masked one, with its packed-mask storage, for a graph instance with a custom mask) and the plans of a graph instance are all of one kind, so it holds one. At batch 256, width 8192: 16 MiB; on fa2 24 MiB + 8 MiB device + 8 MiB pinned, with sinks too; a masked instance adds its packed mask, 16 MiB at 1024 query tokens over 131072 tokens of context. vLLM shares one set of buffers today | by formula |
| Graph re-plan per step: a clone and a copy of each staged buffer, the whole table included (`PA/_graph.py:400-416`) | no |
| Rows with `kv_len == 0` and causal `q_len > kv_len > 0`: on `fa2` / `fa3` with `use_sinks=False`, `kv_len == 0` writes `(0, -inf)` by contract, and causal `q_len > kv_len > 0` is accepted (`fa2` for `kv_len < 16`, ledger M25; `fa3` without sinks), writing `(0, -inf)` for fully-masked leading rows. On `trtllm-gen` / `cudnn`, `kv_len == 0` output and LSE remain unspecified (trtllm-gen leaves them unwritten; never read padding rows there) and causal `q_len > kv_len > 0` is declined in preflight (`PA/_planning.py`) | contract |
| Host lengths. With mirrors the metadata and the plan make no device read-back; an fa2 / fa3 plan may still wait for the previous plan's schedule upload (`PA/_backends/fa_backend.py:791-801`), the wait vLLM's `_plan_copied.synchronize()` (`:2011`) makes on its native path and not on the TRTLLM path. Without mirrors the constructor does one packed D2H (`PA/_contracts.py:628-636`). The all-trtllm path skips `seq_lens_cpu` today (`:1945`); the unified branch takes `:1946-1955` in every `build()` of a builder with a prefill row (each KV-cache group, each microbatch builder, the draft model's builders): no sync when there are no speculative tokens and `seq_lens_cpu_upper_bound` is passed (the DFlash capture producer passes none, `worker/gpu/spec_decode/dflash/cudagraph.py:56-71`), else one `seq_lens.cpu()` | no read-back: by test (`test_vllm_shaped_prefill_mixed_batch`); the wait: read, not timed |
| Finite values. The slots of a request's last page past `kv_len` must be finite on trtllm-gen and cuDNN (README, "Limitations"). In CUDA-graph mode cuDNN binds the instance's reserved table with all of the caller's columns (`PA/_backends/cudnn_backend.py:317-322`, `cudnn_backend.py:443-448`): with the full-width table of section 4 every page a column names must hold finite values, and pool page 0 too unless the capacity's KV bound is a whole number of 128-token tiles | README contract; not verified for vLLM's pool |

## What stays

| path | legacy API | blocker | library work that would lift it |
| --- | --- | --- | --- |
| FP8-Q prefill: fp8 KV on SM90 and SM100 by default (`:1379-1389`) | prefill wrapper; `trtllm_batch_context_with_kv_cache` | SM100 family: trtllm-gen declares an e4m3 Q over an e4m3 cache with `plan(output_dtype=)` and `run(q_scale=)` (the legacy `bmm1_scale` of `:2580-2586` is `sm_scale * q_scale * k_scale`), but the Q clause keeps the group out and the sketch passes neither (without `output_dtype` an fp8 Q fails at resolve, which keeps it on the legacy path). SM90: no backend declares an fp8 Q (fa3 does not); an e5m2 Q has no backend | SM100: none; engine: pass `output_dtype=self.model_config.dtype` for unfused FP8-Q prefill and `run(q_scale=self.get_q_scale(layer, attn_metadata.q_data_type_prefill))` for an e4m3 cache, not sketched or measured. SM90: fp8 Q on fa3 |
| NVFP4 KV (`:2820-2826`, `:2906-2915`) | wrapper / one-shot with `kv_cache_sf` | no NVFP4 KV dtype, no block-scale argument | an NVFP4 KV axis |
| Fused FP8 / NVFP4 output (`:2887-2903`) | one-shot with `o_sf_scale`, `FP4Tensor` | FP8: trtllm-gen writes an e4m3 output of an e4m3 Q (`output_dtype=torch.float8_e4m3fn`, the output scale folded into `v_scale` as `:2634-2636` folds it into `bmm2_scale`), but fusion asserts an FP8 Q (`:2609-2614`) and `prefill_use_trtllm` (`:2615-2617`) and is enabled per layer via `output_scale` in `forward()` (`:2549-2550`), unknown to `FlashInferMetadataBuilder`. NVFP4: no output axis | FP8: none in the library; engine: a separate `output_dtype=torch.float8_e4m3fn` resolution / plan (and instance when fused and unfused layers share a KV-cache group), `1 / layer._o_scale_float` folded into `v_scale`, and admitting the unified path in `:2615-2617`, not sketched or measured. NVFP4: an NVFP4 output axis |
| Mixed causal, per-request tensor (`:2080-2096`, `:2952-3009`) | one-shot with `variable_window_token_starts/ends` | `causal` is one bool per plan; no per-token bounds | per-request causal flags |
| mm-prefix (`:1669-1687`, `:2195-2234`, `:2738-2777`); the causal plan made beside it can move | `BatchPrefillWithCausalBidirectionalRangesWrapper` | no range mask (`custom_mask` is dense and fa2 only) | a range-mask axis |
| DCP prefill (`:433-510`, `:513-638`, `:2140-2161`, `:2782-2808`) | paged context pass (the wrapper, or `trtllm_batch_context_with_kv_cache` with `causal=False`, `return_lse=True`, `:490-507`) plus `BatchPrefillWithRaggedKVCacheWrapper` | no ragged-KV entry; on `trtllm-gen` / `cudnn` the context pass reads the LSE of rows with an empty local shard (`kv_len == 0` is now guaranteed `(0, -inf)` on `fa2` / `fa3` without sinks, unspecified on `trtllm-gen` / `cudnn`) | a ragged entry; defined `kv_len == 0` output on `trtllm-gen` / `cudnn` |
| Non-causal with a sliding window (`:1596-1631`) | prefill / sink wrapper | no backend (fa2 kernel defect, design doc M20) | the fa2 fix, or a window on cuDNN |
| Non-causal at `page_size >= 128` | prefill wrapper | not a library blocker: section 1 does not resolve it, because the engine documents these pages as running only on trtllm-gen (`:647-649`) and fa2 on vLLM's pool at these pages was not verified | a GPU test of fa2 at these pages |
| Sinks with a soft cap; sinks at head dim 512 | sink wrapper / one-shot | fa2 / fa3 decline the pair; fa2 sink defect at 512 (M21), trtllm-gen undeclared there | kernel fixes, measurements |
| A group whose layers differ in `window_left` (TRTLLM path, `:2956`, `:2987`; `:1901-1920` forbids it elsewhere) | one-shot, per-layer argument | `window_left` is a `plan()` argument | none: one instance and one plan per value (not sketched) |
| Forced-TRTLLM groups (`use_trtllm_attention=True`, `page_size >= 128`) that `"trtllm-gen"` does not resolve: fp8 KV under an fp16 / bf16 Q, head dim 256 / 512, soft cap | one-shot, with the mock cache for the fp8 pair | trtllm-gen declares fp16 / bf16 KV under a 16-bit Q (fp8 KV only under an e4m3 Q), head dim 64 / 128, no soft cap (`PA/_backends/_capabilities.py:377-431`) | head dim 256 / 512 and fp8 KV declarations once tested (`_capabilities.py:246-250`); none for the soft cap. The engine can name `"fa2"` instead |
| Compute capability 11.x | all | no backend declares it | validation on that hardware |
| FULL-graph prefill | one-shot with persistent buffers | engine side: no FULL-graph signal or bucket key in `build()` (section 4; cross-stream capture-then-serve re-plans are ordered via `wait_stream()`) | none for the signal |
| Decode half | trtllm-gen decode, XQA, decode wrapper | no decode-kernel adapter | a decode adapter |
| Other callers, read only as far as the blocker named: Step5 DSA sparse prefill (`vllm/models/step5/nvidia/ops/sparse_prefill_pages.py:157-271`: fa2, NHD, `causal=False`, page size 8, `disable_split_kv`, writes the wrapper's `_paged_kv_indptr_buf` / `_paged_kv_last_page_len_buf`; head dim 192, `vllm/models/step5/nvidia/flashinfer_sparse.py:80-86`); the `FLASHINFER_TS` backend, Step5 `prims_ts` and Qwen4Exp QSA (`backends/flashinfer_ts.py:204-207`, `vllm/models/step5/nvidia/prims_ts.py:385`, `prims_ts.py:403`, `vllm/models/qwen4_exp/nvidia/ops/qsa_flashinfer.py:169`, `qsa_flashinfer.py:194`); Nemotron Shortcut SDSA (`vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py:724`, `backend.py:750`); the kernel benchmarks (`benchmarks/kernels/benchmark_trtllm_prefill_attention.py`, lines 122 and 183; `benchmark_trtllm_decode_attention.py`, lines 109 and 171) | `BatchPrefillWithPagedKVCacheWrapper`; `flashinfer.attention.prims_ts` wrappers; `trtllm_batch_decode_with_kv_cache`; prefill / decode wrappers and both trtllm one-shots | head dim 192 (qk = vo) is declared by no backend and the private CSR buffers have no counterpart; no `prims_ts` adapter; no decode adapter; the benchmarks time the legacy entries | not assessed |

## Verification status

The sketch was written from the two trees and not run against vLLM; no vLLM test exercises
it and no number above was measured in vLLM. Machine-checked by tests of this repository,
on synthetic tensors that do not import vLLM, against an fp32 oracle:

| test | what it replicates |
| --- | --- |
| `T/test_paged_attention_engine_shapes.py::test_vllm_shaped_prefill_mixed_batch` | A full-width persistent int32 table, the rebased prefill slice of a mixed batch, CPU mirrors and host maxes; metadata and `plan()` under `set_sync_debug_mode("error")`, one eager `run()` into a preallocated `out` (bf16, heads 8 / 2, head dim 128, page 16, LSE on). `::test_vllm_shaped_sliding_window_uniform`: a plan with a window of 64 |
| `T/test_paged_attention_coverage.py::test_tc04_vllm_prefill_fixture_whole_batch` | The lengths of vLLM's `tests/kernels/attention/test_flashinfer.py:389-397` in one call per backend. Also `::test_tc09_wide_dense_table_is_legal`, `::test_tc09_zero_q_row`, `::test_tc05_strided_inputs` (a fused-QKV head slice among others) |
| `T/test_paged_attention_cuda_graph.py::test_replan_toggles_padding_rows`, `::test_decode_bucket_replan_with_zero_q_tail_rows` | Rows turning into padding across re-plans of one captured graph. Also `::test_plan_during_capture_raises`, `::test_eager_run_during_capture_raises`, `::test_replan_on_another_stream_orders_and_replays` |

A one-off script, not a repository test and not a validated result (SM100 container, cuDNN
9.25 / frontend 1.29, below the frontend 1.32 the library asks for; fa3 not run), ran the
calls of sections 1 to 4 on synthetic tensors shaped like vLLM's: a fused K / V pool,
FULL-graph padding, the capture dummy, with the engine's platform and config values
stubbed. It ran at `980715cb7`, with that revision's keyword names (`q_dtype`, `kv_dtype`,
`need_lse`, `sinks`), before `run()` refused a capture on an eager instance, and before
cross-stream re-plans were switched from `ValueError` to `wait_stream()` (now covered by
`test_replan_on_another_stream_orders_and_replays` in the table above); it was not
repeated with the names used here. It reproduced the old stream failure in vLLM's order (first plans and capture
inside `torch.cuda.stream(S)`, then `plan()` on the default stream: `ValueError`; re-plan
and replay on `S` work) and the `disable_split_kv` rule (bitwise equal across batches with
the same query tile, not with different tiles). The graph-mode cuDNN finite-values rule
did not show at the one shape tried.

Not covered by the tests, or not verified here: vLLM's fused K / V pool (the tests
allocate K and V separately); vLLM's live capture and serving streams and the microbatch
capture path; fa2 and cuDNN on vLLM's pool at page sizes >= 128 (no repository GPU test
runs fa2 there); that vLLM's head counts, head dim and page size are builtin `int` and its
sink tensor contiguous and on the query's device (all required); this API on SM8x, SM90
and SM12x hardware; the 0.7.4 wheel; which of the two `cum_seq_lens_kv` conventions the
context kernel reads (vLLM passes cumulative page counts, `:2041-2052`, the library
cumulative token lengths).
