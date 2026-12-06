# Engine integration notes for the unified paged-prefill API

Index of the two notes in this folder. Each sketches how an engine would move its paged-prefill path to
`flashinfer.prefill.PagedAttention`, what that costs, and what has to stay on the legacy API:
[`vllm-paged-attention.md`](vllm-paged-attention.md) (`vllm/v1/attention/backends/flashinfer.py`) and
[`sglang-paged-attention.md`](sglang-paged-attention.md) (`FlashInferAttnBackend`, `TRTLLMHAAttnBackend`).
`PagedAttention` is experimental, exists only on an unmerged branch and is in no FlashInfer release; both engines pin
FlashInfer 0.7.4, so every sketch keeps the legacy path beside the new branch. Contract and limits:
[`../README.md`](../README.md). Below, `PA/` is this package and `T/` is `tests/experimental/paged_attention/`.

## Verification status (read this first)

- **Not run in an engine.** Neither sketch has been run against the live engine: no vLLM or SGLang code was executed,
  no engine test exercises them, and no number in the notes was measured inside an engine.
- **Engine commits read.** vLLM `6311f4474f` and SGLang `144bcf56cf` (commit date of both: 2026-11-27); library
  `dd1e21bd6`, equal in package and tests to the PR head `0b6751a92`. Only a sample of the notes' engine anchors was
  re-opened for this index.
- **Machine-checked instead:** the library half, by the tests below. They build synthetic tensors in the engines'
  shapes, import no engine code, and the numerical ones compare with an independent fp32 oracle
  (`T/paged_attention_reference.py`). For this revision they were run only in a local SM100 container on cuDNN 9.25 /
  frontend 1.29 (no failure; what needs other hardware is skipped there), not in the validated cuDNN 9.27 / frontend
  1.32 environment.

| test (under `T/`) | what it replicates |
| --- | --- |
| `test_paged_attention_engine_shapes.py::test_vllm_shaped_prefill_mixed_batch` | vLLM's metadata shapes: a persistent int32 block table of `max_model_len // page_size` columns, pinned CPU lengths with device copies, the rebased prefill slice of a mixed batch (2 decode rows, 3 prefill rows), host maxes. Metadata construction and `plan()` run under `torch.cuda.set_sync_debug_mode("error")`; one eager `run()` writes a preallocated `out`; output and base-2 LSE against the oracle (bf16, 8 / 2 heads, head dim 128, page 16, HND, backend chosen by `auto`). K and V are two separate tensors, not vLLM's fused pool. `::test_vllm_shaped_sliding_window_uniform`: one causal plan with `window_left=64`, no sync guard |
| `...engine_shapes.py::test_sglang_shaped_prefill_token_csr` | `FlashInferAttnBackend`'s shapes: page size 1, flat token ids in a buffer over-allocated by 256 with an uninitialised tail, a slice of a preallocated int32 `qo_indptr`, int32 host mirrors, a 4-D NHD pool `(slots, 1, heads, dim)`; the same sync guard; output and LSE against the oracle. It asserts that fa2 is a resolved candidate and does not pin it. The engine's int64 lengths and 3-D pools are not replicated |
| `test_paged_attention_coverage.py::test_tc04_vllm_prefill_fixture_whole_batch`; `::test_tc04_sglang_prefix_extend_cases`, `::test_tc04_sglang_swa_cases` | the lengths of vLLM's `test_flashinfer_prefill_with_paged_kv` (q 1 / 5 / 129 over KV 1328 / 18 / 463) in one call per backend: heads 32 / 8 and 6 / 1, page 16 / 32, bf16, NHD. The prefix / extend lengths of SGLang's attention unit tests (page 1 / 16 / 32, fp16, NHD, flat ids): the twelve dense cases of its unittest kit and two GQA / MQA variants that are this suite's own, and six window-4 cases, two from the kit and four from SGLang's registered SWA tests; each backend against the oracle, the flat form against the dense form bitwise from page size 8 |
| `...coverage.py::test_tc05_strided_inputs` | strided views: a fused-QKV head slice, a storage offset and a head-stride gap of `q` must be right on every backend; a non-unit inner stride, a narrow page-table view and K / V pools with different strides must be rejected or right; a K cache on the CPU must be rejected |
| `...coverage.py::test_tc07_graph_cross_feature_replay` | plan, capture, re-plan a sibling batch, replay, for page-1 flat ids, NHD, window 16, fp16, fp8 KV and the three LSE modes; the re-plans run under the sync guard |
| `...coverage.py::test_tc09_zero_q_row`, `::test_tc09_wide_dense_table_is_legal`; `test_paged_attention_prototype.py::test_zero_length_kv_rows_are_padding` | `q_len == 0` rows; a block table wider than the batch needs; `kv_len == 0` padding rows (vLLM style) and fill-value-1 rows (SGLang style: ordinary live rows) |
| `test_paged_attention_cuda_graph.py`: `test_replan_toggles_padding_rows`, `test_decode_bucket_replan_with_zero_q_tail_rows`, `test_plan_during_capture_raises`, `test_eager_run_during_capture_raises`, `test_replan_on_another_stream_orders_and_replays`, `test_failed_replan_restores_previous_plan`, `test_graph_replan_rejects_semantic_drift`, `test_replan_capacity_bounds` | the graph rules the sketches rely on: rows turning into padding across re-plans of one captured graph; cross-stream capture-then-serve re-plan ordering; the rejections (a plan under capture, a `run()` of an eager instance under capture, a plan with a changed semantic argument or above the capacity); a failed re-plan leaves the previous plan replaying |

Not covered by any test: vLLM's fused K / V pool, SGLang's int64 lengths, 3-D pools and verify-shaped fill rows, the
`TRTLLMHAAttnBackend` pipeline, and either engine's capture and serving streams. The one-off scripts the notes quote
(synthetic tensors, SM100, a cuDNN 9.25 container) are not repository tests and not validated results.

## Coverage at a glance

**Moves today**: the branch in the note is complete, with the same kernel and, by reading, the same output. **Moves
with a cost**: the kernel or the output changes, or it needs engine work the note names without sketching. **Stays on
legacy**: a blocker is named, or the path was not assessed. Every row holds only under its note's predicate; none was
measured in an engine. The vLLM rows that move cover eager and PIECEWISE steps and need the runner to tell `build()`
which batches a FULL CUDA graph captures or replays. No such signal exists, and the one builder-level flag,
`self.enable_cuda_graph`, is true in the default FULL_AND_PIECEWISE mode (vLLM note, section 4): in that mode none
moves today.

| engine path | status | reason |
| --- | --- | --- |
| vLLM: causal prefill the engine forces onto the TRTLLM path (`use_trtllm_attention=True` or `page_size >= 128`), fp16 / bf16 Q over a cache of the same dtype, head dim 64 / 128, no soft cap | moves with a cost | `backend="trtllm-gen"` keeps the kernel; the cost is the FULL-graph flag and exact host lengths on every `build()` with a prefill row |
| vLLM: other causal prefill (sink groups and an fp16 / bf16 Q over an fp8 cache, fa2 only, included) | moves with a cost | the kernel choice changes. SM100 family: `auto` ranks cuDNN / trtllm-gen / fa2 per batch where vLLM runs trtllm-gen today (the eager plan passes `avoid_shape_builds=True`, which moves cuDNN to the end); where the engine keeps trtllm-gen out the sketch names fa2, which also moves the batches the legacy `auto` promotes to cuDNN; a soft-cap group goes from trtllm-gen without the cap to fa2 with it. Other architectures: fixed orders, not measured through this API |
| vLLM: non-causal prefill without a window at page size below 128 | moves with a cost | fa2 is named on the SM100 family, where a sink group planned non-causal starts applying sinks |
| vLLM: FULL-graph prefill | stays on legacy | engine side: `build()` gets no FULL-graph signal or bucket key (cross-stream capture-then-serve re-plans are ordered via `wait_stream()` and no longer rejected) |
| vLLM: FP8-Q prefill (the default for an fp8 cache on SM90 and the SM100 family), NVFP4 KV, fused FP8 / NVFP4 output; mixed-causal batches, mm-prefix, DCP prefill | stays on legacy | an fp8 e4m3 Q is declared on trtllm-gen (SM100 family, an e4m3 cache, a named `output_dtype`, the e4m3 output of the fused FP8 output included) but not sketched, and on no SM90 backend; there is no NVFP4 KV or NVFP4 output axis; `causal` is one bool per plan; no range mask; no ragged-KV entry, and the DCP context pass reads the LSE of rows with an empty local shard |
| vLLM: non-causal with a sliding window or at `page_size >= 128`; sinks with a soft cap or at head dim 512; a group whose layers differ in `window_left`; forced-TRTLLM groups with fp8 KV, head dim 256 / 512 or a soft cap; compute capability 11.x | stays on legacy | no backend runs non-causal with a window; the sketch does not resolve non-causal at those pages (fa2 on vLLM's pool there was not verified); fa2 / fa3 decline sinks with a cap and no backend declares sinks at head dim 512; `window_left` is a plan argument (one instance per value, not sketched); trtllm-gen declares none of the three; no backend declares 11.x |
| vLLM: decode half; other callers (Step5 DSA sparse prefill, `FLASHINFER_TS` / `prims_ts` including Qwen4Exp QSA, Nemotron Shortcut SDSA, kernel benchmarks) | stays on legacy | no adapter for the trtllm-gen decode kernel, XQA or `fast_decode_plan` (`q_len == 1` rows run on the prefill kernels, not measured against the decode kernels). The other callers were read only as far as the first blocker: head dims (192, 192) undeclared and private CSR buffers (Step5), no `prims_ts` adapter, no decode adapter (SDSA); the benchmarks time the legacy entries |
| SGLang P1: paged-only EXTEND / MIXED on `FlashInferAttnBackend` (multimodal model, deterministic mode or `SGLANG_FLASHINFER_USE_PAGED`), eager | moves today | `PagedAttentionMetadata.csr(..., page_size=1)` with `backend="fa2"`, today's kernel; needs one head count across layers, no soft cap, no layer window and a live `seq_lens_cpu` |
| SGLang P2: zigzag context-parallel prefill | moves today | an instance of its own, planned causal without a window from the host lists and int32 tensors the CP path holds; same predicate |
| SGLang P3: CUDA-graph buckets without a custom mask (DFLASH TARGET_VERIFY, plain EXTEND under the `full` prefill graph) | moves with a cost | one instance per bucket plus the engine work section 3 of the note lists without sketching; reserved page-id storage and re-plan copies per bucket |
| SGLang P4: `TRTLLMHAAttnBackend` SM100 context call for EXTEND / MIXED without CP (KV dtype equal to Q's, head dim 64 / 128, no native NVFP4, no skip-softmax) | moves with a cost | `PagedAttentionMetadata.dense(...)` with `backend="trtllm-gen"`, the same kernel for multi-token rows; the one-token tail rows of an EXTEND / MIXED batch leave the decode kernel for the context kernel, and one instance per layer group has to be derived at init (not sketched) |
| SGLang: EXTEND when `use_ragged` is true (ragged wrapper, cached-prefix paged half, `merge_state`); DLLM_EXTEND graph | stays on legacy | no ragged-KV entry (`fa2` / `fa3` without sinks now guarantee `(0, -inf)` for `kv_len == 0` rows, so the paged half of the cached-prefix merge needs no fill on `fa2`) |
| SGLang: TARGET_VERIFY with a custom mask (EAGLE, graph and eager), eager TARGET_VERIFY without a mask, multi-item scoring, DRAFT_EXTEND_V2, eager DLLM_EXTEND | stays on legacy | a bool mask is accepted on fa2, on an eager and on a CUDA-graph instance, but the masked verify was not sketched (its legacy plan also passes a `uniform_q_len` tile hint, which `plan()` does not take); no multi-item plan arguments; `fa2` now accepts the DRAFT_EXTEND_V2 graph fill rows (`q_len > kv_len = 1`), but the path is not sketched and `fast_prefill_plan` has no counterpart; the eager ones are not sketched or not assessed |
| SGLang: models with a soft cap, or with a layer window and no sliding-window dispatch | stays on legacy | engine side: the legacy calls pass the cap, and the paged and ragged ones the window, at `forward()` only, where the cap is inert and the window is a tile-granular KV trim without split KV and matches no reference under it (legacy wrappers of this tree, synthetic tensors; not verified against 0.7.4). No unified plan reproduces that output for a windowed layer, and the cap is kept out so that no model moves while its cap is ignored; decode and the ragged path stay legacy |
| SGLang: non-causal layers with a window (EmbeddingGemma, by reading), SLIDING_WINDOW / CROSS_ATTENTION dispatch, FP4 dequant-workspace prefill, per-layer head counts below the planned maximum | stays on legacy | no backend declares `causal=False` with a window; the two-wrapper dispatch and the FP4 path were not assessed; `run()` requires the planned head count |
| SGLang: decode and multi-step draft on both backends; `TRTLLMHAAttnBackend` TARGET_VERIFY and DRAFT_EXTEND_V2 | stays on legacy | no decode-kernel adapter and no `fast_decode_plan`; that backend refreshes its metadata inside the captured graph, where `plan()` raises |
| SGLang `TRTLLMHAAttnBackend`: FP8 e4m3 KV, native NVFP4, skip-softmax; SM90 / SM120 (`trtllm_fmha_v2_prefill`); the CP launch; head dims other than 64 / 128. Other call sites: MiniCPM adapter, LLaDA CFG subclass, QSA, MiniMax sparse, vision cuDNN, MLA backends, `multimodal_gen` | stays on legacy | FP8 e4m3 KV: expressible on trtllm-gen (an e4m3 Q, a named `output_dtype`, host scales), not sketched; no NVFP4 or skip-softmax argument; no FMHA v2 backend; the CP launch is expressible but not sketched; other head dims would change the kernel (fa2, or cuDNN for (192, 128)). The other call sites are outside the notes and not assessed |

## Friction found

Library-side, closed (each item re-checked against the code at `980715cb7`):

- **Flat-to-dense derivation.** cuDNN gathers pages by table width before masking, so the dense table derived from
  flat page ids clamps each row's tail to the request's own last page (`PA/_planning.py:473-504`; fuzzer mutation
  `csr_overallocated_nan_tail`).
- **`window_left < -1`** is rejected at resolve and at `plan()` for every backend (`PA/_contracts.py:76-85`). At this
  checkout the trtllm-gen launcher and the legacy context function reject it too (`flashinfer/prefill.py:9498`,
  `csrc/trtllm_fmha_kernel_launcher.cu:129`): the SM100-only wrong result this list used to describe is not reachable.
- **Tensor ABI.** `run()` rejects, for every backend, a `q` that is not dense along `head_dim`, token-major and 16-byte
  aligned, and a K / V pool that is not dense along `head_dim` (`PA/_controller.py:975-1054`); within that rule every
  backend, cuDNN included, reads strided views such as a fused-QKV head slice. fa3, trtllm-gen and cake also need K and
  V to share strides. Head dims (192, 128) are declared for cuDNN only (`PA/_backends/_capabilities.py`).
- **Page table.** trtllm-gen declines a non-contiguous table in its preflight, so `auto` moves on and a named backend
  raises (`PA/_backends/trtllm_gen_backend.py:101-117`). An eager cuDNN plan binds a table of its own built from each
  request's pages; a CUDA-graph plan binds the reserved table with the caller's columns, whose pages must then hold
  finite values. A dense graph capacity requires `table_width == ceil(max_kv_len / page_size)` (`PA/_graph.py:122-143`).
- **cuDNN graph cache.** The key holds the page table's shape and strides (`_prefill_descriptor_key`,
  `flashinfer/cudnn/prefill.py:345-417`). That file equals upstream `main` (`a0b040ea9`) here, so the fix is no longer
  a change of this branch, which keeps regression tests for it (`tests/attention/test_cudnn_graph_cache_key.py`).
- **Graph lifecycle.** The first successful graph-mode `plan()` freezes the backend and every semantic argument,
  staging into the reserved storage is transactional, and an inferred capacity is published only with a successful
  plan (`PA/_controller.py:762-812`, `PA/_graph.py:382-425`). A graph instance is re-planned by calling `plan()` again
  with the same arguments: the class has no other re-plan method.
- **Rows and plan cost.** `kv_len == 0` is a legal padding row (vLLM's graph padding) and so is `q_len == 0`; SGLang's
  fill value 1 is an ordinary live row. With both host mirrors, metadata construction and `plan()` read nothing back
  from the device and upload from pinned memory only (`test_warm_plan_uploads_from_pinned_memory_only` in
  `T/test_paged_attention_prototype.py`); by the code, an eager cuDNN plan adds five small kernels for its own table
  (`PA/_backends/cudnn_backend.py:276-283`), not re-measured.

Library-side, open (details in the notes; the missing axes are the "reason" column above):

- **Stream rule (lifted for cross-stream re-plans).** `plan()` still raises while the current stream is capturing, as
  does `run()` of an instance that is not in graph mode. A re-plan on another stream than the previous graph-mode plan
  now orders itself after the previous stream with a non-blocking `stream.wait_stream(gb.stream)` before staging and
  rebinds `gb.stream` (`PA/_controller.py`), so capturing on a dedicated stream and re-planning / replaying on the
  serving stream works without extra stream plumbing in either engine. Each re-plan and its `graph.replay()` still belong
  on one stream (or the caller orders them).
- **Plan-time axes.** `causal`, `window_left`, `logits_soft_cap`, sinks and the head count are fixed by `plan()`, one
  instance per distinct combination, where the engines pass them per layer or per request. `resolve_paged_attention`
  and `workspace_requirements` take the flags under `plan()`'s names (`lse_mode=`, `use_sinks=`), so one dict serves
  the three calls; only the mask differs, declared as `use_custom_mask=<bool>` there and passed as
  `custom_mask=<tensor>` to `plan()`.
- **`auto` on a graph bucket** freezes the backend ranked on the capacity's bounds and the first planned batch, which
  in vLLM is the capture dummy: name the backend per bucket.

Engine-side, to carry in the real PRs (no shared block can be deleted: each migrated call site keeps its legacy branch):

- **vLLM.** A runner-set flag and bucket key telling `build()` that a FULL graph captures or replays the batch; without
  it such a batch reaches the eager instance, whose `run()` raises `RuntimeError` when the FULL graph is captured. Exact
  host lengths on every `build()` with a prefill row, which the all-trtllm path skips today (one `seq_lens.cpu()` unless
  there are no speculative tokens and an upper bound is passed); the mirrors are trusted, not compared. One
  `(window_left, soft cap, sinks)` per KV-cache group; `sm_scale` and the K / V scales stay per layer in `run()`.
  `needs_native_paged_prefill` must exclude the unified branch. Batch-invariant mode is not reachable today (vLLM
  rejects its FlashInfer backend when `VLLM_BATCH_INVARIANT` is set); if the engine declares it, pass `disable_split_kv`
  alone (with `fixed_split_size` it is a `ValueError`) and expect fa2 on every architecture. Packaging: a FlashInfer
  build with this package, matching kernel packages or a JIT toolchain in the image, `nvidia-cudnn-frontend>=1.32.0`.
- **SGLang.** An import probe and an init-time test: one head count across layers, no soft cap, no layer window. Every
  call site branches on the object type, because `self.prefill_wrappers_paged` stays for the CP plan, the ragged path
  and the MiniCPM adapter. `extend_seq_lens_cpu` is threaded to the plan site; the device lengths and `seq_lens_cpu` are
  int64 and need int32 casts; a mirror is passed only when it is live; the 3-D pools become 4-D views.
  `fast_prefill_plan` has no counterpart: a unified verify bucket skips its install and calls `plan()` on every replay;
  the function stays for DRAFT_EXTEND_V2 and the opt-in EAGLE branch. Graph buckets need section 3 of the note: a
  widened host mirror for verify fill rows, one instance and a bucket key per
  `full`-graph bucket, a `flat_capacity` that covers the 256 spare ids (or a sliced id list), zero-padded
  `extend_seq_lens_cpu`. `TRTLLMHAAttnBackend` needs layer groups derived at init, host mirrors from the extend lists
  and a `q`-shaped output with `run()` on `q[:total]`.

Both engines: pass the workspace the engine already shares with its legacy wrappers. The buffer is required and
caller-owned: `PagedAttention(workspace_buffer, *, graph_capacity=None, use_cuda_graph=False)` takes a contiguous 1-D
uint8 or int8 tensor, runs on its device and allocates none of its own; instances sharing a buffer must not run
concurrently on different streams. The static method `PagedAttention.workspace_requirements(capacity, *, device=None,
num_qo_heads, num_kv_heads, head_dim_qk, q_data_type, kv_layout, causal, ..., use_cuda_graph=True, backend="auto") ->
int` bounds a bucket's need: a conservative upper bound in bytes on what the resolvable backends' planners carve out of
the buffer for any plan within the `GraphCapacity`, not counting each instance's reserved metadata storage, the
generated-FA wrapper's own 8 MiB int workspace, or a masked instance's packed-mask storage.
