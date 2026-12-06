# SGLang: paged prefill via the unified API

Targets: `python/sglang/srt/layers/attention/flashinfer_backend.py` (`FlashInferAttnBackend`, anchors `:N`) and
`.../attention/trtllm_mha_backend.py` (`TRTLLMHAAttnBackend`, anchors `T:N`); other engine paths are relative to
`python/sglang/srt/`. Engine commit: SGLang `144bcf56cf`, commit date 2026-11-27; every anchor was opened there.
FlashInfer pins in the engine: `flashinfer_python[cu13]==0.7.4` (`python/pyproject.toml:40`),
`ARG FLASHINFER_VERSION=0.7.4` (`docker/Dockerfile:28`, `docker/Dockerfile.cu134:45`), `flashinfer-python==0.2.6+musa`
(`python/pyproject_other.toml:202`); the start-up minimum of 0.7.4 (`entrypoints/engine.py:2001-2014`) is checked only
when `flashinfer` is a resolved prefill or decode attention backend (or a DSA top-k backend) and
`SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK` is unset, so not for `--attention-backend trtllm_mha` (P4). Library: this tree
(`version.txt` 0.7.5). `PagedAttention`, `PagedAttentionMetadata`, `GraphCapacity` and `resolve_paged_attention`
(imported from `flashinfer.prefill`) are experimental, are not on `main` and are in no FlashInfer release: adoption
needs a FlashInfer build that contains them, and the engine keeps the legacy path behind an import probe
(section 1). The 0.7.4 wheel was not inspected; what this note says about the
legacy API is read from this tree (not verified against 0.7.4). Signatures: `flashinfer/_paged_attention.py`. Contract
and limits: `../README.md`.

## Scope

`FlashInferAttnBackend` passes page size `1`, flat token ids and `"NHD"` to wrappers pinned to `"fa2"` (`:373`,
`:595-608`, `:2607-2626`); here that is `PagedAttentionMetadata.csr(..., page_size=1)`. At page size 1 the capability
table excludes cuDNN, trtllm-gen and cake (they read a dense block table, not derived below page size 8), leaving fa2
and, on SM90, fa3; `backend="fa2"` keeps today's kernel.

| id | path that can move | plan / run | mode |
| --- | --- | --- | --- |
| P1 | paged-only EXTEND / MIXED: `use_ragged` is always `False` because the model is multimodal, deterministic mode is on or `SGLANG_FLASHINFER_USE_PAGED` is set (`:1188-1203`). The same `else` branch (`:1184-1238`) serves every mode that is neither decode / idle (`:1149`) nor TARGET_VERIFY (`:1165`): eager DRAFT_EXTEND_V2, DLLM_EXTEND and TC-piecewise forwards (`:1200`; whether their attention call runs outside every captured piece was not verified) stay on the legacy call. Under the breakable prefill graph, the default on CUDA, the EXTEND attention call is an eager break by reading (`layers/radix_attention.py:150-190`, `:208`; not run) | `:1215-1231`, `:2607-2626` / `:1618-1632` | eager |
| P2 | zigzag context-parallel prefill (gate `:638-668`) | `:711-725` / `:1538-1549` | eager |
| P3 | CUDA-graph buckets without a custom mask: TARGET_VERIFY under the condition of `:1000-1024` (DFLASH), plain EXTEND under the `full` prefill graph (`:958-976`, `:1402-1466`) | `:2607-2626` / `:1618-1632` | one instance per bucket, with the engine work of section 3 |
| P4 | `TRTLLMHAAttnBackend`, SM100 prefill call `flashinfer.prefill.trtllm_batch_context_with_kv_cache` for EXTEND / MIXED without CP, as `PagedAttentionMetadata.dense(...)` with `backend="trtllm-gen"` (the same kernel) | `T:1479-1509` / `T:2116-2156`, `T:2186-2222` | eager |

The predicate has an engine side (section 1 for P1-P3, section 4 for P4) and a library side, which
`resolve_paged_attention(...)` carries by raising `PagedAttentionUnsupportedError` (a `ValueError` subclass;
argument and contract errors stay plain `ValueError`) unless:
- `backend="fa2"`, flat form: compute-capability major is 8, 9, 10 or 12; q is fp16 or bf16; KV has q's dtype or is
  fp8 e4m3 / e5m2; `(head_dim_qk, head_dim_vo)` is (64, 64), (128, 128), (256, 256) or (512, 512); not `causal=False`
  with `window_left >= 0`; `num_qo_heads % num_kv_heads == 0`;
- `backend="trtllm-gen"`, dense form: SM10x; q is fp16 or bf16 and KV has q's dtype, or q and KV are fp8 e4m3 with
  `output_dtype` (bf16, fp16 or e4m3) named; head dims (64, 64) or (128, 128);
  page size one of 16 ... 1024; no soft cap; not non-causal with a window (the legacy function raises there too,
  `flashinfer/prefill.py:9550`).

Per batch the engine still guarantees: on `trtllm-gen` (P4) causal rows have `q_len <= kv_len` or `kv_len == 0`
(declined in preflight otherwise; `fa2` accepts causal `q_len > kv_len` for `0 < kv_len < 16`, ledger M25, and
`fa3` without sinks accepts any `q_len > kv_len > 0`, writing `(0, -inf)` for fully-masked rows when
`use_sinks=False`); the host mirrors describe every row, graph fill rows included (they are trusted,
`_planning.py:111-113`);
the batch has a query token (`_planning.py:311-315`; whether a CP rank can be empty was not traced); a graph
instance gets a custom mask on every plan or on none (P3 passes none); `q` carries the planned head count.

## 1. Init (P1-P3)

```python
 # module level, under `if is_flashinfer_available():` (:89-98); this file imports names, not the module
+    try:
+        from flashinfer.prefill import (
+            GraphCapacity, PagedAttention, PagedAttentionMetadata,
+            PagedAttentionUnsupportedError, resolve_paged_attention)
+    except ImportError:       # a FlashInfer build without the API
+        PagedAttention = ()   # falsy, and isinstance(x, ()) is False at every call site below
def _resolve_unified_prefill(self, model_runner):   # (eager, graph) Resolutions; None keeps the legacy path
    from sglang.srt.layers.radix_attention import RadixAttention   # TYPE_CHECKING-only in this file (:77-78)
    upd, cfg = self.indices_updater_prefill, model_runner.model_config
    layers = [m for m in model_runner.model.modules() if isinstance(m, RadixAttention)]  # as T:380-383
    if (not PagedAttention
            or self.enable_mis or self.dispatch_reason is not None   # :386 multi-item scoring; :451-459 two wrappers
            or self.prefill_uses_dequant_workspace                   # :407, not assessed
            or any(m.is_cross_attention or m.attn_type == AttentionType.ENCODER_ONLY for m in layers)
            or any((m.logit_cap or 0) > 0 or m.sliding_window_size >= 0 for m in layers)   # see Costs
            or len({m.tp_q_head_num for m in layers}) != 1
            or layers[0].tp_q_head_num != upd.num_qo_heads):         # :2098-2104 plans the maximum head count
        return None
    self.prefill_plan_args = dict(                               # every plan() passes exactly these
        num_qo_heads=upd.num_qo_heads, num_kv_heads=upd.num_kv_heads, head_dim_qk=upd.head_dim,
        head_dim_vo=cfg.v_head_dim, q_data_type=upd.q_data_type, kv_data_type=upd.data_type, kv_layout="NHD",
        causal=True)                                             # no window, no soft cap: the defaults
    resolve = partial(resolve_paged_attention, device=self.workspace_buffer.device, page_size=1, lse_mode="none",
                      kv_input_form="page_indices", backend=self.prefill_backend, **self.prefill_plan_args)  # "fa2"
    try:                      # the error message carries the reason per backend
        return (resolve(fixed_split_size=self.prefill_split_tile_size),   # None unless deterministic (:479-486)
                resolve())    # for graph plans: a graph instance rejects fixed_split_size
    except PagedAttentionUnsupportedError:
        return None
 # FlashInferAttnBackend.__init__, after the updaters (:619-623). A skip_prefill backend has no updater (:619-622):
 # one FlashInferAttnBackend(skip_prefill=True) per multi-step draft step (:2720-2731); T:259-265 forwards the flag
+res = None if skip_prefill else self._resolve_unified_prefill(model_runner)
+self.prefill_resolution, self.prefill_resolution_graph = res or (None, None)
+self.prefill_unified = PagedAttention(self.workspace_buffer) if res else None   # eager, P1; workspace of :499-514
```

`self.prefill_wrappers_paged` (`:595-601`) stays as built and every call site branches on the object: `PagedAttention`
has none of `begin_forward`, `forward`, `forward_return_lse`, `is_cuda_graph_enabled`, `_custom_mask_buf`,
`_window_left`, which `_init_forward_metadata_cp` (`:709-725`), the cached-prefix half of the ragged path
(`:1686-1696`) and the MiniCPM adapter (What stays) still use on that list. The workspace argument is required.
`causal` and the head count are per-layer run-time arguments today (`:1618-1628`), plan-time here, hence the
uniformity test. A soft cap and a layer window are plan-time here too; a model with either stays on the legacy path:
no unified plan reproduces what the legacy paged call returns for a windowed layer, and the cap is ignored by every
legacy call (Costs).

## 2. Per step: metadata and plan (P1, P2); per layer: run (P1-P3)

```python
 # init_forward_metadata, else branch, once use_ragged is known (:1188-1203). paged goes to PrefillMetadata and, as
 # prefill_wrappers, to indices_updater_prefill.update() (:1215-1231), which also gets the new parameter
 # extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu, threaded through update_single_wrapper (:2152-2201)
+unified = (self.prefill_unified is not None and not use_ragged and not is_in_tc_piecewise_cuda_graph()
+           and forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed()   # EXTEND / MIXED only
+           and forward_batch.seq_lens_cpu is not None)    # no live KV mirror: keep the legacy call
+paged = [self.prefill_unified] if unified else self.prefill_wrappers_paged
 # P2, _init_forward_metadata_cp (:709-725): an instance of its own, stored where cp_wrapper is (:726-731), planned
 # from the host lists (:674-677) and int32 device tensors (:680-704) it holds, with prefill_plan_args,
 # fixed_split_size=self.prefill_split_tile_size (as :724) and backend=self.prefill_resolution; the CP run's
 # hard-coded causal=True, window_left=-1 (:1543-1545) are the planned values; its closure (:1537-1549) makes the
 # run() call below
 # FlashInferIndicesUpdaterPrefill.call_begin_forward, spec_info is None (:2438-2475)
             kv_indptr[1 : bs + 1] = torch.cumsum(paged_kernel_lens, dim=0)   # :2452 stays: the gather reads it
+        if isinstance(wrapper_paged, PagedAttention):   # placed before :2531
+            qo_indptr_cpu = torch.zeros(bs + 1, dtype=torch.int32)
+            qo_indptr_cpu[1:] = torch.tensor(extend_seq_lens_cpu).cumsum(0)
+            md = PagedAttentionMetadata.csr(
+                qo_indptr, paged_kernel_lens.to(torch.int32),   # int32 buffer slice (:2472-2473); int64 seq_lens
+                kv_indices,                                     # over-allocated by 256 (:2458-2462): accepted
+                page_size=1, max_q_len=max(extend_seq_lens_cpu), max_kv_len=int(seq_lens_cpu.max()),
+                qo_indptr_cpu=qo_indptr_cpu, kv_seq_lens_cpu=seq_lens_cpu.to(torch.int32))   # int64 in the engine
+            wrapper_paged.plan(md, **self.attn_backend.prefill_plan_args, fixed_split_size=fixed_split_size,
+                               backend=self.attn_backend.prefill_resolution)
+            return
 # forward_extend, paged branch (:1618-1632), P1-P3; kv_cache from :1598 is two 3-D (slots, heads, dim) buffers
+            if isinstance(prefill_wrapper_paged, PagedAttention):   # else: the legacy forward() (:1622-1632)
+                o, _ = prefill_wrapper_paged.run(                      # eager: q.shape[0] == qo_indptr[-1]
+                    q.view(-1, layer.tp_q_head_num, layer.head_dim),
+                    (kv_cache[0].unsqueeze(1), kv_cache[1].unsqueeze(1)),  # NHD (slots, 1, heads, dim); 3-D rejected
+                    sm_scale=layer.scaling,                                # per layer; one plan serves all layers
+                    k_scale=layer.k_scale_float, v_scale=layer.v_scale_float)   # host floats; None means 1.0
```

The plan branch returns before `:2531-2556`, which read `wrapper_paged.is_cuda_graph_enabled` and `_custom_mask_buf`
(spec batch without a mask, `:2534-2538`) and `wrapper_paged.begin_forward` (every call, `:2553-2556`). Device tensors
and mirrors must be int32 (`seq_lens` and `seq_lens_cpu` are int64, `managers/schedule_batch.py:2346-2349`). With both
mirrors the constructor and `plan()` issue no device-to-host copy (the legacy `plan()` copies `qo_indptr` to the host
on every call, `flashinfer/prefill.py:4169`). Mirrors are trusted, not compared with the device tensors, and the
engine documents a stale `seq_lens_cpu` for GPU-only batches (`T:1576`): pass a mirror only when it is live. A batch
without `seq_lens_cpu` keeps the legacy call (`merge_batch` drops it when either side lacks it,
`managers/schedule_batch.py:3496-3497`; `gpu_only` batches: What stays).

## 3. CUDA graph: capture and per-step re-plan (P3)

There is no `update()` method: a graph instance is re-planned by calling `plan()` again, same arguments.

```python
 # _prepare_cuda_graph_metadata, verify branch (:1483-1495), for a batch under the condition of :1000-1024
 # with prefill_resolution_graph set; _create_prefill_wrappers (:1327-1356) stays for every other batch
+cap = GraphCapacity(batch_size=bs, total_q_tokens=num_tokens,   # rows of the bucket's q buffer (:903)
+                    max_q_len=num_tokens // bs, max_kv_len=self.max_kv_len,   # per-request width; row width (:377)
+                    page_size=1, kv_input_form="page_indices", flat_capacity=bs * self.max_kv_len)
+self.prefill_cuda_graph_metadata[bs] = [PagedAttention(self.workspace_buffer, graph_capacity=cap)]
 # call_begin_forward, spec branch, after generate_attn_arg_prefill (:2480-2490) and before :2531;
 # num_fill_rows is a new parameter: bs under in_capture, fb_view.num_padding on a replay
+        if isinstance(wrapper_paged, PagedAttention):
+            n = spec_info.num_tokens_per_req
+            kv_cpu = seq_lens_cpu.to(torch.int32)   # a copy (the slot is int64); None is not handled, as at :2558-2560
+            kv_cpu[bs - num_fill_rows:] += n        # fill rows: host 1, device 1 + draft
+            md = PagedAttentionMetadata.csr(
+                qo_indptr, kv_indptr[1:] - kv_indptr[:-1],   # from :2480-2490
+                kv_indices[: int(kv_cpu.sum())],             # the list carries spare ids (table, re-plan)
+                page_size=1, max_q_len=n, max_kv_len=int(kv_cpu.max()), kv_seq_lens_cpu=kv_cpu,
+                qo_indptr_cpu=torch.arange(0, (bs + 1) * n, step=n, dtype=torch.int32))   # as :2571-2577
+            wrapper_paged.plan(md, **self.attn_backend.prefill_plan_args,
+                               backend=self.attn_backend.prefill_resolution_graph)
+            return
```

Rules and the engine work P3 needs beyond these diffs (engine side read, not run; none of that work is sketched):

| item | engine today | library rule | required |
| --- | --- | --- | --- |
| streams | the capture pass makes the named stream `cuda_graph_capture` current (`distributed/parallel_state.py:676-680`, `model_executor/runner_utils/pool.py:38`, `:118-124`); the capture-time `init_forward_metadata_out_graph(..., in_capture=True)`, which creates the instance and issues its first plan (`:902-904`), runs inside it (`model_executor/runner/decode_cuda_graph_runner.py:1395-1404`, `:1498`; `model_executor/runner/prefill_cuda_graph_runner.py:1872-1878`, `:2034-2038`). Replay-time metadata calls (`decode_cuda_graph_runner.py:1950`, `prefill_cuda_graph_runner.py:1437`) run on the serving thread's stream (`managers/scheduler.py:2202`, `:5583`) and the replay does not switch streams (`model_executor/runner_backend/full_cuda_graph_backend.py:248-264`) | a re-plan on another stream than the previous graph-mode plan orders itself after the previous stream via a non-blocking `stream.wait_stream(gb.stream)` before staging and rebinds `gb.stream` (`PA/_controller.py`), so capturing on `cuda_graph_capture` and re-planning / replaying on the serving stream works directly | none: keep each re-plan and its `graph.replay()` on the serving stream |
| verify: fill-row mirror | `seq_lens_cpu` carries prefix + draft for live rows only (`:1011-1017`, `speculative/dflash_worker_v2.py:3582-3583`). Fill rows (every row at capture, the rows past the live batch on a padded replay) hold the fill value 1 in `seq_lens` and `seq_lens_cpu` (`:1516-1517`, `model_executor/cuda_graph_buffer_registry.py:656-672`, `decode_cuda_graph_runner.py:1385-1386`, `:221-233`), and the device length of every row is widened by the verify width (`speculative/dflash_info.py:184-186`): a fill row has `q_len = draft`, device `kv_len = 1 + draft`, host 1 | mirrors are trusted without a device read-back (`_planning.py:111-113`): on `fa2`, `q_len = draft > kv_len = 1` is accepted (writing `(0, -inf)` for the `draft - 1` fully-masked rows), but passing the unwidened `seq_lens_cpu` still plans fill rows from the shorter host length `1` instead of the device length `1 + draft` | the widened mirror of the sketch (`num_padding`, `decode_cuda_graph_runner.py:233`); or fill rows with `kv_len == 0` on both sides; or no KV mirror, at one device-to-host copy per plan (what the `fast_prefill_plan` install removes, `:1017-1020`) |
| `full` graph: instances | one wrapper set for all `num_tokens` buckets (`:631-636`, `:1505-1512`); `num_tokens` exists only under `in_capture` (`:902-904`) and the replay passes one list (`:958-976`) | the smallest `q` row count a `run()` has seen bounds every later batch of that instance | one instance per bucket (`batch_size=num_slots`, `max_q_len=total_q_tokens=num_tokens`), on the dedicated workspace these wrappers use today (`:1433-1435`, `:1456`), and a bucket key at replay |
| `full` graph: `flat_capacity` | `kv_indices` has `paged_kernel_lens_sum + 256` entries on the `spec_info is None` path (`:2458-2462`); the engine sizes its own buffer `num_slots * self.max_kv_len + 256` (`:1444-1451`) | a graph instance rejects `len(kv_page_indices) > flat_capacity` (`_graph.py:321-327`) | `flat_capacity = num_slots * self.max_kv_len + 256`, or pass `kv_indices[:paged_kernel_lens_sum]` |
| `full` graph: host lists | the replay view pads `seq_lens`, `seq_lens_cpu`, `extend_seq_lens` and `extend_prefix_lens` to the slot count and leaves `extend_seq_lens_cpu` at the real batch size (`prefill_cuda_graph_runner.py:1415-1437`); the slot count is `full_prefill_max_req` (`prefill_cuda_graph_runner.py:590-592`), not 1 as the comment at `:631-633` says; unused slots have zero lengths (`prefill_cuda_graph_runner.py:2346-2358`) | the mirrors describe every row; `q_len == 0`, `kv_len == 0` rows are legal | pad `extend_seq_lens_cpu` with zeros before building the section 2 `qo_indptr_cpu` |
| frozen contract | these plans pass no split control today (`:920-931`, `:966-976`) | the first successful plan freezes the backend and every semantic argument (`ValueError` on a change); a graph instance rejects `fixed_split_size` | plan with `prefill_resolution_graph` and the same arguments every time |
| re-plan | each replay re-plans its bucket; `max_kv_len` above is the `req_to_token` row width, assumed to bound `kv_len`. The verify path's `len(kv_indices)` is the host length sum plus `draft * bs` (`speculative/dflash_info.py:195-199`), and the worker has already widened that sum for the live rows (`speculative/dflash_worker_v2.py:3582-3584`, `model_executor/forward_batch_info.py:1047`), so on a live replay the list is `raw_bs * draft` longer than `sum(kv_len)`: the sketch passes the exact slice (read, not run) | it must fit the capacity (batch size, paging form, page size exactly; total query tokens, both maxes, `len(kv_indices)` at most the capacity's). A rejection raised before the backend's own plan (causal envelope, capacity, frozen contract, fixed split, custom mask) leaves the previous plan replaying; a failure inside the fa2 wrapper's plan may leave wrapper-internal state moved (`_controller.py:13-19`; its reserved buffers, `_backends/fa_backend.py:290-305`, are outside the controller's snapshot) and was not provoked | none |
| plan during capture | the metadata glue graph exists only in the decode runner, is opt-in and is forced off for the DFlash family (`decode_cuda_graph_runner.py:630-641`); its backend-declared variants need `glue_target_verify_metadata()` / `glue_draft_metadata()` to return an empty string, which this backend does not (`layers/attention/base_attn_backend.py:182-190`); the prefill runner has none | `plan()` raises `RuntimeError` while the current stream is capturing | none: neither bucket can reach a captured metadata call |
| variants of one `bs` | adaptive-spec and other variants captured for one `bs` share a wrapper set (`:1475-1476`) | one frozen contract and one capacity per instance | not traced |

## 4. `TRTLLMHAAttnBackend`: SM100 context call (P4)

```python
unified_ctx = (                              # at init; the CUDA-graph modes (T:1278-1296) stay on the decode kernel
    hasattr(flashinfer.prefill, "PagedAttention")
    and not self.use_fmha_v2                 # T:417, SM90 / SM120 run trtllm_fmha_v2_prefill
    and self.data_type == self.q_data_type   # T:302-303; FP8 KV casts Q to FP8 (T:1951-1956), last table
    and not self.uses_trtllm_gen_native_fp4  # T:318, kv_cache_sf
    and not envs.SGLANG_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR.get())  # T:2151
unified_batch = (unified_ctx                 # per batch, in init_forward_metadata and forward_extend
    and forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed()  # EXTEND / MIXED (forward_mode.py:85-90)
    and not is_in_tc_piecewise_cuda_graph()  # as section 2; not imported in T: today
    and not is_cp_active(forward_batch))     # T:1893; the CP launch is a synthetic 2 x batch layout
 # init_forward_metadata, else branch (T:1479-1509), after the page table (T:1511-1550), when unified_batch
+ext = forward_batch.extend_seq_lens_cpu
+pre = forward_batch.extend_prefix_lens_cpu or [0] * len(ext)   # None is possible (T:1498-1507)
+qo_cpu = torch.zeros(batch_size + 1, dtype=torch.int32)
+qo_cpu[1:] = torch.tensor(ext).cumsum(0)
+metadata.unified = flashinfer.prefill.PagedAttentionMetadata.dense(   # T: binds the module only (T:76)
+    metadata.cu_seqlens_q, metadata.cache_seqlens_int32, metadata.page_table,
+    page_size=self.page_size, max_q_len=metadata.max_seq_len_q,
+    max_kv_len=metadata.page_table.shape[1] * self.page_size, qo_indptr_cpu=qo_cpu,
+    kv_seq_lens_cpu=torch.tensor([p + e for p, e in zip(pre, ext)], dtype=torch.int32))
+attn.plan(metadata.unified, **plan_args, backend=resolution)   # one per layer group
 # forward_extend, non-CP branch (T:2168-2222), when unified_batch; else the legacy code, unchanged
+out = forward_batch._attn_output                                # T:2169
+out = torch.empty_like(q) if out is None else out.view_as(q)    # the legacy branches return q.shape[0] rows
+total = sum(forward_batch.extend_seq_lens_cpu)                  # q may be DP-padded (T:2198)
+attn.run(q[:total], kv_cache, out=out[:total],                  # HND views of T:1967-1992, kv_layout="HND"
+         sm_scale=layer.scaling, sinks=attention_sink)
+o = out                                                         # rows past total stay unwritten
```

| topic | rule |
| --- | --- |
| output rows | `run()` returns the rows of the `q` it is given, so the result goes into a `q`-shaped buffer, as both legacy branches return (`T:2183-2185`, `T:2215-2222`). `RadixAttention` narrows a DP-padded extend batch to its real rows when the real count is known (`layers/radix_attention.py:191-203`, `layers/attention/graph_utils.py:163-179`); which configurations still pass a padded `q` was not traced, and P1 rejects such a `q` (`_controller.py:1004-1005`) |
| layer groups | one group per combination of page table (full or SWA, `T:750-758`), `window_left` (`T:2149`), `causal` (`T:2155`) and `use_sinks` (a per-call kwarg today, `T:1995`: the groups have to be derived at init; not sketched). Each group needs its own Resolution and instance; metadata is one object per page table (full, SWA), shared by the groups that read it (derived forms are cached per need set, `_contracts.py:492-495`, `:602-633`) |
| flag names | `resolve_paged_attention`, `plan` and `workspace_requirements` take `use_sinks=` and `lse_mode=` under the same names (`flashinfer/_paged_attention.py:201-225`, `:522-542`, `:406-427`), so the dict of section 1 may carry them; the mask is `use_custom_mask=<bool>` in resolve and `workspace_requirements` and `custom_mask=<tensor>` in `plan`. A `use_sinks=True` plan needs a Resolution resolved with `use_sinks=True` (`ValueError` otherwise); `run(sinks=...)` is required exactly when the plan declared `use_sinks=True` |
| mirrors | this backend opted out of `seq_lens_cpu` (`T:218`), so the KV mirror comes from the two host lists. What `unified_batch` excludes is under What stays |
| prefill graph modes | `T:` has no TC-piecewise test today; the sketch adds the one section 2 uses. Whether this backend's EXTEND attention call can run inside a captured piece under the breakable prefill graph was not traced; `plan()` raises under capture, and so does `run()` of an eager instance, which the P4 instances are (as `self.prefill_unified` of sections 1 and 2 is) |

## What the engine can delete, and what it cannot

Can delete: no shared block. Every migrated call site gains a branch and keeps its legacy branch, which the kept paths
and every predicate-false configuration still execute. A unified branch only stops passing the per-layer `causal` /
`window_left` / `logits_soft_cap` arguments (`:1625-1628`) and `kv_last_page_len` (`:2611`), and a unified verify
bucket skips the `fast_prefill_plan` install (`:1000-1024`).

| cannot delete | still executed by |
| --- | --- |
| `self.prefill_wrappers_paged` (`:595-601`) and the legacy calls on it | the CP plan, the ragged path, the MiniCPM adapter (section 1) and every batch the section 2 branch leaves out |
| host-kwargs block `:2546-2588` | the two kept `fast_prefill_plan` users (DRAFT_EXTEND_V2 `:986-998`, opt-in EAGLE `:1026-1040`); it holds EAGLE-only lines (`:2565-2570`, `:2587-2588`) |
| `fast_prefill_plan` (`:210-353`); `_create_prefill_wrappers` (`:1327-1356`) | the same two users; the masked EAGLE verify and DLLM_EXTEND (`:1491`), DRAFT_EXTEND_V2 (`:1500`) |
| split-KV workspace formula (`:181-187`, `:1358-1400`) | the dedicated workspace of two-wrapper models (`:1436-1466`) and of every model whose resolution is `None`. A unified bucket can use `PagedAttention.workspace_requirements(cap, ...)`; the engine formula before its margin is that bound times the GQA group size (`:1397` against `_backends/fa_backend.py:221`; computed on SM100 with this tree for groups 1, 2, 4 and 8; by the source at the 0.7.4 version-bump commit, `include/flashinfer/attention/scheduler.cuh:868-896`, identical to this tree, the planner allocates the library's bound; the wheel was not run) |
| read of `_window_left` (`:1565-1568`) | the SLIDING_WINDOW dispatch |
| `_trtllm_context_attn` (`T:2116-2156`); mixed-tail bookkeeping (`T:1487-1497`, `T:2172-2213`) | the CP launch (`T:2158-2167`) and every predicate-false configuration; the branch FP8 e4m3 KV on SM100 takes (`T:2176-2182`) |
| `kv_indptr` cumsum (`:2452`) | `pack_read_stream`, which reads it (`:2463-2471`) |
| legacy imports (`:89-98`), the `"fa2"` pin (`:373`, now the `backend=` of the Resolution), workspace buffers, `should_use_tensor_core` (`:2999-3044`), ragged / decode / verify wrappers (`:578-616`), the engine's index gather and page-table kernels | every kept path |

## Costs that remain on a migrated path

| cost | detail | measured |
| --- | --- | --- |
| no decode-kernel adapter; planner hints not forwarded | next section; `uniform_q_len` (`:2601-2605`) and `fixed_uniform_q_len` are not passed on, the SM90 fp8-KV verify kernel is unreachable, a graph plan sizes its query tile from the capacity | not measured |
| reserved graph storage per bucket | `flat_capacity` int32 page ids twice (`_graph.py:234`, `_backends/fa_backend.py:303`), `8 * flat_capacity` bytes per instance, where SGLang shares one `cuda_graph_kv_indices` across all buckets (`:1253-1257`, `:1351`). Each fa2 instance also holds the legacy wrapper's 8 MiB device int workspace and its 8 MiB pinned host mirror (`flashinfer/prefill.py:3401-3409`; one wrapper, built by the first plan, since a graph instance's plans are all of one kind): the verify buckets pay this today (one wrapper per `bs`, `:1489-1492`), the `full` prefill graph does not (one shared wrapper set), so one instance per bucket adds it per `num_tokens` bucket. A masked bucket also holds its packed mask, one bit per mask position its capacity admits (1 MiB for 64 requests of 4 query tokens over 32768-token contexts at page size 1) | from the code; not measured |
| graph re-plan copies | a snapshot and a staging copy of the passed page ids (`_graph.py:401-405`), then the fa wrapper copies its whole reserved buffer (`flashinfer/prefill.py:4447`), where `fast_prefill_plan` copies the live length once (`:290-293`) | from the code; not measured |
| rows with `kv_len == 0`; causal rows with `q_len > kv_len > 0` | on `fa2` / `fa3` with `use_sinks=False`, `kv_len == 0` rows write `(0, -inf)` by contract, and causal `q_len > kv_len > 0` rows are accepted (`fa2` for `kv_len < 16`, ledger M25; `fa3` without sinks), writing `(0, -inf)` for the fully-masked leading rows. On `trtllm-gen` (P4), `kv_len == 0` output and LSE remain unspecified (never read them) and causal `q_len > kv_len > 0` is declined in preflight (`_planning.py`) | contract, not a timing |
| one device-to-host copy at metadata construction when a mirror is missing | `_contracts.py:628-636`; zero-sync with both mirrors is machine-checked on synthetic data, not in the engine | not measured |
| soft cap and layer window: why section 1 leaves such models on the legacy path | Both are plan-time here. The legacy plan call passes no `logits_soft_cap` and, without a window read (`:2593-2599`), no `window_left` (`:2607-2626`, `:711-725`); the engine passes the per-layer values at `forward()` only (`:1627-1628`, `:1545-1546`). In this tree's legacy wrapper the kernel variant is compiled from the plan arguments (`flashinfer/prefill.py:4660-4661`); `forward()` stores the run-time values (`flashinfer/prefill.py:5014-5022`) and `run()` passes them to the kernel. Soft cap: inert today, the transform is compiled out (`include/flashinfer/attention/variants.cuh:72-74`); `forward(logits_soft_cap=0.5)` on a plan without a cap changed the output by 0.0, on the paged wrapper and on the two paths that stay legacy: decode (`:1765-1773`, plans `:2051-2071`, `:2074-2089`; tensor cores on and off) and ragged prefill (`:1658-1666` measured; the `forward_return_lse` pair `:1677-1696` by reading; plan `:2494-2504`). Window (the CP run passes -1, `:1545`): not inert. The per-element window mask is compiled out (`variants.cuh:88-89`), but the fa2 kernel uses the run-time value unconditionally (`variants.cuh:64`): each query tile's KV range starts at the window of the tile's first query (`include/flashinfer/attention/prefill.cuh:4379-4380`), and under split KV the partial rows are strided by a chunk count computed from it (`prefill.cuh:4892-4893`) while the merge layout was planned without it (`include/flashinfer/attention/scheduler.cuh:628-633`, `:674-676`). A layer window that reaches only `forward()` (`:1562-1572`) therefore gives neither full attention nor the exact window today: with `window_left=16`, q 40 / 8 over KV 440 / 45, max abs diff 1.35 / 1.46 from the wrapper's own no-window output and 1.81 / 2.02 from the exact-window reference (two runs, different random data); without split KV the output matches the tile-granular trim to about 5e-3, the bf16 noise level (five single-request shapes, four of them with `disable_split_kv=True`), and those four under the default plan, which splits them, match no reference (NaN in two). A unified plan given the cap and the window applies both exactly (each matched its reference), which no legacy path of such a model does: the decode call passes the cap at `forward()` only and no window (`:1765-1773`, single-wrapper update `:1840-1866`), and stays legacy. The plan section 1 builds has neither: it ignores the cap as every legacy call does, and runs a windowed layer as full attention, which by reading is what decode computes but not what the legacy paged prefill returns today. Section 1 therefore keeps such models on the legacy path: for the window because no unified plan reproduces today's output (prefill and decode of such a model already differ on the legacy path), for the cap so that no model is moved while its cap is ignored or applied in one path only. By reading, the clause concerns a model with `logit_cap > 0` (by a grep of `models/*.py`, Grok is the only one without a sliding-window dispatch, `models/grok.py:426-435`) and one with dispatch `None` and a non-negative window on any layer (`models/iquest_loopcoder.py:184-207` gives `loop_window_size` to every loop >= 1 layer and has neither the hook nor a hybrid-SWA route; `models/commandr.py:207-219` gets the sliding-window dispatch through the mixed `layer_types` rule, `configs/model_config.py:2976-3002`, unless hybrid SWA memory is disabled; dispatch is set at `model_executor/model_runner_components/load_model_utils.py:213-226`; served configurations were not inspected). Moving such a model needs the engine to pass the cap to every legacy plan and to give a windowed model the sliding-window dispatch in the same change, which changes the model's output | soft cap and window: measured on synthetic tensors with the legacy wrappers (this tree, SM100, bf16, 8/2 heads, head dim 128, cuDNN 9.25 container; not a timing); the decode window statement is read, not measured; not verified against the 0.7.4 wheel; no SGLang code run |
| per-step int32 casts; host time of `plan()` and `run()` against the legacy wrapper at page size 1 | no number exists | not measured |
| validation coverage | the numbers quoted in `../README.md` are from B200 / GB200 (SM100) at page size 16; fa2 is declared for compute-capability majors 8, 9, 10 and 12, and this API was not run on the other three here | not verified |

## Decode-shaped batches

A decode step is expressible: `qo_indptr = arange(bs + 1)`, `max_q_len=1`, the same `.csr` / `.dense` metadata. It
runs on the prefill kernels (fa2's batch-prefill module, trtllm-gen's context kernel). There is no decode-kernel
adapter, so these are not reachable through `PagedAttention`:
- the fa2 decode module (`BatchDecodeWithPagedKVCacheWrapper` with `use_tensor_cores=False`), which SGLang selects for
  fp16 / bf16 KV with a GQA group below 4 (`:3035-3044`) unless `SGLANG_FLASHINFER_USE_TENSOR_CORE` decides first
  (`:3015-3017`) or deterministic mode forces tensor cores (`:482-483`); with tensor cores the legacy wrapper runs the
  batch-prefill module too, with `uniform_q_len` and `fixed_uniform_q_len=True` (`flashinfer/decode.py:2897-2935`);
  with it go `fast_decode_plan` (`:980-984`, `:2049-2071`) and the in-place index gather (`:2004-2006`);
- `trtllm_batch_decode_with_kv_cache` (trtllm-gen decode on SM100, XQA on SM90 / SM120), which `TRTLLMHAAttnBackend`
  runs for decode, verify, draft-extend and the one-token tail of a mixed batch.

Library numbers (B200, bf16, 32/8 heads, head dim 128, page 16, batch 32, KV 4096, q 1, CUDA-graph `run()` medians;
`_selection.py:153`): fa2 92 us, trtllm-gen context kernel 513 us, cuDNN 143 us, unified backends against each other.
Against the legacy decode kernels, and at page size 1: not measured. Recommendation: keep decode, and every
`TRTLLMHAAttnBackend` path that runs the decode kernel, on the legacy API; use `q_len == 1` rows only where they ride
in a prefill plan that moves anyway (the tail of a mixed EXTEND batch, `T:2176-2213`), which swaps the decode kernel
for the context kernel on those rows at a cost that is not measured.

## What stays

| path | legacy API | blocker | library work that would lift it |
| --- | --- | --- | --- |
| EXTEND with a cached prefix when `use_ragged` (`:1668-1698`), no-prefix ragged (`:1654-1666`), DLLM_EXTEND graph (`:932-944`) | ragged wrapper `forward` / `forward_return_lse`, paged `forward_return_lse`, `cascade.merge_state` | no ragged-KV entry (`fa2` / `fa3` now guarantee `(0, -inf)` for `kv_len == 0` rows, so the paged half of the cached-prefix merge needs no fill on `fa2`) | a ragged entry |
| models with a soft cap, or with a layer window and no sliding-window dispatch (section 1 predicate) | paged, ragged and decode wrappers; the cap is passed at `forward()` only, the window too on the paged and ragged calls and not at all on decode | engine side: the legacy calls ignore the cap and do not apply the window exactly (Costs); a unified plan with the window, or without it, would change the paged prefill output, and decode and the ragged path stay legacy | none needed; engine: pass the cap to every legacy plan and give a windowed model the sliding-window dispatch, in the same change |
| multi-item scoring (`:2513-2529`, `:2621-2624`) | paged `plan(prefix_len_ptr=, token_pos_in_items_ptr=, token_pos_in_items_len=, max_item_len_ptr=)` | no such plan arguments | a multi-item mask axis |
| TARGET_VERIFY with a custom mask under CUDA graph (EAGLE; `:1484-1492`, `:295-318`, `:1026-1040`), and its eager twin (`:1165-1183`) | paged wrapper with `custom_mask_buf`, `fast_prefill_plan` | a bool mask is accepted on fa2, on an eager and on a CUDA-graph instance (the latter reserves the packed-mask storage on its first masked plan, `_backends/fa_backend.py:290-319`, `:765-775`), but neither was sketched; `fast_prefill_plan`'s `uniform_q_len` has no counterpart (Costs) | none for the result; a query-tile hint for the legacy kernel choice |
| eager TARGET_VERIFY without a custom mask (`:1165-1183`): DFLASH-family verify carries no mask on this backend (`speculative/dflash_utils.py:44-54`, `:222`) and runs eagerly whenever the graph does not take the batch; the graph path raises for a ragged verify layout (`:893-900`) | `prefill_wrappers_verify`: paged `begin_forward` / `forward` | not sketched; ragged verify layouts not assessed | none identified |
| DRAFT_EXTEND_V2 graph (`:945-957`, `:986-998`) | paged wrapper, `fast_prefill_plan` | `fa2` now accepts causal fill rows with `q_len = num_tokens_per_req > kv_len = 1` (`test_fa2_graph_replan_accepts_causal_q_gt_kv_fill_rows`), but the path is not sketched and `fast_prefill_plan` hints have no counterpart | none for the causal fill rows |
| eager DRAFT_EXTEND_V2 and DLLM_EXTEND through the P1 `else` branch (`:1184-1238`) | paged or ragged wrappers | not assessed. `gpu_only` batches, which are EAGLE draft-extend batches, carry `extend_seq_lens_cpu` but no `seq_lens_cpu` (`speculative/eagle_worker_common.py:422`, `:501-507`, `model_executor/forward_batch_info.py:1260-1264`). DP MLP-sync padding adds draft-extend rows with `seq_len` 1, prefix 0 and host extend length `num_tokens_per_req` (`model_executor/forward_batch_info.py:2078-2094`, `:2135-2157`) while the device `qo_indptr` comes from `seq_lens - prefix_lens` (`:2472`) and `q` is not narrowed for that mode (`layers/attention/graph_utils.py:172`), so the section 2 mirror and row count would both fail (read, not run) | not assessed |
| layers with `causal=False` and a window: reachable by reading, EmbeddingGemma builds ENCODER_ONLY layers with window 512 (`models/embedding_gemma2.py:125`, `:185-188`) and has the sliding-window dispatch (`models/embedding_gemma2.py:639`), so it reaches the paged run when `use_ragged` is false | paged `forward(causal=False, window_left=W)` | no backend declares it; fa2 is wrong past 128 query tokens (`../README.md`, M20) | fa2 kernel fix |
| SLIDING_WINDOW and CROSS_ATTENTION dispatch (`:2203-2405`); FP4 dequant-workspace prefill (`:1058-1131`, `:1584-1596`) | two paged wrappers, `custom_mask`; paged wrapper over `custom_kv_indices` | not assessed: two instances, per-layer `causal` (`encoder_lens == 0` rows are `kv_len == 0` rows, now guaranteed `(0, -inf)` on `fa2` / `fa3`) | none for `kv_len == 0` on `fa2`; not assessed otherwise |
| per-layer head counts below the planned maximum (`:2098-2104`) | paged `forward` with fewer heads | `run()` requires `q.shape[1] == num_qo_heads` | a run-time head count |
| decode, multi-step draft (`:609-616`, `:1295-1308`, `:1765-1773`, `:2669-2996`) | `BatchDecodeWithPagedKVCacheWrapper`, `fast_decode_plan` | no decode adapter | decode adapter, hint forwarding, a handle to the reserved index buffer |
| `T`: decode, TARGET_VERIFY, DRAFT_EXTEND_V2 (`T:1686`, `T:2022`, `T:2041`, `T:2061-2081`), the last also when eager, where the metadata branch P4 plans in serves it (`T:1501`, `T:1943-1946`) | `flashinfer.decode.trtllm_batch_decode_with_kv_cache` | decode kernel; metadata is refreshed inside the captured graph (`T:1388-1399`), where `plan()` raises | decode adapter with a plan-free replay |
| `T`: FP8 e4m3 KV (`T:1951-1956`, `T:2153`), native NVFP4 (`T:2154`), skip-softmax (`T:2151`) | context / decode functions with `out_dtype`, `kv_cache_sf`, `skip_softmax_threshold_scale_factor` | FP8 e4m3 KV: expressible on trtllm-gen, not sketched: the e4m3 Q (cast at `T:1951-1956`, or the fused path's at `T:1907-1912`) over the e4m3 cache, `output_dtype=self.q_data_type` (`T:2153`), raw host `k_scale` / `v_scale` from `_get_scalar_scale` (`T:780-799`, called at `T:814-815`) alongside `q_scale=1.0` (`T:1948`) and `sm_scale=layer.scaling` (not `_get_bmm_scales`, which folds `layer.scaling` into `bmm1_scale`), and allocating `out = torch.empty_like(q, dtype=self.q_data_type)` when `out is None` (as `T:2185` does, instead of section 4's `torch.empty_like(q)`); no NVFP4 or skip-softmax argument | FP8 KV: none; engine: drop the dtype clause of section 4 for an e4m3 cache and pass those arguments with the `dtype=self.q_data_type` allocation, not measured. NVFP4 and skip-softmax axes on trtllm-gen |
| `T`: SM90 / SM120 prefill (`T:2082-2113`); under CP those architectures call `trtllm_batch_context_with_kv_cache` instead (`T:2082` has `and not cp_active`; the CP gate checks the FlashInfer backend only, `layers/cp/zigzag.py:188-190`) | `flashinfer.prefill.trtllm_fmha_v2_prefill`; the context function | no FMHA v2 backend (fa3 / fa2 / cuDNN would change the kernel); trtllm-gen is declared for SM10x only | an fmha_v2 backend |
| `T`: CP launch on SM100, a synthetic 2 x batch with its own `cu_seqlens` and the zigzag page table (`T:2158-2167`, `T:771-777`, `layers/cp/zigzag.py:455-464`); DLLM_EXTEND | the context function | CP: expressible, not sketched; DLLM_EXTEND: not assessed | none identified |
| `T`: head dims other than 64 / 128 on SM100; forced KV split count (`T:140-148`, `T:513-532`) | context function; patched `flashinfer.decode.get_device_sm_count` | trtllm-gen declares (64, 64) and (128, 128); other dims resolve to fa2 or, for (192, 128), cuDNN; the split count is a decode-kernel control | measure and declare; none planned |
| MiniCPM adapter: builds its own `FlashInferAttnBackend(skip_prefill=False)`, calls `prefill_wrappers_paged[0].begin_forward` / `.forward` and rewrites page ids per layer (`layers/attention/minicpm/attention_adapter.py:128-133`, `:189-203`, `:272-288`) | paged wrapper | outside this note; one of the consumers that keep the list on legacy objects (section 1). Whether MiniCPM sparse models pass the section 1 predicate was not verified | not assessed here |
| other call sites (the LLaDA CFG subclass's own ragged wrapper, `layers/attention/llada2_cfg_flashinfer_backend.py:87-99`; QSA, MiniMax sparse, vision cuDNN, MLA backends, `multimodal_gen`) | various | outside this note | not assessed here |

## Verification status

This sketch has not been run against the live engine: no SGLang code was executed, and the tests below were not re-run
for this note. No test covers the int64-to-int32 casts, the 3-D pool views, the verify-shaped fill row of section 3
(`q_len = draft`, host `kv_len` 1, device `1 + draft`) or the engine's streams, and none is shaped after the `T:`
pipeline. The library behaviour quoted in sections 3 and 4 (fill-row mirror, `flat_capacity`, `out` rows)
and the legacy soft cap / window behaviour of the Costs table were reproduced by scripts on synthetic tensors (SM100, a
cuDNN 9.25 container, not the validated 9.27 environment; the scripts are not in the suite; they ran at `980715cb7`,
with that revision's keyword names, and were not repeated with the names used here). Machine-checked by the library
suite (`tests/experimental/paged_attention/`):

| test | what it replicates |
| --- | --- |
| `test_paged_attention_engine_shapes.py::test_sglang_shaped_prefill_token_csr` | synthetic tensors in this backend's layout (page size 1 flat ids over-allocated by 256, a slice of a preallocated int32 `qo_indptr`, int32 host mirrors, a 4-D NHD pool; bf16, 8/2 heads, head dim 128, causal, base-2 LSE, 4 requests), metadata construction and `plan()` under `torch.cuda.set_sync_debug_mode("error")`, output against the fp32 oracle. It runs no SGLang code |
| `test_paged_attention_coverage.py::test_tc04_sglang_prefix_extend_cases`, `::test_tc04_sglang_swa_cases` | the prefix / extend lengths of SGLang's attention unit tests (page sizes 1, 16, 32; fp16): the twelve dense cases of its unittest kit (`python/sglang/test/kits/attention_unittest/attention_methods/dense_attention.py:100-250`, also from the repository root) plus two GQA / MQA variants that are this suite's own, and six window-4 cases, two from the kit and four from the registered SWA tests (`test/registered/attention/unittests/swa/test_flashinfer.py` at the repository root); each backend against the oracle, flat against dense form bitwise from page size 8 |
| `test_paged_attention_prototype.py::test_zero_length_kv_rows_are_padding` with `style="sglang"` | decode-shaped fill rows (fill value 1, one query token; page size 16, flat and dense form), every row against the oracle |
| `test_paged_attention_coverage.py::test_tc07_graph_cross_feature_replay`, `::test_tc09_causal_envelope_and_metadata_device`; `test_paged_attention_features.py::test_custom_mask_contract`; `test_paged_attention_fa_prepared.py::test_graph_capture_replan_replay_with_custom_mask`; `test_paged_attention_cuda_graph.py`: `test_graph_replan_rejects_custom_mask_drift`, `test_plan_during_capture_raises`, `test_eager_run_during_capture_raises`, `test_failed_replan_restores_previous_plan`, `test_graph_replan_rejects_semantic_drift`, `test_replan_capacity_bounds`, `test_capture_on_smaller_buffers_binds_the_row_count`, `test_replan_on_another_stream_orders_and_replays` | graph and rejection rules; `tc07` feature `csr_page1` is plan, capture, re-plan and replay at page size 1 |
