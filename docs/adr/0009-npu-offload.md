# 0009: Hardware-agnostic NPU offload, opt-in and coarse-grained

- Status: Accepted
- Date: 2026-11-27

## Context

`MacBook Air Alifia` (Apple M4, 16 GB unified RAM, ARM64 with `FEAT_SME2 = 1`, `FEAT_I8MM = 1`,
`FEAT_DotProd = 1`) is available before the HX370 laptop. That makes the Apple Neural Engine
(CoreML / BNNS) the first NPU worth wiring, with AMD XDNA 2 as the second slot once the HX370 frees
up. Intel OpenVINO and Qualcomm QNN are reserved slots, not commitments.

Three constraints shape this decision:

- **ADR 0002.** The per-token hot path is ours: `peregrine-core` and `peregrine-kernels` may not grow a
  runtime dependency on CoreML, XRT, OpenVINO or QNN. Those SDKs bring their own allocators, thread
  pools and quantisation, which are exactly the quantities this engine measures and reports.
- **ADR 0003.** A faster setting must give the same tokens as the exact reference, or be explicit
  about the accuracy it trades. An NPU that silently changes logits is a regression, not a speedup.
- **Granularity.** Dispatching one matmul row at a time across the CPU/ANE boundary would cost more
  in handoff than it saves. The useful unit is a whole encoder pass or a whole prefill chunk, at a
  small set of fixed widths that a backend can specialise once.

Unified memory changes the last constraint: on Apple Silicon an ANE output can be written straight
into the cache the CPU decoder reads, so there is no copy and no second prefill when the NPU hands
back. The interface must expose that, or a later backend cannot take advantage of it.

## Decision

1. **Dependency boundary (ADR 0002).**
   - `peregrine-core` and `peregrine-kernels` never depend on CoreML, OpenVINO, XRT or QNN. The only
     new workspace dependency is `peregrine-npu`'s *inbound* use of `peregrine-core` for the `KvCache`
     layout contract; the hot path learns nothing about any NPU SDK.
   - `crates/peregrine-npu` is an optional crate behind Cargo features `npu-coreml`, `npu-xdna`,
     `npu-openvino` and `npu-qnn`. It is not a default workspace member, so a default build adds no
     dependency and sees no change. It is wired only into the `peregrine` facade and
     `peregrine-server`, never into core or kernels.
   - Vendor runtimes are loaded dynamically where the platform allows. macOS system frameworks
     (`CoreML`, `Accelerate`) are considered only under
     `#[cfg(all(target_os = "macos", feature = "npu-coreml"))]`; N01 declares that gate and ships a
     stub, N02 links it. No new crates.io dependency is added.

2. **Coarse-grained static-bucket offload.**
   Never dispatch per matmul row. Offload whole encoder passes and whole prefill chunks at static
   bucket widths `M ∈ {16, 64, 128, 256, 512}`. The frozen ABI is:

   ```rust
   pub trait EncoderOffload: Send + Sync {
       fn name(&self) -> &'static str;
       fn buckets(&self) -> &'static [usize];
       fn run_tokens(&self, tokens: &[u32], out_hidden: &mut [f32]) -> Result<(), String>;
   }

   pub trait PrefillOffload: Send + Sync {
       fn name(&self) -> &'static str;
       fn buckets(&self) -> &'static [usize];
       /// Run a prompt chunk of `tokens.len()` rows starting at `pos_start`,
       /// writing K/V directly into `kv` and returning final hidden states (if requested).
       fn prefill_chunk(
           &self,
           tokens: &[u32],
           pos_start: usize,
           kv: &mut KvCache,
           out_last_hidden: Option<&mut [f32]>,
       ) -> Result<(), String>;
   }
   ```

   A backend reports the widths it can serve; a chunk longer than its largest bucket is split, not
   dispatched by row. `pick_bucket` in `peregrine-npu` picks the smallest width that fits.

3. **Zero-copy unified-memory handoff.**
   On Apple Silicon an offload writes K/V directly into `KvCache`, whose F16 layout is
   `[layer][kv_head][pos][head_dim]`. The CPU decode loop then continues from that same cache: no
   re-prefill, no extra KV buffer, no copy back through a backend-owned tensor. A backend that cannot
   do this (a discrete accelerator) must adapt at its own boundary, not by changing this trait.

4. **Accuracy and opt-in policy (ADR 0003).**
   - Offload is off by default: `--npu` or `PEREGRINE_NPU=auto|coreml|xdna|off`, default `off`.
     `auto` selects an available backend by a fixed priority (CoreML/ANE first, then XDNA).
   - F16/Q8_0 encoders target cosine `>= 0.999` against the exact CPU reference. Chat prefill reports
     KL divergence (`kld`) and task-accuracy parity on the gate models before a backend leaves
     Experimental. A backend that misses either gate stays opt-in and is labelled with the measured
     numbers, as ADR 0003 requires.
   - Any change to default logits or tokens is forbidden; the golden tests remain the authority.

5. **Backend order.** ANE (`npu-coreml`) is Backend #1; XDNA 2 (`npu-xdna`) is Backend #2. Phase 1
   (N02) targets bidirectional encoders first (MiniLM / BGE / Qwen3-Embedding, F16), then
   Hybrid ANE-Prefill + CPU-Decode for Llama 3.2 1B / Qwen3. `aarch64-sme2` kernels are a separate
   track (M01) and stay inside `peregrine-kernels`.

## Consequences

What gets easier: a new accelerator implements two small traits without touching the engine; CI can
exercise the whole handoff path with a deterministic `MockOffload` on Linux, macOS and Windows and no
NPU hardware; default builds and `cargo deny` are unchanged; a failed or unavailable backend simply
leaves the CPU path in charge.

What gets harder: backends must accept the cache's layout instead of their own, and must batch to the
fixed buckets; achieving cosine `>= 0.999` on quantised encoders needs a measured accuracy report per
backend before it can be called stable.

What we give up: the ability to offload a single layer or row, and any claim that an NPU backend is
"free" — users must opt in and read its accuracy numbers.

Revisit when a backend cannot reach the accuracy gate even opt-in, when unified memory stops being a
reasonable assumption for the primary target, or when a vendor SDK becomes a measurable win on the
per-token path that owning the code cannot match (that would need its own ADR to amend ADR 0002).
