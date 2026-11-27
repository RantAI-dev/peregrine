# `peregrine-npu`

Optional, hardware-agnostic NPU offload for Peregrine ([ADR 0009](../../docs/adr/0009-npu-offload.md)).

This crate is **not** a default workspace member. `peregrine-core` and `peregrine-kernels` never
depend on an NPU SDK; this crate depends *inbound* on `peregrine-core` only for the `KvCache` layout
contract. It is wired into the `peregrine` facade and `peregrine-server` behind the Cargo features
`npu-coreml` (Apple ANE, Backend #1), `npu-xdna` (AMD XDNA 2, Backend #2), `npu-openvino` and
`npu-qnn`. Runtime selection is `--npu` / `PEREGRINE_NPU=auto|coreml|xdna|off`, default `off`.

The ABI is coarse-grained: `EncoderOffload` runs a whole encoder pass and `PrefillOffload` runs a
whole prefill chunk at a static width from `BUCKETS = [16, 64, 128, 256, 512]`. `prefill_chunk`
writes K/V directly into the caller's `KvCache`, so CPU decode continues on unified memory with no
re-prefill and no KV copy. No per-row dispatch, no per-token allocation in the engine.

`MockOffload` is a deterministic backend that needs no hardware. It fills a real `KvCache`, so CI on
Linux, macOS and Windows can prove zero-copy handoff and CPU-decode parity before any vendor backend
lands. The four `npu-*` features each compile to a loud `UnavailableOffload` placeholder until N02;
no vendor runtime is linked in N01.

`npu-accelerate` (macOS only, N03) adds `accelerate::AccelerateDevice`, a safe FP32 GEMM backend.
It resolves `cblas_sgemm` from `Accelerate.framework` at runtime with `dlopen`/`dlsym`/`dlclose`
from libSystem — no crate dependency, no link flag, and no code compiled into default builds.
`sgemm(m, n, k, a, b_t, out)` computes `[M,K] × [N,K]^T → [M,N]` in Peregrine's row-major layout,
validates every slice and dimension, and is checked against a scalar reference on M4. Measured
numbers are in [docs/design/m4-sme2-accelerate-probe.md](../../docs/design/m4-sme2-accelerate-probe.md).
