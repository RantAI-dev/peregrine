//! Optional, hardware-agnostic NPU offload for Peregrine (ADR 0009).
//!
//! This crate is the dependency boundary: it is not a default workspace member,
//! no default build links it, and `peregrine-core` / `peregrine-kernels` know
//! nothing about it. A host opts in with `--npu` / `PEREGRINE_NPU` and the
//! matching Cargo feature (`npu-coreml`, `npu-xdna`, `npu-openvino`, `npu-qnn`).
//! Apple ANE (CoreML / BNNS) is Backend #1; AMD XDNA 2 is Backend #2.
//!
//! The ABI is deliberately coarse: [`EncoderOffload`] runs a whole encoder pass
//! and [`PrefillOffload`] runs a whole prefill chunk at a static bucket width
//! from [`BUCKETS`]. [`PrefillOffload::prefill_chunk`] writes K/V directly into
//! the caller's `KvCache`, so CPU decode continues on unified memory with no
//! re-prefill and no KV copy. Offload is off by default and must meet the
//! accuracy gates of ADR 0003 before it leaves Experimental.

mod mock;

pub use mock::{mock_k, mock_scalar, mock_v, Geometry, MockOffload};
/// macOS Accelerate FP32 GEMM backend. Enabled by `npu-accelerate` on macOS only;
/// default builds neither compile nor link it (ADR 0002 / ADR 0009).
#[cfg(all(target_os = "macos", feature = "npu-accelerate"))]
pub mod accelerate;
/// macOS Accelerate whole-pass BERT encoder (N06), behind the same gate.
#[cfg(all(target_os = "macos", feature = "npu-accelerate"))]
pub mod accelerate_encoder;
/// macOS Accelerate whole-chunk dense prefill (N04/N06), behind the same gate.
#[cfg(all(target_os = "macos", feature = "npu-accelerate"))]
pub mod accelerate_prefill;
#[cfg(all(target_os = "macos", feature = "npu-accelerate"))]
pub use accelerate_encoder::AccelerateBertEncoder;
#[cfg(all(target_os = "macos", feature = "npu-accelerate"))]
pub use accelerate_prefill::{AccelerateDensePrefill, AccelerateLlamaPrefill};
// The ABI lives in `peregrine-core` (zero dependencies) so the engine can accept
// a backend without depending on this crate. Re-export it unchanged (ADR 0009).
pub use peregrine_core::offload::*;

/// Placeholder behind each `npu-*` feature until its real backend lands in N02.
///
/// Enabling a feature therefore compiles and yields a backend object whose
/// methods fail loudly instead of silently falling back — so `cargo hack
/// --each-feature check -p peregrine-npu` exercises every gate today.
#[cfg(any(
    feature = "npu-coreml",
    feature = "npu-xdna",
    feature = "npu-openvino",
    feature = "npu-qnn"
))]
pub mod stub;
