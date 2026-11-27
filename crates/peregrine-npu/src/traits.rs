//! The frozen offload ABI (ADR 0009). Both traits are coarse-grained on purpose:
//! a backend sees whole encoder passes and whole prefill chunks, never a matmul
//! row. Keeping the ABI small is what lets a new accelerator be added without
//! touching the engine's hot path.

use peregrine_core::kv::KvCache;

/// Static widths an offload may be specialised for (ADR 0009). A backend can
/// report a subset, but every width comes from this set.
pub const BUCKETS: &[usize] = &[16, 64, 128, 256, 512];

/// A whole bidirectional encoder pass (MiniLM, BGE, Qwen3-Embedding, ...).
///
/// `out_hidden` is `tokens.len() * d_model` floats. A backend writes every
/// element on success; on error it must leave the caller's buffer untouched.
pub trait EncoderOffload: Send + Sync {
    /// Stable backend id for logs and the accuracy report (`"coreml-ane"`, ...).
    fn name(&self) -> &'static str;
    /// Static widths this backend can serve; a subset of [`BUCKETS`], ascending.
    fn buckets(&self) -> &'static [usize];
    /// Encode `tokens`, writing one hidden vector per token into `out_hidden`.
    fn run_tokens(&self, tokens: &[u32], out_hidden: &mut [f32]) -> Result<(), String>;
}

/// A whole causal prefill chunk, with the K/V written straight into the cache.
///
/// This is the zero-copy handoff of ADR 0009: on unified memory the backend
/// writes into `kv`'s `[layer][kv_head][pos][head_dim]` F16 layout and the CPU
/// decode loop continues from that same cache — no re-prefill, no KV copy back.
pub trait PrefillOffload: Send + Sync {
    /// Stable backend id for logs and the accuracy report (`"coreml-ane"`, ...).
    fn name(&self) -> &'static str;
    /// Static widths this backend can serve; a subset of [`BUCKETS`], ascending.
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

/// Smallest static bucket that fits `rows`, or `None` when `rows` exceeds the
/// largest bucket the backend reports. Callers split a longer chunk at the
/// largest bucket rather than dispatching per row.
pub fn pick_bucket(buckets: &[usize], rows: usize) -> Option<usize> {
    buckets.iter().copied().find(|&bucket| bucket >= rows)
}
