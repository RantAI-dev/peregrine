//! A deterministic, hardware-free backend that exercises the whole offload ABI
//! in CI on Linux, macOS and Windows (ADR 0009).
//!
//! It writes K/V straight into the caller's `KvCache` with the safe
//! [`KvCache::put`] API — the same cache the CPU decoder then reads — so a test
//! can prove zero-copy handoff and CPU-decode parity without an NPU. Its values
//! come from a pure integer mix: identical on every target, no `libm`, no RNG
//! state, no per-token allocation in the engine.

use peregrine_core::kv::KvCache;

use peregrine_core::offload::{EncoderOffload, PrefillOffload, BUCKETS};

/// The shape a backend is built for. A real backend gets this from the model
/// config at construction; the mock carries it so it can fill `KvCache` slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    /// Transformer layers whose K/V the backend produces.
    pub layers: usize,
    /// KV heads (the cache's `n_kv_head`).
    pub kv_heads: usize,
    /// Per-head dimension (also the mock encoder's `d_model`).
    pub head_dim: usize,
}

impl Geometry {
    pub const fn new(layers: usize, kv_heads: usize, head_dim: usize) -> Self {
        Self {
            layers,
            kv_heads,
            head_dim,
        }
    }
}

/// Deterministic pseudo-random scalar in `[-1, 1)` from one KV coordinate.
///
/// Pure integer mixing followed by one scale: no floats in the hash, no `libm`,
/// no platform dependence. `kind` separates K (0), V (1) and hidden (2).
pub fn mock_scalar(token: u32, pos: usize, layer: usize, head: usize, d: usize, kind: u8) -> f32 {
    let mut x = (token as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((kind as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    x ^= (pos as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= (layer as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= (head as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    x ^= (d as u64).wrapping_mul(0x65FB_E0E1_23A6_5B6D);
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    ((x & 0xFFFF) as f32 / 32_768.0) - 1.0
}

/// The key a mock prefill writes at `(token, pos, layer, head, d)`.
pub fn mock_k(token: u32, pos: usize, layer: usize, head: usize, d: usize) -> f32 {
    mock_scalar(token, pos, layer, head, d, 0)
}

/// The value a mock prefill writes at `(token, pos, layer, head, d)`.
pub fn mock_v(token: u32, pos: usize, layer: usize, head: usize, d: usize) -> f32 {
    mock_scalar(token, pos, layer, head, d, 1)
}

/// Deterministic offload backend for tests and for the accuracy harness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MockOffload {
    geometry: Geometry,
}

impl MockOffload {
    pub const fn new(geometry: Geometry) -> Self {
        Self { geometry }
    }

    pub const fn geometry(&self) -> Geometry {
        self.geometry
    }
}

impl EncoderOffload for MockOffload {
    fn name(&self) -> &'static str {
        "mock"
    }

    fn buckets(&self) -> &'static [usize] {
        BUCKETS
    }

    fn run_tokens(&self, tokens: &[u32], out_hidden: &mut [f32]) -> Result<(), String> {
        let hd = self.geometry.head_dim;
        let need = tokens
            .len()
            .checked_mul(hd)
            .ok_or("mock encoder: hidden buffer size overflow")?;
        if out_hidden.len() < need {
            return Err(format!(
                "mock encoder: need {need} floats, got {}",
                out_hidden.len()
            ));
        }
        for (pos, &token) in tokens.iter().enumerate() {
            let row = &mut out_hidden[pos * hd..(pos + 1) * hd];
            for (d, out) in row.iter_mut().enumerate() {
                *out = mock_scalar(token, pos, 0, 0, d, 2);
            }
        }
        Ok(())
    }
}

impl PrefillOffload for MockOffload {
    fn name(&self) -> &'static str {
        "mock"
    }

    fn buckets(&self) -> &'static [usize] {
        BUCKETS
    }

    fn prefill_chunk(
        &self,
        tokens: &[u32],
        pos_start: usize,
        kv: &mut KvCache,
        out_last_hidden: Option<&mut [f32]>,
    ) -> Result<(), String> {
        let Geometry {
            layers,
            kv_heads,
            head_dim: hd,
        } = self.geometry;
        let end = pos_start
            .checked_add(tokens.len())
            .ok_or("mock prefill: position overflow")?;
        if end > kv.max_ctx() {
            return Err(format!(
                "mock prefill: chunk ends at {end}, cache holds {}",
                kv.max_ctx()
            ));
        }
        if let Some(out) = out_last_hidden.as_deref() {
            if out.len() < hd {
                return Err(format!(
                    "mock prefill: need {hd} hidden floats, got {}",
                    out.len()
                ));
            }
        }

        // One scratch pair per chunk, reused for every layer/head/token — not
        // one allocation per token. `KvCache::put` then writes the bytes into
        // the caller's cache in place (zero-copy handoff).
        let mut k = vec![0.0f32; hd];
        let mut v = vec![0.0f32; hd];
        for (i, &token) in tokens.iter().enumerate() {
            let pos = pos_start + i;
            for layer in 0..layers {
                for head in 0..kv_heads {
                    for (d, (kd, vd)) in k.iter_mut().zip(v.iter_mut()).enumerate() {
                        *kd = mock_k(token, pos, layer, head, d);
                        *vd = mock_v(token, pos, layer, head, d);
                    }
                    kv.put(layer, head, pos, &k, &v);
                }
            }
        }
        kv.advance(end);

        if let Some(out) = out_last_hidden {
            let last = end.saturating_sub(1);
            let token = tokens.last().copied().unwrap_or(0);
            for (d, out_d) in out.iter_mut().enumerate().take(hd) {
                *out_d = mock_scalar(token, last, 0, 0, d, 2);
            }
        }
        Ok(())
    }
}
