//! Shared placeholder for the four `npu-*` feature gates (ADR 0009).
//!
//! N02 replaces each alias with a real backend (CoreML/ANE first, XDNA second).
//! Until then, a host that opts in gets an explicit error rather than a silent
//! CPU fallback, so an accuracy report can never be mistaken for an NPU result.

use peregrine_core::kv::KvCache;
use peregrine_core::offload::{EncoderOffload, PrefillOffload, BUCKETS};

/// A backend slot that is reserved but not yet implemented.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnavailableOffload {
    name: &'static str,
}

impl UnavailableOffload {
    pub const fn new(name: &'static str) -> Self {
        Self { name }
    }
}

fn unavailable(name: &str) -> String {
    format!("{name}: backend reserved for N02 (ADR 0009)")
}

impl EncoderOffload for UnavailableOffload {
    fn name(&self) -> &'static str {
        self.name
    }

    fn buckets(&self) -> &'static [usize] {
        BUCKETS
    }

    fn run_tokens(&self, _tokens: &[u32], _out_hidden: &mut [f32]) -> Result<(), String> {
        Err(unavailable(self.name))
    }
}

impl PrefillOffload for UnavailableOffload {
    fn name(&self) -> &'static str {
        self.name
    }

    fn buckets(&self) -> &'static [usize] {
        BUCKETS
    }

    fn prefill_chunk(
        &self,
        _tokens: &[u32],
        _pos_start: usize,
        _kv: &mut KvCache,
        _out_last_hidden: Option<&mut [f32]>,
    ) -> Result<(), String> {
        Err(unavailable(self.name))
    }
}
