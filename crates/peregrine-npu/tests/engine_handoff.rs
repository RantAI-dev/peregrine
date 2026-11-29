//! End-to-end handoff of ADR 0009, with no NPU hardware: a `PrefillOffload`
//! implementation runs a whole prompt chunk through the exact CPU forward and
//! writes K/V into the engine's real `KvCache`. CPU decode then continues from
//! that same cache and must produce bit-identical tokens to a CPU-only engine.
//!
//! The synthetic F16 Llama is written at test time, so CI needs no model file.

#![allow(dead_code)] // the shared support builders expose more than this test uses

#[path = "../../peregrine-models/tests/support/models.rs"]
mod models;
#[path = "../../peregrine-models/tests/support/vocab.rs"]
mod vocab;
#[path = "../../peregrine-models/tests/support/weights.rs"]
mod weights;
#[path = "../../peregrine-models/tests/support/writer.rs"]
mod writer;

use peregrine_core::gguf::Format;
use peregrine_core::kv::{KvCache, KvPrec};
use peregrine_core::model::{Model, State, StepStats};
use peregrine_core::offload::PrefillOffload;
use peregrine_core::pool::Pool;
use peregrine_core::serve::{Engine, SlotCfg};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const THREADS: usize = 2;
const MAX_CTX: usize = 128;
const TOKENS: usize = 8;
const PROMPT: [u32; 12] = [11, 3, 42, 7, 199, 256, 88, 120, 5, 64, 31, 2];

fn tmpdir(test: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("peregrine-npu-{}-{test}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn slot_cfg() -> SlotCfg {
    SlotCfg {
        max_tokens: TOKENS,
        ..SlotCfg::default()
    }
}

/// A backend that computes the exact CPU forward. It owns its own reusable
/// state and pool; the K/V destination is the engine's cache, handed to it by
/// the trait, so there is no copy or second prefill when decode resumes.
struct CpuReference {
    model: Arc<Model>,
    pool: Pool,
    calls: AtomicUsize,
    inner: Mutex<CpuReferenceInner>,
}

struct CpuReferenceInner {
    state: State,
    stats: StepStats,
}

impl CpuReference {
    fn new(model: Arc<Model>) -> Self {
        let pool = Pool::new(THREADS);
        let state = model.new_state(64, 2, MAX_CTX, pool.width());
        Self {
            model,
            pool,
            calls: AtomicUsize::new(0),
            inner: Mutex::new(CpuReferenceInner {
                state,
                stats: StepStats::default(),
            }),
        }
    }
}

impl PrefillOffload for CpuReference {
    fn name(&self) -> &'static str {
        "cpu-reference"
    }

    fn buckets(&self) -> &'static [usize] {
        peregrine_npu::BUCKETS
    }

    fn prefill_chunk(
        &self,
        tokens: &[u32],
        pos_start: usize,
        kv: &mut KvCache,
        _out_last_hidden: Option<&mut [f32]>,
    ) -> Result<(), String> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let mut inner = self.inner.lock().map_err(|e| e.to_string())?;
        let CpuReferenceInner { state, stats } = &mut *inner;
        self.model
            .forward_marked(state, kv, &self.pool, tokens, pos_start, &[], &[], stats)
    }
}

/// Prefill the prompt (offloaded or on CPU), then decode `TOKENS` tokens on CPU.
fn decode_tokens(model: Arc<Model>, offload: bool) -> Vec<u32> {
    let backend = offload.then(|| Arc::new(CpuReference::new(model.clone())));
    let mut e = Engine::new(model, THREADS, MAX_CTX, 1, KvPrec::F16, 0);
    if let Some(backend) = &backend {
        assert_eq!(e.prefill_offload_name(), None);
        e.set_prefill_offload(backend.clone());
        assert_eq!(e.prefill_offload_name(), Some("cpu-reference"));
    } else {
        assert_eq!(e.prefill_offload_name(), None);
    }
    e.admit(PROMPT.to_vec(), slot_cfg()).unwrap();
    let mut tokens = Vec::with_capacity(TOKENS);
    while e.active() > 0 && tokens.len() < TOKENS {
        for em in e.step() {
            tokens.push(em.token);
        }
    }
    assert_eq!(
        tokens.len(),
        TOKENS,
        "the slot stopped before {TOKENS} tokens"
    );
    if let Some(backend) = &backend {
        assert!(
            backend.calls.load(Ordering::Relaxed) > 0,
            "the engine never handed a prefill chunk to the backend"
        );
    }
    tokens
}

#[test]
fn offloaded_prefill_gives_bit_identical_cpu_decode_tokens() {
    let dir = tmpdir("handoff");
    let path = models::write_dense(&dir, "llama", Format::F16, 9127, models::Dense::default());
    let model = peregrine_models::open(&path).expect("open the synthetic llama F16 model");

    let cpu_only = decode_tokens(model.clone(), false);
    let offloaded = decode_tokens(model, true);

    assert_eq!(
        offloaded, cpu_only,
        "the prefill handoff changed the decoded token ids"
    );
    assert!(
        offloaded.iter().any(|&t| t != PROMPT[PROMPT.len() - 1]),
        "the synthetic model produced no new tokens"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
