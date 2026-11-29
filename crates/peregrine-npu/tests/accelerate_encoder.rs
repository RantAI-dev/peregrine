//! End-to-end Accelerate BERT encoder (N06): pooled-embedding parity with the
//! CPU `bert` forward on synthetic F16 and Q8_0 GGUFs (no model file needed).
//!
//! Gated on macOS + `npu-accelerate`; the synthetic files are written at test
//! time and removed afterwards.

#![cfg(all(target_os = "macos", feature = "npu-accelerate"))]
#![allow(dead_code)] // the shared support builders expose more than this test uses

#[path = "../../peregrine-models/tests/support/models.rs"]
mod models;
#[path = "../../peregrine-models/tests/support/vocab.rs"]
mod vocab;
#[path = "../../peregrine-models/tests/support/weights.rs"]
mod weights;
#[path = "../../peregrine-models/tests/support/writer.rs"]
mod writer;

use models::{write_bert, BertConfig};
use peregrine_core::arch::TextWant;
use peregrine_core::embed::{self, Pooling};
use peregrine_core::gguf::Format;
use peregrine_core::model::{Model, StepStats};
use peregrine_core::offload::EncoderOffload;
use peregrine_core::pool::Pool;
use peregrine_npu::AccelerateBertEncoder;
use std::path::PathBuf;

const THREADS: usize = 2;
const TEXT: [u32; 9] = [11, 3, 42, 7, 199, 256, 88, 120, 5];

fn tmpdir(test: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("peregrine-npu-enc-{}-{test}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// The CPU `bert` forward, pooled exactly as the engine pools a text and then
/// L2-normalised with `embed::finish` — the vector a caller sees.
fn cpu_embedding(model: &Model, tokens: &[u32], pooling: Pooling) -> Vec<f32> {
    let pool = Pool::new(THREADS);
    let mut st = model.new_state(tokens.len(), 1, model.cfg.ctx_train, THREADS);
    let mut stats = StepStats::default();
    let texts: [&[u32]; 1] = [tokens];
    let wants = [TextWant::Pooled(pooling)];
    model
        .forward_texts(&mut st, &pool, &texts, &wants, &mut stats)
        .expect("CPU bert forward");
    let mut v = st.hidden[..model.cfg.d_model].to_vec();
    embed::finish(&mut v, None).unwrap();
    v
}

/// The Accelerate encoder returns one hidden row per token; pool those rows
/// with the engine's own `pool_rows`, then apply the same `embed::finish`.
fn offloaded_embedding(
    backend: &AccelerateBertEncoder,
    tokens: &[u32],
    dim: usize,
    pooling: Pooling,
) -> Vec<f32> {
    let mut hidden = vec![0.0f32; tokens.len() * dim];
    backend
        .run_tokens(tokens, &mut hidden)
        .expect("Accelerate BERT pass");
    let mut v = Vec::new();
    embed::pool_rows(&hidden, dim, pooling, &mut v);
    embed::finish(&mut v, None).unwrap();
    v
}

fn check(fmt: Format, pooling: Pooling, test: &str, tolerance: f64) {
    let dir = tmpdir(test);
    let shape = BertConfig {
        d_model: 128,
        n_layer: 3,
        n_head: 4,
        n_ff: 256,
        ctx: 64,
        pooling_type: match pooling {
            Pooling::Mean => 1,
            Pooling::Cls => 2,
            Pooling::Last => 3,
        },
        ..BertConfig::default()
    };
    let path = write_bert(&dir, fmt, 0x0817, shape);
    let model = peregrine_models::open(&path).expect("open synthetic bert");
    let backend = AccelerateBertEncoder::from_model(&model).expect("build Accelerate BERT encoder");
    assert_eq!(backend.name(), "accelerate-bert-encoder");
    assert_eq!(backend.calls(), 0);
    assert_eq!(
        EncoderOffload::buckets(&backend),
        peregrine_core::offload::NPU_BUCKETS
    );

    let want = cpu_embedding(&model, &TEXT, pooling);
    let got = offloaded_embedding(&backend, &TEXT, model.cfg.d_model, pooling);
    let sim = cosine(&want, &got);
    println!("N06_BERT format={} hidden_cosine={sim:.12}", fmt.label());
    assert!(
        sim >= tolerance,
        "BERT {} pooled cosine {sim} < {tolerance}",
        fmt.label()
    );
    assert_eq!(backend.calls(), 1, "the encoder was not actually run");

    // A short text takes the other attention tile width and a different
    // position range; it must match as well.
    let short = &TEXT[..3];
    let want = cpu_embedding(&model, short, pooling);
    let got = offloaded_embedding(&backend, short, model.cfg.d_model, pooling);
    let sim = cosine(&want, &got);
    assert!(
        sim >= tolerance,
        "BERT short-text cosine {sim} < {tolerance}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bert_f16_cls_embedding_matches_cpu() {
    check(Format::F16, Pooling::Cls, "f16-cls", 0.9999);
}

#[test]
fn bert_f16_mean_embedding_matches_cpu() {
    check(Format::F16, Pooling::Mean, "f16-mean", 0.9999);
}

#[test]
fn bert_q8_0_cls_embedding_matches_cpu() {
    // The CPU multiplies Q8_0 weights against int8-quantised activations; the
    // offload uses the exact dequantised panels. The task's Q8 tolerance is
    // 0.9999 rather than the F16 one.
    check(Format::Q8_0, Pooling::Cls, "q8-cls", 0.9999);
}

#[test]
fn bert_q8_0_mean_embedding_matches_cpu() {
    check(Format::Q8_0, Pooling::Mean, "q8-mean", 0.9999);
}

#[test]
fn bert_encoder_rejects_unsupported_calls() {
    let dir = tmpdir("errors");
    let path = write_bert(&dir, Format::F16, 5, BertConfig::default());
    let model = peregrine_models::open(&path).expect("open synthetic bert");
    let backend = AccelerateBertEncoder::from_model(&model).unwrap();
    let dim = model.cfg.d_model;

    assert!(backend.run_tokens(&[], &mut vec![0.0; dim]).is_err());
    let mut short = vec![0.0f32; dim];
    assert!(backend.run_tokens(&TEXT, &mut short).is_err()); // buffer too small
    let too_long: Vec<u32> = (0..model.cfg.ctx_train + 1)
        .map(|i| (i % model.cfg.n_vocab) as u32)
        .collect();
    assert!(backend
        .run_tokens(&too_long, &mut vec![0.0; too_long.len() * dim])
        .is_err());
    assert_eq!(backend.calls(), 0, "refused calls must not be counted");
    let _ = std::fs::remove_dir_all(&dir);
}
