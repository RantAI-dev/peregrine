//! End-to-end Accelerate dense prefill (N04/N06): exact K/V handoff, post-norm
//! hidden parity, and 100 % CPU-decoded token parity with no model file.
//!
//! N06 covers every capable dense causal family — Llama (Mistral/SmolLM share
//! its arch), Qwen2/Qwen2.5, Qwen3 and Gemma 3. Gated on macOS +
//! `npu-accelerate`; the synthetic GGUFs are written at test time and removed
//! afterwards, so CI leaves no temporary files.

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

use peregrine_core::gguf::Format;
use peregrine_core::kv::{KvCache, KvPrec};
use peregrine_core::model::{Model, StepStats};
use peregrine_core::offload::PrefillOffload;
use peregrine_core::pool::Pool;
use peregrine_core::serve::{Engine, SlotCfg};
use peregrine_npu::AccelerateLlamaPrefill;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const THREADS: usize = 2;
const MAX_CTX: usize = 128;
const TOKENS: usize = 8;
const PROMPT: [u32; 12] = [11, 3, 42, 7, 199, 256, 88, 120, 5, 64, 31, 2];

fn tmpdir(test: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("peregrine-npu-accel-{}-{test}", std::process::id()));
    // A test that panics before its final cleanup must not leave a synthetic
    // GGUF behind for the next run (or for the developer's temp directory).
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn slot_cfg() -> SlotCfg {
    SlotCfg {
        max_tokens: TOKENS,
        ..SlotCfg::default()
    }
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

/// Prefill the prompt (offloaded or on CPU), then decode `TOKENS` tokens on CPU.
/// Returns the token ids and the number of chunks the backend actually served.
fn decode_tokens(
    model: Arc<Model>,
    backend: Option<Arc<AccelerateLlamaPrefill>>,
    chunk: Option<usize>,
) -> (Vec<u32>, usize) {
    let mut e = match chunk {
        Some(n) => Engine::new_with_chunk(model, THREADS, MAX_CTX, 1, KvPrec::F16, 0, n),
        None => Engine::new(model, THREADS, MAX_CTX, 1, KvPrec::F16, 0),
    };
    assert_eq!(e.prefill_offload_name(), None);
    if let Some(b) = &backend {
        e.set_prefill_offload(b.clone());
        assert_eq!(e.prefill_offload_name(), Some("accelerate-llama-prefill"));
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
    let calls = backend.as_ref().map_or(0, |b| b.calls());
    (tokens, calls)
}

/// Compare the backend's `out_last_hidden` against the CPU forward's
/// `result_norm` rows, and the K/V the two paths wrote into their caches.
fn check_hidden_and_kv(model: &Arc<Model>, backend: &AccelerateLlamaPrefill, tokens: &[u32]) {
    let cfg = model.cfg;
    let ctx = tokens.len() + 2;
    let mut kv_cpu = KvCache::new(
        KvPrec::F16,
        cfg.kv_layers(),
        cfg.n_kv_head,
        cfg.head_dim,
        ctx,
    );
    let mut kv_acc = KvCache::new(
        KvPrec::F16,
        cfg.kv_layers(),
        cfg.n_kv_head,
        cfg.head_dim,
        ctx,
    );
    let pool = Pool::new(THREADS);
    let mut st = model.new_state(tokens.len(), 2, ctx, pool.width());
    let mut stats = StepStats::default();
    st.want_hidden = true; // layer::write_hidden: post-output_norm rows
    model
        .forward_marked(&mut st, &mut kv_cpu, &pool, tokens, 0, &[], &[], &mut stats)
        .expect("CPU forward");

    let mut hidden = vec![0.0f32; tokens.len() * cfg.d_model];
    backend
        .prefill_chunk(tokens, 0, &mut kv_acc, Some(&mut hidden))
        .expect("Accelerate prefill");
    let want = &st.hidden[..hidden.len()];
    let sim = cosine(want, &hidden);
    assert!(
        sim >= 0.99999,
        "last_hidden cosine {sim} < 0.99999 (max |Δ| {})",
        want.iter()
            .zip(&hidden)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    );

    // Same bytes go into the cache the CPU decode will read.
    let hd = cfg.head_dim;
    let mut a = vec![0.0f32; tokens.len() * hd];
    let mut b = vec![0.0f32; tokens.len() * hd];
    for li in 0..cfg.kv_layers() {
        for h in 0..cfg.n_kv_head {
            kv_cpu.decode_block(true, li, h, 0, tokens.len(), &mut a);
            kv_acc.decode_block(true, li, h, 0, tokens.len(), &mut b);
            let ks = cosine(&a, &b);
            assert!(ks >= 0.99999, "layer {li} kv head {h}: key cosine {ks}");
            kv_cpu.decode_block(false, li, h, 0, tokens.len(), &mut a);
            kv_acc.decode_block(false, li, h, 0, tokens.len(), &mut b);
            let vs = cosine(&a, &b);
            assert!(vs >= 0.99999, "layer {li} kv head {h}: value cosine {vs}");
        }
    }
}

#[test]
fn accelerate_prefill_matches_cpu_hidden_and_decode_tokens() {
    let dir = tmpdir("parity");
    let shape = models::Dense {
        d_model: 128,
        n_layer: 4,
        n_head: 4,
        n_head_kv: 2, // GQA: four query heads per two KV heads
        n_ff: 256,
        ctx: MAX_CTX,
        tied: false,
    };
    let path = models::write_dense(&dir, "llama", Format::F16, 9127, shape);
    let model = peregrine_models::open(&path).expect("open synthetic llama F16");
    let backend = Arc::new(
        AccelerateLlamaPrefill::from_model(&model).expect("build Accelerate prefill backend"),
    );
    assert_eq!(backend.name(), "accelerate-llama-prefill");
    assert_eq!(backend.calls(), 0);

    check_hidden_and_kv(&model, &backend, &PROMPT);

    let (cpu, _) = decode_tokens(model.clone(), None, None);
    let (offloaded, calls) = decode_tokens(model, Some(backend), None);
    assert!(calls >= 1, "the engine never handed a chunk to the backend");
    assert_eq!(
        offloaded, cpu,
        "offloaded prefill changed the decoded tokens"
    );
    assert!(
        offloaded.iter().any(|&t| t != PROMPT[PROMPT.len() - 1]),
        "the synthetic model produced no new tokens"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A synthetic Q8_0 Llama GGUF runs through the same `from_weights` load path
/// as an F16 file: the quantised panels are dequantised once with the CPU
/// engine's own reference decoder, so hidden/KV cosine and greedy tokens match.
#[test]
fn q8_0_quantized_weights_match_cpu_hidden_and_decode_tokens() {
    let dir = tmpdir("q8-0");
    let shape = models::Dense {
        d_model: 256,
        n_layer: 1,
        n_head: 8,
        n_head_kv: 4,
        n_ff: 512,
        ctx: MAX_CTX,
        tied: false,
    };
    let path = models::write_dense(&dir, "llama", Format::Q8_0, 31_337, shape);
    let model = peregrine_models::open(&path).expect("open synthetic llama Q8_0");
    let backend = Arc::new(
        AccelerateLlamaPrefill::from_weights(model.weights(), &model.cfg)
            .expect("build Accelerate prefill backend from Q8_0 weights"),
    );
    assert_eq!(backend.name(), "accelerate-llama-prefill");

    // The CPU engine multiplies Q8_0 weights against *int8-quantised*
    // activations, while the Accelerate path uses exact f32 panels. The
    // reference decoder makes the weights bit-identical; the remaining
    // difference is the CPU's activation quantisation, so the gate here is
    // the task's 0.9999 rather than the F16 path's 0.99999.
    let cfg = model.cfg;
    let ctx = PROMPT.len() + 2;
    let mut kv_cpu = KvCache::new(
        KvPrec::F16,
        cfg.kv_layers(),
        cfg.n_kv_head,
        cfg.head_dim,
        ctx,
    );
    let mut kv_acc = KvCache::new(
        KvPrec::F16,
        cfg.kv_layers(),
        cfg.n_kv_head,
        cfg.head_dim,
        ctx,
    );
    let pool = Pool::new(THREADS);
    let mut st = model.new_state(PROMPT.len(), 2, ctx, pool.width());
    let mut stats = StepStats::default();
    st.want_hidden = true;
    model
        .forward_marked(
            &mut st,
            &mut kv_cpu,
            &pool,
            &PROMPT,
            0,
            &[],
            &[],
            &mut stats,
        )
        .expect("CPU Q8_0 forward");
    let mut hidden = vec![0.0f32; PROMPT.len() * cfg.d_model];
    backend
        .prefill_chunk(&PROMPT, 0, &mut kv_acc, Some(&mut hidden))
        .expect("Accelerate Q8_0 prefill");
    let sim = cosine(&st.hidden[..hidden.len()], &hidden);
    println!("N05_Q8_0 hidden_cosine={sim:.12}");
    assert!(sim >= 0.9999, "Q8_0 last_hidden cosine {sim} < 0.9999");

    let (cpu, _) = decode_tokens(model.clone(), None, None);
    let (offloaded, calls) = decode_tokens(model, Some(backend), None);
    assert!(
        calls >= 1,
        "the engine never handed a Q8_0 chunk to the backend"
    );
    assert_eq!(
        offloaded, cpu,
        "Q8_0 offloaded prefill changed the decoded tokens"
    );
    assert!(
        offloaded.iter().any(|&t| t != PROMPT[PROMPT.len() - 1]),
        "the synthetic Q8_0 model produced no new tokens"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn chunked_continuation_prefill_keeps_token_parity() {
    let dir = tmpdir("chunked");
    let shape = models::Dense {
        d_model: 128,
        n_layer: 3,
        n_head: 4,
        n_head_kv: 2,
        n_ff: 256,
        ctx: MAX_CTX,
        tied: false,
    };
    let path = models::write_dense(&dir, "llama", Format::F16, 4242, shape);
    let model = peregrine_models::open(&path).expect("open synthetic llama F16");
    let backend = Arc::new(AccelerateLlamaPrefill::from_model(&model).unwrap());
    let (cpu, _) = decode_tokens(model.clone(), None, Some(4));
    let (offloaded, calls) = decode_tokens(model, Some(backend), Some(4));
    assert!(
        calls >= 2,
        "a 11-token prompt in 4-token chunks needs 3 calls, got {calls}"
    );
    assert_eq!(offloaded, cpu, "chunked offload changed the decoded tokens");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A Qwen3 file whose query width is deliberately **not** `d_model`: 8 heads
/// of 32 over a 128-wide residual (`d_model / n_head` would be 16). The loader
/// and the offload must both read `q_dim = n_head · head_dim = 256` and
/// `kv_dim = n_kv_head · head_dim = 128` from `attention.key_length`.
fn write_qwen3_wide_head(dir: &std::path::Path, fmt: Format, seed: u64) -> PathBuf {
    use weights::{generate_norm, generate_weights, Rng};
    use writer::GgufWriter;

    const D: usize = 128;
    const N_HEAD: usize = 8;
    const HD: usize = 32;
    const N_KV: usize = 4;
    const N_LAYER: usize = 2;
    const FF: usize = 256;
    const QD: usize = N_HEAD * HD;
    const KD: usize = N_KV * HD;
    const VOCAB: usize = vocab::VOCAB_SIZE;

    let mut rng = Rng::new(seed);
    let mut w = GgufWriter::new();
    w.str("general.architecture", "qwen3");
    let k = |s: &str| format!("qwen3.{s}");
    w.u32(&k("block_count"), N_LAYER as u32);
    w.u32(&k("embedding_length"), D as u32);
    w.u32(&k("attention.head_count"), N_HEAD as u32);
    w.u32(&k("attention.head_count_kv"), N_KV as u32);
    w.u32(&k("attention.key_length"), HD as u32);
    w.u32(&k("attention.value_length"), HD as u32);
    w.u32(&k("feed_forward_length"), FF as u32);
    w.u32(&k("context_length"), MAX_CTX as u32);
    w.u32(&k("vocab_size"), VOCAB as u32);
    w.u32(&k("rope.dimension_count"), HD as u32);
    w.f32(&k("rope.freq_base"), 10_000.0);
    w.f32(&k("attention.layer_norm_rms_epsilon"), 1e-6);
    vocab::add_tokenizer_metadata(&mut w, "qwen2");
    w.str(
        "tokenizer.chat_template",
        vocab::chat_template(vocab::TemplateKind::Qwen3),
    );

    let mat = |w: &mut GgufWriter, rng: &mut Rng, name: &str, cols: usize, rows: usize| {
        w.add_tensor(
            name,
            &[cols as u64, rows as u64],
            fmt,
            generate_weights(fmt, cols * rows, rng),
        );
    };
    let norm = |w: &mut GgufWriter, rng: &mut Rng, name: &str, n: usize| {
        w.add_tensor(name, &[n as u64], Format::F32, generate_norm(n, rng));
    };
    mat(&mut w, &mut rng, "token_embd.weight", D, VOCAB);
    for i in 0..N_LAYER {
        let p = |name: &str| format!("blk.{i}.{name}");
        norm(&mut w, &mut rng, &p("attn_norm.weight"), D);
        mat(&mut w, &mut rng, &p("attn_q.weight"), D, QD);
        mat(&mut w, &mut rng, &p("attn_k.weight"), D, KD);
        mat(&mut w, &mut rng, &p("attn_v.weight"), D, KD);
        norm(&mut w, &mut rng, &p("attn_q_norm.weight"), HD);
        norm(&mut w, &mut rng, &p("attn_k_norm.weight"), HD);
        mat(&mut w, &mut rng, &p("attn_output.weight"), QD, D);
        norm(&mut w, &mut rng, &p("ffn_norm.weight"), D);
        mat(&mut w, &mut rng, &p("ffn_gate.weight"), D, FF);
        mat(&mut w, &mut rng, &p("ffn_up.weight"), D, FF);
        mat(&mut w, &mut rng, &p("ffn_down.weight"), FF, D);
    }
    norm(&mut w, &mut rng, "output_norm.weight", D);
    mat(&mut w, &mut rng, "output.weight", D, VOCAB);
    let path = dir.join("qwen3-wide-head.gguf");
    w.write_to_file(&path).expect("write synthetic Qwen3 F16");
    path
}

/// Qwen2/Qwen2.5: optional Q/K/V biases applied before NeoX RoPE. F16 weights
/// make the CPU path use exact f32 activations, so hidden and K/V are near
/// bit-identical and the greedy tokens must match 8/8.
#[test]
fn qwen2_bias_neox_matches_cpu_hidden_and_decode_tokens() {
    let dir = tmpdir("qwen2");
    let shape = models::Dense {
        d_model: 128,
        n_layer: 3,
        n_head: 8,
        n_head_kv: 4,
        n_ff: 256,
        ctx: MAX_CTX,
        tied: false,
    };
    let path = models::write_dense(&dir, "qwen2", Format::F16, 0x0512, shape);
    let model = peregrine_models::open(&path).expect("open synthetic Qwen2 F16");
    let backend = Arc::new(
        AccelerateLlamaPrefill::from_model(&model).expect("build Accelerate Qwen2 prefill"),
    );
    assert_eq!(backend.name(), "accelerate-llama-prefill");

    check_hidden_and_kv(&model, &backend, &PROMPT);

    let (cpu, _) = decode_tokens(model.clone(), None, None);
    let (offloaded, calls) = decode_tokens(model, Some(backend), None);
    assert!(
        calls >= 1,
        "the engine never handed a Qwen2 chunk to the backend"
    );
    assert_eq!(
        offloaded, cpu,
        "Qwen2 offloaded prefill changed the decoded tokens"
    );
    assert!(offloaded.iter().any(|&t| t != PROMPT[PROMPT.len() - 1]));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Qwen3: per-head Q/K RMSNorm before NeoX RoPE, and a wider query width than
/// the residual (`q_dim = 256`, `d_model = 128`, `head_dim = 32`).
#[test]
fn qwen3_head_norm_wide_head_neox_matches_cpu_hidden_and_decode_tokens() {
    let dir = tmpdir("qwen3");
    let path = write_qwen3_wide_head(&dir, Format::F16, 0x0773);
    let model = peregrine_models::open(&path).expect("open synthetic Qwen3 F16");
    assert_eq!(model.cfg.q_dim(), 256);
    assert_eq!(model.cfg.d_model, 128);
    let backend = Arc::new(
        AccelerateLlamaPrefill::from_model(&model).expect("build Accelerate Qwen3 prefill"),
    );

    check_hidden_and_kv(&model, &backend, &PROMPT);

    let (cpu, _) = decode_tokens(model.clone(), None, None);
    let (offloaded, calls) = decode_tokens(model, Some(backend), None);
    assert!(
        calls >= 1,
        "the engine never handed a Qwen3 chunk to the backend"
    );
    assert_eq!(
        offloaded, cpu,
        "Qwen3 offloaded prefill changed the decoded tokens"
    );
    assert!(offloaded.iter().any(|&t| t != PROMPT[PROMPT.len() - 1]));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Gemma 3: `√d_model` embedding scale, four RMSNorms, per-head Q/K norms,
/// GeGLU, Gemma's attention scale, and five local (window 16 / base 10k) plus
/// one global (base 1M) layer.
#[test]
fn gemma3_geglu_window_matches_cpu_hidden_and_decode_tokens() {
    let dir = tmpdir("gemma3");
    let shape = models::Gemma3Config {
        d_model: 128,
        n_layer: 6, // five local, one global with llama.cpp's default pattern
        n_head: 8,
        n_head_kv: 4,
        n_ff: 256,
        ctx: MAX_CTX,
        sliding_window: 16,
        rope: models::Rope::None,
    };
    let path = models::write_gemma3(&dir, Format::F16, 0x093, shape);
    let model = peregrine_models::open(&path).expect("open synthetic Gemma 3 F16");
    let backend = Arc::new(
        AccelerateLlamaPrefill::from_model(&model).expect("build Accelerate Gemma 3 prefill"),
    );

    check_hidden_and_kv(&model, &backend, &PROMPT);

    let (cpu, _) = decode_tokens(model.clone(), None, None);
    let (offloaded, calls) = decode_tokens(model, Some(backend), None);
    assert!(
        calls >= 1,
        "the engine never handed a Gemma 3 chunk to the backend"
    );
    assert_eq!(
        offloaded, cpu,
        "Gemma 3 offloaded prefill changed the decoded tokens"
    );
    assert!(offloaded.iter().any(|&t| t != PROMPT[PROMPT.len() - 1]));
    let _ = std::fs::remove_dir_all(&dir);
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// Real M4 end-to-end A/B: synthetic Llama F16, CPU 1/4/8 threads against one
/// `AccelerateLlamaPrefill` instance, 3 runs per cell, median TTFT, cosine and
/// token parity. Ignored in CI; run with `--ignored --nocapture`.
#[test]
#[ignore = "genuine M4 timing benchmark (minutes); not a CI gate"]
fn m4_end_to_end_prefill_ab() {
    let dir = tmpdir("m4-ab");
    let shape = models::Dense {
        d_model: 1024,
        n_layer: 8,
        n_head: 16,
        n_head_kv: 4,
        n_ff: 2816,
        ctx: 4096,
        tied: false,
    };
    let path = models::write_dense(&dir, "llama", Format::F16, 0x4d34, shape);
    let model = peregrine_models::open(&path).expect("open synthetic llama F16");
    let backend = Arc::new(AccelerateLlamaPrefill::from_model(&model).unwrap());
    let n_vocab = model.cfg.n_vocab;

    for &prompt_len in &[512usize, 2048usize] {
        let prompt: Vec<u32> = (0..prompt_len)
            .map(|i| ((i * 7 + 3) % (n_vocab - 2)) as u32)
            .collect();
        let mut cpu_med = std::collections::BTreeMap::new();
        let mut reference = Vec::new();
        for &threads in &[1usize, 4, 8] {
            let mut times = Vec::new();
            for _ in 0..3 {
                let mut e = Engine::new(model.clone(), threads, prompt_len + 16, 1, KvPrec::F16, 0);
                let t0 = Instant::now();
                e.admit(prompt.clone(), slot_cfg()).unwrap();
                let mut out = Vec::new();
                let mut ttft = 0.0;
                while e.active() > 0 && out.len() < TOKENS {
                    for em in e.step() {
                        if ttft == 0.0 {
                            ttft = t0.elapsed().as_secs_f64();
                        }
                        out.push(em.token);
                    }
                }
                assert_eq!(out.len(), TOKENS);
                if reference.is_empty() {
                    reference = out.clone();
                }
                assert_eq!(out, reference, "CPU token count changed with threads");
                times.push(ttft);
            }
            cpu_med.insert(threads, median(&mut times));
        }
        let mut acc_times = Vec::new();
        let mut acc_tokens = Vec::new();
        for _ in 0..3 {
            let mut e = Engine::new(model.clone(), 4, prompt_len + 16, 1, KvPrec::F16, 0);
            e.set_prefill_offload(backend.clone());
            let t0 = Instant::now();
            e.admit(prompt.clone(), slot_cfg()).unwrap();
            let mut out = Vec::new();
            let mut ttft = 0.0;
            while e.active() > 0 && out.len() < TOKENS {
                for em in e.step() {
                    if ttft == 0.0 {
                        ttft = t0.elapsed().as_secs_f64();
                    }
                    out.push(em.token);
                }
            }
            assert_eq!(out.len(), TOKENS);
            if acc_tokens.is_empty() {
                acc_tokens = out.clone();
            }
            assert_eq!(out, acc_tokens, "Accelerate tokens changed between runs");
            acc_times.push(ttft);
        }
        assert!(backend.calls() >= 3, "offload never ran");
        assert_eq!(
            acc_tokens, reference,
            "offloaded prefill changed the tokens"
        );

        // Hidden parity on the benchmarked shape and the full prompt
        // (post-output_norm rows, one per token).
        let hd = &prompt[..];
        let ctx = hd.len() + 2;
        let mut kv_cpu = KvCache::new(
            KvPrec::F16,
            model.cfg.kv_layers(),
            model.cfg.n_kv_head,
            model.cfg.head_dim,
            ctx,
        );
        let mut kv_acc = KvCache::new(
            KvPrec::F16,
            model.cfg.kv_layers(),
            model.cfg.n_kv_head,
            model.cfg.head_dim,
            ctx,
        );
        let pool = Pool::new(4);
        let mut st = model.new_state(hd.len(), 2, ctx, pool.width());
        let mut stats = StepStats::default();
        st.want_hidden = true;
        model
            .forward_marked(&mut st, &mut kv_cpu, &pool, hd, 0, &[], &[], &mut stats)
            .unwrap();
        let mut hidden = vec![0.0f32; hd.len() * model.cfg.d_model];
        backend
            .prefill_chunk(hd, 0, &mut kv_acc, Some(&mut hidden))
            .unwrap();
        let sim = cosine(&st.hidden[..hidden.len()], &hidden);
        assert!(sim >= 0.99999, "benchmark shape hidden cosine {sim}");

        let acc = median(&mut acc_times);
        println!("prompt_len={prompt_len} hidden_cosine={sim:.12} token_parity=true");
        for (&t, &cpu) in cpu_med.iter() {
            let tok_s_cpu = prompt_len as f64 / cpu;
            let tok_s_acc = prompt_len as f64 / acc;
            println!(
                "N05_AB prompt={prompt_len} cpu_threads={t} cpu_ttft_ms={:.3} \
                 cpu_tok_s={tok_s_cpu:.2} acc_ttft_ms={:.3} acc_tok_s={tok_s_acc:.2} \
                 speedup={:.3}x",
                cpu * 1e3,
                acc * 1e3,
                cpu / acc
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
