//! Whole-chunk Llama prefill on macOS Accelerate (N04, ADR 0009).
//!
//! `AccelerateLlamaPrefill` dequantises a dense Llama GGUF's F16/F32 matrices
//! into contiguous f32 panels once, at construction. Every projection of every
//! prefill chunk then goes through [`AccelerateDevice::sgemm_nt`] — one BLAS
//! call for all the chunk's rows at once, with the GGUF `[out, in]` weight rows
//! passed unchanged. The remainder of the forward (RMSNorm, RoPE, causal GQA,
//! SwiGLU, residuals) is plain safe Rust following
//! `peregrine-models/src/dense/mod.rs` and `peregrine-models/src/layer.rs`.
//!
//! There is no `unsafe` in this file: the only FFI boundary is
//! [`crate::accelerate`], and K/V writes use `KvCache`'s safe public API. The
//! backend is opt-in; an engine without one attached runs the unchanged CPU
//! path (ADR 0003).

use crate::accelerate::AccelerateDevice;
use peregrine_core::blocks::rope::{build_rope_table, rope};
use peregrine_core::format::{cast_f32_slice, f16};
use peregrine_core::gguf::Format;
use peregrine_core::kv::{KvCache, KvPrec};
use peregrine_core::model::{Config, Model, Weights};
use peregrine_core::offload::{PrefillOffload, NPU_BUCKETS};
use peregrine_core::vmath::{det_exp, sumsq_f64, swiglu};
use std::sync::atomic::{AtomicUsize, Ordering};

/// One layer's dequantised matrices, in GGUF's `[out_dim, in_dim]` row order.
struct Layer {
    attn_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

/// An opt-in whole-chunk prefill backend for dense Llama-family GGUF files.
///
/// F16 and F32 weights are copied into f32 once here (never per chunk); other
/// formats are refused at construction rather than silently approximated. The
/// backend is `Send + Sync` because every call allocates its own scratch and
/// only shares immutable weights plus a call counter.
pub struct AccelerateLlamaPrefill {
    cfg: Config,
    dev: AccelerateDevice,
    embd: Vec<f32>,
    out_norm: Vec<f32>,
    layers: Vec<Layer>,
    /// The engine's own deterministic sin/cos table, so RoPE is the same
    /// convention (classic pairs for Llama, NeoX when a config asks for it).
    rope_table: Vec<f32>,
    calls: AtomicUsize,
}

impl std::fmt::Debug for AccelerateLlamaPrefill {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AccelerateLlamaPrefill")
            .field("arch", &self.cfg.arch_name)
            .field("layers", &self.layers.len())
            .field("calls", &self.calls())
            .finish()
    }
}

impl AccelerateLlamaPrefill {
    /// Build from a loaded file's weights and config, with no per-frequency
    /// RoPE factor table. Plain Llama files have none.
    ///
    /// Prefer [`Self::from_model`] for a real model: it also carries the
    /// Llama-3.x `rope_freqs.weight` factors when the file has them.
    pub fn from_weights(w: &Weights, cfg: &Config) -> Result<Self, String> {
        Self::from_parts(w, cfg, None)
    }

    /// Build from a loaded model, including its per-frequency RoPE factors.
    pub fn from_model(model: &Model) -> Result<Self, String> {
        Self::from_parts(model.weights(), &model.cfg, model.rope_factors.as_deref())
    }

    /// How many chunks this backend has run (for tests and telemetry).
    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }

    fn from_parts(w: &Weights, cfg: &Config, rope_factors: Option<&[f32]>) -> Result<Self, String> {
        if cfg.arch_name != "llama" {
            return Err(format!(
                "accelerate prefill: architecture {:?} is not a dense Llama; \
                 only llama's order (attn_norm → Q/K/V → RoPE → GQA → Wo → \
                 ffn_norm → gate/up → SwiGLU → down) is implemented",
                cfg.arch_name
            ));
        }
        if cfg.rope_yarn.is_some() {
            return Err("accelerate prefill: YaRN RoPE is not implemented".into());
        }
        if cfg.n_layer == 0
            || cfg.d_model == 0
            || cfg.n_head == 0
            || cfg.n_kv_head == 0
            || cfg.head_dim == 0
            || cfg.n_ff == 0
            || !cfg.n_head.is_multiple_of(cfg.n_kv_head)
        {
            return Err(format!("accelerate prefill: implausible config {cfg:?}"));
        }
        if cfg.rope_dim == 0 || !cfg.rope_dim.is_multiple_of(2) || cfg.rope_dim > cfg.head_dim {
            return Err(format!(
                "accelerate prefill: implausible rope_dim {} for head_dim {}",
                cfg.rope_dim, cfg.head_dim
            ));
        }

        let dev = AccelerateDevice::open()?;
        let d = cfg.d_model;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let embd = matrix(w, "token_embd.weight", d, cfg.n_vocab)?;
        let out_norm = vector(w, "output_norm.weight", d)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for li in 0..cfg.n_layer {
            let p = |name: &str| format!("blk.{li}.{name}");
            layers.push(Layer {
                attn_norm: vector(w, &p("attn_norm.weight"), d)?,
                wq: matrix(w, &p("attn_q.weight"), d, qd)?,
                wk: matrix(w, &p("attn_k.weight"), d, kvd)?,
                wv: matrix(w, &p("attn_v.weight"), d, kvd)?,
                wo: matrix(w, &p("attn_output.weight"), d, d)?,
                ffn_norm: vector(w, &p("ffn_norm.weight"), d)?,
                gate: matrix(w, &p("ffn_gate.weight"), d, cfg.n_ff)?,
                up: matrix(w, &p("ffn_up.weight"), d, cfg.n_ff)?,
                down: matrix(w, &p("ffn_down.weight"), cfg.n_ff, d)?,
            });
        }
        // One position more than the model's own context, like the engine's
        // `max_ctx`: a Llama turn stops one position short of a full cache.
        let rope_table =
            build_rope_table(cfg.rope_dim, cfg.rope_base, cfg.ctx_train + 1, rope_factors);
        Ok(Self {
            cfg: *cfg,
            dev,
            embd,
            out_norm,
            layers,
            rope_table,
            calls: AtomicUsize::new(0),
        })
    }

    /// One RMSNorm row, the same f64 sum and f32 rounding as
    /// `peregrine_core::blocks::norm::rmsnorm_into`.
    fn norm_row(&self, weight: &[f32], x: &[f32], out: &mut [f32]) {
        let ss = sumsq_f64(x) / x.len() as f64;
        let inv = (1.0 / (ss + self.cfg.eps as f64).sqrt()) as f32;
        for ((o, &xi), &wi) in out.iter_mut().zip(x).zip(weight) {
            *o = xi * inv * wi;
        }
    }
}

impl PrefillOffload for AccelerateLlamaPrefill {
    fn name(&self) -> &'static str {
        "accelerate-llama-prefill"
    }

    fn buckets(&self) -> &'static [usize] {
        NPU_BUCKETS
    }

    fn prefill_chunk(
        &self,
        tokens: &[u32],
        pos_start: usize,
        kv: &mut KvCache,
        out_last_hidden: Option<&mut [f32]>,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Err("accelerate prefill: an empty chunk".into());
        }
        // Refuse before writing anything: the trait promises an error leaves
        // the caller's cache and hidden buffer untouched.
        match kv.prec() {
            KvPrec::F16 | KvPrec::F32 => {}
            KvPrec::I8 => {
                return Err("accelerate prefill: the rotated int8 KV cache is not supported".into())
            }
        }
        if kv.rotated() {
            return Err("accelerate prefill: a rotated KV cache is not supported".into());
        }
        let cfg = &self.cfg;
        let (d, hd, qd, kvd, ff) = (
            cfg.d_model,
            cfg.head_dim,
            cfg.q_dim(),
            cfg.kv_dim(),
            cfg.n_ff,
        );
        if kv.n_layer() != cfg.n_layer || kv.n_kv_head() != cfg.n_kv_head || kv.head_dim() != hd {
            return Err(format!(
                "accelerate prefill: cache geometry ({} layers, {} kv heads, head_dim {}) \
                 does not match the model ({} layers, {} kv heads, head_dim {})",
                kv.n_layer(),
                kv.n_kv_head(),
                kv.head_dim(),
                cfg.n_layer,
                cfg.n_kv_head,
                hd
            ));
        }
        let rows = tokens.len();
        let pos_end = pos_start
            .checked_add(rows)
            .ok_or("accelerate prefill: position overflow")?;
        if pos_end > kv.max_ctx() {
            return Err(format!(
                "accelerate prefill: positions {pos_start}..{pos_end} exceed the cache's {}",
                kv.max_ctx()
            ));
        }
        let half = cfg.rope_dim / 2;
        if pos_end * half * 2 > self.rope_table.len() {
            return Err(format!(
                "accelerate prefill: position {pos_end} exceeds the RoPE table of {} positions",
                self.rope_table.len() / (half * 2)
            ));
        }
        for &t in tokens {
            if t as usize >= cfg.n_vocab {
                return Err(format!(
                    "accelerate prefill: token {t} is outside the vocabulary of {}",
                    cfg.n_vocab
                ));
            }
        }
        if let Some(out) = &out_last_hidden {
            if out.len() < rows * d {
                return Err(format!(
                    "accelerate prefill: last_hidden needs {} floats, got {}",
                    rows * d,
                    out.len()
                ));
            }
        }

        // Per-call scratch. No weights are converted or copied here: the
        // panels in `self` are read-only and reused by every chunk.
        let mut x = vec![0.0f32; rows * d];
        let mut xb = vec![0.0f32; rows * d];
        let mut xb2 = vec![0.0f32; rows * d];
        let mut q = vec![0.0f32; rows * qd];
        let mut k = vec![0.0f32; rows * kvd];
        let mut v = vec![0.0f32; rows * kvd];
        let mut attn_out = vec![0.0f32; rows * qd];
        let mut gate = vec![0.0f32; rows * ff];
        let mut up = vec![0.0f32; rows * ff];
        let mut k_ctx = vec![0.0f32; pos_end * hd];
        let mut v_ctx = vec![0.0f32; pos_end * hd];
        let gqa = cfg.gqa();
        let mg = rows * gqa;
        let mut q_group = vec![0.0f32; mg * hd];
        // Scores and weights are the same buffer: one row per (chunk row,
        // query head in this GQA group), one column per cached position.
        let mut scores = vec![0.0f32; mg * pos_end];
        let mut attn_group = vec![0.0f32; mg * hd];

        // Embedding: ggml's `token_embd` row, with no scale (Llama's
        // `build_inp_embd` applies none).
        for (row, &tok) in tokens.iter().enumerate() {
            let src = tok as usize * d;
            x[row * d..(row + 1) * d].copy_from_slice(&self.embd[src..src + d]);
        }

        let scale = 1.0 / (hd as f32).sqrt();
        for (li, l) in self.layers.iter().enumerate() {
            // ---- attention pre-norm ----
            for row in 0..rows {
                self.norm_row(
                    &l.attn_norm,
                    &x[row * d..(row + 1) * d],
                    &mut xb[row * d..(row + 1) * d],
                );
            }

            // ---- Q/K/V: one sgemm_nt each, all rows at once ----
            self.dev.sgemm_nt(rows, qd, d, &xb, &l.wq, &mut q)?;
            self.dev.sgemm_nt(rows, kvd, d, &xb, &l.wk, &mut k)?;
            self.dev.sgemm_nt(rows, kvd, d, &xb, &l.wv, &mut v)?;

            // ---- RoPE on Q and K, Llama's classic adjacent pairs ----
            for row in 0..rows {
                let pos = pos_start + row;
                rope(
                    &self.rope_table,
                    &mut q[row * qd..(row + 1) * qd],
                    cfg.n_head,
                    pos,
                    hd,
                    cfg.rope_dim,
                    cfg.rope_neox,
                );
                rope(
                    &self.rope_table,
                    &mut k[row * kvd..(row + 1) * kvd],
                    cfg.n_kv_head,
                    pos,
                    hd,
                    cfg.rope_dim,
                    cfg.rope_neox,
                );
            }

            // ---- write this chunk's K/V straight into the engine's cache ----
            for row in 0..rows {
                let pos = pos_start + row;
                for h in 0..cfg.n_kv_head {
                    let ks = row * kvd + h * hd;
                    kv.put(li, h, pos, &k[ks..ks + hd], &v[ks..ks + hd]);
                }
            }
            kv.advance(pos_end);

            // ---- causal attention, including the already-filled prefix ----
            // The keys and values that were just written are readable now,
            // so a row can attend to every earlier row of this same chunk.
            for kh in 0..cfg.n_kv_head {
                kv.decode_block(true, li, kh, 0, pos_end, &mut k_ctx);
                kv.decode_block(false, li, kh, 0, pos_end, &mut v_ctx);
                // The g query heads sharing this KV head are one matrix:
                // Q_group · K_ctx^T (sgemm_nt) then weights · V_ctx (sgemm_nn).
                for row in 0..rows {
                    for g in 0..gqa {
                        let h = kh * gqa + g;
                        q_group[(row * gqa + g) * hd..(row * gqa + g + 1) * hd]
                            .copy_from_slice(&q[row * qd + h * hd..row * qd + (h + 1) * hd]);
                    }
                }
                self.dev
                    .sgemm_nt(mg, pos_end, hd, &q_group, &k_ctx, &mut scores)?;
                for m in 0..mg {
                    let s = &mut scores[m * pos_end..(m + 1) * pos_end];
                    let visible = pos_start + m / gqa; // last position this row may read
                    let mut max = f32::NEG_INFINITY;
                    for sp in s.iter_mut().take(visible + 1) {
                        *sp *= scale;
                        max = max.max(*sp);
                    }
                    let mut denom = 0.0f64;
                    for &sp in s.iter().take(visible + 1) {
                        denom += det_exp(sp - max) as f64;
                    }
                    let inv = 1.0 / denom;
                    for (p, sp) in s.iter_mut().enumerate() {
                        *sp = if p <= visible {
                            (det_exp(*sp - max) as f64 * inv) as f32
                        } else {
                            0.0
                        };
                    }
                }
                // V is cached as `[positions, head_dim]`, i.e. `[K, N]`, so
                // the value mix is the NoTrans sibling (`sgemm_nn`). The
                // score GEMM above uses `sgemm_nt` because keys are `[N, K]`.
                self.dev
                    .sgemm_nn(mg, hd, pos_end, &scores, &v_ctx, &mut attn_group)?;
                for row in 0..rows {
                    for g in 0..gqa {
                        let h = kh * gqa + g;
                        attn_out[row * qd + h * hd..row * qd + (h + 1) * hd].copy_from_slice(
                            &attn_group[(row * gqa + g) * hd..(row * gqa + g + 1) * hd],
                        );
                    }
                }
            }

            // ---- output projection and the attention residual ----
            self.dev.sgemm_nt(rows, d, qd, &attn_out, &l.wo, &mut xb2)?;
            for (xi, &xo) in x.iter_mut().zip(&xb2) {
                *xi += xo;
            }

            // ---- feed-forward: ffn_norm → gate/up → SwiGLU → down → residual ----
            for row in 0..rows {
                self.norm_row(
                    &l.ffn_norm,
                    &x[row * d..(row + 1) * d],
                    &mut xb[row * d..(row + 1) * d],
                );
            }
            self.dev.sgemm_nt(rows, ff, d, &xb, &l.gate, &mut gate)?;
            self.dev.sgemm_nt(rows, ff, d, &xb, &l.up, &mut up)?;
            for row in 0..rows {
                swiglu(
                    &mut gate[row * ff..(row + 1) * ff],
                    &up[row * ff..(row + 1) * ff],
                );
            }
            self.dev.sgemm_nt(rows, d, ff, &gate, &l.down, &mut xb2)?;
            for (xi, &xo) in x.iter_mut().zip(&xb2) {
                *xi += xo;
            }
        }

        // `last_hidden` is llama.cpp's `result_norm`: the post-`output_norm`
        // rows, one per token, in position order. This is what
        // `layer::write_hidden` writes when the engine asks for hidden states.
        if let Some(out) = out_last_hidden {
            for row in 0..rows {
                self.norm_row(
                    &self.out_norm,
                    &x[row * d..(row + 1) * d],
                    &mut out[row * d..(row + 1) * d],
                );
            }
        }
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

/// Copy a `[in_dim, out_dim]` GGUF matrix into f32 panel order. The bytes are
/// read once, here; no FFI and no per-chunk conversion.
fn matrix(w: &Weights, name: &str, in_dim: usize, out_dim: usize) -> Result<Vec<f32>, String> {
    let t = w.tensor(name)?;
    if t.dims.len() != 2 || t.dims[0] as usize != in_dim || t.dims[1] as usize != out_dim {
        return Err(format!(
            "accelerate prefill: {name} has dims {:?}, expected [{in_dim}, {out_dim}]",
            t.dims
        ));
    }
    let n = in_dim
        .checked_mul(out_dim)
        .ok_or_else(|| format!("accelerate prefill: {name} dimensions overflow"))?;
    let bytes = w.bytes(t);
    match t.kind {
        Format::F32 => {
            if bytes.len() < n * 4 {
                return Err(format!(
                    "accelerate prefill: {name} is too short for {n} f32"
                ));
            }
            if let Some(v) = cast_f32_slice(bytes, n) {
                return Ok(v.to_vec());
            }
            Ok((0..n)
                .map(|i| {
                    let o = i * 4;
                    f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
                })
                .collect())
        }
        Format::F16 => {
            if bytes.len() < n * 2 {
                return Err(format!(
                    "accelerate prefill: {name} is too short for {n} f16"
                ));
            }
            Ok((0..n)
                .map(|i| {
                    let o = i * 2;
                    f16(u16::from_le_bytes([bytes[o], bytes[o + 1]]))
                })
                .collect())
        }
        other => Err(format!(
            "accelerate prefill: {name} is {}, only F16/F32 are supported",
            other.label()
        )),
    }
}

/// Copy a one-dimensional RMSNorm weight vector into f32.
fn vector(w: &Weights, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let t = w.tensor(name)?;
    if t.dims.len() != 1 || t.dims[0] as usize != n {
        return Err(format!(
            "accelerate prefill: {name} has dims {:?}, expected [{n}]",
            t.dims
        ));
    }
    let bytes = w.bytes(t);
    match t.kind {
        Format::F32 => {
            if bytes.len() < n * 4 {
                return Err(format!(
                    "accelerate prefill: {name} is too short for {n} f32"
                ));
            }
            if let Some(v) = cast_f32_slice(bytes, n) {
                return Ok(v.to_vec());
            }
            Ok((0..n)
                .map(|i| {
                    let o = i * 4;
                    f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
                })
                .collect())
        }
        Format::F16 => {
            if bytes.len() < n * 2 {
                return Err(format!(
                    "accelerate prefill: {name} is too short for {n} f16"
                ));
            }
            Ok((0..n)
                .map(|i| {
                    let o = i * 2;
                    f16(u16::from_le_bytes([bytes[o], bytes[o + 1]]))
                })
                .collect())
        }
        other => Err(format!(
            "accelerate prefill: {name} is {}, only F16/F32 are supported",
            other.label()
        )),
    }
}
