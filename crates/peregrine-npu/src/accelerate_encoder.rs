//! Whole-pass BERT encoder on macOS Accelerate (N06, ADR 0009).
//!
//! `AccelerateBertEncoder` transcribes `peregrine-models/src/bert/mod.rs` onto
//! the same FP32 GEMM backend the dense prefill uses: token + token-type (row
//! 0) + absolute-position embeddings, a LayerNorm, then post-norm blocks —
//! Q/K/V with biases, full bidirectional attention at `1/√head_dim`, the
//! output projection with its bias, a residual and a LayerNorm, then the FFN
//! (exact GELU), its bias, a residual and a second LayerNorm. Nothing is
//! causal, nothing is cached, and the layer's output *is* its normalised
//! value: the next layer applies no pre-norm.
//!
//! As everywhere in this crate, weights are dequantised once at construction
//! with the engine's own reference decoder; every projection is a single
//! `sgemm_nt` over all the text's rows. There is no `unsafe` here: the only FFI
//! boundary is [`crate::accelerate`].

use crate::accelerate::AccelerateDevice;
use crate::accelerate_prefill::{dequant_panels, matrix, vector};
use peregrine_core::format::{cast_f32_slice, f16};
use peregrine_core::gguf::Format;
use peregrine_core::model::{Config, Model, Weights};
use peregrine_core::offload::{EncoderOffload, NPU_BUCKETS};
use peregrine_core::vmath::{det_exp, gelu_erf_rows, layer_norm_row};
use std::sync::atomic::{AtomicUsize, Ordering};

/// One post-norm BERT layer, with all biases materialised (absent tensors are
/// zeros, exactly as llama.cpp's `TENSOR_NOT_REQUIRED` reader does).
struct BertLayer {
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    bq: Vec<f32>,
    bk: Vec<f32>,
    bv: Vec<f32>,
    bo: Vec<f32>,
    up_b: Vec<f32>,
    down_b: Vec<f32>,
    attn_norm_w: Vec<f32>,
    attn_norm_b: Vec<f32>,
    out_norm_w: Vec<f32>,
    out_norm_b: Vec<f32>,
}

/// An opt-in whole-text BERT encoder for GGUF files with
/// `general.architecture = "bert"`.
pub struct AccelerateBertEncoder {
    cfg: Config,
    dev: AccelerateDevice,
    d: usize,
    hd: usize,
    n_head: usize,
    n_ff: usize,
    n_vocab: usize,
    n_pos: usize,
    eps: f32,
    tok_embd: Vec<f32>,
    pos_embd: Vec<f32>,
    type_row0: Vec<f32>,
    tok_norm_w: Vec<f32>,
    tok_norm_b: Vec<f32>,
    layers: Vec<BertLayer>,
    calls: AtomicUsize,
}

impl std::fmt::Debug for AccelerateBertEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AccelerateBertEncoder")
            .field("arch", &self.cfg.arch_name)
            .field("layers", &self.layers.len())
            .field("calls", &self.calls())
            .finish()
    }
}

impl AccelerateBertEncoder {
    /// Build from a loaded `bert` model. Unsupported architectures, missing
    /// tensors and malformed geometry return an `Err` so the caller can keep
    /// the CPU encoder in charge (ADR 0009).
    pub fn from_model(model: &Model) -> Result<Self, String> {
        let cfg = &model.cfg;
        if cfg.arch_name != "bert" {
            return Err(format!(
                "accelerate BERT encoder: architecture {:?} is not `bert`",
                cfg.arch_name
            ));
        }
        let w = model.weights();
        let d = cfg.d_model;
        let hd = cfg.head_dim;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        if d == 0
            || hd == 0
            || cfg.n_head == 0
            || cfg.n_ff == 0
            || qd != d
            || kvd != d
            || hd * cfg.n_head != d
        {
            return Err(format!(
                "accelerate BERT encoder: implausible config {cfg:?}"
            ));
        }

        let dev = AccelerateDevice::open()?;
        let pos_t = w.tensor("position_embd.weight")?;
        if pos_t.dims.len() != 2 || pos_t.dims[0] as usize != d || pos_t.dims[1] == 0 {
            return Err(format!(
                "accelerate BERT encoder: position_embd.weight is {:?}, expected [{d}, positions]",
                pos_t.dims
            ));
        }
        let n_pos = pos_t.dims[1] as usize;
        let tok_embd = matrix(w, "token_embd.weight", d, cfg.n_vocab)?;
        let pos_embd = matrix(w, "position_embd.weight", d, n_pos)?;
        // llama.cpp hardcodes token type 0 for every token; the table may be
        // written 1-d (one type) or 2-d `[d, n_types]`. Row 0 is all we read.
        let type_row0 = match w.tensor("token_types.weight") {
            Ok(_) => first_row(w, "token_types.weight", d)?,
            Err(_) => vec![0.0f32; d],
        };
        let tok_norm_w = vector(w, "token_embd_norm.weight", d)?;
        let tok_norm_b = vector(w, "token_embd_norm.bias", d)?;

        let bias_or_zero = |name: &str, n: usize| -> Result<Vec<f32>, String> {
            if w.tensor(name).is_ok() {
                vector(w, name, n)
            } else {
                Ok(vec![0.0f32; n])
            }
        };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = |name: &str| format!("blk.{i}.{name}");
            layers.push(BertLayer {
                wq: matrix(w, &p("attn_q.weight"), d, qd)?,
                wk: matrix(w, &p("attn_k.weight"), d, kvd)?,
                wv: matrix(w, &p("attn_v.weight"), d, kvd)?,
                wo: matrix(w, &p("attn_output.weight"), qd, d)?,
                up: matrix(w, &p("ffn_up.weight"), d, cfg.n_ff)?,
                down: matrix(w, &p("ffn_down.weight"), cfg.n_ff, d)?,
                bq: bias_or_zero(&p("attn_q.bias"), qd)?,
                bk: bias_or_zero(&p("attn_k.bias"), kvd)?,
                bv: bias_or_zero(&p("attn_v.bias"), kvd)?,
                bo: bias_or_zero(&p("attn_output.bias"), d)?,
                up_b: bias_or_zero(&p("ffn_up.bias"), cfg.n_ff)?,
                down_b: bias_or_zero(&p("ffn_down.bias"), d)?,
                attn_norm_w: vector(w, &p("attn_output_norm.weight"), d)?,
                attn_norm_b: vector(w, &p("attn_output_norm.bias"), d)?,
                out_norm_w: vector(w, &p("layer_output_norm.weight"), d)?,
                out_norm_b: vector(w, &p("layer_output_norm.bias"), d)?,
            });
        }

        Ok(Self {
            cfg: *cfg,
            dev,
            d,
            hd,
            n_head: cfg.n_head,
            n_ff: cfg.n_ff,
            n_vocab: cfg.n_vocab,
            n_pos,
            eps: cfg.eps,
            tok_embd,
            pos_embd,
            type_row0,
            tok_norm_w,
            tok_norm_b,
            layers,
            calls: AtomicUsize::new(0),
        })
    }

    /// How many texts this backend has encoded (for tests and telemetry).
    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }

    /// Full bidirectional softmax attention, one query head at a time. `q`
    /// already carries the `1/√head_dim` scale, as in `bert/mod.rs` (which
    /// passes `kq_scale = 1` to the attention block).
    fn attend(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        out: &mut [f32],
        rows: usize,
    ) -> Result<(), String> {
        let (hd, qd) = (self.hd, self.d);
        for h in 0..self.n_head {
            let mut qt = vec![0.0f32; rows * hd];
            let mut kp = vec![0.0f32; rows * hd];
            let mut vp = vec![0.0f32; rows * hd];
            for r in 0..rows {
                qt[r * hd..(r + 1) * hd]
                    .copy_from_slice(&q[r * qd + h * hd..r * qd + (h + 1) * hd]);
                kp[r * hd..(r + 1) * hd]
                    .copy_from_slice(&k[r * qd + h * hd..r * qd + (h + 1) * hd]);
                vp[r * hd..(r + 1) * hd]
                    .copy_from_slice(&v[r * qd + h * hd..r * qd + (h + 1) * hd]);
            }
            let mut scores = vec![0.0f32; rows * rows];
            self.dev.sgemm_nt(rows, rows, hd, &qt, &kp, &mut scores)?;
            for r in 0..rows {
                let s = &mut scores[r * rows..(r + 1) * rows];
                let max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let denom = s
                    .iter()
                    .fold(0.0f64, |acc, &x| acc + det_exp(x - max) as f64);
                let inv = 1.0 / denom;
                for x in s.iter_mut() {
                    *x = (det_exp(*x - max) as f64 * inv) as f32;
                }
            }
            let mut tile = vec![0.0f32; rows * hd];
            self.dev.sgemm_nn(rows, hd, rows, &scores, &vp, &mut tile)?;
            for r in 0..rows {
                out[r * qd + h * hd..r * qd + (h + 1) * hd]
                    .copy_from_slice(&tile[r * hd..(r + 1) * hd]);
            }
        }
        Ok(())
    }
}

impl EncoderOffload for AccelerateBertEncoder {
    fn name(&self) -> &'static str {
        "accelerate-bert-encoder"
    }

    fn buckets(&self) -> &'static [usize] {
        NPU_BUCKETS
    }

    fn run_tokens(&self, tokens: &[u32], out_hidden: &mut [f32]) -> Result<(), String> {
        if tokens.is_empty() {
            return Err("accelerate BERT encoder: an empty text".into());
        }
        let rows = tokens.len();
        if rows > self.n_pos {
            return Err(format!(
                "accelerate BERT encoder: {} tokens exceed the {} position rows",
                rows, self.n_pos
            ));
        }
        if out_hidden.len() < rows * self.d {
            return Err(format!(
                "accelerate BERT encoder: out_hidden needs {} floats, got {}",
                rows * self.d,
                out_hidden.len()
            ));
        }
        for &t in tokens {
            if t as usize >= self.n_vocab {
                return Err(format!(
                    "accelerate BERT encoder: token {t} is outside the vocabulary of {}",
                    self.n_vocab
                ));
            }
        }

        let (d, ff, hd) = (self.d, self.n_ff, self.hd);
        let mut x = vec![0.0f32; rows * d];
        let mut xb = vec![0.0f32; rows * d];
        let mut xb2 = vec![0.0f32; rows * d];
        let mut q = vec![0.0f32; rows * d];
        let mut k = vec![0.0f32; rows * d];
        let mut v = vec![0.0f32; rows * d];
        let mut hb = vec![0.0f32; rows * ff];

        // token + token type (row 0) + absolute position.
        for (r, &tok) in tokens.iter().enumerate() {
            let src = tok as usize * d;
            let dst = &mut x[r * d..(r + 1) * d];
            for (i, xv) in dst.iter_mut().enumerate() {
                *xv = self.tok_embd[src + i] + self.type_row0[i] + self.pos_embd[r * d + i];
            }
        }
        // `token_embd_norm` feeds the first block: the layer input is its output.
        for r in 0..rows {
            layer_norm_row(
                &x[r * d..(r + 1) * d],
                &self.tok_norm_w,
                &self.tok_norm_b,
                self.eps,
                &mut xb[r * d..(r + 1) * d],
            );
        }
        x.copy_from_slice(&xb[..rows * d]);

        let scale = 1.0 / (hd as f32).sqrt();
        for l in &self.layers {
            // ---- q/k/v (+ biases), then the query scale ----
            self.dev.sgemm_nt(rows, d, d, &x, &l.wq, &mut q)?;
            self.dev.sgemm_nt(rows, d, d, &x, &l.wk, &mut k)?;
            self.dev.sgemm_nt(rows, d, d, &x, &l.wv, &mut v)?;
            for r in 0..rows {
                for i in 0..d {
                    q[r * d + i] = (q[r * d + i] + l.bq[i]) * scale;
                    k[r * d + i] += l.bk[i];
                    v[r * d + i] += l.bv[i];
                }
            }

            // ---- full bidirectional attention ----
            self.attend(&q, &k, &v, &mut xb, rows)?;

            // ---- attn_output (+ bias), residual, attn_output_norm ----
            self.dev.sgemm_nt(rows, d, d, &xb, &l.wo, &mut xb2)?;
            for r in 0..rows {
                let row = &mut xb2[r * d..(r + 1) * d];
                for i in 0..d {
                    row[i] = (row[i] + l.bo[i]) + x[r * d + i];
                }
                layer_norm_row(
                    row,
                    &l.attn_norm_w,
                    &l.attn_norm_b,
                    self.eps,
                    &mut x[r * d..(r + 1) * d],
                );
            }

            // ---- ffn_up (+ bias), exact GELU, ffn_down (+ bias) ----
            self.dev.sgemm_nt(rows, ff, d, &x, &l.up, &mut hb)?;
            for r in 0..rows {
                let row = &mut hb[r * ff..(r + 1) * ff];
                for (o, &b) in row.iter_mut().zip(&l.up_b) {
                    *o += b;
                }
                gelu_erf_rows(row);
            }
            self.dev.sgemm_nt(rows, d, ff, &hb, &l.down, &mut xb2)?;
            for r in 0..rows {
                let row = &mut xb2[r * d..(r + 1) * d];
                for i in 0..d {
                    row[i] = (row[i] + l.down_b[i]) + x[r * d + i];
                }
                // The layer's output is its normalised value: the next layer
                // applies no pre-norm (post-norm encoder).
                layer_norm_row(
                    row,
                    &l.out_norm_w,
                    &l.out_norm_b,
                    self.eps,
                    &mut x[r * d..(r + 1) * d],
                );
            }
        }

        out_hidden[..rows * d].copy_from_slice(&x[..rows * d]);
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

/// The first row of a token-type table, which the converter may write 1-d
/// (one type) or 2-d `[d_model, n_types]`.
fn first_row(w: &Weights, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let t = w.tensor(name)?;
    if t.dims.len() > 2 || t.dims.first().copied().unwrap_or(0) as usize != n {
        return Err(format!(
            "accelerate BERT encoder: {name} is {:?}, expected [{n}, types]",
            t.dims
        ));
    }
    let bytes = w.bytes(t);
    match t.kind {
        Format::F32 => {
            if bytes.len() < n * 4 {
                return Err(format!("accelerate BERT encoder: {name} is too short"));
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
                return Err(format!("accelerate BERT encoder: {name} is too short"));
            }
            Ok((0..n)
                .map(|i| {
                    let o = i * 2;
                    f16(u16::from_le_bytes([bytes[o], bytes[o + 1]]))
                })
                .collect())
        }
        fmt if fmt.is_supported() => dequant_panels(fmt, bytes, n, 1, name),
        other => Err(format!(
            "accelerate BERT encoder: {name} is {}, expected F16/F32 or a supported quantisation",
            other.label()
        )),
    }
}
