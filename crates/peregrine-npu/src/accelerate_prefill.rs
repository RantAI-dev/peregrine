//! Whole-chunk Llama prefill on macOS Accelerate (N04/N05, ADR 0009).
//!
//! `AccelerateLlamaPrefill` dequantises a dense Llama GGUF's matrices into
//! contiguous f32 panels once, at construction. F16/F32 and the common GGUF
//! quantisations (Q8_0, Q4_K, Q5_0, Q5_K, Q6_K) go through the public
//! `peregrine_core::quant::dequant_row` reference decoder, so the panels are
//! bit-for-bit the weights the CPU engine reads. Every projection of every
//! prefill chunk then goes through [`AccelerateDevice::sgemm_nt`] — one BLAS
//! call for all the chunk's rows at once, with the GGUF `[out, in]` weight rows
//! passed unchanged. The remainder of the forward (RMSNorm, RoPE, causal GQA,
//! SwiGLU, residuals) is plain safe Rust following
//! `peregrine-models/src/dense/mod.rs` and `peregrine-models/src/layer.rs`.
//!
//! N05 parallelises the parts N04 left on the calling thread: independent query
//! heads run their score/softmax/value GEMMs on at most four `std::thread::scope`
//! workers (each with an L2-sized `256 × positions` score tile), and the
//! row-wise norms, RoPE and SwiGLU are sharded across row chunks once a chunk
//! reaches [`PAR_ROWS`] rows. Every worker writes a disjoint slice, so no
//! synchronisation or `unsafe` is needed here.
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
use peregrine_core::quant::dequant_row;
use peregrine_core::vmath::{det_exp, sumsq_f64, swiglu};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The M4 has four P-cores. More scoped workers only add contention and make the
/// score tiles compete for the same L2, so this is the hard cap (N05).
const MAX_THREADS: usize = 4;
/// Below this many rows, spawning scoped workers costs more than the row-wise
/// work they save; the sequential body is used instead (N05).
const PAR_ROWS: usize = 64;
/// Query rows per attention tile. `tile × pos_end` f32 scores stay L2-resident
/// instead of allocating a `rows × gqa × pos_end` matrix per head (N05).
const ATTN_TILE_ROWS: usize = 256;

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
/// F16/F32 and the Q4/Q5/Q6/Q8 quantisations are copied into f32 once here
/// (never per chunk); other formats are refused at construction rather than
/// silently approximated. The backend is `Send + Sync` because every call
/// allocates its own scratch and only shares immutable weights plus a call
/// counter.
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

/// Apply `f` to each row of `dst`, paired with the matching row of `src`.
///
/// `chunks_mut` yields disjoint `&mut` slices, so each group can be moved into
/// its own scoped worker with no lock and no `unsafe`. Below [`PAR_ROWS`] rows
/// the sequential loop avoids thread-start overhead.
fn par_zip<T, U, F>(src: &[T], dst: &mut [U], src_chunk: usize, dst_chunk: usize, f: F)
where
    T: Sync,
    U: Send,
    F: Fn(&[T], &mut [U]) + Sync,
{
    let rows = dst.len() / dst_chunk;
    if rows == 0 {
        return;
    }
    if rows < PAR_ROWS {
        for (s, d) in src.chunks(src_chunk).zip(dst.chunks_mut(dst_chunk)) {
            f(s, d);
        }
        return;
    }
    let workers = rows.clamp(1, MAX_THREADS);
    let group = rows.div_ceil(workers);
    std::thread::scope(|scope| {
        for (s, d) in src
            .chunks(group * src_chunk)
            .zip(dst.chunks_mut(group * dst_chunk))
        {
            let f = &f;
            scope.spawn(move || {
                for (ss, dd) in s.chunks(src_chunk).zip(d.chunks_mut(dst_chunk)) {
                    f(ss, dd);
                }
            });
        }
    });
}

/// RoPE Q and K in lockstep, one row per position. Both buffers are mutated
/// through disjoint `chunks_mut` groups; the position comes from the row index.
#[allow(clippy::too_many_arguments)]
fn par_rope(
    q: &mut [f32],
    k: &mut [f32],
    qd: usize,
    kvd: usize,
    table: &[f32],
    n_head: usize,
    n_kv_head: usize,
    pos_start: usize,
    hd: usize,
    rope_dim: usize,
    neox: bool,
) {
    let rows = q.len() / qd;
    debug_assert_eq!(k.len() / kvd, rows);
    if rows == 0 {
        return;
    }
    if rows < PAR_ROWS {
        for r in 0..rows {
            let pos = pos_start + r;
            rope(
                table,
                &mut q[r * qd..(r + 1) * qd],
                n_head,
                pos,
                hd,
                rope_dim,
                neox,
            );
            rope(
                table,
                &mut k[r * kvd..(r + 1) * kvd],
                n_kv_head,
                pos,
                hd,
                rope_dim,
                neox,
            );
        }
        return;
    }
    let workers = rows.clamp(1, MAX_THREADS);
    let group = rows.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut start = 0;
        for (qg, kg) in q.chunks_mut(group * qd).zip(k.chunks_mut(group * kvd)) {
            let s = start;
            let n = qg.len() / qd;
            scope.spawn(move || {
                for r in 0..n {
                    let pos = pos_start + s + r;
                    rope(
                        table,
                        &mut qg[r * qd..(r + 1) * qd],
                        n_head,
                        pos,
                        hd,
                        rope_dim,
                        neox,
                    );
                    rope(
                        table,
                        &mut kg[r * kvd..(r + 1) * kvd],
                        n_kv_head,
                        pos,
                        hd,
                        rope_dim,
                        neox,
                    );
                }
            });
            start += n;
        }
    });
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

    /// Causal GQA attention, one query head per task.
    ///
    /// `k_ctx` / `v_ctx` are already-decoded `[positions, head_dim]` panels,
    /// immutable for the duration of the workers. Each head gets its own L2-
    /// sized score tile; its result is returned as `(head, row_start, values)`
    /// and copied into the caller's disjoint slice once all workers join.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        q: &[f32],
        k_ctx: &[Vec<f32>],
        v_ctx: &[Vec<f32>],
        attn_out: &mut [f32],
        rows: usize,
        pos_start: usize,
        pos_end: usize,
    ) -> Result<(), String> {
        let cfg = &self.cfg;
        let (hd, qd) = (cfg.head_dim, cfg.q_dim());
        let gqa = cfg.gqa();
        let n_head = cfg.n_head;
        let scale = 1.0 / (hd as f32).sqrt();
        let dev = &self.dev;

        let workers = n_head.clamp(1, MAX_THREADS);
        let heads_per_worker = n_head.div_ceil(workers);
        let mut pieces: Vec<(usize, usize, Vec<f32>)> = Vec::with_capacity(n_head);

        std::thread::scope(|scope| -> Result<(), String> {
            let mut handles = Vec::with_capacity(workers);
            let mut h0 = 0;
            while h0 < n_head {
                let h1 = (h0 + heads_per_worker).min(n_head);
                let (q, k_ctx, v_ctx, dev) = (q, k_ctx, v_ctx, dev);
                handles.push(scope.spawn(
                    move || -> Result<Vec<(usize, usize, Vec<f32>)>, String> {
                        let mut out = Vec::new();
                        let mut q_tile = vec![0.0f32; ATTN_TILE_ROWS * hd];
                        let mut scores = vec![0.0f32; ATTN_TILE_ROWS * pos_end];
                        let mut attn_tile = vec![0.0f32; ATTN_TILE_ROWS * hd];
                        for h in h0..h1 {
                            let kh = h / gqa;
                            let (kc, vc) = (&k_ctx[kh], &v_ctx[kh]);
                            let mut row0 = 0;
                            while row0 < rows {
                                let nr = ATTN_TILE_ROWS.min(rows - row0);
                                for r in 0..nr {
                                    let src = (row0 + r) * qd + h * hd;
                                    q_tile[r * hd..(r + 1) * hd].copy_from_slice(&q[src..src + hd]);
                                }
                                dev.sgemm_nt(
                                    nr,
                                    pos_end,
                                    hd,
                                    &q_tile[..nr * hd],
                                    kc,
                                    &mut scores[..nr * pos_end],
                                )?;
                                for m in 0..nr {
                                    let s = &mut scores[m * pos_end..(m + 1) * pos_end];
                                    let visible = pos_start + row0 + m;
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
                                dev.sgemm_nn(
                                    nr,
                                    hd,
                                    pos_end,
                                    &scores[..nr * pos_end],
                                    vc,
                                    &mut attn_tile[..nr * hd],
                                )?;
                                out.push((h, row0, attn_tile[..nr * hd].to_vec()));
                                row0 += nr;
                            }
                        }
                        Ok(out)
                    },
                ));
                h0 = h1;
            }
            for handle in handles {
                let part = handle
                    .join()
                    .map_err(|_| "accelerate prefill: attention worker panicked".to_string())??;
                pieces.extend(part);
            }
            Ok(())
        })?;

        for (h, row0, values) in pieces {
            let nr = values.len() / hd;
            for r in 0..nr {
                let dst = (row0 + r) * qd + h * hd;
                attn_out[dst..dst + hd].copy_from_slice(&values[r * hd..(r + 1) * hd]);
            }
        }
        Ok(())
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
        // One decoded `[positions, head_dim]` panel per KV head, shared
        // read-only by the attention workers (N05).
        let mut k_ctx = vec![vec![0.0f32; pos_end * hd]; cfg.n_kv_head];
        let mut v_ctx = vec![vec![0.0f32; pos_end * hd]; cfg.n_kv_head];

        // Embedding: ggml's `token_embd` row, with no scale (Llama's
        // `build_inp_embd` applies none).
        for (row, &tok) in tokens.iter().enumerate() {
            let src = tok as usize * d;
            x[row * d..(row + 1) * d].copy_from_slice(&self.embd[src..src + d]);
        }

        for (li, l) in self.layers.iter().enumerate() {
            // ---- attention pre-norm ----
            par_zip(&x, &mut xb, d, d, |sx, dx| {
                self.norm_row(&l.attn_norm, sx, dx)
            });

            // ---- Q/K/V: one sgemm_nt each, all rows at once ----
            self.dev.sgemm_nt(rows, qd, d, &xb, &l.wq, &mut q)?;
            self.dev.sgemm_nt(rows, kvd, d, &xb, &l.wk, &mut k)?;
            self.dev.sgemm_nt(rows, kvd, d, &xb, &l.wv, &mut v)?;

            // ---- RoPE on Q and K, Llama's classic adjacent pairs ----
            par_rope(
                &mut q,
                &mut k,
                qd,
                kvd,
                &self.rope_table,
                cfg.n_head,
                cfg.n_kv_head,
                pos_start,
                hd,
                cfg.rope_dim,
                cfg.rope_neox,
            );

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
            // The keys and values that were just written are readable now.
            // Decode each KV head once, then let the query heads work in
            // parallel on tiled score panels (N05).
            for kh in 0..cfg.n_kv_head {
                kv.decode_block(true, li, kh, 0, pos_end, &mut k_ctx[kh]);
                kv.decode_block(false, li, kh, 0, pos_end, &mut v_ctx[kh]);
            }
            self.attention(&q, &k_ctx, &v_ctx, &mut attn_out, rows, pos_start, pos_end)?;

            // ---- output projection and the attention residual ----
            self.dev.sgemm_nt(rows, d, qd, &attn_out, &l.wo, &mut xb2)?;
            par_zip(&xb2, &mut x, d, d, |s, dst| {
                for (a, &b) in dst.iter_mut().zip(s) {
                    *a += b;
                }
            });

            // ---- feed-forward: ffn_norm → gate/up → SwiGLU → down → residual ----
            par_zip(&x, &mut xb, d, d, |sx, dx| {
                self.norm_row(&l.ffn_norm, sx, dx)
            });
            self.dev.sgemm_nt(rows, ff, d, &xb, &l.gate, &mut gate)?;
            self.dev.sgemm_nt(rows, ff, d, &xb, &l.up, &mut up)?;
            par_zip(&up, &mut gate, ff, ff, |u, g| swiglu(g, u));
            self.dev.sgemm_nt(rows, d, ff, &gate, &l.down, &mut xb2)?;
            par_zip(&xb2, &mut x, d, d, |s, dst| {
                for (a, &b) in dst.iter_mut().zip(s) {
                    *a += b;
                }
            });
        }

        // `last_hidden` is llama.cpp's `result_norm`: the post-`output_norm`
        // rows, one per token, in position order. This is what
        // `layer::write_hidden` writes when the engine asks for hidden states.
        if let Some(out) = out_last_hidden {
            par_zip(&x, out, d, d, |sx, dx| {
                self.norm_row(&self.out_norm, sx, dx)
            });
        }
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

/// Copy one GGUF matrix into f32 panel order. F32/F16 are read once here; the
/// common quantisations use the public reference dequantiser so the panels are
/// bit-for-bit the CPU engine's reconstruction. No FFI and no per-chunk work.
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
        fmt if fmt.is_supported() && !matches!(fmt, Format::F32 | Format::F16) => {
            dequant_panels(fmt, bytes, in_dim, out_dim, name)
        }
        other => Err(format!(
            "accelerate prefill: {name} is {}, only F16/F32 and Q8_0/Q4_K/Q5_0/Q5_K/Q6_K are supported",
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
        fmt if fmt.is_supported() && !matches!(fmt, Format::F32 | Format::F16) => {
            // A quantised vector is one row of `n` weights.
            dequant_panels(fmt, bytes, n, 1, name)
        }
        other => Err(format!(
            "accelerate prefill: {name} is {}, only F16/F32 and Q8_0/Q4_K/Q5_0/Q5_K/Q6_K are supported",
            other.label()
        )),
    }
}

/// Reference-dequantise `rows` rows of `cols` weights each into f32, using the
/// same `dequant_row` the CPU engine uses as its oracle. `dequant_row` rejects
/// formats whose feature is compiled out by panicking, so the caller checks
/// `Format::is_supported` first; a non-block-aligned row is refused here.
fn dequant_panels(
    fmt: Format,
    bytes: &[u8],
    cols: usize,
    rows: usize,
    name: &str,
) -> Result<Vec<f32>, String> {
    if !matches!(
        fmt,
        Format::Q8_0 | Format::Q4_K | Format::Q5_0 | Format::Q6_K | Format::Q5_K
    ) {
        return Err(format!(
            "accelerate prefill: {name} is {}, only Q8_0/Q4_K/Q5_0/Q5_K/Q6_K quantisation is supported",
            fmt.label()
        ));
    }
    if cols == 0 || !cols.is_multiple_of(fmt.block()) {
        return Err(format!(
            "accelerate prefill: {name} has {cols} columns, not a multiple of {}",
            fmt.block()
        ));
    }
    let rb = peregrine_core::quant::row_bytes(fmt, cols);
    let need = rows
        .checked_mul(rb)
        .ok_or_else(|| format!("accelerate prefill: {name} byte size overflow"))?;
    if bytes.len() < need {
        return Err(format!(
            "accelerate prefill: {name} is too short for {rows} quantised rows ({need} bytes)"
        ));
    }
    let mut out = vec![0.0f32; cols * rows];
    for r in 0..rows {
        let src = &bytes[r * rb..(r + 1) * rb];
        let dst = &mut out[r * cols..(r + 1) * cols];
        dequant_row(fmt, src, dst);
    }
    Ok(out)
}
