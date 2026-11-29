//! Root-mean-square normalisation blocks.

use crate::blocks::par::{for_row_chunks, for_row_chunks_2, for_row_chunks_3, Sched};
use crate::blocks::ROW_PARALLEL;
use crate::gguf::{f16, Format, TensorInfo};
use crate::model::{StepStats, Weights};
use crate::pool::Pool;
use crate::quant::QuantAct;

#[inline]
fn f32_at(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]])
}

/// RMSNorm of one attention head in place, against its `head_dim` weights (Qwen3's
/// q/k norm). Summed in f64 like `rmsnorm_into`, so both norms round the same way.
#[inline]
pub fn head_rmsnorm(x: &mut [f32], w: &[f32], eps: f32) {
    let ss = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64;
    let inv = (1.0 / (ss + eps as f64).sqrt()) as f32;
    for (v, g) in x.iter_mut().zip(w) {
        *v = *v * inv * g;
    }
}

pub fn rmsnorm_into(w: &Weights, weight: &TensorInfo, eps: f32, x: &[f32], out: &mut [f32]) {
    let n = x.len();
    let wb = w.bytes(weight);
    let ss = crate::vmath::sumsq_f64(x) / n as f64;
    let inv = (1.0 / (ss + eps as f64).sqrt()) as f32;
    match weight.kind {
        Format::F32 => {
            // read the weight as f32 in place when it is aligned (GGUF aligns tensor data), so the loop
            // vectorises; the byte-by-byte decode was most of a norm's time.
            if let Some(wf) = crate::format::cast_f32_slice(wb, n) {
                for ((o, &xi), &wi) in out[..n].iter_mut().zip(&x[..n]).zip(&wf[..n]) {
                    *o = xi * inv * wi;
                }
            } else {
                for i in 0..n {
                    out[i] = x[i] * inv * f32_at(wb, i);
                }
            }
        }
        Format::F16 => {
            for i in 0..n {
                out[i] = x[i] * inv * f16(u16::from_le_bytes([wb[i * 2], wb[i * 2 + 1]]));
            }
        }
        other => {
            // A quantised norm vector would be a model we cannot read correctly;
            // refuse rather than approximate.
            panic!("norm weight in {} is not supported", other.label());
        }
    }
}

#[inline]
pub fn rmsnorm(
    w: &Weights,
    weight: &TensorInfo,
    eps: f32,
    x: &[f32],
    out: &mut [f32],
    st: &mut StepStats,
) {
    rmsnorm_into(w, weight, eps, x, out);
    st.bytes_weights += weight.bytes();
}

/// For every batch row: `xb[b] = rmsnorm(x[b])`, without quantising the result.
///
/// Two norms of a Gemma 3 block (the post-attention and post-FFN ones) feed only a
/// residual add: no matmul reads their output, so the quantisation [`norm_rows`]
/// does would be thrown away a few instructions later (S4.9a).
#[allow(clippy::too_many_arguments)]
pub fn norm_rows_f32(
    w: &Weights,
    weight: &TensorInfo,
    d_model: usize,
    eps: f32,
    x: &[f32],
    xb: &mut [f32],
    nb: usize,
    pool: &Pool,
    stats: &mut StepStats,
) {
    let d = d_model;
    let parallel = nb >= ROW_PARALLEL && pool.width() > 1;
    for_row_chunks(
        pool,
        parallel,
        xb,
        d,
        nb,
        Sched::Static,
        |_wk, rows, xb_chunk| {
            for (i, b) in rows.enumerate() {
                let out = &mut xb_chunk[i * d..(i + 1) * d];
                crate::prof::time(crate::prof::Slot::Norm, || {
                    rmsnorm_into(w, weight, eps, &x[b * d..(b + 1) * d], out)
                });
            }
        },
    );
    if parallel {
        stats.barriers += 1;
    }
    stats.bytes_weights += weight.bytes();
}

/// For every batch row: `xb[b] = rmsnorm(x[b])`, then quantise it into `acts[b]`.
///
/// Rows are independent, so with a batch (prefill, speculative verification) they
/// are split across the pool. This was a fifth of prefill time on one thread.
#[allow(clippy::too_many_arguments)]
pub fn norm_rows(
    w: &Weights,
    weight: &TensorInfo,
    d_model: usize,
    eps: f32,
    x: &[f32],
    xb: &mut [f32],
    acts: &mut [QuantAct],
    nb: usize,
    pool: &Pool,
    stats: &mut StepStats,
) {
    let d = d_model;
    let parallel = nb >= ROW_PARALLEL && pool.width() > 1;
    for_row_chunks_2(
        pool,
        parallel,
        xb,
        d,
        acts,
        1,
        nb,
        Sched::Static,
        |_wk, rows, xb_chunk, acts_chunk| {
            for (i, b) in rows.enumerate() {
                let out = &mut xb_chunk[i * d..(i + 1) * d];
                crate::prof::time(crate::prof::Slot::Norm, || {
                    rmsnorm_into(w, weight, eps, &x[b * d..(b + 1) * d], out)
                });
                crate::prof::time(crate::prof::Slot::Quant, || acts_chunk[i].fill(out));
            }
        },
    );
    if parallel {
        stats.barriers += 1;
    }
    // Once per call, like the matmuls: the vector crosses the memory interface
    // once however many rows reuse it.
    stats.bytes_weights += weight.bytes();
}

/// For every batch row: add `resid[b]` into `x[b]`, RMSNorm the sum into `xb[b]` and
/// quantise it into `acts[b]`, in one parallel pass.
///
/// This is the post-attention residual of a layer followed by the next norm of the same
/// rows. The addition is element by element in the same order as the standalone residual
/// loop, and the norm and the quantisation are the same calls `norm_rows` makes, so every
/// byte of `x`, `xb` and `acts` is bit-identical to running the two passes separately.
#[allow(clippy::too_many_arguments)]
pub fn resid_norm_rows(
    w: &Weights,
    weight: &TensorInfo,
    d_model: usize,
    eps: f32,
    x: &mut [f32],
    resid: &[f32],
    xb: &mut [f32],
    acts: &mut [QuantAct],
    nb: usize,
    pool: &Pool,
    stats: &mut StepStats,
) {
    let d = d_model;
    assert!(x.len() >= nb * d, "the residual rows are too short");
    assert!(resid.len() >= nb * d, "the addend rows are too short");
    assert!(xb.len() >= nb * d, "the norm rows are too short");
    assert!(acts.len() >= nb, "the activation rows are too short");
    let parallel = nb >= ROW_PARALLEL && pool.width() > 1;
    for_row_chunks_3(
        pool,
        parallel,
        x,
        d,
        xb,
        d,
        acts,
        1,
        nb,
        Sched::Static,
        |_wk, rows, x_chunk, xb_chunk, acts_chunk| {
            for (i, b) in rows.enumerate() {
                let row = &mut x_chunk[i * d..(i + 1) * d];
                let addend = &resid[b * d..(b + 1) * d];
                crate::prof::time(crate::prof::Slot::Resid, || {
                    for (v, r) in row.iter_mut().zip(addend) {
                        *v += *r;
                    }
                });
                let out = &mut xb_chunk[i * d..(i + 1) * d];
                crate::prof::time(crate::prof::Slot::Norm, || {
                    rmsnorm_into(w, weight, eps, row, out)
                });
                crate::prof::time(crate::prof::Slot::Quant, || acts_chunk[i].fill(out));
            }
        },
    );
    if parallel {
        stats.barriers += 1;
    }
    stats.bytes_weights += weight.bytes();
}

/// For every batch row: add `resid[b]` into `x[b]`, then bias-less LayerNorm the
/// sum into `out[b]`, in one parallel pass.
///
/// This is ModernBERT's post-attention residual followed by its weight-only
/// `ffn_norm`. The add is element by element in `x`'s order and the norm is the
/// same `vmath::layer_norm_rows_nobias` call `norm_rows_nobias` makes, so every
/// byte of `x` and `out` is bit-identical to running the two passes separately.
#[allow(clippy::too_many_arguments)]
pub fn resid_norm_rows_nobias(
    pool: &Pool,
    stats: &mut StepStats,
    dim: usize,
    eps: f32,
    x: &mut [f32],
    resid: &[f32],
    w: &[f32],
    nb: usize,
    out: &mut [f32],
) {
    assert!(x.len() >= nb * dim, "the residual rows are too short");
    assert!(resid.len() >= nb * dim, "the addend rows are too short");
    assert!(out.len() >= nb * dim, "the norm rows are too short");
    let parallel = nb >= ROW_PARALLEL && pool.width() > 1;
    for_row_chunks_2(
        pool,
        parallel,
        x,
        dim,
        out,
        dim,
        nb,
        Sched::Static,
        |_wk, rows, x_chunk, out_chunk| {
            let n = rows.len();
            for (i, b) in rows.enumerate() {
                let row = &mut x_chunk[i * dim..(i + 1) * dim];
                let addend = &resid[b * dim..(b + 1) * dim];
                crate::prof::time(crate::prof::Slot::Resid, || {
                    for (v, r) in row.iter_mut().zip(addend) {
                        *v += *r;
                    }
                });
            }
            crate::prof::time(crate::prof::Slot::Norm, || {
                crate::vmath::layer_norm_rows_nobias(x_chunk, w, eps, dim, n, out_chunk)
            });
        },
    );
    if parallel {
        stats.barriers += 1;
    }
}

/// For every batch row: add `resid[b]` (and, optionally, a projection bias) into
/// `x[b]`, then LayerNorm the sum into `out[b]` and quantise `out` into `acts[b]`,
/// in one parallel pass.
///
/// This is the encoder families' residual + output-norm pair: the add is the
/// element-by-element `(v + bias) + resid` of `add_bias_residual_par`, and the
/// norm and activation fill are `vmath::layer_norm_rows`'s, so every byte is
/// bit-identical to the two passes it replaces.
#[allow(clippy::too_many_arguments)]
pub fn resid_layer_norm_rows_fill(
    pool: &Pool,
    stats: &mut StepStats,
    dim: usize,
    eps: f32,
    x: &mut [f32],
    resid: &[f32],
    add_bias: Option<&[f32]>,
    w: &[f32],
    norm_b: &[f32],
    nb: usize,
    out: &mut [f32],
    acts: &mut [QuantAct],
) {
    assert!(x.len() >= nb * dim, "the residual rows are too short");
    assert!(resid.len() >= nb * dim, "the addend rows are too short");
    assert!(out.len() >= nb * dim, "the norm rows are too short");
    assert!(acts.len() >= nb, "the activation rows are too short");
    let parallel = nb >= ROW_PARALLEL && pool.width() > 1;
    let has_bias = add_bias.is_some_and(|b| !b.iter().all(|&v| v == 0.0));
    for_row_chunks_3(
        pool,
        parallel,
        x,
        dim,
        out,
        dim,
        acts,
        1,
        nb,
        Sched::Static,
        |_wk, rows, xc, oc, ac| {
            let base = rows.start * dim;
            let end = rows.end * dim;
            let res = &resid[base..end];
            match add_bias {
                Some(bias) if has_bias => {
                    for (row, r) in xc.chunks_mut(dim).zip(res.chunks_exact(dim)) {
                        for ((v, &b), &rv) in row.iter_mut().zip(bias).zip(r) {
                            *v = (*v + b) + rv;
                        }
                    }
                }
                _ => {
                    for (v, &r) in xc.iter_mut().zip(res) {
                        *v += r;
                    }
                }
            }
            let n = rows.len();
            crate::vmath::layer_norm_rows(xc, w, norm_b, eps, dim, n, oc);
            for (i, a) in ac.iter_mut().enumerate() {
                a.fill(&oc[i * dim..(i + 1) * dim]);
            }
        },
    );
    if parallel {
        stats.barriers += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::model::{FpStore, KqStore, TileStore};

    /// Write a one-tensor F32 GGUF, so the norm reads its weight exactly as it does in a model.
    fn norm_weights(d: usize) -> (Weights, TensorInfo, std::path::PathBuf) {
        let path = std::env::temp_dir().join(format!(
            "peregrine-norm-fused-{}-{d}.gguf",
            std::process::id()
        ));
        let weight: Vec<f32> = (0..d).map(|i| 0.5 + (i % 7) as f32 * 0.125).collect();
        let mut bytes = Vec::new();
        for v in &weight {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&4u64.to_le_bytes());
        out.extend_from_slice(b"norm");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(d as u64).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // F32
        out.extend_from_slice(&0u64.to_le_bytes()); // first tensor, relative to data_start
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.extend_from_slice(&bytes);
        std::fs::write(&path, out).expect("write the test model");
        let g = Gguf::open(&path).expect("open the test model");
        let t = g.tensor("norm").expect("the norm tensor").clone();
        let w = Weights {
            g,
            tiles: TileStore::default(),
            kq: KqStore::default(),
            fp: FpStore::default(),
            q8: KqStore::default(),
            #[cfg(feature = "littlebit")]
            lb: None,
        };
        (w, t, path)
    }

    /// Every byte of every activation, with floats compared by bits.
    fn act_bits(a: &QuantAct) -> Vec<u32> {
        let mut v = Vec::new();
        v.push(a.n as u32);
        v.push(a.prompt as u32);
        v.extend(a.q.iter().map(|&x| x as u32));
        v.extend(a.d.iter().map(|x| x.to_bits()));
        v.extend(a.sums.iter().map(|&x| x as u32));
        v.extend(a.sums16.iter().map(|&x| x as u32));
        v.extend(a.lane_sums.iter().map(|&x| x as u32));
        v.extend(a.qk.iter().map(|&x| x as u32));
        v.extend(a.dk.iter().map(|x| x.to_bits()));
        v.extend(a.bsums.iter().map(|&x| x as u32));
        v.push(a.ternary as u32);
        v.extend(a.tq.iter().map(|&x| x as u32));
        v.extend(a.tp.iter().map(|&x| x as u32));
        v.extend(a.td.iter().map(|x| x.to_bits()));
        v.extend(a.tls.iter().map(|&x| x as u32));
        v.push(a.tb_span as u32);
        v.extend(a.tb.iter().map(|&x| x as u32));
        v.extend(a.tbd.iter().map(|x| x.to_bits()));
        v.extend(a.tbn.iter().map(|&x| x as u32));
        v.push(a.ptq1 as u32);
        v.extend(a.t1a.iter().map(|&x| x as u32));
        v.extend(a.t1init.iter().map(|&x| x as u32));
        v.extend(a.t1sc.iter().map(|x| x.to_bits()));
        v.extend(a.xf.iter().map(|x| x.to_bits()));
        v.push(a.keep_f32 as u32);
        v.push(a.quantize as u32);
        v.push(a.k_layout as u32);
        v
    }

    /// Fusing the residual add into the norm must not change one bit of the residual stream,
    /// the normalised rows or their quantised activations, at any batch width or thread count.
    #[test]
    fn resid_norm_rows_is_bit_identical_to_resid_then_norm() {
        let (d, eps) = (64usize, 1e-5f32);
        let (w, weight, path) = norm_weights(d);
        for nb in [1usize, 7, 16, 64] {
            let mut x = vec![0.0f32; nb * d];
            let mut resid = vec![0.0f32; nb * d];
            for b in 0..nb {
                for i in 0..d {
                    x[b * d + i] = ((b * 17 + i * 7) % 41) as f32 * 0.125 - 2.0;
                    resid[b * d + i] = ((b * 29 + i * 11) % 37) as f32 * 0.25 - 4.0;
                }
            }
            for threads in [1usize, 2, 4] {
                let pool = Pool::new(threads);
                let parallel = nb >= ROW_PARALLEL && pool.width() > 1;
                let mut x_ref = x.clone();
                let xb2: &[f32] = &resid;
                for_row_chunks(
                    &pool,
                    parallel,
                    &mut x_ref,
                    d,
                    nb,
                    Sched::Static,
                    |_wk, rows, xc| {
                        let base = rows.start * d;
                        for (i, v) in xc.iter_mut().enumerate() {
                            *v += xb2[base + i];
                        }
                    },
                );
                let mut xb_ref = vec![0.0f32; nb * d];
                let mut acts_ref: Vec<QuantAct> =
                    (0..nb).map(|_| QuantAct::with_capacity(d)).collect();
                let mut st_ref = StepStats::default();
                norm_rows(
                    &w,
                    &weight,
                    d,
                    eps,
                    &x_ref,
                    &mut xb_ref,
                    &mut acts_ref,
                    nb,
                    &pool,
                    &mut st_ref,
                );

                let mut x_fused = x.clone();
                let mut xb_fused = vec![0.0f32; nb * d];
                let mut acts_fused: Vec<QuantAct> =
                    (0..nb).map(|_| QuantAct::with_capacity(d)).collect();
                let mut st_fused = StepStats::default();
                resid_norm_rows(
                    &w,
                    &weight,
                    d,
                    eps,
                    &mut x_fused,
                    &resid,
                    &mut xb_fused,
                    &mut acts_fused,
                    nb,
                    &pool,
                    &mut st_fused,
                );

                let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
                assert_eq!(
                    bits(&x_fused),
                    bits(&x_ref),
                    "x, nb={nb}, threads={threads}"
                );
                assert_eq!(
                    bits(&xb_fused),
                    bits(&xb_ref),
                    "xb, nb={nb}, threads={threads}"
                );
                for i in 0..nb {
                    assert_eq!(
                        act_bits(&acts_fused[i]),
                        act_bits(&acts_ref[i]),
                        "acts[{i}], nb={nb}, threads={threads}"
                    );
                }
                assert_eq!(
                    st_fused.bytes_weights, st_ref.bytes_weights,
                    "weight accounting, nb={nb}, threads={threads}"
                );
            }
        }
        let _ = std::fs::remove_file(path);
    }

    /// Fusing an encoder's bias+residual add into its norm must not change one bit
    /// of the accumulator, the normalised rows or the quantised activations.
    #[test]
    fn resid_layer_norm_rows_fill_is_bit_identical() {
        let d = 64;
        for nb in [1usize, 8, ROW_PARALLEL] {
            let x: Vec<f32> = (0..nb * d)
                .map(|i| ((i * 29) % 97) as f32 * 0.01 - 0.5)
                .collect();
            let resid: Vec<f32> = (0..nb * d)
                .map(|i| ((i * 13) % 79) as f32 * 0.02 - 0.8)
                .collect();
            let add_bias: Vec<f32> = (0..d).map(|i| (i % 3) as f32 * 0.01).collect();
            let w: Vec<f32> = (0..d).map(|i| 0.5 + (i % 7) as f32 * 0.125).collect();
            let b: Vec<f32> = (0..d).map(|i| (i % 5) as f32 * 0.01 - 0.02).collect();
            for bias in [None, Some(add_bias.as_slice())] {
                for threads in [1usize, 4] {
                    let pool = Pool::new(threads);
                    let mut x_ref = x.clone();
                    match bias {
                        Some(ab) => {
                            for (row, r) in x_ref.chunks_mut(d).zip(resid.chunks_exact(d)) {
                                for ((v, &bv), &rv) in row.iter_mut().zip(ab).zip(r) {
                                    *v = (*v + bv) + rv;
                                }
                            }
                        }
                        None => {
                            for (v, &r) in x_ref.iter_mut().zip(&resid) {
                                *v += r;
                            }
                        }
                    }
                    let mut out_ref = vec![0.0f32; nb * d];
                    let mut acts_ref: Vec<QuantAct> =
                        (0..nb).map(|_| QuantAct::with_capacity(d)).collect();
                    let parallel = nb >= ROW_PARALLEL && pool.width() > 1;
                    for_row_chunks_2(
                        &pool,
                        parallel,
                        &mut out_ref,
                        d,
                        &mut acts_ref,
                        1,
                        nb,
                        Sched::Static,
                        |_wk, rows, oc, ac| {
                            let n = rows.len();
                            crate::vmath::layer_norm_rows(
                                &x_ref[rows.start * d..rows.end * d],
                                &w,
                                &b,
                                1e-5,
                                d,
                                n,
                                oc,
                            );
                            for (i, a) in ac.iter_mut().enumerate() {
                                a.fill(&oc[i * d..(i + 1) * d]);
                            }
                        },
                    );

                    let mut x_fused = x.clone();
                    let mut out_fused = vec![0.0f32; nb * d];
                    let mut acts_fused: Vec<QuantAct> =
                        (0..nb).map(|_| QuantAct::with_capacity(d)).collect();
                    let mut st_fused = StepStats::default();
                    resid_layer_norm_rows_fill(
                        &pool,
                        &mut st_fused,
                        d,
                        1e-5,
                        &mut x_fused,
                        &resid,
                        bias,
                        &w,
                        &b,
                        nb,
                        &mut out_fused,
                        &mut acts_fused,
                    );

                    let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
                    assert_eq!(
                        bits(&x_fused),
                        bits(&x_ref),
                        "x, nb={nb}, threads={threads}"
                    );
                    assert_eq!(
                        bits(&out_fused),
                        bits(&out_ref),
                        "out, nb={nb}, threads={threads}"
                    );
                    for i in 0..nb {
                        assert_eq!(
                            act_bits(&acts_fused[i]),
                            act_bits(&acts_ref[i]),
                            "acts[{i}], nb={nb}, threads={threads}"
                        );
                    }
                    // The fused call replaces two fork-joins with one; the
                    // arithmetic (and every bit) is what is compared here.
                }
            }
        }
    }

    /// Fusing ModernBERT's post-attention add into its weight-only norm must not
    /// change one bit of the residual rows or the normalised rows.
    #[test]
    fn resid_norm_rows_nobias_is_bit_identical_to_resid_then_norm() {
        let d = 64;
        for nb in [1usize, 8, ROW_PARALLEL] {
            let x: Vec<f32> = (0..nb * d)
                .map(|i| ((i * 37) % 101) as f32 * 0.01 - 0.5)
                .collect();
            let resid: Vec<f32> = (0..nb * d)
                .map(|i| ((i * 19) % 83) as f32 * 0.02 - 0.8)
                .collect();
            let w: Vec<f32> = (0..d).map(|i| 0.5 + (i % 5) as f32 * 0.25).collect();
            for threads in [1usize, 2, 4] {
                let pool = Pool::new(threads);
                let mut x_ref = x.clone();
                for (v, r) in x_ref.iter_mut().zip(&resid) {
                    *v += *r;
                }
                let mut out_ref = vec![0.0f32; nb * d];
                let mut st_ref = StepStats::default();
                let parallel = nb >= ROW_PARALLEL && pool.width() > 1;
                for_row_chunks(
                    &pool,
                    parallel,
                    &mut out_ref,
                    d,
                    nb,
                    Sched::Static,
                    |_wk, rows, oc| {
                        let n = rows.len();
                        crate::vmath::layer_norm_rows_nobias(
                            &x_ref[rows.start * d..rows.end * d],
                            &w,
                            1e-5,
                            d,
                            n,
                            oc,
                        );
                    },
                );

                let mut x_fused = x.clone();
                let mut out_fused = vec![0.0f32; nb * d];
                let mut st_fused = StepStats::default();
                resid_norm_rows_nobias(
                    &pool,
                    &mut st_fused,
                    d,
                    1e-5,
                    &mut x_fused,
                    &resid,
                    &w,
                    nb,
                    &mut out_fused,
                );

                let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
                assert_eq!(
                    bits(&x_fused),
                    bits(&x_ref),
                    "x, nb={nb}, threads={threads}"
                );
                assert_eq!(
                    bits(&out_fused),
                    bits(&out_ref),
                    "out, nb={nb}, threads={threads}"
                );
                if parallel {
                    st_ref.barriers += 1;
                }
                assert_eq!(
                    st_fused.barriers, st_ref.barriers,
                    "barriers, nb={nb}, threads={threads}"
                );
            }
        }
    }
}
