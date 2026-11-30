//! Feed-forward network (SwiGLU) block.

use crate::blocks::par::{for_q8_prefill_groups, for_row_chunks, for_row_chunks_2, row_sched};
use crate::blocks::ROW_PARALLEL;
use crate::model::StepStats;
use crate::pool::Pool;
use crate::quant::QuantAct;

/// SwiGLU — `hb = silu(gate) ⊙ up` — and its quantisation, row-parallel like
/// `norm_rows`. The activation is `vmath::swiglu`, ggml's vector form, so the
/// feed-forward nonlinearity is llama.cpp's to the last rounding of its `exp`.
pub fn swiglu_rows(
    n_ff: usize,
    hb: &mut [f32],
    up: &[f32],
    acts: &mut [QuantAct],
    nb: usize,
    pool: &Pool,
    stats: &mut StepStats,
) {
    let f = n_ff;
    if nb >= ROW_PARALLEL && pool.width() > 1 {
        for_row_chunks_2(
            pool,
            true,
            hb,
            f,
            acts,
            1,
            nb,
            row_sched(nb, pool.width()),
            |_wk, rows, hb_chunk, acts_chunk| {
                for (i, b) in rows.enumerate() {
                    let g = &mut hb_chunk[i * f..(i + 1) * f];
                    crate::vmath::swiglu(g, &up[b * f..(b + 1) * f]);
                    acts_chunk[i].fill(g);
                }
            },
        );
        stats.barriers += 1;
    } else if nb == 1 && pool.width() > 1 && f >= 1024 {
        // Decode: one row, but thousands of `exp`s on the calling thread while
        // the workers spin — a tenth of a SmolLM2 step at four threads.
        let a = &mut acts[0];
        // SwiGLU and the quantisation in one pass. The quantise is per 32-block, so a
        // worker's contiguous block range produces exactly the bytes one call would;
        // the down matmul then starts from a ready activation without the caller first
        // spending the serial quantise on it. Fall back to the two-step form when the
        // activation has a layout this split cannot write (ternary, or a width that is
        // not whole 256-blocks).
        let fused = !a.ternary && f.is_multiple_of(256) && f / 256 >= pool.width();
        if fused {
            a.prepare(f);
            // Each worker writes only its own 256-aligned block range of `a`.
            struct ActPtr(*mut QuantAct);
            // SAFETY: the ranges partition [0, f/256) by construction (`share`), so no
            // two workers write the same field element.
            unsafe impl Sync for ActPtr {}
            impl ActPtr {
                /// The activation this worker's range belongs to.
                ///
                /// # Safety
                /// The caller must write only its own block range.
                unsafe fn get(&self) -> *mut QuantAct {
                    self.0
                }
            }
            let ptr = ActPtr(a as *mut QuantAct);
            let out = crate::blocks::par::Disjoint::new(&mut hb[..f]);
            crate::prof::time(crate::prof::Slot::Swiglu, || {
                let blocks = f / 256;
                if pool.claiming() {
                    let claim = (blocks / (pool.width() * 2)).max(1);
                    pool.run_claimed(blocks, claim, |_wk, _nw, b0, b1| {
                        let (lo, hi) = (b0 * 256, b1 * 256);
                        // SAFETY: the pool hands `[b0, b1)` to one worker only.
                        let g = unsafe { out.chunk(lo, hi - lo) };
                        crate::vmath::swiglu(g, &up[lo..hi]);
                        // SAFETY: the same exclusive range, 256-aligned, in `ActPtr`.
                        unsafe { (*ptr.get()).fill_range(g, lo) };
                    });
                } else {
                    pool.run(move |wk, nw| {
                        let (b0, b1) = crate::pool::share(blocks, wk, nw);
                        let (lo, hi) = (b0 * 256, b1 * 256);
                        // SAFETY: `lo..hi` is this worker's exclusive share of the row.
                        let g = unsafe { out.chunk(lo, hi - lo) };
                        crate::vmath::swiglu(g, &up[lo..hi]);
                        // SAFETY: the same exclusive range, 256-aligned, in `ActPtr`.
                        unsafe { (*ptr.get()).fill_range(g, lo) };
                    });
                }
            });
            stats.barriers += 1;
        } else {
            crate::prof::time(crate::prof::Slot::Swiglu, || {
                for_row_chunks(
                    pool,
                    true,
                    &mut hb[..f],
                    1,
                    f,
                    row_sched(f, pool.width()),
                    |_wk, range, gs| {
                        crate::vmath::swiglu(gs, &up[range]);
                    },
                );
            });
            stats.barriers += 1;
            crate::prof::time(crate::prof::Slot::Quant, || acts[0].fill(&hb[..f]));
        }
    } else {
        for_row_chunks_2(
            pool,
            false,
            hb,
            f,
            acts,
            1,
            nb,
            row_sched(nb, pool.width()),
            |_wk, rows, hb_chunk, acts_chunk| {
                for (i, b) in rows.enumerate() {
                    let g = &mut hb_chunk[i * f..(i + 1) * f];
                    crate::vmath::swiglu(g, &up[b * f..(b + 1) * f]);
                    acts_chunk[i].fill(g);
                }
            },
        );
    }
}

/// OpenAI's `swiglu_oai` — the gated activation gpt-oss's experts use:
/// `hb = x / (1 + e^(α·(−x))) ⊙ (y + 1)` with `x = min(gate, limit)` and
/// `y = clamp(up, −limit, limit)` — and its quantisation, row-parallel like
/// `swiglu_rows`.
///
/// llama.cpp v0.9.0's `LLM_FFN_SWIGLU_OAI_MOE` (`src/llama-graph.cpp:2519-2526`,
/// `ggml/src/ggml-cpu/ops.cpp:3388-3450`); the alpha and the limit are its
/// constants (`1.702` and `7.0`).
#[allow(clippy::too_many_arguments)]
pub fn swiglu_oai_rows(
    n_ff: usize,
    hb: &mut [f32],
    up: &[f32],
    acts: &mut [QuantAct],
    nb: usize,
    alpha: f32,
    limit: f32,
    pool: &Pool,
    stats: &mut StepStats,
) {
    let f = n_ff;
    if nb >= ROW_PARALLEL && pool.width() > 1 {
        for_row_chunks_2(
            pool,
            true,
            hb,
            f,
            acts,
            1,
            nb,
            row_sched(nb, pool.width()),
            |_wk, rows, hb_chunk, acts_chunk| {
                for (i, b) in rows.enumerate() {
                    let g = &mut hb_chunk[i * f..(i + 1) * f];
                    crate::vmath::swiglu_oai(g, &up[b * f..(b + 1) * f], alpha, limit);
                    acts_chunk[i].fill(g);
                }
            },
        );
        stats.barriers += 1;
    } else if nb == 1 && pool.width() > 1 && f >= 1024 {
        // Decode: one row, but thousands of exponentials on the calling thread
        // while the workers spin.
        for_row_chunks(
            pool,
            true,
            &mut hb[..f],
            1,
            f,
            row_sched(f, pool.width()),
            |_wk, range, gs| {
                crate::vmath::swiglu_oai(gs, &up[range], alpha, limit);
            },
        );
        stats.barriers += 1;
        acts[0].fill(&hb[..f]);
    } else {
        for_row_chunks_2(
            pool,
            false,
            hb,
            f,
            acts,
            1,
            nb,
            row_sched(nb, pool.width()),
            |_wk, rows, hb_chunk, acts_chunk| {
                for (i, b) in rows.enumerate() {
                    let g = &mut hb_chunk[i * f..(i + 1) * f];
                    crate::vmath::swiglu_oai(g, &up[b * f..(b + 1) * f], alpha, limit);
                    acts_chunk[i].fill(g);
                }
            },
        );
    }
}

/// GeGLU — `hb = gelu_tanh(gate) ⊙ up` — and its quantisation, row-parallel like
/// `norm_rows`.
pub fn geglu_rows(
    n_ff: usize,
    hb: &mut [f32],
    up: &[f32],
    acts: &mut [QuantAct],
    nb: usize,
    pool: &Pool,
    stats: &mut StepStats,
) {
    let f = n_ff;
    if nb >= ROW_PARALLEL && pool.width() > 1 {
        for_row_chunks_2(
            pool,
            true,
            hb,
            f,
            acts,
            1,
            nb,
            row_sched(nb, pool.width()),
            |_wk, rows, hb_chunk, acts_chunk| {
                for (i, b) in rows.enumerate() {
                    let g = &mut hb_chunk[i * f..(i + 1) * f];
                    crate::vmath::geglu(g, &up[b * f..(b + 1) * f]);
                    acts_chunk[i].fill(g);
                }
            },
        );
        stats.barriers += 1;
    } else if nb == 1 && pool.width() > 1 && f >= 1024 {
        for_row_chunks(
            pool,
            true,
            &mut hb[..f],
            1,
            f,
            row_sched(f, pool.width()),
            |_wk, range, gs| {
                crate::vmath::geglu(gs, &up[range]);
            },
        );
        stats.barriers += 1;
        acts[0].fill(&hb[..f]);
    } else {
        for_row_chunks_2(
            pool,
            false,
            hb,
            f,
            acts,
            1,
            nb,
            row_sched(nb, pool.width()),
            |_wk, rows, hb_chunk, acts_chunk| {
                for (i, b) in rows.enumerate() {
                    let g = &mut hb_chunk[i * f..(i + 1) * f];
                    crate::vmath::geglu(g, &up[b * f..(b + 1) * f]);
                    acts_chunk[i].fill(g);
                }
            },
        );
    }
}

/// [`swiglu_rows`] with the down projection's 8-bit form interleaved inside the
/// same join (X05 B). Only the group's four just-computed rows are copied, so the
/// quantised codes are still in L1; the separate `fill_form` join disappears.
#[allow(clippy::too_many_arguments)]
pub fn swiglu_rows_q8_prefill(
    n_ff: usize,
    hb: &mut [f32],
    up: &[f32],
    acts: &mut [QuantAct],
    kq: &mut peregrine_kernels::kq::KqActs,
    n: usize,
    padded: bool,
    nb: usize,
    pool: &Pool,
    stats: &mut StepStats,
) {
    let f = n_ff;
    let parallel = nb >= ROW_PARALLEL && pool.width() > 1;
    for_q8_prefill_groups(
        pool,
        parallel,
        acts,
        kq,
        hb,
        nb,
        n,
        padded,
        crate::blocks::par::row_sched_group4(nb, pool.width()),
        |b, a, g| {
            crate::vmath::swiglu(g, &up[b * f..(b + 1) * f]);
            a.fill(g);
        },
    );
    if parallel {
        stats.barriers += 1;
    }
}

/// [`geglu_rows`] with the down projection's 8-bit form interleaved inside the
/// same join (X05 B). Gemma 3's gate/up feed GeGLU rather than SwiGLU; the fill
/// rule is otherwise identical to [`swiglu_rows_q8_prefill`].
#[allow(clippy::too_many_arguments)]
pub fn geglu_rows_q8_prefill(
    n_ff: usize,
    hb: &mut [f32],
    up: &[f32],
    acts: &mut [QuantAct],
    kq: &mut peregrine_kernels::kq::KqActs,
    n: usize,
    padded: bool,
    nb: usize,
    pool: &Pool,
    stats: &mut StepStats,
) {
    let f = n_ff;
    let parallel = nb >= ROW_PARALLEL && pool.width() > 1;
    for_q8_prefill_groups(
        pool,
        parallel,
        acts,
        kq,
        hb,
        nb,
        n,
        padded,
        crate::blocks::par::row_sched_group4(nb, pool.width()),
        |b, a, g| {
            crate::vmath::geglu(g, &up[b * f..(b + 1) * f]);
            a.fill(g);
        },
    );
    if parallel {
        stats.barriers += 1;
    }
}

/// The gate-less GELU expert activation with the down projection's 8-bit form
/// interleaved in the same join (X05 c). The activation applies `gelu_tanh` to
/// `up` in place, as `moe::gelu_rows` does; the fill rule is otherwise
/// [`swiglu_rows_q8_prefill`]'s.
#[allow(clippy::too_many_arguments)]
pub fn gelu_rows_q8_prefill(
    n_ff: usize,
    up: &mut [f32],
    acts: &mut [QuantAct],
    kq: &mut peregrine_kernels::kq::KqActs,
    n: usize,
    padded: bool,
    nb: usize,
    pool: &Pool,
    stats: &mut StepStats,
) {
    let parallel = nb >= ROW_PARALLEL && pool.width() > 1;
    for_q8_prefill_groups(
        pool,
        parallel,
        acts,
        kq,
        up,
        nb,
        n,
        padded,
        crate::blocks::par::row_sched_group4(nb, pool.width()),
        |_b, a, g| {
            debug_assert_eq!(g.len(), n_ff);
            for v in g.iter_mut() {
                *v = crate::vmath::gelu_tanh(*v);
            }
            a.fill(g);
        },
    );
    if parallel {
        stats.barriers += 1;
    }
}

/// [`swiglu_oai_rows`] with the down projection's 8-bit form interleaved in the
/// same join (X05 c). gpt-oss's experts use this activation; the fill rule is
/// [`swiglu_rows_q8_prefill`]'s.
#[allow(clippy::too_many_arguments)]
pub fn swiglu_oai_rows_q8_prefill(
    n_ff: usize,
    hb: &mut [f32],
    up: &[f32],
    acts: &mut [QuantAct],
    kq: &mut peregrine_kernels::kq::KqActs,
    n: usize,
    padded: bool,
    nb: usize,
    alpha: f32,
    limit: f32,
    pool: &Pool,
    stats: &mut StepStats,
) {
    let f = n_ff;
    let parallel = nb >= ROW_PARALLEL && pool.width() > 1;
    for_q8_prefill_groups(
        pool,
        parallel,
        acts,
        kq,
        hb,
        nb,
        n,
        padded,
        crate::blocks::par::row_sched_group4(nb, pool.width()),
        |b, a, g| {
            crate::vmath::swiglu_oai(g, &up[b * f..(b + 1) * f], alpha, limit);
            a.fill(g);
        },
    );
    if parallel {
        stats.barriers += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::Pool;
    use peregrine_kernels::kq::{fill_group_q8_only, ACT_GROUP};

    /// The engine's padded Q5_0 form keeps `ceil(n/256)` super-blocks per
    /// activation. `fill` alone cannot build that layout with the fast-prompt
    /// option off, so mirror the zero padding; both paths below use it.
    fn fill_act(a: &mut QuantAct, x: &[f32], padded: bool) {
        a.fill(x);
        if padded {
            let n_sb = x.len().div_ceil(256);
            a.qk.resize(n_sb * 256, 0);
            a.dk.resize(n_sb, 0.0);
            a.bsums.resize(n_sb * 16, 0);
        }
    }

    /// Prompt rows of a padded Q5_0 pass. The padded per-256 layout is normally
    /// decided by the tier's kernel table; opting in per row makes these tests
    /// exercise the same layout on avx512, avx2, scalar and aarch64 alike.
    fn prompt_acts(n: usize, nb: usize) -> Vec<QuantAct> {
        (0..nb)
            .map(|_| {
                let mut a = QuantAct::with_capacity(n);
                a.set_k_layout(true);
                a.set_pad_k_layout(true);
                a.prompt = true;
                a
            })
            .collect()
    }

    fn bits(xs: &[f32]) -> Vec<u32> {
        xs.iter().map(|x| x.to_bits()).collect()
    }

    /// `gelu_rows_q8_prefill` is the plain GELU activation + quantise + `fill_form`
    /// bit for bit: the `up` output, every activation code and scale, and every
    /// interleaved code, scale and sum must agree to the last bit (X05 c).
    #[test]
    fn gelu_rows_q8_prefill_is_bit_identical() {
        // Each row opts into the padded per-256 layout (see `prompt_acts`), so
        // this test does not depend on the tier or on a process-wide form.
        let mut seed = 0x5eed_1234_5678_9abcu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for n in [256usize, 896] {
            let padded = !n.is_multiple_of(256);
            for nb in [1usize, 3, 4, 5, 16] {
                let up: Vec<f32> = (0..nb * n)
                    .map(|_| ((next() % 2001) as f32 - 1000.0) / 512.0)
                    .collect();
                let mut acts_ref = prompt_acts(n, nb);
                let mut up_ref = up.clone();
                for b in 0..nb {
                    let row = &mut up_ref[b * n..(b + 1) * n];
                    for v in row.iter_mut() {
                        *v = crate::vmath::gelu_tanh(*v);
                    }
                    fill_act(&mut acts_ref[b], row, padded);
                }
                for threads in [1usize, 4] {
                    let pool = Pool::new(threads);
                    let mut up_fused = up.clone();
                    let mut acts_fused = prompt_acts(n, nb);
                    let mut kq = peregrine_kernels::kq::KqActs::default();
                    gelu_rows_q8_prefill(
                        n,
                        &mut up_fused,
                        &mut acts_fused,
                        &mut kq,
                        n,
                        padded,
                        nb,
                        &pool,
                        &mut StepStats::default(),
                    );
                    assert_eq!(
                        bits(&up_fused),
                        bits(&up_ref),
                        "n {n} nb {nb} t {threads}: gelu output"
                    );
                    for b in 0..nb {
                        if acts_fused[b].q.is_empty() && acts_fused[b].qk.is_empty() {
                            // Wave B quantises straight into kq; no per-row
                            // layouts are built. The interleaved buffers are
                            // compared with the full-fill reference below.
                            assert_eq!(acts_fused[b].n, acts_ref[b].n, "row {b}: width");
                            assert!(
                                acts_fused[b].q.is_empty() && acts_fused[b].qk.is_empty(),
                                "row {b}: the direct path must not fill unused layouts"
                            );
                        } else {
                            assert_eq!(acts_fused[b].q, acts_ref[b].q, "row {b}: codes");
                            assert_eq!(
                                bits(&acts_fused[b].d),
                                bits(&acts_ref[b].d),
                                "row {b}: scales"
                            );
                            assert_eq!(acts_fused[b].qk, acts_ref[b].qk, "row {b}: 256 codes");
                            assert_eq!(
                                bits(&acts_fused[b].dk),
                                bits(&acts_ref[b].dk),
                                "row {b}: 256 scales"
                            );
                        }
                    }
                    // The group-local interleave is the same function the
                    // separate fill uses, group for group.
                    let n_sb = kq.n_sb;
                    let mut kq_ref = peregrine_kernels::kq::KqActs::default();
                    kq_ref.size_for_q8_only(&acts_ref[..nb], padded);
                    for g in 0..nb.div_ceil(ACT_GROUP) {
                        fill_group_q8_only(
                            &mut kq_ref.q[g * n_sb * 1024..(g + 1) * n_sb * 1024],
                            &mut kq_ref.d[g * n_sb * ACT_GROUP..(g + 1) * n_sb * ACT_GROUP],
                            &mut kq_ref.sum256[g * n_sb * ACT_GROUP..(g + 1) * n_sb * ACT_GROUP],
                            &acts_ref[..nb],
                            g,
                            n_sb,
                        );
                    }
                    assert_eq!(kq.q, kq_ref.q, "n {n} nb {nb}: interleaved codes");
                    assert_eq!(
                        bits(&kq.d),
                        bits(&kq_ref.d),
                        "n {n} nb {nb}: interleaved scales"
                    );
                    assert_eq!(kq.sum256, kq_ref.sum256, "n {n} nb {nb}: interleaved sums");
                }
            }
        }
    }

    /// The same for gpt-oss's `swiglu_oai` experts (X05 c).
    #[test]
    fn swiglu_oai_rows_q8_prefill_is_bit_identical() {
        // As in the GELU test, the rows opt into the padded layout explicitly.
        let (alpha, limit) = (1.702f32, 7.0f32);
        let mut seed = 0xdead_beef_cafe_1234u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for n in [256usize, 896] {
            let padded = !n.is_multiple_of(256);
            for nb in [1usize, 3, 4, 5, 16] {
                let gate: Vec<f32> = (0..nb * n)
                    .map(|_| ((next() % 2001) as f32 - 1000.0) / 512.0)
                    .collect();
                let up: Vec<f32> = (0..nb * n)
                    .map(|_| ((next() % 2001) as f32 - 1000.0) / 512.0)
                    .collect();
                let mut acts_ref = prompt_acts(n, nb);
                let mut gate_ref = gate.clone();
                for b in 0..nb {
                    let row = &mut gate_ref[b * n..(b + 1) * n];
                    crate::vmath::swiglu_oai(row, &up[b * n..(b + 1) * n], alpha, limit);
                    fill_act(&mut acts_ref[b], row, padded);
                }
                for threads in [1usize, 4] {
                    let pool = Pool::new(threads);
                    let mut gate_fused = gate.clone();
                    let mut acts_fused = prompt_acts(n, nb);
                    let mut kq = peregrine_kernels::kq::KqActs::default();
                    swiglu_oai_rows_q8_prefill(
                        n,
                        &mut gate_fused,
                        &up,
                        &mut acts_fused,
                        &mut kq,
                        n,
                        padded,
                        nb,
                        alpha,
                        limit,
                        &pool,
                        &mut StepStats::default(),
                    );
                    assert_eq!(
                        bits(&gate_fused),
                        bits(&gate_ref),
                        "n {n} nb {nb} t {threads}: swiglu_oai output"
                    );
                    for b in 0..nb {
                        if acts_fused[b].q.is_empty() && acts_fused[b].qk.is_empty() {
                            // See `gelu_rows_q8_prefill_is_bit_identical`: the
                            // direct path's promise is the interleaved form.
                            assert_eq!(acts_fused[b].n, acts_ref[b].n, "row {b}: width");
                        } else {
                            assert_eq!(acts_fused[b].q, acts_ref[b].q, "row {b}: codes");
                            assert_eq!(
                                bits(&acts_fused[b].d),
                                bits(&acts_ref[b].d),
                                "row {b}: scales"
                            );
                        }
                    }
                    let n_sb = kq.n_sb;
                    let mut kq_ref = peregrine_kernels::kq::KqActs::default();
                    kq_ref.size_for_q8_only(&acts_ref[..nb], padded);
                    for g in 0..nb.div_ceil(ACT_GROUP) {
                        fill_group_q8_only(
                            &mut kq_ref.q[g * n_sb * 1024..(g + 1) * n_sb * 1024],
                            &mut kq_ref.d[g * n_sb * ACT_GROUP..(g + 1) * n_sb * ACT_GROUP],
                            &mut kq_ref.sum256[g * n_sb * ACT_GROUP..(g + 1) * n_sb * ACT_GROUP],
                            &acts_ref[..nb],
                            g,
                            n_sb,
                        );
                    }
                    assert_eq!(kq.q, kq_ref.q, "n {n} nb {nb}: interleaved codes");
                    assert_eq!(
                        bits(&kq.d),
                        bits(&kq_ref.d),
                        "n {n} nb {nb}: interleaved scales"
                    );
                    assert_eq!(kq.sum256, kq_ref.sum256, "n {n} nb {nb}: interleaved sums");
                }
            }
        }
    }
}
