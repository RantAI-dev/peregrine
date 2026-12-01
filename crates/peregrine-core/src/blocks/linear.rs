//! Fused linear transformation blocks (dense GEMM groups and LittleBit).

use crate::blocks::par::{Disjoint, OutPtr, SharedBuf};
use crate::gguf::{Format, TensorInfo};
use crate::lbq::Slb;
use crate::model::{Linear, StepStats, Weights};
use crate::pool::{share, Pool};
use crate::quant::{row_bytes, QuantAct};
use crate::table::{MatKernels, MatPath};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// The rows one repacked k-quant tile holds.
const KQ_TILE_ROWS: usize = 8;

/// The output panels one unit of packed-float work covers (S4.9f). Two are what
/// the AVX-512 tile multiplies at once; on AVX2 the kernel runs them in turn.
const FP_UNIT_PANELS: usize = 2;

/// Largest batch one matmul call accepts. A stack array of this many scratch floats
/// holds one row's results; `PEREGRINE_PREFILL_CHUNK` and `draft_len + 1` are both far below it.
///
/// S5.4b raises it from 128 to 512 so the fast prompt mode can measure the widest
/// useful prompt chunk (64 to 512): a wider pass is what reads the weights once for
/// more rows, and the driver split it into 128-row blocks before. A row's bits do not
/// depend on the batch (ADR 0003), so this moves time, never a number: with the option
/// off the default chunk is 64 and no pass changes.
pub const MAX_BATCH: usize = 512;

/// The rows one matmul call takes by default. Every batch the engine built before
/// S5.4b was split at this width; the fast prompt mode is what asks for more, and
/// widening a pass is the whole point of its wide chunk, so only a marked pass goes
/// past it. With the option off the split is exactly today's.
pub const DEFAULT_BATCH: usize = 128;

/// Largest number of matrices a fused `matmul_group` accepts. The decode MoE path hands it every
/// selected expert's gate and up projection in one call (`2 * k`, at most 32), so all of them
/// share a single fork–join. `linear_group` keeps its own smaller, four-slot limit.
pub const MAX_GROUP_JOBS: usize = 32;

/// whether matmul rows are handed out in chunks from a counter (default) or in equal shares
/// (`PEREGRINE_DYNAMIC=0`, the static partition).
fn dynamic_rows() -> bool {
    use std::sync::OnceLock;
    static D: OnceLock<bool> = OnceLock::new();
    *D.get_or_init(|| crate::options::get().dynamic_rows)
}

/// The transposed output of one matrix of a group: `rows` floats per activation.
///
/// A repacked tile's block is activation-major — `blk[b · nrows + i]`, row `i` of
/// the tile for activation `b` — and the output is transposed, `out[(b0 + b) ·
/// rows + row]`. The old write-out walked the rows first, which is one
/// single-float store per (row, activation), each `rows` floats from the next
/// (32 KiB on the 1B at chunk 128): every store its own cache line, so a wider
/// pass paid for it. Turned around the same data is contiguous on both sides —
/// one activation's tile is `nrows` consecutive floats in the block *and* in the
/// output — so each activation is one slice copy and the tile block stays in L1.
///
/// The packed-float and per-row paths keep the scatter: their blocks are
/// row-major (`blk[i · nb + b]`), so their activation-major output would need a
/// transpose, which is a job for a kernel that writes the treated layout.
struct Untiler<'a, 'b> {
    out: &'b OutPtr<'a>,
    /// The first activation of the group's output block.
    b0: usize,
    /// The floats between two activations of the output.
    rows: usize,
    /// The activations in the block.
    nb: usize,
}

impl Untiler<'_, '_> {
    /// Copy rows `lo..hi` of `base_row`'s tile from `blk` into every activation.
    ///
    /// # Safety
    ///
    /// Every row in `lo..hi` of the range must belong to this worker, as it did
    /// for the scatter this replaces.
    #[inline]
    unsafe fn untile(&self, base_row: usize, blk: &[f32], nrows: usize, lo: usize, hi: usize) {
        for b in 0..self.nb {
            let src = &blk[b * nrows + lo..b * nrows + hi];
            let dst = self
                .out
                .chunk((self.b0 + b) * self.rows + base_row + lo, hi - lo);
            dst.copy_from_slice(src);
        }
    }
}

/// One matrix of a fused matmul group, and where its output goes.
#[derive(Clone, Copy)]
pub struct MatJob<'a> {
    pub w: &'a TensorInfo,
    pub out: OutPtr<'a>,
    /// Output rows to compute, when fewer than the matrix's full `dims[1]` (the MTP draft head reads only the
    /// first part of the vocabulary). Kept here rather than in a cloned `TensorInfo`, whose `String` and `dims`
    /// would allocate on every draft step.
    pub rows: Option<usize>,
}

impl<'a> MatJob<'a> {
    /// The number of output rows this job computes.
    #[inline(always)]
    pub fn rows(&self) -> usize {
        self.rows.unwrap_or(self.w.dims[1] as usize)
    }
}

/// The bytes one activation row holds: its codes, its scales and its run sums.
///
/// The activation traffic is counted in bytes the same way the weight traffic
/// is: what the matrix product reads of the activation, once per pass over it.
fn act_bytes(a: &QuantAct) -> usize {
    a.q.len()
        + a.qk.len()
        + a.tq.len()
        + 4 * (a.d.len() + a.dk.len() + a.td.len() + a.xf.len())
        + 2 * (a.sums.len() + a.bsums.len() + a.tls.len())
}

/// The format of a matrix's packed float panels: the file's format, or F32 for a
/// Q8_0 matrix dequantised into f32 panels at load (S4.9m).
#[inline]
fn panel_fmt(t: &TensorInfo) -> Format {
    t.fp_kind.unwrap_or(t.kind)
}

/// One matrix of a fused group, dense or LittleBit. `linear_group` dispatches.
#[derive(Clone, Copy)]
pub struct LinJob<'a> {
    pub lin: &'a Linear,
    pub out: OutPtr<'a>,
}

/// Whether the group that follows a quantise pass can have its interleaved
/// activation built *inside* that pass (X05 B).
///
/// `Some(padded)` says yes and is the padding the fused quantise function must
/// use. `None` keeps the ordinary `norm_rows`/`swiglu_rows` + `matmul_group`
/// path. The decision is `matmul_block`'s own one — the same `MatKernels` paths,
/// the same `kq_exact`, the same `q8_plain`/`q8_pad` — with the extra
/// preconditions that let the caller know the fill will be one block over all
/// prompt rows of a single input width. Any disagreement would either leave a
/// stale `kq` or build a form no kernel reads, so the two share this rule.
pub fn q8_prefill_plan(lins: &[&Linear], acts: &[QuantAct], nb: usize) -> Option<bool> {
    if nb == 0 || nb > MAX_BATCH || nb > acts.len() || lins.is_empty() || lins.len() > 4 {
        return None;
    }
    let mut tis: [Option<&TensorInfo>; 4] = [None; 4];
    for (t, lin) in tis.iter_mut().zip(lins.iter()) {
        *t = lin.dense();
    }
    q8_prefill_plan_inner(&tis[..lins.len()], acts, nb)
}

/// [`q8_prefill_plan`] for callers that hold plain tensors rather than
/// [`Linear`]s — the MoE block's expert views and the hybrid pass's matrices.
/// Both share the one rule so a fused fill can never disagree with the matmul
/// that reads it ([`matmul_group_kq_ready`]).
pub fn q8_prefill_plan_tensors(ts: &[&TensorInfo], acts: &[QuantAct], nb: usize) -> Option<bool> {
    if nb == 0 || nb > MAX_BATCH || nb > acts.len() || ts.is_empty() || ts.len() > 4 {
        return None;
    }
    let mut tis: [Option<&TensorInfo>; 4] = [None; 4];
    for (t, x) in tis.iter_mut().zip(ts.iter()) {
        *t = Some(*x);
    }
    q8_prefill_plan_inner(&tis[..ts.len()], acts, nb)
}

fn q8_prefill_plan_inner(ts: &[Option<&TensorInfo>], acts: &[QuantAct], nb: usize) -> Option<bool> {
    if ts.iter().any(|t| t.is_none()) || !acts[..nb].iter().all(|a| a.prompt) {
        return None;
    }
    let mk = MatKernels::get();
    let act_ptq1 = acts[0].ptq1;
    let mut paths = [MatPath::PerRow; 4];
    for (p, t) in paths.iter_mut().zip(ts.iter()) {
        let t = t.unwrap();
        *p = mk.path(
            panel_fmt(t),
            t.tile_off.is_some(),
            t.kq_off.is_some(),
            t.fp_off.is_some(),
            act_ptq1,
        );
    }
    let paths = &paths[..ts.len()];
    // All rows are prompt rows here, so every job's `q8_off` is live and `fast_row`
    // is true — exactly `matmul_block`'s state for this one block.
    let fast_row = true;
    let kq_exact = nb >= 4
        && ts.iter().zip(paths).any(|(t, &p)| {
            let t = t.unwrap();
            p == MatPath::KqTiles
                && matches!(t.kind, Format::Q4_K | Format::Q5_K | Format::Q6_K)
                && !(fast_row && t.q8_off.is_some())
        });
    let q8_plain = ts
        .iter()
        .any(|t| t.unwrap().q8_off.is_some() && (t.unwrap().dims[0] as usize).is_multiple_of(256));
    let q8_pad = ts
        .iter()
        .any(|t| t.unwrap().q8_off.is_some() && !(t.unwrap().dims[0] as usize).is_multiple_of(256));
    debug_assert!(!(q8_plain && q8_pad));
    if !(q8_plain || q8_pad) || kq_exact {
        return None;
    }
    let n = ts[0].unwrap().dims[0] as usize;
    if !ts.iter().all(|t| t.unwrap().dims[0] as usize == n) {
        return None;
    }
    Some(q8_pad)
}

/// Several matrices that share one activation — Q, K and V; gate and up — in a
/// single fork–join. Three barriers become one, and the workers run through the
/// concatenated row space, so the split stays balanced even though K and V have a
/// third of Q's rows. The byte, MAC and barrier accounting is unchanged except
/// that the barrier count honestly falls.
pub fn matmul_group(
    w: &Weights,
    jobs: &[MatJob],
    acts: &[QuantAct],
    nb: usize,
    pool: &Pool,
    st: &mut StepStats,
    kq: &mut peregrine_kernels::kq::KqActs,
) {
    matmul_group_impl(w, jobs, acts, nb, pool, st, kq, false)
}

/// [`matmul_group`] when the quantise pass already built the interleaved
/// activation (X05 B): `matmul_block` skips `fill_form` and its fork–join.
/// Only valid for the one-block, q8-only case [`q8_prefill_plan`] describes.
pub fn matmul_group_kq_ready(
    w: &Weights,
    jobs: &[MatJob],
    acts: &[QuantAct],
    nb: usize,
    pool: &Pool,
    st: &mut StepStats,
    kq: &mut peregrine_kernels::kq::KqActs,
) {
    matmul_group_impl(w, jobs, acts, nb, pool, st, kq, true)
}

#[allow(clippy::too_many_arguments)]
fn matmul_group_impl(
    w: &Weights,
    jobs: &[MatJob],
    acts: &[QuantAct],
    nb: usize,
    pool: &Pool,
    st: &mut StepStats,
    kq: &mut peregrine_kernels::kq::KqActs,
    kq_ready: bool,
) {
    assert!(
        !acts.is_empty() && nb <= acts.len(),
        "batch of {nb} exceeds the activations it was given"
    );
    // A pass may be wider than one kernel call (S4.9b: a non-decoding pass carries up to
    // `PEREGRINE_PASS_ROWS` rows). The kernel's row limit is a property of its stack scratch,
    // not of the result: every output element is a function of one activation row and one
    // weight row, so the batch is split into blocks of `MAX_BATCH` rows and the results are
    // the same bits. The weight traffic is counted once per matrix, not once per block.
    let t0 = Instant::now();
    // The weight traffic is counted once per matrix, however many blocks the batch is split
    // into: the bytes crossed the memory interface once per block, but a pass's cost is reported
    // per matrix with the format's row size, as before.
    for j in jobs {
        let n = j.w.dims[0] as usize;
        st.bytes_weights += (j.rows() * row_bytes(j.w.kind, n)) as u64;
    }
    // A pass can carry prompt rows and generated rows: the fast prompt mode computes
    // the prompt rows from the resident 8-bit form and the generated rows with the
    // exact kernels (S5.4b). A row's kernel depends on its own kind and on nothing
    // else, so the batch is split into runs of one kind and each run is multiplied
    // as it would be alone. With no mixed pass — the default engine, a decode step,
    // a prompt with no decoder beside it — the split makes one call, as before.
    let has_form = jobs.iter().any(|j| j.w.q8_off.is_some());
    let split =
        has_form && acts[..nb].iter().any(|a| a.prompt) && acts[..nb].iter().any(|a| !a.prompt);
    let mut b0 = 0usize;
    while b0 < nb {
        let run_end = if split {
            let kind = acts[b0].prompt;
            let mut e = b0 + 1;
            while e < nb && acts[e].prompt == kind {
                e += 1;
            }
            e
        } else {
            nb
        };
        // A fast prompt pass reads the weights once for up to `MAX_BATCH` rows; every
        // other pass keeps the 128-row split it had before S5.4b. A group with no
        // resident form — every format outside the tier's table — keeps that split
        // too, so the mode runs the exact engine's own kernel calls (S5.4f).
        let cap = if acts[b0].prompt && has_form {
            MAX_BATCH
        } else {
            DEFAULT_BATCH
        };
        let mut p = b0;
        while p < run_end {
            let n = cap.min(run_end - p);
            matmul_block(w, jobs, &acts[p..p + n], n, p, pool, st, kq, None, kq_ready);
            p += n;
        }
        b0 = run_end;
    }
    st.ns_matmul += t0.elapsed().as_nanos() as u64;
}

/// [`matmul_group`] for a decode step whose jobs read *different* activation rows.
///
/// The MoE decode path selects `k` experts, each with its own intermediate row, so
/// `matmul_group`'s single shared activation cannot express their `down`
/// projections: calling it `k` times costs `k` fork–joins (T02b). This helper gives
/// job `s` only slot `s`'s one activation and runs the whole concatenated row space
/// in one job. `matmul_block` is the single source of kernel dispatch: each job
/// sees exactly the `(acts, nb)` it would have seen in its own one-row call, so the
/// result is bit-identical to `k` calls of `matmul_group(..., nb = 1)`.
pub fn matmul_decode_multi(
    w: &Weights,
    jobs: &[MatJob],
    acts: &[&QuantAct],
    pool: &Pool,
    st: &mut StepStats,
    kq: &mut peregrine_kernels::kq::KqActs,
) {
    assert!(
        !jobs.is_empty() && jobs.len() == acts.len() && jobs.len() <= MAX_GROUP_JOBS,
        "a decode group needs one activation per job, at most {MAX_GROUP_JOBS}"
    );
    let t0 = Instant::now();
    for j in jobs {
        let n = j.w.dims[0] as usize;
        st.bytes_weights += (j.rows() * row_bytes(j.w.kind, n)) as u64;
    }
    let mut slices: [&[QuantAct]; MAX_GROUP_JOBS] = [&[]; MAX_GROUP_JOBS];
    for (d, a) in slices.iter_mut().zip(acts) {
        *d = std::slice::from_ref(a);
    }
    matmul_block(
        w,
        jobs,
        std::slice::from_ref(acts[0]),
        1,
        0,
        pool,
        st,
        kq,
        Some(&slices[..jobs.len()]),
        false,
    );
    st.ns_matmul += t0.elapsed().as_nanos() as u64;
}

/// The form's interleaved activation, filled on the pool (S5.4o).
///
/// [`KqActs::fill_with`] is the caller's own work: every output row of the group reads
/// the whole interleaved buffer, and each group of four activation rows is an
/// independent transpose, so a worker can write the groups it owns and no byte of the
/// buffer depends on who wrote it. Measured at 512 tokens and twelve threads, the
/// serial fill was **6 %** of a fast pass (78 ms of 1.23 s, 112 MiB of interleaving —
/// S5.4j's estimate of 24 MiB was low by the size of the `down` group's 32
/// super-blocks), which is worth the one join it costs; below ~256 KiB of interleaved
/// codes the join costs more than the copy, and the serial fill is kept.
///
/// X04 adds two cases. A padded activation (Qwen's 896-wide rows) used to get a
/// separate, freshly allocated scratch buffer filled on the calling thread; it now
/// reuses `kq` and runs on the pool like any other fill. And when only `q8k_gemm`
/// will read the buffer, `q8_only` sizes and writes just `q`, `d` and `sum256`,
/// skipping the ~1.8 MiB of `bs`/`bs16`/`bsp` interleaving a layer no longer needs.
#[allow(clippy::too_many_arguments)]
fn fill_form(
    pool: &Pool,
    kq: &mut peregrine_kernels::kq::KqActs,
    acts: &[QuantAct],
    sum256: bool,
    padded: bool,
    q8_only: bool,
    st: &mut StepStats,
) {
    use peregrine_kernels::kq::{fill_group, fill_group_q8_only, ACT_GROUP};
    if q8_only {
        kq.size_for_q8_only(acts, padded);
    } else {
        kq.size_for(acts, sum256, padded);
    }
    let groups = acts.len().div_ceil(ACT_GROUP);
    let n_sb = kq.n_sb;
    if pool.width() < 2 || groups < 2 || groups * n_sb < 256 {
        if q8_only {
            for g in 0..groups {
                fill_group_q8_only(
                    &mut kq.q[g * n_sb * 1024..(g + 1) * n_sb * 1024],
                    &mut kq.d[g * n_sb * ACT_GROUP..(g + 1) * n_sb * ACT_GROUP],
                    &mut kq.sum256[g * n_sb * ACT_GROUP..(g + 1) * n_sb * ACT_GROUP],
                    acts,
                    g,
                    n_sb,
                );
            }
        } else {
            for g in 0..groups {
                fill_group(
                    &mut kq.q[g * n_sb * 1024..(g + 1) * n_sb * 1024],
                    &mut kq.d[g * n_sb * ACT_GROUP..(g + 1) * n_sb * ACT_GROUP],
                    &mut kq.bs[g * n_sb * ACT_GROUP * 8..(g + 1) * n_sb * ACT_GROUP * 8],
                    &mut kq.bs16[g * n_sb * ACT_GROUP * 16..(g + 1) * n_sb * ACT_GROUP * 16],
                    &mut kq.bsp[g * n_sb * ACT_GROUP * 4..(g + 1) * n_sb * ACT_GROUP * 4],
                    sum256
                        .then(|| &mut kq.sum256[g * n_sb * ACT_GROUP..(g + 1) * n_sb * ACT_GROUP]),
                    acts,
                    g,
                    n_sb,
                );
            }
        }
        return;
    }
    // Groups are independent. With mixed-speed cores a static share leaves the
    // fast cores idle at the join, so a worker claims a small run of groups from
    // a counter instead (X05 A). Who interleaves a group changes no byte of it.
    let chunk = (groups / (pool.width() * 4)).clamp(1, 4);
    let dynamic = dynamic_rows();
    if q8_only {
        let q = Disjoint::new(kq.q.as_mut_slice());
        let d = Disjoint::new(kq.d.as_mut_slice());
        let sums = Disjoint::new(kq.sum256.as_mut_slice());
        let groups_run = |g0: usize, g1: usize| {
            for g in g0..g1 {
                // SAFETY: the groups of one fill are disjoint in every buffer, and
                // this worker writes only the groups it claimed.
                let (q, d, sums) = unsafe {
                    (
                        q.chunk(g * n_sb * 1024, n_sb * 1024),
                        d.chunk(g * n_sb * ACT_GROUP, n_sb * ACT_GROUP),
                        sums.chunk(g * n_sb * ACT_GROUP, n_sb * ACT_GROUP),
                    )
                };
                fill_group_q8_only(q, d, sums, acts, g, n_sb);
            }
        };
        if dynamic {
            let next = AtomicUsize::new(0);
            pool.run(|_wk, _nw| loop {
                let g0 = next.fetch_add(chunk, Ordering::Relaxed);
                if g0 >= groups {
                    break;
                }
                groups_run(g0, (g0 + chunk).min(groups));
            });
        } else {
            pool.run(|wk, nw| {
                let (g0, g1) = share(groups, wk, nw);
                groups_run(g0, g1);
            });
        }
        st.barriers += 1;
        return;
    }
    let q = Disjoint::new(kq.q.as_mut_slice());
    let d = Disjoint::new(kq.d.as_mut_slice());
    let bs = Disjoint::new(kq.bs.as_mut_slice());
    let bs16 = Disjoint::new(kq.bs16.as_mut_slice());
    let bsp = Disjoint::new(kq.bsp.as_mut_slice());
    let sums = Disjoint::new(kq.sum256.as_mut_slice());
    let groups_run = |g0: usize, g1: usize| {
        for g in g0..g1 {
            // SAFETY: the groups of one fill are disjoint in every buffer, and this
            // worker writes only the groups it claimed. `sums` is only sized (and
            // only read) when the 8-bit form asked for the whole-block sums.
            let (q, d, bs, bs16, bsp) = unsafe {
                (
                    q.chunk(g * n_sb * 1024, n_sb * 1024),
                    d.chunk(g * n_sb * ACT_GROUP, n_sb * ACT_GROUP),
                    bs.chunk(g * n_sb * ACT_GROUP * 8, n_sb * ACT_GROUP * 8),
                    bs16.chunk(g * n_sb * ACT_GROUP * 16, n_sb * ACT_GROUP * 16),
                    bsp.chunk(g * n_sb * ACT_GROUP * 4, n_sb * ACT_GROUP * 4),
                )
            };
            let sums =
                sum256.then(|| unsafe { sums.chunk(g * n_sb * ACT_GROUP, n_sb * ACT_GROUP) });
            fill_group(q, d, bs, bs16, bsp, sums, acts, g, n_sb);
        }
    };
    if dynamic {
        let next = AtomicUsize::new(0);
        pool.run(|_wk, _nw| loop {
            let g0 = next.fetch_add(chunk, Ordering::Relaxed);
            if g0 >= groups {
                break;
            }
            groups_run(g0, (g0 + chunk).min(groups));
        });
    } else {
        pool.run(|wk, nw| {
            let (g0, g1) = share(groups, wk, nw);
            groups_run(g0, g1);
        });
    }
    st.barriers += 1;
}

/// [`matmul_group`] for one block of at most `MAX_BATCH` activation rows (a fast prompt
/// pass's width; the default is [`DEFAULT_BATCH`]), starting at batch row
/// `b0` of the caller's batch. `b0` only shifts where the results are written: a row's value is
/// a function of the activation row and the weight row alone.
#[allow(clippy::too_many_arguments)]
fn matmul_block(
    w: &Weights,
    jobs: &[MatJob],
    acts: &[QuantAct],
    nb: usize,
    b0: usize,
    pool: &Pool,
    st: &mut StepStats,
    kq: &mut peregrine_kernels::kq::KqActs,
    per_job_acts: Option<&[&[QuantAct]]>,
    kq_ready: bool,
) {
    assert!(
        nb <= MAX_BATCH,
        "batch of {nb} exceeds the matmul scratch of {MAX_BATCH}"
    );
    if let Some(per) = per_job_acts {
        assert!(
            per.len() == jobs.len(),
            "a per-job batch needs one activation slice per job"
        );
        assert!(
            per.iter().all(|a| a.len() == 1),
            "the decode MoE path has one activation per job"
        );
    }
    let total: usize = jobs.iter().map(|j| j.rows()).sum();
    let acts = &acts[..nb];
    // Every activation row of this block carries the same kind (matmul_group splits
    // a mixed pass into runs): true is a prompt row the fast mode may re-round.
    // A per-job decode group's activations are all filled by the same caller, so
    // their kinds agree too.
    let act0 = &per_job_acts.map_or(acts, |per| per[0])[0];
    let fast_row = act0.prompt;
    // Each matrix's kernel is chosen once, from the kernel table: by format, storage (tiles or rows),
    // activation layout and CPU. Tiled matrices are worked in whole 16-row tiles, so every range below
    // starts and ends on one.
    let mk = MatKernels::get();
    let act_ptq1 = act0.ptq1;
    // A fixed array of paths, no allocation per call: up to `MAX_GROUP_JOBS` matrices (the MoE
    // decode path fuses every selected expert's gate and up into one group).
    assert!(
        jobs.len() <= MAX_GROUP_JOBS,
        "a matmul group has at most {MAX_GROUP_JOBS} matrices"
    );
    let mut paths = [MatPath::PerRow; MAX_GROUP_JOBS];
    for (p, j) in paths.iter_mut().zip(jobs) {
        *p = mk.path(
            panel_fmt(j.w),
            j.w.tile_off.is_some(),
            j.w.kq_off.is_some(),
            j.w.fp_off.is_some(),
            act_ptq1,
        );
    }
    let paths = &paths[..jobs.len()];
    let tiled = paths.contains(&MatPath::Tiles);
    // The interleaved activation is built once for the group, from the
    // activation the group shares: every output row of the group reads it, so
    // building it per matrix would multiply the work by the group's size. Only
    // the k-quant tiles need it — the Q5_0 and Q8_0 exact tiles read the per-32
    // layout the activation already has — and its fill requires a whole number of
    // 256-weight super-blocks, which a Q5_0 exact matrix's 896-wide rows are not.
    // An exact k-quant tile kernel is the only consumer of `bs`/`bs16`/`bsp`.
    // The kernel table still routes a prompt row with a resident form through
    // `KqTiles`, but that row takes `q8k_gemm`, which reads only `q`/`d`/`sum256`
    // (the sub-eight tail rows use `mk.row` on the plain activation). So a job
    // counts as "exact" only when it will actually take the native tile kernel
    // (X04).
    let kq_exact = nb >= 4
        && jobs.iter().zip(paths).any(|(j, &p)| {
            p == MatPath::KqTiles
                && matches!(j.w.kind, Format::Q4_K | Format::Q5_K | Format::Q6_K)
                && !(fast_row && j.w.q8_off.is_some())
        });
    // The 8-bit form reads the interleaved activation at every width, even one row
    // (S5.4b); the exact k-quant kernels only need it from four rows up. A form
    // matrix whose row stops inside its last 256-weight super-block (Q5_0's
    // 896-wide rows) needs the padded layout. Every matrix of one group shares
    // the activation width, so plain and padded are mutually exclusive, and a
    // padded group cannot hold a Q4_K/Q5_K/Q6_K matrix (their width is a whole
    // number of super-blocks). A padded fill therefore always reuses `kq` (X04).
    // A per-job decode group's one activation per job is used from `act0`, so a
    // shared and a per-job group decide the layout from the same row kind.
    let q8_plain = act0.prompt
        && jobs
            .iter()
            .any(|j| j.w.q8_off.is_some() && (j.w.dims[0] as usize).is_multiple_of(256));
    let q8_pad = act0.prompt
        && jobs
            .iter()
            .any(|j| j.w.q8_off.is_some() && !(j.w.dims[0] as usize).is_multiple_of(256));
    debug_assert!(
        !(q8_plain && q8_pad),
        "one activation width cannot be both padded and plain"
    );
    let q8_only = (q8_plain || q8_pad) && !kq_exact;
    if kq_ready {
        // The quantise pass already interleaved this group's four-row groups
        // into `kq`, on the same rows and with the same `fill_group_q8_only`.
        debug_assert!(
            q8_only,
            "a prefilled kq must belong to a q8-only matmul group"
        );
    } else if kq_exact || q8_plain || q8_pad {
        fill_form(pool, kq, &acts[..nb], q8_plain, q8_pad, q8_only, st);
    }
    // The rows `lo..hi` of the concatenated row space.
    let rows_range = |lo: usize, hi: usize, tmp: &mut [f32; MAX_BATCH]| {
        let mut off = 0usize;
        for (ji, (j, &path)) in jobs.iter().zip(paths).enumerate() {
            // A shared group uses one activation batch for every job. A decode MoE
            // group gives job `s` only slot `s`'s one activation row; every kernel
            // below then sees exactly the same `(acts, nb)` it saw in its own
            // `matmul_group` call, so the arithmetic — and every bit — is the same.
            let (acts, nb) = match per_job_acts {
                Some(per) => (per[ji], 1),
                None => (acts, nb),
            };
            let n = j.w.dims[0] as usize;
            let rows = j.rows();
            let (a, z) = (lo.max(off), hi.min(off + rows));
            if a >= z {
                off += rows;
                continue;
            }
            let rb = row_bytes(j.w.kind, n);
            let (mut r, rz) = (a - off, z - off);
            let tf = crate::prof::detail().then(Instant::now);
            match path {
                MatPath::Tiles => {
                    let toff = j.w.tile_off.expect("a tiled path has a tile offset");
                    let ng = n / 128;
                    let tb = 16 * rb;
                    const TPC: usize = 2; // tiles per call: 32 rows × MAX_BATCH outputs fit `blk`
                    let mut blk = [0.0f32; 32 * MAX_BATCH];
                    debug_assert!(r % 16 == 0 && rz % 16 == 0);
                    while r < rz {
                        let nt = TPC.min((rz - r) / 16);
                        let w_tiles = &w.tiles()[toff + (r / 16) * tb..toff + (r / 16 + nt) * tb];
                        mk.tiles_pq2(w_tiles, ng, nt, acts, &mut blk[..16 * nt * nb]);
                        for i in 0..16 * nt {
                            for b in 0..nb {
                                // SAFETY: row `r + i` of this job belongs to this worker (tile-aligned ranges).
                                unsafe { j.out.set((b0 + b) * rows + r + i, blk[i * nb + b]) };
                            }
                        }
                        r += 16 * nt;
                    }
                }
                MatPath::RowsPq2 | MatPath::RowsPtq1 => {
                    // A block of rows per kernel call (the dispatch is paid per block, not per row).
                    let bytes = w.bytes(j.w);
                    const BLK: usize = 32;
                    let mut blk = [0.0f32; BLK * MAX_BATCH];
                    while r < rz {
                        let k = BLK.min(rz - r).min(MAX_BATCH * BLK / nb.max(1));
                        let (wr, o) = (&bytes[r * rb..(r + k) * rb], &mut blk[..k * nb]);
                        if path == MatPath::RowsPtq1 {
                            mk.rows_ptq1(wr, rb, k, acts, o)
                        } else {
                            mk.rows_pq2(wr, rb, k, acts, o)
                        }
                        for i in 0..k {
                            for b in 0..nb {
                                // SAFETY: row `r + i` of this job belongs to this worker.
                                unsafe { j.out.set((b0 + b) * rows + r + i, blk[i * nb + b]) };
                            }
                        }
                        r += k;
                    }
                }
                MatPath::KqTiles => {
                    // The repacked eight-row tiles (S3.4). The store holds the
                    // rows in whole groups of eight; the rows past the last
                    // whole group keep today's kernel, so a row's result
                    // depends only on its index.
                    let kq_off = j.w.kq_off.expect("the repacked path has a store offset");
                    let n_sb = n / j.w.kind.block();
                    let tile_bytes = match j.w.kind {
                        Format::Q4_K => peregrine_kernels::kq::Q4K8::SIZE,
                        Format::Q5_K => peregrine_kernels::kq::Q5K8::SIZE,
                        Format::Q5_0 => peregrine_kernels::kq::Q5_08::SIZE,
                        Format::Q8_0 => peregrine_kernels::kq::Q8_08::SIZE,
                        Format::Q6_K => peregrine_kernels::kq::Q6K8::SIZE,
                        _ => unreachable!("a repacked path has a repacked format"),
                    };
                    let store = w.kq();
                    let rows = j.rows();
                    // The fast prompt mode's resident form, when this matrix has one
                    // and the pass's rows are prompt rows (S5.4b; Q5_0 joins where the
                    // tier's table selects it, S5.4f).
                    let q8_off = if fast_row { j.w.q8_off } else { None };
                    let repacked = (rows / KQ_TILE_ROWS) * KQ_TILE_ROWS;
                    // The tiles that cover the rows of this range. A tile is
                    // computed whole, so a range that starts inside one costs
                    // the whole tile and keeps the rows it does not want.
                    let lo = r.min(repacked);
                    let hi = rz.min(repacked);
                    if lo < hi {
                        let mut blk = [0.0f32; KQ_TILE_ROWS * MAX_BATCH];
                        let first = lo / KQ_TILE_ROWS;
                        let last = hi.div_ceil(KQ_TILE_ROWS);
                        for t in first..last {
                            let at = kq_off + t * n_sb * tile_bytes;
                            let tile = &store[at..at + n_sb * tile_bytes];
                            let out = &mut blk[..KQ_TILE_ROWS * nb];
                            if let Some(qo) = q8_off {
                                let form_sb = n.div_ceil(256);
                                let q = qo + t * form_sb * peregrine_kernels::kq8::Q8K_SIZE;
                                let form =
                                    &w.q8()[q..q + form_sb * peregrine_kernels::kq8::Q8K_SIZE];
                                // A row whose width is not a whole number of
                                // super-blocks reads the padded activation buffer.
                                // X04: the padded fill now reuses `kq` too, so
                                // there is no separate scratch buffer to choose.
                                mk.q8k_gemm_cols(form, form_sb, n, kq, nb, out);
                            } else {
                                match j.w.kind {
                                    Format::Q5_0 => {
                                        // The Q5_0 tile reads the per-32 activation
                                        // layout, the same one decode uses.
                                        if nb >= 4 {
                                            mk.kq_tiles_q5_0(tile, n_sb, &acts[..nb], nb, out);
                                        } else {
                                            mk.kq_tiles_q5_0_gemv(tile, n_sb, &acts[..nb], nb, out);
                                        }
                                    }
                                    Format::Q8_0 => {
                                        // Q8_0 also reads the per-32 layout: no
                                        // interleaved activation to build.
                                        if nb >= 4 {
                                            mk.kq_tiles_q8_0(tile, n_sb, &acts[..nb], nb, out);
                                        } else {
                                            mk.kq_tiles_q8_0_gemv(tile, n_sb, &acts[..nb], nb, out);
                                        }
                                    }
                                    Format::Q6_K => {
                                        if nb >= 4 {
                                            mk.kq_tiles_q6k(tile, n_sb, kq, nb, out);
                                        } else {
                                            mk.kq_tiles_q6k_gemv(tile, n_sb, &acts[..nb], nb, out);
                                        }
                                    }
                                    Format::Q5_K => {
                                        if nb >= 4 {
                                            mk.kq_tiles_q5k(tile, n_sb, kq, nb, out);
                                        } else {
                                            mk.kq_tiles_q5k_gemv(tile, n_sb, &acts[..nb], nb, out);
                                        }
                                    }
                                    _ => {
                                        if nb >= 4 {
                                            mk.kq_tiles_q4k(tile, n_sb, kq, nb, out);
                                        } else {
                                            mk.kq_tiles_q4k_gemv(tile, n_sb, &acts[..nb], nb, out);
                                        }
                                    }
                                }
                            }
                            // Only the tile's rows this worker owns: a range can
                            // start or end inside a tile, and the other rows of
                            // it belong to another worker (or to nobody).
                            let lo = r.max(t * KQ_TILE_ROWS) - t * KQ_TILE_ROWS;
                            let hi = rz.min((t + 1) * KQ_TILE_ROWS) - t * KQ_TILE_ROWS;
                            let u = Untiler {
                                out: &j.out,
                                b0,
                                rows,
                                nb,
                            };
                            // SAFETY: those rows of this job belong to this
                            // worker (a `share` range, or a chunk claimed from
                            // the counter), and the tile's rows are the job's.
                            unsafe { u.untile(t * KQ_TILE_ROWS, out, KQ_TILE_ROWS, lo, hi) };
                        }
                    }
                    // The rows past the last whole group of eight: today's
                    // kernel, on the file's own bytes.
                    let tail = r.max(repacked);
                    if tail < rz {
                        let bytes = w.bytes(j.w);
                        for rr in tail..rz {
                            mk.row(
                                j.w.kind,
                                &bytes[rr * rb..(rr + 1) * rb],
                                acts,
                                &mut tmp[..nb],
                            );
                            for (b, &v) in tmp[..nb].iter().enumerate() {
                                // SAFETY: the row of the concatenated row space
                                // is taken by exactly one worker.
                                unsafe { j.out.set((b0 + b) * rows + rr, v) };
                            }
                        }
                    }
                }
                MatPath::FloatPanels => {
                    // S4.9f: whole panels of the packed float store. A range that
                    // starts or ends inside a panel computes the panel and keeps
                    // the rows it asked for; a row's bits do not depend on that.
                    let off = j.w.fp_off.expect("a packed float path has a store offset");
                    let fmt = panel_fmt(j.w);
                    let pb = peregrine_kernels::fpack::panel_bytes(fmt, n);
                    let store = w.fp();
                    let mut blk = [0.0f32; 16 * MAX_BATCH];
                    let first = r / 16;
                    let last = rz.div_ceil(16);
                    for p in first..last {
                        let at = off + p * pb;
                        mk.fp_panels_gemm(
                            fmt,
                            &store[at..at + pb],
                            n,
                            1,
                            acts,
                            None,
                            &mut blk[..16 * nb],
                        );
                        for i in 0..16 {
                            let row = p * 16 + i;
                            if row < r || row >= rz {
                                continue;
                            }
                            for b in 0..nb {
                                // SAFETY: the row belongs to this worker (a `share`
                                // range, or a chunk claimed from the counter).
                                unsafe { j.out.set((b0 + b) * rows + row, blk[b * 16 + i]) };
                            }
                        }
                    }
                }
                MatPath::PerRow => {
                    let bytes = w.bytes(j.w);
                    let mut r = r;
                    // A prompt row of a matrix with a resident form (S5.4b; Q5_0
                    // joins where the tier's table selects it, S5.4f). This path is
                    // the Q6_K prompt kernel on x86 (its tile GEMV loses there) and
                    // every form format on a tier whose k-quant tiles are off; the
                    // form's own kernel is 8-row, so whole runs are multiplied from
                    // it and a short tail stays exact.
                    if let Some(q8_off) = j.w.q8_off.filter(|_| fast_row) {
                        let form_sb = n.div_ceil(256);
                        let rows = j.rows();
                        let repacked = (rows / KQ_TILE_ROWS) * KQ_TILE_ROWS;
                        let lo = r.min(repacked);
                        let hi = rz.min(repacked);
                        if lo < hi {
                            let mut blk = [0.0f32; KQ_TILE_ROWS * MAX_BATCH];
                            let first = lo / KQ_TILE_ROWS;
                            let last = hi.div_ceil(KQ_TILE_ROWS);
                            for t in first..last {
                                let q = q8_off + t * form_sb * peregrine_kernels::kq8::Q8K_SIZE;
                                let form =
                                    &w.q8()[q..q + form_sb * peregrine_kernels::kq8::Q8K_SIZE];
                                let out = &mut blk[..KQ_TILE_ROWS * nb];
                                // X04: the padded fill now reuses `kq` too, so
                                // there is no separate scratch buffer to choose.
                                mk.q8k_gemm_cols(form, form_sb, n, kq, nb, out);
                                let lo = r.max(t * KQ_TILE_ROWS) - t * KQ_TILE_ROWS;
                                let hi = rz.min((t + 1) * KQ_TILE_ROWS) - t * KQ_TILE_ROWS;
                                let u = Untiler {
                                    out: &j.out,
                                    b0,
                                    rows,
                                    nb,
                                };
                                // SAFETY: those rows of this job belong to this
                                // worker, and the tile's rows are the job's.
                                unsafe { u.untile(t * KQ_TILE_ROWS, out, KQ_TILE_ROWS, lo, hi) };
                            }
                        }
                        let tail = r.max(repacked);
                        if tail < rz {
                            for rr in tail..rz {
                                mk.row(
                                    j.w.kind,
                                    &bytes[rr * rb..(rr + 1) * rb],
                                    acts,
                                    &mut tmp[..nb],
                                );
                                for (b, &v) in tmp[..nb].iter().enumerate() {
                                    // SAFETY: the row belongs to this worker.
                                    unsafe { j.out.set((b0 + b) * rows + rr, v) };
                                }
                            }
                        }
                        r = rz;
                    }
                    // A decode step (one activation) runs a Q5_0/Q8_0 row eight at a
                    // time: the activation block (and, for Q5_0, its lane sums) is then
                    // loaded once for eight rows instead of once per row. Each row is
                    // still accumulated block by block exactly as the one-row kernel
                    // does, so the bits do not depend on the batch (a prefill uses
                    // `dot_batch` unchanged).
                    let mut eight = [0.0f32; 8];
                    if nb == 1 && mk.rows8(j.w.kind) {
                        while r + 8 <= rz {
                            mk.row8(
                                j.w.kind,
                                &bytes[r * rb..(r + 8) * rb],
                                rb,
                                &acts[0],
                                &mut eight,
                            );
                            for (i, &v) in eight.iter().enumerate() {
                                // SAFETY: row `r + i` is in this worker's range.
                                unsafe { j.out.set(b0 + r + i, v) };
                            }
                            r += 8;
                        }
                    }
                    for r in r..rz {
                        mk.row(j.w.kind, &bytes[r * rb..(r + 1) * rb], acts, &mut tmp[..nb]);
                        for (b, &v) in tmp[..nb].iter().enumerate() {
                            // SAFETY: each row of the concatenated row space is taken by exactly one worker
                            // (a `share` range, or a chunk claimed from the counter), so `(job, r)` — hence the
                            // index `b*rows + r` within this job's output — is written once.
                            unsafe { j.out.set((b0 + b) * rows + r, v) };
                        }
                    }
                }
            }
            if let Some(t) = tf {
                crate::prof::add_shared(
                    crate::prof::format_slot(j.w.kind),
                    t.elapsed().as_nanos() as u64,
                );
            }
            off += rows;
        }
    };
    // S4.9f: a group that is entirely packed float panels is worked in (panel,
    // activation-row block) units — the units the kernel itself would have used, so
    // distributing them changes neither the work nor a bit of the result. Every
    // other group (and a mixed one) keeps the row partition above.
    if per_job_acts.is_none() && paths.iter().all(|&p| p == MatPath::FloatPanels) {
        fp_group(w, jobs, acts, nb, b0, pool, st);
        return;
    }
    // on a CPU with fast and slow cores (Zen 5 + Zen 5c) equal shares make every matmul wait for the
    // slowest core. Workers instead claim chunks of rows from a counter, so a fast core takes more of them.
    // Which worker computes a row never changes the row's value, so the output is identical either way.
    if dynamic_rows() && pool.width() > 1 {
        // The grain is a tail, not just a load-balance knob: the caller's share ends
        // when the counter is exhausted, so what it then waits for is the chunk (or
        // two) another worker claimed just before — at 512 tokens and twelve threads
        // that tail was 287 µs a join, 11 % of the pass. One 32nd of the row space per
        // worker (at most 64 rows) is the grain that measured best (S5.4o: +6.7 % on
        // the fast 512-token cell, +1.7 % at 4 096, and the exact engine gains too);
        // finer than that and the claims themselves cost more than the tail they save.
        // A *decode* step is the other side of it: one activation row per matmul, 224
        // joins a token, and no tail worth chasing — the finer grain cost 11 % of the
        // decode rate in the first cut, so a one-row pass keeps the grain it had.
        // Which worker takes which range still cannot change a row's value.
        let (div, cap) = if nb == 1 { (8, 256) } else { (32, 64) };
        let mut chunk = (total / (pool.width() * div)).clamp(8, cap);
        if tiled {
            chunk = chunk.div_ceil(16) * 16;
        }
        if pool.claiming() {
            // The pool is stalled on a worker the host has taken away: the join waits
            // only for the ranges in flight, not for that worker to come back.
            pool.run_claimed(total, chunk, |_wk, _nw, lo, hi| {
                let mut tmp = [0.0f32; MAX_BATCH];
                rows_range(lo, hi, &mut tmp);
            });
        } else {
            let next = AtomicUsize::new(0);
            pool.run(|_wk, _nw| {
                let mut tmp = [0.0f32; MAX_BATCH];
                loop {
                    let lo = next.fetch_add(chunk, Ordering::Relaxed);
                    if lo >= total {
                        break;
                    }
                    rows_range(lo, (lo + chunk).min(total), &mut tmp);
                }
            });
        }
    } else {
        pool.run(|wk, nw| {
            let (lo, hi) = if tiled {
                let (a, b) = share(total / 16, wk, nw);
                (a * 16, b * 16)
            } else {
                share(total, wk, nw)
            };
            let mut tmp = [0.0f32; MAX_BATCH];
            rows_range(lo, hi, &mut tmp);
        });
    }
    // The activation's traffic, per block; the weight traffic is counted once by
    // `matmul_group`, and the MACs here sum over blocks to the batch's whole.
    for (j, &path) in jobs.iter().zip(paths) {
        let n = j.w.dims[0] as usize;
        let rows = j.rows();
        st.macs += (rows * n * nb) as u64;
        // The activation's traffic: how many times the activation crossed the
        // memory interface, and how many bytes it was. The repacked tile reads
        // it once per eight output rows, the ordinary path once per row, so
        // this is where the design note's claim (a 32× cut) is measured.
        let per_row = act_bytes(&acts[0]);
        let reads = match path {
            MatPath::KqTiles => rows.div_ceil(KQ_TILE_ROWS),
            MatPath::Tiles => rows.div_ceil(16),
            // One pass over the activation per 16-row panel and L2-sized block.
            MatPath::FloatPanels => {
                rows.div_ceil(16) * nb.div_ceil(peregrine_kernels::fpack::row_block(n))
            }
            _ => rows,
        };
        st.bytes_acts += (reads * nb * per_row) as u64;
    }
    st.barriers += 1;
}

/// The most activation bytes one packed-float unit reads per pass over its panels.
///
/// A unit streams its row block's activations once (for its two panels) and its panels
/// once, so a larger block means fewer reads of the weights and a larger activation to
/// keep near. S4.9w measured the old block, [`peregrine_kernels::fpack::row_block`]
/// (half of L2, 21 rows at 3 072 inputs on a 512 KiB L2): a 128-row pass was cut into
/// seven blocks and the down projection's weights were streamed seven times, 9–10 % of
/// a 128-token pass, while the whole pass's activation (128 × 3 072 × 4 bytes = 1.5 MiB)
/// sat in L3 unused. The matmul driver splits every pass that is not a fast prompt at
/// [`DEFAULT_BATCH`] rows, so a unit's block is at most 128 rows (1.5 MiB at 3 072
/// inputs) and two mebibytes cover it up to 4 096 inputs. The bound binds below that only
/// on the measured 6 144-wide FFN down projection (Nemotron F16, two blocks, 0.995×
/// whole, inside the round spread) and above it on a wide fast-prompt pass; it is what
/// keeps a 512-row pass from streaming its 6 MB activation per unit. One mebibyte was
/// measured too: it splits a 128-row pass at 3 072 inputs and loses 1.4–2.8 % on the
/// 128-token cells, so 2 MiB is the measured floor; 4 MiB is indistinguishable from it
/// and has identical counters.
const FP_BLOCK_BYTES: usize = 2 << 20;

/// The activation rows one packed-float unit covers.
///
/// As many as [`FP_BLOCK_BYTES`] holds (never fewer than the kernel's own L2 block), cut
/// further only so that a group with fewer units than the pool still fills it: a group of
/// one panel pair (a router, the MTP head's slice) would otherwise be one unit, one
/// thread. The block changes how often a panel and an activation row are read, never a
/// result. S4.9w report, design §27.
fn fp_row_block(n_in: usize, nb: usize, per: usize, width: usize) -> usize {
    let want = (width / per.max(1)).max(1);
    let fit = (FP_BLOCK_BYTES / (4 * n_in.max(1))).max(peregrine_kernels::fpack::row_block(n_in));
    nb.div_ceil(want).min(fit).max(1)
}

/// The packed float panels of a group, one work unit at a time (S4.9f).
///
/// A unit is [`FP_UNIT_PANELS`] panels against one block of activation rows;
/// the units of every job are concatenated and partitioned
/// exactly as `matmul_group`'s row space is, so nothing about who computed a unit
/// can reach the result. Threading: a group with more units than the pool gives each
/// worker a run of panels over the pass's whole row block; a group with fewer splits
/// the rows instead, so the pool is never left with an idle worker. Both are the same
/// work the kernel would do serially and the same total weight traffic.
fn fp_group(
    w: &Weights,
    jobs: &[MatJob],
    acts: &[QuantAct],
    nb: usize,
    b_off: usize,
    pool: &Pool,
    st: &mut StepStats,
) {
    let store = w.fp();
    // Units per job, the running base of each job's units, and the block size each
    // job's units were laid out with (the accounting below reads the same numbers).
    let mut bases = [0usize; MAX_GROUP_JOBS];
    let mut per_of = [0usize; MAX_GROUP_JOBS];
    let mut bs_of = [0usize; MAX_GROUP_JOBS];
    let mut total = 0usize;
    for (ji, j) in jobs.iter().enumerate() {
        bases[ji] = total;
        let n = j.w.dims[0] as usize;
        let panels = j.rows().div_ceil(16);
        let per = panels.div_ceil(FP_UNIT_PANELS).max(1);
        let bs = fp_row_block(n, nb, per, pool.width());
        per_of[ji] = per;
        bs_of[ji] = bs;
        total += per * nb.div_ceil(bs);
    }
    let unit = |u: usize| {
        // The job whose units hold `u`.
        let ji = bases[..jobs.len()]
            .iter()
            .rposition(|&b| b <= u)
            .expect("a unit belongs to a job");
        let j = &jobs[ji];
        let n = j.w.dims[0] as usize;
        let rows = j.rows();
        let panels = rows.div_ceil(16);
        let bs = bs_of[ji];
        let per = per_of[ji];
        let local = u - bases[ji];
        let first_panel = (local % per) * FP_UNIT_PANELS;
        let b0 = (local / per) * bs;
        let pn = FP_UNIT_PANELS.min(panels - first_panel);
        let bn = bs.min(nb - b0);
        let pb = peregrine_kernels::fpack::panel_bytes(panel_fmt(j.w), n);
        let off = j.w.fp_off.expect("a packed float path has a store offset") + first_panel * pb;
        let at = off + pn * pb;
        let tf = crate::prof::detail().then(Instant::now);
        let pan = pn * 16;
        let first_row = first_panel * 16;
        // The direct store is used for the engine's own block (b_off == 0): a wider
        // pass that the matmul driver split, and a shape whose rows are not whole
        // panels, go through the block and the copy.
        if b_off == 0 && first_row + pan <= rows {
            // The kernel writes straight into the projection's row-major output:
            // activation row `b` lands at `out[b · rows ..][..pn · 16]`, the rows this
            // unit owns. No temporary block, no copy (S4.9m).
            // SAFETY: unit `u` is computed by exactly one worker, and the window holds
            // the unit's own rows of every activation row; the other rows of the same
            // output belong to other units and are written by them alone.
            let win = unsafe {
                j.out
                    .window_mut(b0 * rows + first_row, (bn - 1) * rows + pan)
            };
            MatKernels::get().fp_panels_gemm_strided(
                panel_fmt(j.w),
                &store[off..at],
                n,
                pn,
                &acts[b0..b0 + bn],
                None,
                win,
                rows,
            );
        } else {
            // A matrix whose output rows are not a whole number of panels: the
            // kernel's padded lanes have no row in the output, so this last panel
            // goes through a block and only the rows that exist are stored.
            let mut blk = [0.0f32; FP_UNIT_PANELS * 16 * MAX_BATCH];
            let out = &mut blk[..pn * 16 * bn];
            MatKernels::get().fp_panels_gemm(
                panel_fmt(j.w),
                &store[off..at],
                n,
                pn,
                &acts[b0..b0 + bn],
                None,
                out,
            );
            for i in 0..pan {
                let row = first_row + i;
                if row >= rows {
                    break;
                }
                for b in 0..bn {
                    // SAFETY: unit `u` is computed by exactly one worker.
                    unsafe { j.out.set((b_off + b0 + b) * rows + row, out[b * pan + i]) };
                }
            }
        }
        if let Some(t) = tf {
            crate::prof::add_shared(
                crate::prof::format_slot(j.w.kind),
                t.elapsed().as_nanos() as u64,
            );
        }
    };
    if dynamic_rows() && pool.width() > 1 {
        if pool.claiming() {
            pool.run_claimed(total, 1, |_wk, _nw, lo, hi| {
                for u in lo..hi {
                    unit(u);
                }
            });
        } else {
            let next = AtomicUsize::new(0);
            pool.run(|_wk, _nw| loop {
                let u = next.fetch_add(1, Ordering::Relaxed);
                if u >= total {
                    break;
                }
                unit(u);
            });
        }
    } else {
        pool.run(|wk, nw| {
            let (lo, hi) = share(total, wk, nw);
            for u in lo..hi {
                unit(u);
            }
        });
    }
    // The same accounting `matmul_group` does, for this block: the multiply count
    // and the activation's traffic (one pass per 16-row panel and L2-sized block).
    // The weight bytes are counted once per matrix by `matmul_group`.
    for (ji, j) in jobs.iter().enumerate() {
        let n = j.w.dims[0] as usize;
        let rows = j.rows();
        st.macs += (rows * n * nb) as u64;
        let blocks = nb.div_ceil(bs_of[ji].max(1));
        st.bytes_acts += (rows.div_ceil(16) * blocks * nb * act_bytes(&acts[0])) as u64;
    }
    st.barriers += 1;
}

/// One value per requested token id of one activation row, with the arithmetic the
/// full-row head uses for that weight row on this tier (S4.9d).
///
/// A row is computed by the same kernel the full path would run it in: the per-row
/// kernel (`quant::dot_batch`, or the eight-row Q5_0/Q8_0 one when the pass has a
/// single activation) for a matrix stored as rows; the eight-row k-quant tile, the
/// sixteen-row ternary tile or the packed float panel that contains it, taking the
/// one output. Every one of those kernels computes each output independently of its
/// neighbours, so the value is the full row's entry bit for bit. `acts` is the whole
/// pass's activation batch; `b` is taken in the `MAX_BATCH`-row block the matmul
/// driver would have handed the kernel.
#[allow(clippy::too_many_arguments)]
fn one_row_outputs(
    w: &Weights,
    head: &TensorInfo,
    acts: &[QuantAct],
    b: usize,
    ids: &[u32],
    out: &mut [f32],
    st: &mut StepStats,
    kq: &mut peregrine_kernels::kq::KqActs,
) {
    let n = head.dims[0] as usize;
    let n_out = head.dims[1] as usize;
    let rb = row_bytes(head.kind, n);
    // The matmul driver splits a wide pass into blocks of at most `DEFAULT_BATCH`
    // activation rows (a label row is never a fast row), and a block's kernel call is
    // the one the full path makes: take the block that holds this row, and the row's
    // place in it.
    let b0 = (b / DEFAULT_BATCH) * DEFAULT_BATCH;
    let nb = DEFAULT_BATCH.min(acts.len() - b0);
    let block = &acts[b0..b0 + nb];
    let b = b - b0;
    let mk = MatKernels::get();
    let path = mk.path(
        head.kind,
        head.tile_off.is_some(),
        head.kq_off.is_some(),
        head.fp_off.is_some(),
        block[0].ptq1,
    );
    // The batched k-quant tiles read the interleaved activation, which the full
    // path fills once per block (S3.4).
    if nb >= 4
        && matches!(head.kind, Format::Q4_K | Format::Q6_K)
        && head.kq_off.is_some()
        && mk.kq_tiles_for(head.kind)
    {
        // A label row is never a fast row: no whole-block sums are built (S5.4b).
        kq.fill_with(block, false);
    }
    let bytes = w.bytes(head);
    let mut blk = [0.0f32; 16 * MAX_BATCH];
    let mut tmp = [0.0f32; MAX_BATCH];
    let mut eight = [0.0f32; 8];
    for (k, &id) in ids.iter().enumerate() {
        let r = id as usize;
        assert!(r < n_out, "label {r} outside the head's {n_out} rows");
        let (v, read) = match path {
            MatPath::Tiles => {
                // The 16-row ternary tile that holds row `r`; its outputs are the
                // same whatever tile count the call covers.
                let toff = head.tile_off.expect("a tiled path has a tile offset");
                let tb = 16 * rb;
                let p = r / 16;
                mk.tiles_pq2(
                    &w.tiles()[toff + p * tb..toff + (p + 1) * tb],
                    n / 128,
                    1,
                    block,
                    &mut blk[..16 * nb],
                );
                (blk[(r % 16) * nb + b], 16)
            }
            MatPath::RowsPq2 | MatPath::RowsPtq1 => {
                let row = &bytes[r * rb..(r + 1) * rb];
                if path == MatPath::RowsPtq1 {
                    mk.rows_ptq1(row, rb, 1, block, &mut tmp[..nb]);
                } else {
                    mk.rows_pq2(row, rb, 1, block, &mut tmp[..nb]);
                }
                (tmp[b], 1)
            }
            MatPath::KqTiles => {
                let kq_off = head.kq_off.expect("the repacked path has a store offset");
                let n_sb = n / head.kind.block();
                let tile_bytes = match head.kind {
                    Format::Q4_K => peregrine_kernels::kq::Q4K8::SIZE,
                    Format::Q5_K => peregrine_kernels::kq::Q5K8::SIZE,
                    Format::Q5_0 => peregrine_kernels::kq::Q5_08::SIZE,
                    Format::Q8_0 => peregrine_kernels::kq::Q8_08::SIZE,
                    Format::Q6_K => peregrine_kernels::kq::Q6K8::SIZE,
                    _ => unreachable!("a repacked path has a repacked format"),
                };
                let repacked = (n_out / KQ_TILE_ROWS) * KQ_TILE_ROWS;
                if r >= repacked {
                    // Past the last whole group of eight: the file's own row kernel.
                    mk.row(
                        head.kind,
                        &bytes[r * rb..(r + 1) * rb],
                        block,
                        &mut tmp[..nb],
                    );
                    (tmp[b], 1)
                } else {
                    let t = r / KQ_TILE_ROWS;
                    let at = kq_off + t * n_sb * tile_bytes;
                    let tile = &w.kq()[at..at + n_sb * tile_bytes];
                    match head.kind {
                        Format::Q5_0 => {
                            if nb >= 4 {
                                mk.kq_tiles_q5_0(tile, n_sb, block, nb, &mut blk[..8 * nb])
                            } else {
                                mk.kq_tiles_q5_0_gemv(tile, n_sb, block, nb, &mut blk[..8 * nb])
                            }
                        }
                        Format::Q8_0 => {
                            if nb >= 4 {
                                mk.kq_tiles_q8_0(tile, n_sb, block, nb, &mut blk[..8 * nb])
                            } else {
                                mk.kq_tiles_q8_0_gemv(tile, n_sb, block, nb, &mut blk[..8 * nb])
                            }
                        }
                        Format::Q6_K => {
                            if nb >= 4 {
                                mk.kq_tiles_q6k(tile, n_sb, kq, nb, &mut blk[..8 * nb])
                            } else {
                                mk.kq_tiles_q6k_gemv(tile, n_sb, block, nb, &mut blk[..8 * nb])
                            }
                        }
                        Format::Q5_K => {
                            if nb >= 4 {
                                mk.kq_tiles_q5k(tile, n_sb, kq, nb, &mut blk[..8 * nb])
                            } else {
                                mk.kq_tiles_q5k_gemv(tile, n_sb, block, nb, &mut blk[..8 * nb])
                            }
                        }
                        _ => {
                            if nb >= 4 {
                                mk.kq_tiles_q4k(tile, n_sb, kq, nb, &mut blk[..8 * nb])
                            } else {
                                mk.kq_tiles_q4k_gemv(tile, n_sb, block, nb, &mut blk[..8 * nb])
                            }
                        }
                    }
                    (blk[b * KQ_TILE_ROWS + (r % KQ_TILE_ROWS)], KQ_TILE_ROWS)
                }
            }
            MatPath::FloatPanels => {
                let off = head.fp_off.expect("a packed float path has a store offset");
                let fmt = panel_fmt(head);
                let pb = peregrine_kernels::fpack::panel_bytes(fmt, n);
                let p = r / 16;
                mk.fp_panels_gemm(
                    fmt,
                    &w.fp()[off + p * pb..off + (p + 1) * pb],
                    n,
                    1,
                    block,
                    None,
                    &mut blk[..16 * nb],
                );
                (blk[b * 16 + (r % 16)], 16)
            }
            MatPath::PerRow => {
                if nb == 1 && mk.rows8(head.kind) {
                    let start = (r / 8) * 8;
                    if start + 8 <= n_out {
                        mk.row8(
                            head.kind,
                            &bytes[start * rb..(start + 8) * rb],
                            rb,
                            &block[0],
                            &mut eight,
                        );
                        (eight[r - start], 8)
                    } else {
                        mk.row(
                            head.kind,
                            &bytes[r * rb..(r + 1) * rb],
                            block,
                            &mut tmp[..nb],
                        );
                        (tmp[0], 1)
                    }
                } else {
                    mk.row(
                        head.kind,
                        &bytes[r * rb..(r + 1) * rb],
                        block,
                        &mut tmp[..nb],
                    );
                    (tmp[b], 1)
                }
            }
        };
        out[k] = v;
        st.bytes_weights += (read * rb) as u64;
        st.macs += (read * n * nb) as u64;
    }
}

/// The output head's rows for one pass (S4.9d).
///
/// `acts` holds one quantised activation per entry of `want_logits`, normed and
/// quantised by the caller exactly as the full head does it. Every row not named in
/// `label_rows` is written whole into `logits[row · n_out..]` through the same group
/// kernel as before. A label row — `(index into want_logits, start in label_ids,
/// count)` — is evaluated only at its token ids and written to `label_out`.
#[allow(clippy::too_many_arguments)]
pub fn output_rows(
    w: &Weights,
    head: &TensorInfo,
    acts: &[QuantAct],
    want_logits: &[usize],
    logits: &mut [f32],
    label_rows: &[(usize, usize, usize)],
    label_ids: &[u32],
    label_out: &mut [f32],
    pool: &Pool,
    st: &mut StepStats,
    kq: &mut peregrine_kernels::kq::KqActs,
) {
    let n_out = head.dims[1] as usize;
    let nl = want_logits.len();
    debug_assert!(acts.len() >= nl);
    // Every contiguous run of rows that wants the whole vocabulary is one group
    // call; its output starts at that run's first logit row.
    let mut i = 0usize;
    while i < nl {
        if label_rows.iter().any(|r| r.0 == i) {
            i += 1;
            continue;
        }
        let start = i;
        while i < nl && !label_rows.iter().any(|r| r.0 == i) {
            i += 1;
        }
        let job = MatJob {
            w: head,
            out: Disjoint::new(&mut logits[start * n_out..i * n_out]),
            rows: None,
        };
        matmul_group(w, &[job], &acts[start..i], i - start, pool, st, kq);
    }
    if label_rows.is_empty() {
        return;
    }
    let t0 = Instant::now();
    for &(row, start, count) in label_rows {
        debug_assert!(row < nl && start + count <= label_ids.len());
        one_row_outputs(
            w,
            head,
            acts,
            // `acts` is one row per `want_logits` entry, so the label row's
            // activation is at its position in that list, not its batch row.
            row,
            &label_ids[start..start + count],
            &mut label_out[start..start + count],
            st,
            kq,
        );
    }
    st.ns_matmul += t0.elapsed().as_nanos() as u64;
}

/// Several matrices that share one activation, each dense or LittleBit.
///
/// Dense members go through `matmul_group` unchanged (one barrier); LittleBit
/// members run as two barriers — every stage's latent product, then every
/// output row — via `lb_group`. `xs` is the same activation `acts` was
/// quantised from: the LittleBit path works on floats (its per-column scale
/// `g` is applied before the signs), while the dense path keeps its int8 form.
#[cfg_attr(not(feature = "littlebit"), allow(unused_variables))]
#[allow(clippy::too_many_arguments)]
pub fn linear_group(
    w: &Weights,
    slb: Option<&Slb>,
    jobs: &[LinJob],
    acts: &[QuantAct],
    xs: &[f32],
    xstride: usize,
    nb: usize,
    lbx: SharedBuf<'_>,
    lbt: SharedBuf<'_>,
    pool: &Pool,
    st: &mut StepStats,
    kq: &mut peregrine_kernels::kq::KqActs,
) {
    linear_group_impl(
        w, slb, jobs, acts, xs, xstride, nb, lbx, lbt, pool, st, kq, false,
    )
}

/// [`linear_group`] with the dense members' interleaved activation already
/// built by the fused quantise pass (X05 B).
#[cfg_attr(not(feature = "littlebit"), allow(unused_variables))]
#[allow(clippy::too_many_arguments)]
pub fn linear_group_kq_ready(
    w: &Weights,
    slb: Option<&Slb>,
    jobs: &[LinJob],
    acts: &[QuantAct],
    xs: &[f32],
    xstride: usize,
    nb: usize,
    lbx: SharedBuf<'_>,
    lbt: SharedBuf<'_>,
    pool: &Pool,
    st: &mut StepStats,
    kq: &mut peregrine_kernels::kq::KqActs,
) {
    linear_group_impl(
        w, slb, jobs, acts, xs, xstride, nb, lbx, lbt, pool, st, kq, true,
    )
}

#[cfg_attr(not(feature = "littlebit"), allow(unused_variables))]
#[allow(clippy::too_many_arguments)]
fn linear_group_impl(
    w: &Weights,
    slb: Option<&Slb>,
    jobs: &[LinJob],
    acts: &[QuantAct],
    xs: &[f32],
    xstride: usize,
    nb: usize,
    lbx: SharedBuf<'_>,
    lbt: SharedBuf<'_>,
    pool: &Pool,
    st: &mut StepStats,
    kq: &mut peregrine_kernels::kq::KqActs,
    kq_ready: bool,
) {
    debug_assert!(jobs.len() <= 4);
    let mut dense: [Option<MatJob>; 4] = [None; 4];
    #[cfg(feature = "littlebit")]
    let mut lb: [(usize, OutPtr<'_>); 4] = [(0, jobs[0].out); 4];
    let mut nd = 0usize;
    #[cfg(feature = "littlebit")]
    let mut nl = 0usize;
    for j in jobs {
        if let Some(w) = j.lin.dense() {
            dense[nd] = Some(MatJob {
                w,
                out: j.out,
                rows: None,
            });
            nd += 1;
        } else {
            #[cfg(feature = "littlebit")]
            if let Linear::Lb(ti) = j.lin {
                lb[nl] = (*ti, j.out);
                nl += 1;
            }
        }
    }
    if nd > 0 {
        let dj: [MatJob; 4] = std::array::from_fn(|i| dense[i.min(nd - 1)].unwrap());
        if kq_ready {
            matmul_group_kq_ready(w, &dj[..nd], acts, nb, pool, st, kq);
        } else {
            matmul_group(w, &dj[..nd], acts, nb, pool, st, kq);
        }
    }
    #[cfg(feature = "littlebit")]
    if nl > 0 {
        lb_group(slb, &lb[..nl], xs, xstride, nb, lbx, lbt, pool, st);
    }
}

/// The LittleBit members of a fused group: `y = Σ_s h ⊙ (U·(ℓ ⊙ (Vᵀ·(g ⊙ x))))`.
///
/// Three phases. A serial prologue scales each stage's activation copy
/// (`x′ = g ⊙ x` — microseconds against the products). Barrier one runs every
/// latent row of every (job, stage) — `t[j] = Σ ±x′` — batched, so a bit row is
/// read once for the whole batch. A serial seam applies `ℓ` while transposing
/// the latents to row-per-batch order, into the (now dead) `x′` buffer. Barrier
/// two runs every output row, summing its stages: `out = Σ_s h_i·(Σ ±t′)`.
/// Weight traffic counted: the bit matrices plus the decoded f32 scales, once
/// per call — like the dense path, independent of batch size.
#[cfg(feature = "littlebit")]
#[allow(clippy::too_many_arguments)]
pub fn lb_group(
    slb: Option<&Slb>,
    jobs: &[(usize, OutPtr<'_>)],
    xs: &[f32],
    xstride: usize,
    nb: usize,
    lbx: SharedBuf<'_>,
    lbt: SharedBuf<'_>,
    pool: &Pool,
    st: &mut StepStats,
) {
    assert!(
        !xs.is_empty() && nb <= xs.len() / xstride.max(1),
        "batch of {nb} exceeds the activations it was given"
    );
    let t0 = Instant::now();
    let slb0 = slb.expect("a LittleBit job without a sidecar");
    // A wide pass is split into blocks of at most `MAX_BATCH` rows, like the dense path: a row's
    // value is a function of its activation row and the weights alone. The weight traffic is
    // counted once, in the loop after the blocks.
    let mut b0 = 0usize;
    while b0 < nb {
        let n = DEFAULT_BATCH.min(nb - b0);
        lb_block(
            slb0,
            jobs,
            &xs[b0 * xstride..],
            xstride,
            n,
            b0,
            lbx,
            lbt,
            pool,
            st,
        );
        b0 += n;
    }
    for &(ti, _) in jobs {
        st.bytes_weights += slb0.tensors[ti].bytes_per_use;
    }
    st.ns_matmul += t0.elapsed().as_nanos() as u64;
}

/// [`lb_group`] for one block of at most `DEFAULT_BATCH` activation rows starting at batch row `b0`.
#[cfg(feature = "littlebit")]
#[allow(clippy::too_many_arguments)]
fn lb_block(
    slb: &Slb,
    jobs: &[(usize, OutPtr<'_>)],
    xs: &[f32],
    xstride: usize,
    nb: usize,
    b0: usize,
    lbx: SharedBuf<'_>,
    lbt: SharedBuf<'_>,
    pool: &Pool,
    st: &mut StepStats,
) {
    assert!(
        nb <= MAX_BATCH,
        "batch of {nb} exceeds the matmul scratch of {MAX_BATCH}"
    );
    assert!(
        nb <= xs.len() / xstride.max(1),
        "batch of {nb} exceeds the activations it was given"
    );
    #[derive(Clone, Copy, Default)]
    struct Slot {
        ti: usize,
        job: usize,
        stage: usize,
        x_off: usize,
        t_off: usize,
    }
    // Four fused jobs (the most `linear_group` takes) × the eight stages the
    // container allows.
    const MAX_SLOTS: usize = 4 * 8;
    let mut slots = [Slot::default(); MAX_SLOTS];
    let mut ns = 0usize;
    let (mut x_off, mut t_off) = (0usize, 0usize);
    let (mut lat_rows, mut out_rows) = (0usize, 0usize);
    for (ji, &(ti, _)) in jobs.iter().enumerate() {
        let t = &slb.tensors[ti];
        for si in 0..t.stages.len() {
            assert!(
                ns < MAX_SLOTS,
                "too many LittleBit stages in one fused group"
            );
            slots[ns] = Slot {
                ti,
                job: ji,
                stage: si,
                x_off,
                t_off,
            };
            ns += 1;
            // The x′ region is reused for ℓ⊙t after stage one; r_pad ≤ d_in is
            // a loader invariant, so the reuse always fits.
            x_off += nb * t.d_in;
            t_off += nb * t.r_pad;
            lat_rows += t.r_pad;
        }
        out_rows += t.d_out;
    }
    let slots = &slots[..ns];
    let i8p = crate::lbq::i8_enabled();
    for s in slots {
        let t = &slb.tensors[s.ti];
        let g = &t.stages[s.stage].g;
        // SAFETY: each slot's x′ region is disjoint by construction, and no
        // worker runs while this serial prologue writes it.
        let xp = unsafe { lbx.chunk(s.x_off, nb * t.d_in) };
        for b in 0..nb {
            let src = &xs[b * xstride..b * xstride + t.d_in];
            if i8p {
                // Packed int8 row in the space the f32 row would take (lbq.rs).
                crate::lbq::quantize_i8_row(&mut xp[b * t.d_in..], t.d_in, |i| src[i] * g[i]);
                continue;
            }
            let dst = &mut xp[b * t.d_in..(b + 1) * t.d_in];
            for (d, (&x, &gv)) in dst.iter_mut().zip(src.iter().zip(g)) {
                *d = x * gv;
            }
        }
    }
    pool.run(|wk, nw| {
        let (lo, hi) = share(lat_rows, wk, nw);
        let mut tmp = [0.0f32; MAX_BATCH];
        let mut base = 0usize;
        for s in slots {
            let t = &slb.tensors[s.ti];
            let (a, z) = (lo.max(base), hi.min(base + t.r_pad));
            if a < z {
                let v = slb.v_bits(t, s.stage);
                let vrb = t.d_in / 8;
                // SAFETY: x′ was fully written before the barrier and only read
                // here; latent rows a..z belong to this worker alone.
                let xp = unsafe { lbx.slice_ref(s.x_off, nb * t.d_in) };
                for j in (a - base)..(z - base) {
                    let row = &v[j * vrb..(j + 1) * vrb];
                    if i8p {
                        crate::lbq::lb_dot_i8_batch(row, t.d_in, xp, t.d_in, nb, &mut tmp[..nb]);
                    } else {
                        crate::lbq::lb_dot_batch(row, t.d_in, xp, t.d_in, nb, &mut tmp[..nb]);
                    }
                    // SAFETY: slot `s` latent row `j` belongs to this worker alone.
                    unsafe { lbt.chunk(s.t_off + j * nb, nb) }.copy_from_slice(&tmp[..nb]);
                }
            }
            base += t.r_pad;
        }
    });
    st.barriers += 1;
    for s in slots {
        let t = &slb.tensors[s.ti];
        let l = &t.stages[s.stage].l;
        // SAFETY: serial seam between the barriers; regions as above.
        let src = unsafe { lbt.slice_ref(s.t_off, nb * t.r_pad) };
        let dst = unsafe { lbx.chunk(s.x_off, nb * t.r_pad) };
        for b in 0..nb {
            if i8p {
                crate::lbq::quantize_i8_row(&mut dst[b * t.r_pad..], t.r_pad, |j| {
                    l[j] * src[j * nb + b]
                });
                continue;
            }
            for (j, &lv) in l.iter().enumerate() {
                dst[b * t.r_pad + j] = lv * src[j * nb + b];
            }
        }
    }
    pool.run(|wk, nw| {
        let (lo, hi) = share(out_rows, wk, nw);
        let mut tmp = [0.0f32; MAX_BATCH];
        let mut acc = [0.0f32; MAX_BATCH];
        let mut base = 0usize;
        for (ji, &(ti, out)) in jobs.iter().enumerate() {
            let t = &slb.tensors[ti];
            let (a, z) = (lo.max(base), hi.min(base + t.d_out));
            if a < z {
                let urb = t.r_pad / 8;
                // Per-job stage setup, once per worker rather than once per row:
                // the row loop below runs a few hundred nanoseconds per row.
                let mut st2: [(&[u8], &[f32], &[f32]); 8] = [(&[], &[], &[]); 8];
                let mut ns2 = 0usize;
                for s in slots.iter().filter(|s| s.job == ji) {
                    assert!(
                        ns2 < st2.len(),
                        "more than 8 LittleBit stages in one tensor"
                    );
                    // SAFETY: ℓ⊙t was fully written in the seam; read-only here.
                    let tp = unsafe { lbx.slice_ref(s.x_off, nb * t.r_pad) };
                    st2[ns2] = (slb.u_bits(t, s.stage), tp, &t.stages[s.stage].h[..]);
                    ns2 += 1;
                }
                for i in (a - base)..(z - base) {
                    acc[..nb].fill(0.0);
                    for &(u, tp, hs) in &st2[..ns2] {
                        let row = &u[i * urb..(i + 1) * urb];
                        if i8p {
                            crate::lbq::lb_dot_i8_batch(
                                row,
                                t.r_pad,
                                tp,
                                t.r_pad,
                                nb,
                                &mut tmp[..nb],
                            );
                        } else {
                            crate::lbq::lb_dot_batch(row, t.r_pad, tp, t.r_pad, nb, &mut tmp[..nb]);
                        }
                        let h = hs[i];
                        for (av, &tv) in acc[..nb].iter_mut().zip(&tmp[..nb]) {
                            *av += h * tv;
                        }
                    }
                    for (b, &v) in acc[..nb].iter().enumerate() {
                        // SAFETY: output row `i` of job `ji` belongs to this worker.
                        unsafe { out.set((b0 + b) * t.d_out + i, v) };
                    }
                }
            }
            base += t.d_out;
        }
    });
    st.barriers += 1;
    for &(ti, _) in jobs {
        let t = &slb.tensors[ti];
        st.macs += t.macs_per_row() * nb as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The form's activation, filled on the pool, is the serial fill's bytes (S5.4o).
    ///
    /// The fill is the one step that moved onto the pool, and a group's bytes depend on
    /// its own four activation rows only, so who writes a group cannot reach another
    /// group — but the buffers are shared, so the property is worth pinning: 71 rows is
    /// not a whole number of groups (the last one is padded with zero codes) and the
    /// shape is past the size gate the parallel path needs.
    #[test]
    fn the_parallel_form_fill_is_the_serial_fill() {
        let (n, rows) = (4096usize, 71usize);
        let mut acts: Vec<QuantAct> = (0..rows)
            .map(|b| {
                let x: Vec<f32> = (0..n)
                    .map(|i| (((b * 37 + i * 13) % 251) as f32 - 125.0) / 64.0)
                    .collect();
                let mut a = QuantAct::with_capacity(n);
                a.fill(&x);
                a
            })
            .collect();
        acts[0].prompt = true;
        for sum256 in [true, false] {
            let mut serial = peregrine_kernels::kq::KqActs::default();
            serial.fill_with(&acts, sum256);
            let mut parallel = peregrine_kernels::kq::KqActs::default();
            let pool = Pool::new(4);
            fill_form(
                &pool,
                &mut parallel,
                &acts,
                sum256,
                false,
                false,
                &mut StepStats::default(),
            );
            assert_eq!(serial.q, parallel.q, "codes, sum256={sum256}");
            assert_eq!(serial.d, parallel.d, "scales, sum256={sum256}");
            assert_eq!(serial.bs, parallel.bs, "run sums, sum256={sum256}");
            assert_eq!(serial.bs16, parallel.bs16, "16-run sums, sum256={sum256}");
            assert_eq!(serial.bsp, parallel.bsp, "paired sums, sum256={sum256}");
            assert_eq!(
                serial.sum256, parallel.sum256,
                "whole-block sums, sum256={sum256}"
            );
        }
    }

    /// X04: the parallel form-only fill, at both widths, is the serial one's
    /// bytes — including the zeroed tail lanes of a partial last group. The
    /// padded case is Qwen's 896-wide rows; it used to be a separate buffer
    /// filled on the caller, and is now the pool's job like every other fill.
    #[test]
    fn the_parallel_q8_only_form_fill_is_the_serial_fill() {
        use peregrine_kernels::kq::{fill_group_q8_only, ACT_GROUP};
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for (n, padded, rows) in [(4096usize, false, 71usize), (896usize, true, 300usize)] {
            let n_sb = n.div_ceil(256);
            let acts: Vec<QuantAct> = (0..rows)
                .map(|_| QuantAct {
                    n,
                    prompt: true,
                    qk: (0..n_sb * 256).map(|_| next() as i8).collect(),
                    dk: (0..n_sb).map(|_| next() as f32 / u32::MAX as f32).collect(),
                    bsums: (0..n_sb * 16)
                        .map(|_| (next() % 256) as i16 - 128)
                        .collect(),
                    ..Default::default()
                })
                .collect();
            let mut serial = peregrine_kernels::kq::KqActs::default();
            serial.size_for_q8_only(&acts, padded);
            let groups = acts.len().div_ceil(ACT_GROUP);
            for g in 0..groups {
                fill_group_q8_only(
                    &mut serial.q[g * n_sb * 1024..(g + 1) * n_sb * 1024],
                    &mut serial.d[g * n_sb * ACT_GROUP..(g + 1) * n_sb * ACT_GROUP],
                    &mut serial.sum256[g * n_sb * ACT_GROUP..(g + 1) * n_sb * ACT_GROUP],
                    &acts,
                    g,
                    n_sb,
                );
            }
            let mut parallel = peregrine_kernels::kq::KqActs::default();
            let pool = Pool::new(4);
            fill_form(
                &pool,
                &mut parallel,
                &acts,
                false,
                padded,
                true,
                &mut StepStats::default(),
            );
            assert_eq!(serial.q, parallel.q, "n {n}: codes");
            assert_eq!(serial.d, parallel.d, "n {n}: scales");
            assert_eq!(serial.sum256, parallel.sum256, "n {n}: sums");
        }
    }

    /// X05: the fused quantise + q8 fill is the separate quantise + `fill_form`
    /// bit for bit, at every tail shape, width and pool size worth measuring.
    /// `QuantAct::fill` is the exact arithmetic `norm_rows`, `swiglu_rows` and
    /// the attention-output quant pass apply after their own row work, so this
    /// pins the fusion itself; the goldens pin the row work around it.
    #[test]
    fn fused_quantise_and_q8_fill_is_bit_identical() {
        use crate::blocks::par::{for_q8_prefill_groups, row_sched_group4};
        use peregrine_kernels::kq::{fill_group_q8_only, ACT_GROUP};

        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for n in [256usize, 896] {
            let padded = !n.is_multiple_of(256);
            for nb in [1usize, 3, 4, 5, 16, 17, 64] {
                let x: Vec<f32> = (0..nb * n)
                    .map(|_| ((next() % 2001) as f32 - 1000.0) / 512.0)
                    .collect();
                // The engine's padded Q5_0 form keeps `ceil(n/256)` super-blocks
                // per activation. With the fast-prompt option off this test
                // process cannot build that layout through `fill`, so mirror its
                // zero padding explicitly; both paths below use the same helper.
                let fill_act = |a: &mut QuantAct, x: &[f32]| {
                    a.fill(x);
                    if padded {
                        let n_sb = n.div_ceil(256);
                        a.qk.resize(n_sb * 256, 0);
                        a.dk.resize(n_sb, 0.0);
                        a.bsums.resize(n_sb * 16, 0);
                    }
                };
                let make_acts = || {
                    let mut a: Vec<QuantAct> =
                        (0..nb).map(|_| QuantAct::with_capacity(n)).collect();
                    for b in 0..nb {
                        fill_act(&mut a[b], &x[b * n..(b + 1) * n]);
                    }
                    a
                };
                for threads in [1usize, 4, 12] {
                    let pool = Pool::new(threads);

                    // The ordinary path: quantise every row, join, then fill_form.
                    let sep = make_acts();
                    let mut sep_kq = peregrine_kernels::kq::KqActs::default();
                    fill_form(
                        &pool,
                        &mut sep_kq,
                        &sep[..nb],
                        false,
                        padded,
                        true,
                        &mut StepStats::default(),
                    );

                    // The fused path: one join quantises rows and fills groups.
                    let mut fus = make_acts();
                    let mut fus_kq = peregrine_kernels::kq::KqActs::default();
                    let mut out = vec![0.0f32; nb * n];
                    for_q8_prefill_groups(
                        &pool,
                        true,
                        &mut fus,
                        &mut fus_kq,
                        &mut out,
                        nb,
                        n,
                        padded,
                        row_sched_group4(nb, pool.width()),
                        |b, a, out| {
                            out.copy_from_slice(&x[b * n..(b + 1) * n]);
                            fill_act(a, out);
                        },
                    );

                    assert_eq!(sep_kq.q, fus_kq.q, "n {n} nb {nb} t {threads}: codes");
                    assert_eq!(sep_kq.d, fus_kq.d, "n {n} nb {nb} t {threads}: scales");
                    assert_eq!(
                        sep_kq.sum256, fus_kq.sum256,
                        "n {n} nb {nb} t {threads}: sums"
                    );
                    assert_eq!(sep_kq.n_sb, fus_kq.n_sb);
                    for b in 0..nb {
                        assert_eq!(sep[b].q, fus[b].q, "row {b}: codes");
                        assert_eq!(sep[b].d, fus[b].d, "row {b}: scales");
                        assert_eq!(sep[b].qk, fus[b].qk, "row {b}: 256 codes");
                        assert_eq!(sep[b].dk, fus[b].dk, "row {b}: 256 scales");
                        assert_eq!(sep[b].bsums, fus[b].bsums, "row {b}: sums");
                    }
                }
            }
        }

        // The group-local interleaver used by the fused driver is the same
        // function the ordinary serial fill uses, group for group.
        let n = 256usize;
        let mut acts: Vec<QuantAct> = (0..4).map(|_| QuantAct::with_capacity(n)).collect();
        let x: Vec<f32> = (0..4 * n).map(|i| i as f32 / 1024.0).collect();
        for b in 0..4 {
            acts[b].fill(&x[b * n..(b + 1) * n]);
        }
        let n_sb = n / 256;
        let mut full = peregrine_kernels::kq::KqActs::default();
        full.size_for_q8_only(&acts, false);
        fill_group_q8_only(
            &mut full.q[..n_sb * 1024],
            &mut full.d[..n_sb * ACT_GROUP],
            &mut full.sum256[..n_sb * ACT_GROUP],
            &acts,
            0,
            n_sb,
        );
        let mut by_rows = peregrine_kernels::kq::KqActs::default();
        by_rows.size_for_q8_only_dims(4, n, false);
        peregrine_kernels::kq::fill_group_q8_only_rows(
            &mut by_rows.q[..n_sb * 1024],
            &mut by_rows.d[..n_sb * ACT_GROUP],
            &mut by_rows.sum256[..n_sb * ACT_GROUP],
            &acts,
            n_sb,
        );
        assert_eq!(full.q, by_rows.q);
        assert_eq!(full.d, by_rows.d);
        assert_eq!(full.sum256, by_rows.sum256);
    }
}
