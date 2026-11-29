//! The layer pieces the dense and the mixture-of-experts families share (ADR 0006).
//!
//! A Qwen3-style layer — the norm, the Q/K/V projections, the per-head q/k RMSNorm, RoPE, the
//! KV write, the attention itself and the output projection — is the same code in the dense
//! family and in the `qwen3moe` family, and it has to stay the same code: both must produce
//! the same bits for the same weights. So it lives here, moved out of the dense forward
//! unchanged, and both families call it.
//!
//! Nothing here decides anything. The weights come from the caller, the arithmetic is the
//! blocks' (`blocks::norm`, `blocks::attn`, `blocks::linear`), and the order is the dense
//! family's.

use peregrine_core::blocks::linear::LinJob;
use peregrine_core::blocks::par::{for_row_chunks, for_row_chunks_2, row_sched, Disjoint};
use peregrine_core::blocks::ROW_PARALLEL;
use peregrine_core::gguf::TensorInfo;
use peregrine_core::model::{Config, Linear, State, StepStats, Weights};
use peregrine_core::pool::Pool;

/// The attention weights of one layer.
///
/// The biases are Qwen2's (`None` for Qwen3 and for the mixture of experts), the per-head
/// q/k norms are Qwen3's (`None` for Llama and Qwen2).
#[cfg(any(
    feature = "arch-llama",
    feature = "arch-qwen",
    feature = "arch-qwen3moe",
    feature = "arch-phi3",
    feature = "arch-mistral3"
))]
pub(crate) struct AttnWeights {
    pub(crate) attn_norm: TensorInfo,
    pub(crate) wq: Linear,
    pub(crate) wk: Linear,
    pub(crate) wv: Linear,
    pub(crate) bq: Option<Vec<f32>>,
    pub(crate) bk: Option<Vec<f32>>,
    pub(crate) bv: Option<Vec<f32>>,
    pub(crate) q_norm: Option<Vec<f32>>,
    pub(crate) k_norm: Option<Vec<f32>>,
    pub(crate) wo: Linear,
}

/// One layer's attention: the norm, the projections, the per-head q/k norms and RoPE, the KV
/// write, the attention and the output projection, leaving the post-attention residual to the
/// caller: the families follow this with `norm::resid_norm_rows` for the next norm, which adds
/// `st.xb2` in the same pass.
///
/// The rows are `nb` wide: `d_model` for the residual, `q_dim` for the attention's output.
#[cfg(any(
    feature = "arch-llama",
    feature = "arch-qwen",
    feature = "arch-qwen3moe",
    feature = "arch-phi3",
    feature = "arch-mistral3"
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_rows_no_resid(
    w: &Weights,
    cfg: &Config,
    st: &mut State,
    caches: &mut peregrine_core::model::Caches<'_>,
    pool: &Pool,
    l: &AttnWeights,
    li: usize,
    nb: usize,
    positions: &[usize],
    stats: &mut StepStats,
) {
    attention_rows_inner(
        w, cfg, st, caches, pool, l, li, nb, positions, stats, true, false,
    );
}

/// As [`attention_rows_no_resid`], but also leaves the layer's own attention norm to the caller:
/// dense has already fused the previous layer's post-FFN residual into it.
#[cfg(any(
    feature = "arch-llama",
    feature = "arch-qwen",
    feature = "arch-qwen3moe",
    feature = "arch-phi3",
    feature = "arch-mistral3"
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_rows_no_norm_no_resid(
    w: &Weights,
    cfg: &Config,
    st: &mut State,
    caches: &mut peregrine_core::model::Caches<'_>,
    pool: &Pool,
    l: &AttnWeights,
    li: usize,
    nb: usize,
    positions: &[usize],
    stats: &mut StepStats,
) {
    attention_rows_inner(
        w, cfg, st, caches, pool, l, li, nb, positions, stats, false, false,
    );
}

#[cfg(any(
    feature = "arch-llama",
    feature = "arch-qwen",
    feature = "arch-qwen3moe",
    feature = "arch-phi3",
    feature = "arch-mistral3"
))]
#[allow(clippy::too_many_arguments)]
fn attention_rows_inner(
    w: &Weights,
    cfg: &Config,
    st: &mut State,
    caches: &mut peregrine_core::model::Caches<'_>,
    pool: &Pool,
    l: &AttnWeights,
    li: usize,
    nb: usize,
    positions: &[usize],
    stats: &mut StepStats,
    do_norm: bool,
    do_resid: bool,
) {
    // ---- the normed residual ----
    // On a fast-prompt pass whose Q/K/V group only uses the 8-bit form, interleave
    // each four-row group into `kq` inside this join, while the rows are in L1
    // (X05). When the caller has already done the norm (T03's deferred residual),
    // it also did this interleave, so the plan is read from the same activations.
    let qkv_plan =
        peregrine_core::blocks::linear::q8_prefill_plan(&[&l.wq, &l.wk, &l.wv], &st.acts[..nb], nb);
    let mut qkv_ready = false;
    if do_norm {
        if let Some(padded) = qkv_plan {
            peregrine_core::blocks::norm::norm_rows_q8_prefill(
                w,
                &l.attn_norm,
                cfg.d_model,
                cfg.eps,
                &st.x,
                &mut st.xb,
                &mut st.acts,
                &mut st.kq,
                cfg.d_model,
                padded,
                nb,
                pool,
                stats,
            );
            qkv_ready = true;
        } else {
            peregrine_core::blocks::norm::norm_rows(
                w,
                &l.attn_norm,
                cfg.d_model,
                cfg.eps,
                &st.x,
                &mut st.xb,
                &mut st.acts,
                nb,
                pool,
                stats,
            );
        }
    } else {
        // The caller fused the previous layer's residual into this layer's norm
        // and filled the activations; if that fill was the 8-bit one, `kq` already
        // holds this group's interleaved rows.
        qkv_ready = qkv_plan.is_some();
    }
    // ---- the queries, keys and values ----
    {
        let lbx = Disjoint::new(&mut st.lb_x);
        let lbt = Disjoint::new(&mut st.lb_t);
        let acts = &st.acts[..nb];
        let xs: &[f32] = &st.xb;
        let jobs = [
            LinJob {
                lin: &l.wq,
                out: Disjoint::new(&mut st.q),
            },
            LinJob {
                lin: &l.wk,
                out: Disjoint::new(&mut st.k),
            },
            LinJob {
                lin: &l.wv,
                out: Disjoint::new(&mut st.v),
            },
        ];
        peregrine_core::prof::time(peregrine_core::prof::Slot::Qkv, || {
            if qkv_ready {
                peregrine_core::blocks::linear::linear_group_kq_ready(
                    w,
                    w.lb(),
                    &jobs,
                    acts,
                    xs,
                    cfg.d_model,
                    nb,
                    lbx,
                    lbt,
                    pool,
                    stats,
                    &mut st.kq,
                )
            } else {
                peregrine_core::blocks::linear::linear_group(
                    w,
                    w.lb(),
                    &jobs,
                    acts,
                    xs,
                    cfg.d_model,
                    nb,
                    lbx,
                    lbt,
                    pool,
                    stats,
                    &mut st.kq,
                )
            }
        });
    }
    // ---- the biases, the per-head q/k norms and RoPE ----
    //
    // A chunk that is one run of consecutive positions writes its keys and values in
    // this pass's own join, row by row, instead of in a serial write afterwards
    // (S5.4o): the rows' positions are distinct, so a row's write is the worker's own.
    let kvw = peregrine_core::blocks::attn::kv_run(caches, nb, positions);
    let in_join = kvw.is_some();
    peregrine_core::prof::time(peregrine_core::prof::Slot::Rope, || {
        peregrine_core::blocks::attn::prepare_rows_kv(
            cfg,
            l.bq.as_deref(),
            l.bk.as_deref(),
            l.bv.as_deref(),
            l.q_norm.as_deref(),
            l.k_norm.as_deref(),
            &st.rope,
            &mut st.q,
            &mut st.k,
            &mut st.v,
            nb,
            positions,
            pool,
            kvw.map(|w| (w, li)),
            stats,
        );
    });
    let qd = cfg.q_dim();
    peregrine_core::prof::time(peregrine_core::prof::Slot::KvWrite, || {
        if in_join {
            peregrine_core::blocks::attn::advance_kv_rows(caches, nb, positions);
        } else {
            peregrine_core::blocks::attn::write_kv_rows(
                caches,
                li,
                &st.k,
                &st.v,
                nb,
                positions,
                cfg.n_kv_head,
                cfg.head_dim,
            );
        }
    });

    let t_attn = std::time::Instant::now();
    // The fast prompt mode's attention order (S5.4j): a prompt row of the mode takes
    // the fast order on the tiers that have it, on this pass's row flags — the same
    // `QuantAct::prompt` the weight dispatch reads. Generated rows, pooled rows and
    // every pass with the option off are not marked, and the fast rows of an
    // embedding or decision pass are never marked either (§5b), so they keep the
    // exact engine's attention.
    let fast_on = st.fast_attn;
    for b in 0..nb {
        st.fast_rows[b] = fast_on && st.acts[b].prompt;
    }
    let fast: Option<&[bool]> = fast_on.then(|| &st.fast_rows[..nb]);
    peregrine_core::prof::time(peregrine_core::prof::Slot::Attn, || {
        peregrine_core::blocks::attn::attend_mapped(
            cfg,
            &mut st.attn,
            &st.q,
            &mut st.xb,
            caches,
            pool,
            li,
            nb,
            positions,
            fast,
            stats,
        );
    });
    stats.ns_attn += t_attn.elapsed().as_nanos() as u64;

    // ---- the attention's output, projected back into the residual ----
    // The `wo` group is one matrix, so the same fused quantise + q8 fill applies
    // (X05). Its plan is read before the mutable borrow of the activations.
    let wo_plan = peregrine_core::blocks::linear::q8_prefill_plan(&[&l.wo], &st.acts[..nb], nb);
    let mut wo_ready = false;
    if let Some(padded) = wo_plan {
        peregrine_core::blocks::norm::quant_rows_q8_prefill(
            &mut st.xb,
            &mut st.acts,
            &mut st.kq,
            qd,
            padded,
            nb,
            pool,
            stats,
        );
        wo_ready = true;
    } else {
        let parallel = nb >= ROW_PARALLEL && pool.width() > 1;
        peregrine_core::prof::time(peregrine_core::prof::Slot::Quant, || {
            for_row_chunks_2(
                pool,
                parallel,
                &mut st.xb,
                qd,
                &mut st.acts,
                1,
                nb,
                row_sched(nb, pool.width()),
                |_wk, rows, xb, acts| {
                    for i in 0..rows.len() {
                        acts[i].fill(&xb[i * qd..(i + 1) * qd]);
                    }
                },
            );
        });
        if parallel {
            stats.barriers += 1;
        }
    }
    {
        let lbx = Disjoint::new(&mut st.lb_x);
        let lbt = Disjoint::new(&mut st.lb_t);
        let acts = &st.acts[..nb];
        let jobs = [LinJob {
            lin: &l.wo,
            out: Disjoint::new(&mut st.xb2),
        }];
        peregrine_core::prof::time(peregrine_core::prof::Slot::Wo, || {
            if wo_ready {
                peregrine_core::blocks::linear::linear_group_kq_ready(
                    w,
                    w.lb(),
                    &jobs,
                    acts,
                    &st.xb,
                    qd,
                    nb,
                    lbx,
                    lbt,
                    pool,
                    stats,
                    &mut st.kq,
                )
            } else {
                peregrine_core::blocks::linear::linear_group(
                    w,
                    w.lb(),
                    &jobs,
                    acts,
                    &st.xb,
                    qd,
                    nb,
                    lbx,
                    lbt,
                    pool,
                    stats,
                    &mut st.kq,
                )
            }
        });
    }
    if do_resid {
        let xb2: &[f32] = &st.xb2;
        let parallel = nb >= ROW_PARALLEL && pool.width() > 1;
        peregrine_core::prof::time(peregrine_core::prof::Slot::Resid, || {
            for_row_chunks(
                pool,
                parallel,
                &mut st.x,
                cfg.d_model,
                nb,
                row_sched(nb, pool.width()),
                |_wk, rows, xc| {
                    let base = rows.start * cfg.d_model;
                    for (i, x) in xc.iter_mut().enumerate() {
                        *x += xb2[base + i];
                    }
                },
            );
        });
        if parallel {
            stats.barriers += 1;
        }
    }
}

/// The output head: the final norm and the projection into the vocabulary, for the rows the
/// caller asked for.
#[allow(clippy::too_many_arguments)]
pub(crate) fn head_rows(
    w: &Weights,
    cfg: &Config,
    st: &mut State,
    out_norm: &TensorInfo,
    head: &Linear,
    nb: usize,
    want_logits: &[usize],
    pool: &Pool,
    stats: &mut StepStats,
) -> Result<(), String> {
    let nl = want_logits.len();
    if nl > st.acts.len() || nl * cfg.n_vocab > st.logits.len() {
        return Err(format!(
            "logits requested for {nl} rows; scratch holds {} activations and {} logit rows",
            st.acts.len(),
            st.logits.len() / cfg.n_vocab
        ));
    }
    for (i, &b) in want_logits.iter().enumerate() {
        if b >= nb {
            return Err(format!("logits requested for row {b} of a {nb}-row batch"));
        }
        let (xs, xe) = (b * cfg.d_model, (b + 1) * cfg.d_model);
        let (os, oe) = (i * cfg.d_model, (i + 1) * cfg.d_model);
        let (xv, xbv) = (&st.x, &mut st.xb);
        peregrine_core::prof::time(peregrine_core::prof::Slot::Norm, || {
            peregrine_core::blocks::norm::rmsnorm(
                w,
                out_norm,
                cfg.eps,
                &xv[xs..xe],
                &mut xbv[os..oe],
                stats,
            )
        });
        peregrine_core::prof::time(peregrine_core::prof::Slot::Quant, || {
            st.acts[i].fill(&st.xb[os..oe])
        });
    }
    let before = stats.ns_matmul;
    if let Some(ti) = head.dense() {
        // S4.9d: a label row reads only its token ids. The borrows are the state's
        // own fields, which the head touches and nothing else does at once.
        let State {
            acts,
            logits,
            label_rows,
            label_ids,
            label_out,
            kq,
            ..
        } = &mut *st;
        peregrine_core::blocks::linear::output_rows(
            w,
            ti,
            &acts[..nl],
            want_logits,
            logits,
            label_rows,
            label_ids,
            label_out,
            pool,
            stats,
            kq,
        );
    } else {
        // A LittleBit head has no single-row kernel here: compute every row and
        // gather the label ids out of it (the same values, just not the saving).
        let lbx = Disjoint::new(&mut st.lb_x);
        let lbt = Disjoint::new(&mut st.lb_t);
        let acts = &st.acts[..nl];
        let jobs = [LinJob {
            lin: head,
            out: Disjoint::new(&mut st.logits),
        }];
        peregrine_core::prof::time(peregrine_core::prof::Slot::Head, || {
            peregrine_core::blocks::linear::linear_group(
                w,
                w.lb(),
                &jobs,
                acts,
                &st.xb,
                cfg.d_model,
                nl,
                lbx,
                lbt,
                pool,
                stats,
                &mut st.kq,
            )
        });
        for &(row, start, count) in &st.label_rows {
            let base = row * cfg.n_vocab;
            for (k, &id) in st.label_ids[start..start + count].iter().enumerate() {
                st.label_out[start + k] = st.logits[base + id as usize];
            }
        }
    }
    stats.ns_head += stats.ns_matmul - before;
    stats.ns_matmul = before;
    Ok(())
}

/// Write every row's final normed hidden state into `State::hidden` when the caller asked for
/// it (`State::want_hidden`): the input an MTP block reads and the rows an embedding pools.
///
/// This is exactly llama.cpp's `result_norm` tensor (`src/models/llama.cpp`: `cur =
/// build_norm(cur, output_norm, ...)` over every row of the batch), so a vector pooled from
/// these rows is pooled from the same values llama.cpp pools. The norm is the same call the
/// output head makes, and it does not change `x` or the logits: asking for hidden states
/// leaves another slot's bits untouched. No bytes are accounted here, as with the hybrid
/// family's own write (the head accounts the norm it reads).
pub(crate) fn write_hidden(
    w: &Weights,
    cfg: &Config,
    st: &mut State,
    out_norm: &TensorInfo,
    nb: usize,
) {
    if !st.want_hidden {
        return;
    }
    let d = cfg.d_model;
    if st.hidden.len() < nb * d {
        st.hidden.resize(nb * d, 0.0);
    }
    for b in 0..nb {
        let (xs, xe) = (b * d, (b + 1) * d);
        peregrine_core::blocks::norm::rmsnorm_into(
            w,
            out_norm,
            cfg.eps,
            &st.x[xs..xe],
            &mut st.hidden[xs..xe],
        );
    }
}

/// Copy the residual stream after layer `li` into the tap buffer, when the caller asked for
/// that layer (what a DSpark drafter conditions on).
pub(crate) fn copy_tap(st: &mut State, cfg: &Config, li: usize, nb: usize) {
    if let Some(t) = st.tap_layers.iter().position(|&x| x == li) {
        let (d, nt) = (cfg.d_model, st.tap_layers.len());
        for b in 0..nb {
            let dst = (b * nt + t) * d;
            st.tap[dst..dst + d].copy_from_slice(&st.x[b * d..(b + 1) * d]);
        }
    }
}
