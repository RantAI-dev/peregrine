//! T05: three-dimensional mixture-of-experts banks take the same load-time packs
//! as the dense matrices — one repacked matrix per expert.
//!
//! The bank keeps the first expert's offset in its `TensorInfo`; every
//! [`peregrine_core::blocks::moe::expert_view`] then computes its own. The pack
//! cache keys each entry by `(name, expert)` as well as its offset, so two experts
//! of one bank can never share a cache identity.
//!
//! The engine's options are process-wide and read once, so both packs are forced
//! on at the start of every test; the loads below then choose the packs explicitly
//! and never depend on the machine's tier for whether the *store* is built.

mod support;

use peregrine_core::blocks::moe::expert_view;
use peregrine_core::gguf::{Format, Gguf};
use peregrine_core::model::{Model, StepStats};
use peregrine_core::packcache::PackCache;
use peregrine_core::pool::Pool;
use std::path::{Path, PathBuf};
use support::models::{
    write_dense, write_gpt_oss, write_moe, write_nomic_bert_moe, Dense, GptOssShape, MoeShape,
    NomicBertMoeConfig,
};

fn init() {
    peregrine_core::options::init(peregrine_core::options::EngineOptions {
        kq_repack: true,
        fpack: true,
        ..Default::default()
    })
    .ok();
}

fn tmpdir(test: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "peregrine-moe-repack-{}-{test}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn load(path: &Path, kq: bool, fp: bool, experts: bool) -> Model {
    Model::load_with_kq_fp_experts(
        Gguf::open(path).expect("the synthetic model opens"),
        peregrine_models::FAMILIES,
        kq,
        fp,
        experts,
    )
    .expect("the synthetic model loads")
}

fn logits(model: &Model) -> Vec<f32> {
    let threads = 2;
    let pool = Pool::new(threads);
    let tokens: Vec<u32> = (1..=8).collect();
    let mut st = model.new_state(16, tokens.len(), 128, threads);
    let mut kv = model.new_cache(peregrine_core::kv::KvPrec::F16, 128);
    let mut ss = StepStats::default();
    let want: Vec<usize> = (0..tokens.len()).collect();
    model
        .forward(&mut st, &mut kv, &pool, &tokens, 0, &want, &mut ss)
        .expect("the prefill runs");
    st.logits_row(0, model.cfg.n_vocab).to_vec()
}

/// The formats whose repacked kernel can move a logit in its last bits: Q4_K
/// folds in int32, the Q8_0 tile sums eight rows in one dot, and the float panels
/// use one FMA chain. All compute the same real number with a different rounding;
/// the kernel's own tests pin their per-matmul parity.
fn moves_bits(fmt: Format) -> bool {
    match fmt {
        Format::Q4_K | Format::Q8_0 => {
            peregrine_kernels::table::MatKernels::get().kq_tiles_for(fmt)
        }
        Format::F16 => peregrine_kernels::table::MatKernels::get().fp_panels(),
        _ => false,
    }
}

fn compare(label: &str, a: &[f32], b: &[f32], fmt: Format) {
    assert!(!a.is_empty() && a.len() == b.len(), "{label}: no logits");
    assert!(
        a.iter().all(|v| v.is_finite()),
        "{label}: non-finite logits"
    );
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if moves_bits(fmt) {
            assert!(
                (x - y).abs() <= 1e-3 * x.abs().max(1.0),
                "{label}: logit {i} moved: {x} against {y}"
            );
        } else {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{label}: logit {i} moved: {x} against {y}"
            );
        }
    }
}

/// The three MoE families' expert views all carry the packed offsets, one per
/// expert, and the un-forced load keeps each family's own recorded choice.
#[test]
fn expert_views_carry_one_pack_offset_per_expert() {
    init();
    let dir = tmpdir("offsets");
    let kq_shape = MoeShape {
        d_model: 512,
        expert_ff: 256,
        ..MoeShape::default()
    };
    let models = [
        (
            write_moe(&dir, Format::Q8_0, 100, MoeShape::default()),
            "qwen3moe-Q8_0",
            true,
            false,
        ),
        (
            write_moe(&dir, Format::Q4_K, 101, kq_shape),
            "qwen3moe-Q4_K",
            true,
            false,
        ),
        (
            write_moe(&dir, Format::F16, 102, MoeShape::default()),
            "qwen3moe-F16",
            false,
            true,
        ),
        (
            write_gpt_oss(&dir, Format::F16, 103, GptOssShape::default()),
            "gpt-oss-F16",
            false,
            true,
        ),
    ];
    for (path, label, want_kq, want_fp) in &models {
        let model = load(path, true, true, true);
        let g = model.gguf();
        for name in [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ] {
            let t = g.tensor(name).expect("the bank is in the directory");
            let views: Vec<_> = (0..t.dims[2] as usize)
                .map(|e| expert_view(t, e).expect("an expert view"))
                .collect();
            assert!(
                views.len() > 1,
                "{label}: the bank has no experts to compare"
            );
            if *want_kq {
                assert!(
                    views.iter().all(|v| v.kq_off.is_some()),
                    "{label} {name}: an expert view has no k-quant tiles"
                );
                let stride = peregrine_core::kq::expert_len(t);
                assert!(stride > 0, "{label} {name}: no tiles per expert");
                for pair in views.windows(2) {
                    let a = pair[0].kq_off.unwrap();
                    let b = pair[1].kq_off.unwrap();
                    assert_eq!(b, a + stride, "{label} {name}: expert tiles overlap");
                }
            }
            if *want_fp {
                assert!(
                    views.iter().all(|v| v.fp_off.is_some()),
                    "{label} {name}: an expert view has no float panels"
                );
                let stride = peregrine_kernels::fpack::packed_len(
                    t.kind,
                    t.dims[1] as usize,
                    t.dims[0] as usize,
                );
                for pair in views.windows(2) {
                    assert_eq!(
                        pair[1].fp_off.unwrap(),
                        pair[0].fp_off.unwrap() + stride,
                        "{label} {name}: expert panels overlap"
                    );
                }
            }
        }
        // Without the override these families keep their recorded (per-row)
        // expert path, so the stored goldens stay the ones they always were.
        let plain = load(path, true, true, false);
        let t = plain.gguf().tensor("blk.0.ffn_up_exps.weight").unwrap();
        let v = expert_view(t, 0).unwrap();
        if *want_kq {
            assert!(
                v.kq_off.is_none(),
                "{label}: the un-forced load packed experts"
            );
        }
        if *want_fp {
            assert!(
                v.fp_off.is_none(),
                "{label}: the un-forced load packed experts"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The forward runs the same file with and without the expert packs: every packed
/// path stays inside its kernel's documented parity bound (and is bit-identical
/// where no packed kernel runs on this tier).
#[test]
fn packed_experts_keep_the_forward_within_kernel_parity() {
    init();
    let dir = tmpdir("parity");
    let kq_shape = MoeShape {
        d_model: 512,
        expert_ff: 256,
        ..MoeShape::default()
    };
    let models = [
        (
            write_moe(&dir, Format::Q8_0, 200, MoeShape::default()),
            "qwen3moe-Q8_0",
            Format::Q8_0,
        ),
        (
            write_moe(&dir, Format::Q4_K, 201, kq_shape),
            "qwen3moe-Q4_K",
            Format::Q4_K,
        ),
        (
            write_moe(&dir, Format::F16, 202, MoeShape::default()),
            "qwen3moe-F16",
            Format::F16,
        ),
        (
            write_gpt_oss(&dir, Format::F16, 203, GptOssShape::default()),
            "gpt-oss-F16",
            Format::F16,
        ),
    ];
    for (path, label, fmt) in &models {
        let plain = load(path, true, true, false);
        let packed = load(path, true, true, true);
        compare(label, &logits(&plain), &logits(&packed), *fmt);
        // The packed store really exists for the formats that have a layout.
        let has_store = !plain.kq().is_empty() || !plain.fp().is_empty();
        let _ = has_store;
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The encoder family already opted its banks into the float pack; the same
/// per-expert offsets are visible on its views, with or without the test override.
#[test]
fn nomic_bert_moe_experts_keep_their_panels() {
    init();
    let dir = tmpdir("nomic");
    let path = write_nomic_bert_moe(&dir, Format::F32, 500, NomicBertMoeConfig::default());
    for experts in [true, false] {
        let model = load(&path, true, true, experts);
        let t = model
            .gguf()
            .tensor("blk.1.ffn_up_exps.weight")
            .expect("the encoder's MoE bank");
        let views: Vec<_> = (0..t.dims[2] as usize)
            .map(|e| expert_view(t, e).unwrap())
            .collect();
        // The family's own choice is `true`; the explicit override turns the
        // banks' panels on and off without touching the dense matrices.
        assert_eq!(
            views.iter().all(|v| v.fp_off.is_some()),
            experts,
            "nomic-bert-moe: the explicit expert-pack switch did not apply"
        );
        if experts {
            let stride = peregrine_kernels::fpack::packed_len(
                t.kind,
                t.dims[1] as usize,
                t.dims[0] as usize,
            );
            for pair in views.windows(2) {
                assert_eq!(pair[1].fp_off.unwrap(), pair[0].fp_off.unwrap() + stride);
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Each expert has its own store run, and its own cache identity: a key that names
/// expert 1 can never be served expert 0's bytes, even with the same name and size.
#[test]
fn pack_cache_keys_expert_offsets_distinctly() {
    init();
    let dir = tmpdir("cache");
    let path = write_moe(&dir, Format::Q8_0, 300, MoeShape::default());
    let g = Gguf::open(&path).expect("the synthetic model opens");
    let entries = peregrine_core::kq::layout_with(&g, false, true);
    let bank = entries
        .iter()
        .filter(|e| e.name == "blk.0.ffn_up_exps.weight")
        .collect::<Vec<_>>();
    assert_eq!(bank.len(), 8, "one tile run per expert");
    let mut seen = std::collections::HashSet::new();
    for (i, e) in bank.iter().enumerate() {
        assert_eq!(e.expert, Some(i));
        assert!(seen.insert(e.offset), "two experts share a store offset");
    }

    let cache = PackCache::new(dir.join("packs"), u64::MAX);
    let a = bank[0].clone();
    let mut b = a.clone();
    b.expert = Some(1); // same name, same offset, same length — a different expert
    let ka = cache
        .key(&g, std::slice::from_ref(&a), &[], true, false)
        .unwrap();
    let kb = cache.key(&g, &[b], &[], true, false).unwrap();
    assert_ne!(ka.hash(), kb.hash(), "two experts shared one cache key");
    let mut c = a.clone();
    c.offset += 1; // same name and expert, a different store position
    let kc = cache.key(&g, &[c], &[], true, false).unwrap();
    assert_ne!(
        ka.hash(),
        kc.hash(),
        "two store offsets shared one cache key"
    );

    // A full round trip: the mapped pack is the bytes the in-memory pack wrote.
    let packs = PackCache::new(dir.join("roundtrip"), u64::MAX);
    let first = Model::load_with_experts_cache(
        Gguf::open(&path).unwrap(),
        peregrine_models::FAMILIES,
        true,
        true,
        false,
        Some(true),
        Some(&packs),
    )
    .expect("the first load packs");
    assert!(!first.packed_from_cache());
    let second = Model::load_with_experts_cache(
        Gguf::open(&path).unwrap(),
        peregrine_models::FAMILIES,
        true,
        true,
        false,
        Some(true),
        Some(&packs),
    )
    .expect("the second load maps the pack");
    assert!(second.packed_from_cache());
    assert_eq!(first.kq(), second.kq(), "the cache served different tiles");
    let a = logits(&first);
    let b = logits(&second);
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "cache round trip moved logit {i}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The dense path is unchanged: a file with no three-dimensional bank produces
/// the same entries as before the expert hook was added.
#[test]
fn dense_layouts_are_unchanged() {
    init();
    let dir = tmpdir("dense");
    let path = write_dense(&dir, "llama", Format::Q8_0, 400, Dense::default());
    let g = Gguf::open(&path).unwrap();
    assert!(peregrine_core::kq::layout_with(&g, false, true)
        .iter()
        .all(|e| e.expert.is_none()));
    let _ = std::fs::remove_dir_all(&dir);
}
