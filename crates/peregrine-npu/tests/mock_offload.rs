//! End-to-end checks of the ADR 0009 handoff contract with no NPU hardware.
//! These use only the public API, so they also pin the ABI shape of the traits.

use peregrine_core::kv::{KvCache, KvPrec};
use peregrine_npu::{
    mock_k, mock_scalar, mock_v, pick_bucket, EncoderOffload, Geometry, MockOffload,
    PrefillOffload, BUCKETS,
};

fn cache(prec: KvPrec, g: Geometry, max_ctx: usize) -> KvCache {
    KvCache::new(prec, g.layers, g.kv_heads, g.head_dim, max_ctx)
}

#[test]
fn buckets_are_the_static_widths() {
    assert_eq!(BUCKETS, &[16usize, 64, 128, 256, 512]);
    let off = MockOffload::new(Geometry::new(2, 2, 8));
    assert_eq!(EncoderOffload::buckets(&off), BUCKETS);
    assert_eq!(PrefillOffload::buckets(&off), BUCKETS);
    assert_eq!(EncoderOffload::name(&off), "mock");
    assert_eq!(PrefillOffload::name(&off), "mock");
}

#[test]
fn pick_bucket_rounds_up_and_reports_overflow() {
    assert_eq!(pick_bucket(BUCKETS, 1), Some(16));
    assert_eq!(pick_bucket(BUCKETS, 16), Some(16));
    assert_eq!(pick_bucket(BUCKETS, 17), Some(64));
    assert_eq!(pick_bucket(BUCKETS, 64), Some(64));
    assert_eq!(pick_bucket(BUCKETS, 65), Some(128));
    assert_eq!(pick_bucket(BUCKETS, 256), Some(256));
    assert_eq!(pick_bucket(BUCKETS, 512), Some(512));
    assert_eq!(pick_bucket(BUCKETS, 513), None);
}

#[test]
fn mock_encoder_is_deterministic() {
    let g = Geometry::new(2, 2, 8);
    let off = MockOffload::new(g);
    let tokens = [7u32, 11, 13, 17];
    let mut a = vec![0.0f32; tokens.len() * g.head_dim];
    let mut b = vec![0.0f32; tokens.len() * g.head_dim];
    EncoderOffload::run_tokens(&off, &tokens, &mut a).unwrap();
    EncoderOffload::run_tokens(&off, &tokens, &mut b).unwrap();
    assert_eq!(a, b);
    assert!(a.iter().any(|&x| x != 0.0));
    for (pos, &token) in tokens.iter().enumerate() {
        let row = &a[pos * g.head_dim..(pos + 1) * g.head_dim];
        for (d, &got) in row.iter().enumerate() {
            assert_eq!(got, mock_scalar(token, pos, 0, 0, d, 2));
        }
    }
}

#[test]
fn mock_encoder_rejects_a_short_buffer() {
    let off = MockOffload::new(Geometry::new(1, 1, 8));
    let mut short = vec![0.0f32; 8];
    assert!(EncoderOffload::run_tokens(&off, &[1, 2], &mut short).is_err());
    assert!(short.iter().all(|&x| x == 0.0));
}

#[test]
fn prefill_writes_kv_in_place_and_cpu_decode_matches() {
    let g = Geometry::new(2, 3, 8);
    let off = MockOffload::new(g);
    let tokens = [5u32, 9, 14];
    let mut kv = cache(KvPrec::F32, g, 16);

    // The handoff writes into the caller's allocation: `allocated_bytes()` is
    // unchanged, so there is no second KV buffer and nothing to copy back.
    let before = kv.allocated_bytes();
    PrefillOffload::prefill_chunk(&off, &tokens, 0, &mut kv, None).unwrap();
    assert_eq!(kv.allocated_bytes(), before);
    assert_eq!(kv.filled(), tokens.len());

    for (i, &token) in tokens.iter().enumerate() {
        let pos = i;
        for layer in 0..g.layers {
            for head in 0..g.kv_heads {
                let mut got_k = vec![0.0f32; g.head_dim];
                let mut got_v = vec![0.0f32; g.head_dim];
                kv.decode_block(true, layer, head, pos, 1, &mut got_k);
                kv.decode_block(false, layer, head, pos, 1, &mut got_v);
                for (d, (&k_val, &v_val)) in got_k.iter().zip(&got_v).enumerate() {
                    assert_eq!(
                        k_val,
                        mock_k(token, pos, layer, head, d),
                        "K layer {layer} head {head} pos {pos} dim {d}"
                    );
                    assert_eq!(
                        v_val,
                        mock_v(token, pos, layer, head, d),
                        "V layer {layer} head {head} pos {pos} dim {d}"
                    );
                }
            }
        }
    }
}

#[test]
fn prefill_respects_pos_start_and_returns_last_hidden() {
    let g = Geometry::new(1, 2, 4);
    let off = MockOffload::new(g);
    let mut kv = cache(KvPrec::F32, g, 32);

    let first = [1u32, 2];
    PrefillOffload::prefill_chunk(&off, &first, 0, &mut kv, None).unwrap();

    let mut hidden = vec![0.0f32; g.head_dim];
    let second = [3u32, 4, 5];
    PrefillOffload::prefill_chunk(&off, &second, 2, &mut kv, Some(&mut hidden)).unwrap();
    assert_eq!(kv.filled(), 5);
    for (d, &got) in hidden.iter().enumerate() {
        assert_eq!(got, mock_scalar(5, 4, 0, 0, d, 2));
    }

    // The earlier chunk survived the second one: no re-prefill was needed.
    for (pos, &token) in first.iter().enumerate() {
        for head in 0..g.kv_heads {
            let mut got = vec![0.0f32; g.head_dim];
            kv.decode_block(true, 0, head, pos, 1, &mut got);
            for (d, &got_d) in got.iter().enumerate() {
                assert_eq!(got_d, mock_k(token, pos, 0, head, d));
            }
        }
    }
}

#[test]
fn prefill_rejects_bad_inputs_without_touching_the_cache() {
    let g = Geometry::new(1, 1, 8);
    let off = MockOffload::new(g);
    let mut kv = cache(KvPrec::F32, g, 16);

    assert!(PrefillOffload::prefill_chunk(&off, &[1, 2], 15, &mut kv, None).is_err());
    let mut short = vec![0.0f32; 1];
    assert!(PrefillOffload::prefill_chunk(&off, &[1], 0, &mut kv, Some(&mut short)).is_err());
    assert_eq!(kv.filled(), 0);
}

#[test]
fn f16_handoff_meets_the_cosine_gate() {
    let g = Geometry::new(1, 1, 64);
    let off = MockOffload::new(g);
    let tokens: Vec<u32> = (0..16).collect();
    let mut kv = cache(KvPrec::F16, g, 32);
    PrefillOffload::prefill_chunk(&off, &tokens, 0, &mut kv, None).unwrap();

    let pos = 7usize;
    let mut got = vec![0.0f32; g.head_dim];
    kv.decode_block(true, 0, 0, pos, 1, &mut got);
    let expected: Vec<f32> = (0..g.head_dim).map(|d| mock_k(7, pos, 0, 0, d)).collect();

    let dot: f32 = got.iter().zip(&expected).map(|(a, b)| a * b).sum();
    let na: f32 = got.iter().map(|a| a * a).sum();
    let nb: f32 = expected.iter().map(|b| b * b).sum();
    let cosine = dot / (na.sqrt() * nb.sqrt());
    assert!(cosine >= 0.999, "F16 handoff cosine {cosine} < 0.999");
}
