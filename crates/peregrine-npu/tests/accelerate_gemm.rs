//! macOS Accelerate `cblas_sgemm` parity with the plain scalar reference (N03).
//!
//! Gated on macOS + `npu-accelerate`: on other targets this test binary is
//! empty, so `cargo hack --each-feature check` and the default workspace build
//! stay free of any framework dependency (ADR 0002 / ADR 0009).

#![cfg(all(target_os = "macos", feature = "npu-accelerate"))]

use peregrine_npu::accelerate::AccelerateDevice;

/// Deterministic `[-1, 1)` sequence, identical inputs for both implementations.
fn sample(seed: u64, len: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn reference(m: usize, n: usize, k: usize, a: &[f32], b_t: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for d in 0..k {
                acc += a[row * k + d] * b_t[col * k + d];
            }
            out[row * n + col] = acc;
        }
    }
    out
}

/// Largest absolute difference and cosine of two equal-length vectors.
fn compare(want: &[f32], got: &[f32]) -> (f64, f64) {
    assert_eq!(want.len(), got.len());
    let mut max_abs = 0.0f64;
    let mut dot = 0.0f64;
    let mut nw = 0.0f64;
    let mut ng = 0.0f64;
    for (&x, &y) in want.iter().zip(got.iter()) {
        max_abs = max_abs.max((x - y).abs() as f64);
        dot += x as f64 * y as f64;
        nw += x as f64 * x as f64;
        ng += y as f64 * y as f64;
    }
    let cosine = dot / (nw.sqrt() * ng.sqrt());
    (max_abs, cosine)
}

#[test]
fn open_succeeds_on_macos() {
    let dev = AccelerateDevice::open().expect("Accelerate.framework must be present on macOS");
    assert!(format!("{dev:?}").contains("cblas_sgemm"));
}

#[test]
fn sgemm_matches_scalar_reference() {
    let dev = AccelerateDevice::open().expect("Accelerate.framework must be present on macOS");
    for (m, k, n) in [
        (1, 256, 256),
        (16, 256, 256),
        (64, 256, 256),
        (128, 256, 256),
        (256, 256, 256),
        (512, 256, 256),
        (17, 64, 96), // odd, unaligned shapes
    ] {
        let data = sample(0x5eed, m * k + n * k);
        let a = &data[..m * k];
        let b_t = &data[m * k..m * k + n * k];
        let want = reference(m, n, k, a, b_t);
        let mut got = vec![0.0f32; m * n];
        dev.sgemm(m, n, k, a, b_t, &mut got)
            .unwrap_or_else(|e| panic!("sgemm({m}, {n}, {k}): {e}"));
        let (max_abs, cosine) = compare(&want, &got);
        assert!(
            max_abs < 1e-3,
            "M={m} K={k} N={n}: max_abs_err {max_abs} >= 1e-3"
        );
        assert!(
            cosine >= 0.999_999,
            "M={m} K={k} N={n}: cosine {cosine} < 0.999999"
        );
        println!("M={m:<4} K={k:<4} N={n:<4} max_abs_err={max_abs:.3e} cosine={cosine:.12}");
    }
}

#[test]
fn sgemm_nt_matches_scalar_reference_including_unaligned_shapes() {
    let dev = AccelerateDevice::open().expect("Accelerate.framework must be present on macOS");
    // The GGUF projection shape: A is [M, K] rows, B is [N, K] weight rows,
    // and the output is [M, N]. The odd shapes exercise the no-tail path that
    // a multiple-of-16 shape would never take.
    for (m, k, n) in [
        (3, 7, 19),
        (17, 64, 96),
        (33, 17, 65),
        (8, 129, 31),
        (128, 257, 513),
    ] {
        let data = sample(0xacce1, m * k + n * k);
        let a = &data[..m * k];
        let b = &data[m * k..m * k + n * k];
        let want = reference(m, n, k, a, b);
        let mut got = vec![0.0f32; m * n];
        dev.sgemm_nt(m, n, k, a, b, &mut got)
            .unwrap_or_else(|e| panic!("sgemm_nt({m}, {n}, {k}): {e}"));
        let (max_abs, cosine) = compare(&want, &got);
        assert!(
            max_abs < 1e-3,
            "M={m} K={k} N={n}: max_abs_err {max_abs} >= 1e-3"
        );
        assert!(
            cosine >= 0.999_999,
            "M={m} K={k} N={n}: cosine {cosine} < 0.999999"
        );
        println!(
            "sgemm_nt M={m:<4} K={k:<4} N={n:<4} max_abs_err={max_abs:.3e} cosine={cosine:.12}"
        );
    }
}

#[test]
fn sgemm_nn_matches_scalar_reference() {
    let dev = AccelerateDevice::open().expect("Accelerate.framework must be present on macOS");
    for (m, k, n) in [(4, 4, 32), (17, 64, 33), (64, 129, 31)] {
        let a = sample(0xaa11, m * k);
        let b = sample(0xbb22, k * n);
        let mut want = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut acc = 0.0f32;
                for d in 0..k {
                    acc += a[row * k + d] * b[d * n + col];
                }
                want[row * n + col] = acc;
            }
        }
        let mut got = vec![0.0f32; m * n];
        dev.sgemm_nn(m, n, k, &a, &b, &mut got)
            .unwrap_or_else(|e| panic!("sgemm_nn({m}, {n}, {k}): {e}"));
        let (max_abs, cosine) = compare(&want, &got);
        assert!(max_abs < 1e-3, "M={m} K={k} N={n}: max_abs_err {max_abs}");
        assert!(cosine >= 0.999_999, "M={m} K={k} N={n}: cosine {cosine}");
    }
}

#[test]
fn sgemm_nt_rejects_bad_inputs_without_panicking() {
    let dev = AccelerateDevice::open().expect("Accelerate.framework must be present on macOS");
    let a = vec![0.5f32; 8 * 16];
    let b = vec![0.25f32; 4 * 16];
    let mut out = vec![0.0f32; 8 * 4];
    assert!(dev
        .sgemm_nt(8, 4, 16, &a[..a.len() - 1], &b, &mut out)
        .is_err());
    assert!(dev
        .sgemm_nt(8, 4, 16, &a, &b[..b.len() - 1], &mut out)
        .is_err());
    let short_c = out.len() - 1;
    assert!(dev.sgemm_nt(8, 4, 16, &a, &b, &mut out[..short_c]).is_err());
    assert!(dev.sgemm_nt(usize::MAX, 4, 16, &a, &b, &mut out).is_err());
}

#[test]
fn sgemm_rejects_bad_inputs_without_panicking() {
    let dev = AccelerateDevice::open().expect("Accelerate.framework must be present on macOS");
    let (m, n, k) = (8usize, 4usize, 16usize);
    let a = vec![0.5f32; m * k];
    let b_t = vec![0.25f32; n * k];
    let mut out = vec![0.0f32; m * n];

    assert!(dev
        .sgemm(m, n, k, &a[..a.len() - 1], &b_t, &mut out)
        .is_err());
    assert!(dev
        .sgemm(m, n, k, &a, &b_t[..b_t.len() - 1], &mut out)
        .is_err());
    let short_c = out.len() - 1;
    assert!(dev.sgemm(m, n, k, &a, &b_t, &mut out[..short_c]).is_err());
    assert!(dev.sgemm(usize::MAX, n, k, &a, &b_t, &mut out).is_err());
    assert!(dev.sgemm(m, n, usize::MAX, &a, &b_t, &mut out).is_err());
    assert!(dev
        .sgemm(i32::MAX as usize + 1, 0, 0, &[], &[], &mut [])
        .is_err());

    // Zero-sized work is a checked no-op, not a panic or a CBLAS call.
    assert!(dev.sgemm(0, n, k, &[], &b_t, &mut []).is_ok());
    assert!(dev.sgemm(m, 0, k, &a, &[], &mut []).is_ok());
    assert!(dev.sgemm(m, n, 0, &a[..0], &b_t[..0], &mut out).is_ok());
}
