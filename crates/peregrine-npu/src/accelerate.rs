//! macOS Accelerate FP32 matrix backend (N03, ADR 0009).
//!
//! `Accelerate.framework` is a system framework: its symbols are available in
//! the dyld shared cache, so this module resolves `cblas_sgemm` at runtime with
//! `dlopen`/`dlsym`/`dlclose` from libSystem. There is no link-time dependency,
//! no build script and no crate dependency — a default build never sees this
//! module (it is gated on `target_os = "macos"` and `feature = "npu-accelerate"`).
//!
//! On Apple Silicon `cblas_sgemm` dispatches to Apple's hardware matrix engine,
//! but the arithmetic is ordinary IEEE-754 FP32: results are compared against a
//! scalar reference in `tests/accelerate_gemm.rs` before any backend uses it.

use std::ffi::{c_char, c_int, c_void, CString};

// CBLAS enums from `cblas.h`. They are part of the stable C ABI of the framework.
const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_NO_TRANS: c_int = 111;
const CBLAS_TRANS: c_int = 112;
const RTLD_LAZY: c_int = 0x1;

const FRAMEWORK: &str = "/System/Library/Frameworks/Accelerate.framework/Accelerate";
const SYMBOL: &str = "cblas_sgemm";

/// Exact C signature of `cblas_sgemm` (13 arguments, all by value).
type SgemmFn = unsafe extern "C" fn(
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    f32,
    *const f32,
    c_int,
    *const f32,
    c_int,
    f32,
    *mut f32,
    c_int,
);

// These three symbols live in libSystem on macOS, so no `libc` crate and no
// `-ldl` link flag are needed.
extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

/// A resolved handle to Accelerate's FP32 GEMM.
///
/// Constructing it is the only fallible step; every public method is safe and
/// validates its slices before handing pointers to C. The framework is closed
/// once, in `Drop`; a resolved function pointer can never outlive its handle.
pub struct AccelerateDevice {
    handle: *mut c_void,
    sgemm: SgemmFn,
}

impl AccelerateDevice {
    /// Load `Accelerate.framework` and resolve `cblas_sgemm`.
    ///
    /// Returns a descriptive error if the framework is absent or the symbol is
    /// not exported; callers can then fall back to the CPU path (ADR 0009).
    pub fn open() -> Result<Self, String> {
        let path =
            CString::new(FRAMEWORK).map_err(|e| format!("accelerate: bad framework path: {e}"))?;
        // SAFETY: `path` is a live NUL-terminated C string for the duration of
        // the call; `dlopen` returns either a valid handle or null.
        let handle = unsafe { dlopen(path.as_ptr(), RTLD_LAZY) };
        if handle.is_null() {
            return Err(format!("accelerate: dlopen({FRAMEWORK}) failed"));
        }

        let symbol =
            CString::new(SYMBOL).map_err(|e| format!("accelerate: bad symbol name: {e}"))?;
        // SAFETY: `handle` is non-null and `symbol` is a live NUL-terminated C
        // string; `dlsym` returns a valid symbol address or null.
        let addr = unsafe { dlsym(handle, symbol.as_ptr()) };
        if addr.is_null() {
            // SAFETY: `handle` is the non-null handle from the `dlopen` above;
            // close it here so a failed open does not leak a reference.
            unsafe {
                dlclose(handle);
            }
            return Err(format!("accelerate: dlsym({SYMBOL}) failed"));
        }

        // SAFETY: `addr` is the address of `cblas_sgemm` in Accelerate, whose C
        // signature is exactly `SgemmFn`; both are thin pointers of equal size.
        let sgemm = unsafe { std::mem::transmute::<*mut c_void, SgemmFn>(addr) };
        Ok(Self { handle, sgemm })
    }

    /// Compute `out = a * b_t^T` in row-major FP32 Peregrine layout:
    /// `a` is `[M, K]`, `b_t` is `[N, K]`, `out` is `[M, N]`.
    ///
    /// This is `cblas_sgemm(RowMajor, NoTrans, Trans, M, N, K, 1, A, K, B, K,
    /// 0, C, N)`. Slices may be longer than the required prefixes; a short
    /// slice or a non-`i32` dimension is rejected as an `Err`, never panics.
    pub fn sgemm(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b_t: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let need_a = m.checked_mul(k).ok_or("accelerate sgemm: M*K overflow")?;
        let need_b = n.checked_mul(k).ok_or("accelerate sgemm: N*K overflow")?;
        let need_c = m.checked_mul(n).ok_or("accelerate sgemm: M*N overflow")?;
        if a.len() < need_a {
            return Err(format!(
                "accelerate sgemm: A needs {need_a} f32, got {}",
                a.len()
            ));
        }
        if b_t.len() < need_b {
            return Err(format!(
                "accelerate sgemm: B^T needs {need_b} f32, got {}",
                b_t.len()
            ));
        }
        if out.len() < need_c {
            return Err(format!(
                "accelerate sgemm: C needs {need_c} f32, got {}",
                out.len()
            ));
        }
        let mi = i32::try_from(m).map_err(|_| format!("accelerate sgemm: M={m} exceeds i32"))?;
        let ni = i32::try_from(n).map_err(|_| format!("accelerate sgemm: N={n} exceeds i32"))?;
        let ki = i32::try_from(k).map_err(|_| format!("accelerate sgemm: K={k} exceeds i32"))?;

        // BLAS is only called with non-empty operands; zero-sized work is a
        // no-op and needs no pointer arithmetic or CBLAS call at all.
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }

        // SAFETY: all three slices were checked to contain the exact prefixes
        // CBLAS reads/writes (`M*K`, `N*K`, `M*N` f32s). Row-major `[M,K] ×
        // [N,K]^T` is expressed as `NoTrans` A with `lda=K` and `Trans` B with
        // `ldb=K` (B is stored `[N,K]`), writing `[M,N]` with `ldc=N`. `out` is
        // exclusively borrowed by this call, so the C write cannot alias the
        // immutable input slices.
        unsafe {
            (self.sgemm)(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                mi,
                ni,
                ki,
                1.0,
                a.as_ptr(),
                ki,
                b_t.as_ptr(),
                ki,
                0.0,
                out.as_mut_ptr(),
                ni,
            );
        }
        Ok(())
    }
}

impl Drop for AccelerateDevice {
    fn drop(&mut self) {
        // SAFETY: `handle` was returned by a successful `dlopen` in `open`, is
        // stored only in this device, and is closed exactly once here. No
        // resolved function pointer is used after this point.
        unsafe {
            dlclose(self.handle);
        }
    }
}

impl std::fmt::Debug for AccelerateDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AccelerateDevice(cblas_sgemm)")
    }
}
