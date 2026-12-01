//! The repacked k-quant kernels (S3.4): the AVX2 and AVX-512 GEMM and GEMV over
//! the eight-row tiles of [`crate::kq::Q4K8`], [`crate::kq::Q5_08`] and
//! [`crate::kq::Q8_08`].
//!
//! # What the repack buys
//!
//! The tile holds eight output rows side by side, so one pass over the weights
//! serves eight outputs. The activation is read in four rows at a time, four
//! rows side by side ([`crate::kq::KqActs`]), and one `vpmaddubsw` then computes
//! eight distinct (row, activation) partial products of four bytes each — the
//! `_sp1`/`_sp2` shuffle trick of the design note (`docs/design/s3.4.md` §2.3).
//!
//! The consequence that matters is not the instruction count but the *shape* of
//! the arithmetic: the eight lanes of the accumulator are eight different
//! outputs, so the eight sub-block sums of a super-block are reduced in int32
//! inside the super-block and the float fold happens once per super-block
//! instead of once per (row, activation) pair. The old kernel's 64-float
//! accumulator spill disappears with it.
//!
//! # The fold, and why the two paths agree
//!
//! Both paths compute, for every (output row, activation row),
//!
//! ```text
//! value = Σ_sb dk[sb] · ( d[sb] · S − dmin[sb] · M )
//! ```
//!
//! with `S` and `M` exact integers and the same sequential FMA chain over the
//! super-blocks. A row computed alone (the GEMV, decode) and the same row
//! computed in a batch (the GEMM, prefill) therefore agree bit for bit — the
//! batch-invariance requirement of the design note's decisions 8 and 9.
//!
//! # The int16 stage, and the AVX-512 kernel
//!
//! The AVX2 kernel's int16 accumulator holds sixteen products per lane: eight
//! `vpmaddubsw` results, two products each. The bound is `16 · 15 · 127 =
//! 30 480`, inside int16's 32 767 — the same bound the design note works out,
//! and the test `the_int16_stage_has_headroom` in this file asserts it.
//!
//! The AVX-512 kernel (`q4k8_gemm_zmm`, `q5_08_gemm_zmm`, ...) has no int16
//! stage at all: `vpdpbusd` accumulates four products per int32 lane, and the
//! scale is applied with an exact int32 multiply on a different execution unit
//! from the byte dot product. It computes the same integers and folds them the
//! same way, so a row has the same bits as on the AVX2 tier — the test
//! `the_avx512_kernel_agrees_with_the_avx2_one_bit_for_bit` asserts it at every
//! batch width.

#![cfg(target_arch = "x86_64")]
#![cfg_attr(not(feature = "fmt-kquant"), allow(dead_code))]

use crate::format::f16;
use crate::kq::{KqActs, ACT_GROUP, Q4K8, Q5K8, Q6K8};
#[cfg(feature = "fmt-legacy")]
use crate::kq::{Q5_08, Q5_0_WEIGHTS, Q8_08};
use crate::quant::QuantAct;
use std::arch::x86_64::*;

/// The rows one tile holds.
const ROWS: usize = 8;
/// The windows of a super-block: sixteen groups of eight weights per row.
const WINDOWS: usize = 16;
/// The sub-blocks of a super-block.
const SUBS: usize = 8;

/// The byte pairs the six-bit unpack reads: value `i` of a packed group lives at
/// bits `6i`, so it is the low bits of byte `6i/8` and the high bits of the byte
/// after it.
static PAIRS: [u8; 32] = {
    let mut t = [0x80u8; 32];
    let mut i = 0;
    while i < 8 {
        let k = 6 * i / 8;
        t[4 * i] = k as u8;
        t[4 * i + 1] = (k + 1) as u8;
        i += 1;
    }
    t
};

/// The shift each six-bit field of a packed group needs, after the byte pair is
/// in a 32-bit lane.
static SHIFTS: [i32; 8] = [0, 6, 4, 2, 0, 6, 4, 2];

/// The byte shuffle that takes a window's two rows out of their 128-bit lane.
///
/// The lane holds two rows' eight bytes; the shuffle brings the first four
/// bytes of each row to the front and leaves the second four behind, so the
/// four-byte groups of the eight rows end up one per 32-bit lane.
static TRANSPOSE: [u8; 32] = {
    let mut t = [0u8; 32];
    let mut lane = 0;
    while lane < 2 {
        let base = lane * 16;
        let mut k = 0;
        while k < 4 {
            t[base + k] = k as u8;
            t[base + 4 + k] = (8 + k) as u8;
            t[base + 8 + k] = (4 + k) as u8;
            t[base + 12 + k] = (12 + k) as u8;
            k += 1;
        }
        lane += 1;
    }
    t
};

/// The tile's eight rows in the kernel's lane order.
///
/// The transpose's unpack puts the first row of each half next to each other,
/// so the lanes come out in this order rather than the tile's. The scale and
/// min shuffles and the output write follow it.
const LANES: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

/// The dword permutation that puts the tile's rows in the lane order.
static LANEPERM: [i32; 8] = {
    let mut t = [0i32; 8];
    let mut k = 0;
    while k < 8 {
        t[k] = LANES[k] as i32;
        k += 1;
    }
    t
};

/// Where the repacked kernel reads an activation row's codes from.
///
/// The GEMM reads the interleaved layout — four rows side by side — and the
/// GEMV the plain per-row one. Both hold the same codes, so both give the same
/// results; only the way the four-byte groups are addressed differs.
pub trait ActSrc {
    /// The pointers to the four four-byte code groups one window pairs with:
    /// the low nibbles' two groups (the weights `8w .. 8w+4` and `8w+4 ..
    /// 8w+8`) and the high nibbles' two (the weights `8w+32 .. 8w+40`).
    ///
    /// # Safety
    ///
    /// The pointers must be valid for four bytes each.
    unsafe fn quads(&self, row: usize, sb: usize, w: usize) -> [*const u8; 4];
    /// The per-super-block scale of the row.
    fn scale(&self, row: usize, sb: usize) -> f32;
    /// The activation's sum over the sub-block `j` of the super-block.
    ///
    /// The min term of the Q4_K format: the row's six-bit mins against these
    /// sums. The sum is exact in either domain — a sub-block's sum is at most
    /// 4064, and the super-block's min term at most 2 048 256, so the int32
    /// accumulation and the float's exact-integer range agree bit for bit
    /// (`the_min_term_is_exact_in_int32_and_in_float` in this file).
    fn min_sum(&self, row: usize, sb: usize, j: usize) -> i32;

    /// The pointers to the four four-byte code groups of Q6_K's sixteen-weight
    /// run `run` (`0..16`, in the order `c·8 + 2·g + hf`).
    ///
    /// Q6_K's scale changes every sixteen weights, so its runs are half a Q4_K
    /// sub-block: four groups of four codes, in the run's own order.
    ///
    /// # Safety
    ///
    /// The pointers must be valid for four bytes each.
    unsafe fn run_quads(&self, row: usize, sb: usize, run: usize) -> [*const u8; 4];

    /// The activation's sum over Q6_K's sixteen-weight run `run`.
    ///
    /// Q6_K stores its codes with an offset of 32, applied once per run against
    /// this sum. The sum is at most 2032 in magnitude, and the run's term at
    /// most 127 · (128 016 + 32 · 2032), so it is exact in int32.
    fn sum16(&self, row: usize, sb: usize, run: usize) -> i32;

    /// The row's eight sub-block sums as four `(2p, 2p+1)` int32 pairs.
    ///
    /// `pairs[p]` holds `S[2p]` in its low 16 bits and `S[2p+1]` in its high,
    /// both as int16. One `vpdpwssd` against the row's paired mins then sums
    /// two sub-blocks per int32 lane — the same eight exact integer products
    /// the eight `vpmulld`/`vpaddd` pairs summed, at a quarter of the
    /// instructions and with no change to any bit.
    fn min_pairs(&self, row: usize, sb: usize) -> [i32; 4];

    /// Where the row's codes of super-block 0 start, at window 0's low group.
    ///
    /// A kernel that walks the super-blocks itself reads the row's base once
    /// and adds [`ActSrc::codes_stride`] per super-block and
    /// [`ActSrc::window_step`]'s displacements per window, instead of dividing
    /// the row by the group width for every window.
    ///
    /// # Safety
    ///
    /// `row` must be a row of the activation.
    unsafe fn codes_at(&self, row: usize) -> *const u8;

    /// The byte distance between two super-blocks of the row's codes.
    fn codes_stride(&self) -> usize;

    /// The `(low, high)` displacements of window `w`'s code groups from
    /// [`ActSrc::codes_at`]. Both are read as eight bytes.
    fn window_step(&self, w: usize) -> (usize, usize);

    /// The `(first, second)` eight-code displacements of Q6_K's run `run`
    /// (`0..16`, in the order `c·8 + 2·g + hf`) from [`ActSrc::codes_at`].
    ///
    /// Both are read as eight bytes; together they are the run's sixteen codes.
    fn run_step(&self, run: usize) -> (usize, usize);

    /// The row's sixteen per-16-weight sums of super-block `sb`, as eight
    /// `(2p, 2p+1)` int32 pairs — the Q6_K offset term's operands.
    ///
    /// `pairs[p]` holds `Σq[2p]` in its low 16 bits and `Σq[2p+1]` in its high,
    /// both int16. `Σq` is at most 2 032 in magnitude and the run's scale at most
    /// 127, so a `vpdpwssd` of the paired scales against a paired sum is exact.
    fn sum16_pairs(&self, row: usize, sb: usize) -> [i32; 8];
}

/// The interleaved activation: four rows side by side.
pub struct Interleaved<'a> {
    /// The buffer.
    pub acts: &'a KqActs,
}

impl ActSrc for Interleaved<'_> {
    #[inline(always)]
    unsafe fn quads(&self, row: usize, sb: usize, w: usize) -> [*const u8; 4] {
        let g = row / ACT_GROUP;
        let t = row % ACT_GROUP;
        let n_sb = self.acts.super_blocks();
        // The window's low nibbles are the weights 64·(w/4) + 8·(w%4) .. +8, and
        // its high nibbles the same 32 weights further along: the two halves of
        // a window's eight bytes are a whole sub-block apart.
        let j_lo = (w / 4) * 8 + (w % 4);
        let j_hi = j_lo + 4;
        let base = (g * n_sb + sb) * 1024;
        let lo = self.acts.q.as_ptr().add(base + j_lo * 32 + t * 8);
        let hi = self.acts.q.as_ptr().add(base + j_hi * 32 + t * 8);
        [
            lo as *const u8,
            lo.add(4) as *const u8,
            hi as *const u8,
            hi.add(4) as *const u8,
        ]
    }

    #[inline(always)]
    fn scale(&self, row: usize, sb: usize) -> f32 {
        let g = row / ACT_GROUP;
        let t = row % ACT_GROUP;
        let n_sb = self.acts.super_blocks();
        self.acts.d[(g * n_sb + sb) * ACT_GROUP + t]
    }

    #[inline(always)]
    fn min_sum(&self, row: usize, sb: usize, j: usize) -> i32 {
        let g = row / ACT_GROUP;
        let t = row % ACT_GROUP;
        let n_sb = self.acts.super_blocks();
        self.acts.bs[(g * n_sb + sb) * ACT_GROUP * 8 + t * 8 + j]
    }

    #[inline(always)]
    unsafe fn run_quads(&self, row: usize, sb: usize, run: usize) -> [*const u8; 4] {
        let g = row / ACT_GROUP;
        let t = row % ACT_GROUP;
        let n_sb = self.acts.super_blocks();
        // The run's first weight is `sb·256 + c·128 + g·32 + hf·16`, and an
        // eight-weight window holds two four-byte groups of it.
        let c = run / 8;
        let r = run % 8;
        let j0 = c * 16 + (r / 2) * 4 + (r % 2) * 2;
        let base = (g * n_sb + sb) * 1024;
        let p = self.acts.q.as_ptr().add(base);
        [
            p.add(j0 * 32 + t * 8) as *const u8,
            p.add(j0 * 32 + t * 8 + 4) as *const u8,
            p.add((j0 + 1) * 32 + t * 8) as *const u8,
            p.add((j0 + 1) * 32 + t * 8 + 4) as *const u8,
        ]
    }

    #[inline(always)]
    fn sum16(&self, row: usize, sb: usize, run: usize) -> i32 {
        let g = row / ACT_GROUP;
        let t = row % ACT_GROUP;
        let n_sb = self.acts.super_blocks();
        self.acts.bs16[(g * n_sb + sb) * ACT_GROUP * 16 + t * 16 + run]
    }

    #[inline(always)]
    fn min_pairs(&self, row: usize, sb: usize) -> [i32; 4] {
        let g = row / ACT_GROUP;
        let t = row % ACT_GROUP;
        let n_sb = self.acts.super_blocks();
        let at = (g * n_sb + sb) * ACT_GROUP * 4 + t * 4;
        let p = &self.acts.bsp[at..at + 4];
        [p[0], p[1], p[2], p[3]]
    }

    #[inline(always)]
    unsafe fn codes_at(&self, row: usize) -> *const u8 {
        let g = row / ACT_GROUP;
        let t = row % ACT_GROUP;
        let n_sb = self.acts.super_blocks();
        self.acts.q.as_ptr().add(g * n_sb * 1024 + t * 8) as *const u8
    }

    #[inline(always)]
    fn codes_stride(&self) -> usize {
        1024
    }

    #[inline(always)]
    fn window_step(&self, w: usize) -> (usize, usize) {
        // The window's low nibbles are the weights 64·(w/4) + 8·(w%4) .. +8 —
        // super-block entries 8·(w/4) + w%4 — and its high nibbles the same 32
        // weights further along: the two halves are four entries apart.
        let lo = ((w / 4) * 8 + (w % 4)) * 32;
        (lo, lo + 4 * 32)
    }

    #[inline(always)]
    fn run_step(&self, run: usize) -> (usize, usize) {
        let c = run / 8;
        let r = run % 8;
        let j0 = c * 16 + (r / 2) * 4 + (r % 2) * 2;
        (j0 * 32, (j0 + 1) * 32)
    }

    #[inline(always)]
    fn sum16_pairs(&self, row: usize, sb: usize) -> [i32; 8] {
        let g = row / ACT_GROUP;
        let t = row % ACT_GROUP;
        let n_sb = self.acts.super_blocks();
        let at = (g * n_sb + sb) * ACT_GROUP * 16 + t * 16;
        let mut out = [0i32; 8];
        unsafe {
            let v = _mm512_loadu_si512(self.acts.bs16.as_ptr().add(at) as *const __m512i);
            // Sixteen int32 in, sixteen int16 out: eight `(2p, 2p+1)` pairs.
            _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, _mm512_cvtepi32_epi16(v));
        }
        out
    }
}

/// The plain per-row activation: one row at a time.
pub struct Plain<'a> {
    /// The rows.
    pub acts: &'a [QuantAct],
}

impl ActSrc for Plain<'_> {
    #[inline(always)]
    unsafe fn quads(&self, row: usize, sb: usize, w: usize) -> [*const u8; 4] {
        // The window's low nibbles are the weights 64·(w/4) + 8·(w%4) .. +8, and
        // its high nibbles the same 32 weights further along.
        let lo = sb * 256 + (w / 4) * 64 + (w % 4) * 8;
        let hi = lo + 32;
        let p = self.acts[row].qk.as_ptr();
        [
            p.add(lo) as *const u8,
            p.add(lo + 4) as *const u8,
            p.add(hi) as *const u8,
            p.add(hi + 4) as *const u8,
        ]
    }

    #[inline(always)]
    fn scale(&self, row: usize, sb: usize) -> f32 {
        self.acts[row].dk[sb]
    }

    #[inline(always)]
    fn min_sum(&self, row: usize, sb: usize, j: usize) -> i32 {
        // The per-16 run sums, added into the sub-block's sum.
        let rs = &self.acts[row].bsums[sb * 16..sb * 16 + 16];
        rs[2 * j] as i32 + rs[2 * j + 1] as i32
    }

    #[inline(always)]
    unsafe fn run_quads(&self, row: usize, sb: usize, run: usize) -> [*const u8; 4] {
        let c = run / 8;
        let r = run % 8;
        let o = sb * 256 + c * 128 + (r / 2) * 32 + (r % 2) * 16;
        let p = self.acts[row].qk.as_ptr();
        [
            p.add(o) as *const u8,
            p.add(o + 4) as *const u8,
            p.add(o + 8) as *const u8,
            p.add(o + 12) as *const u8,
        ]
    }

    #[inline(always)]
    fn sum16(&self, row: usize, sb: usize, run: usize) -> i32 {
        self.acts[row].bsums[sb * 16 + run] as i32
    }

    #[inline(always)]
    fn min_pairs(&self, row: usize, sb: usize) -> [i32; 4] {
        // The per-16 run sums *are* the pairs: two of them make one sub-block's
        // sum, and `vpmaddwd` adds each pair exactly. `vpackssdw` then leaves
        // the four `(2p, 2p+1)` pairs one per 32-bit lane.
        let rs = &self.acts[row].bsums[sb * 16..sb * 16 + 16];
        let mut out = [0i32; 4];
        unsafe {
            let ones = _mm_set1_epi16(1);
            let a = _mm_madd_epi16(_mm_loadu_si128(rs.as_ptr() as *const __m128i), ones);
            let b = _mm_madd_epi16(_mm_loadu_si128(rs.as_ptr().add(8) as *const __m128i), ones);
            _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, _mm_packs_epi32(a, b));
        }
        out
    }

    #[inline(always)]
    unsafe fn codes_at(&self, row: usize) -> *const u8 {
        self.acts[row].qk.as_ptr() as *const u8
    }

    #[inline(always)]
    fn codes_stride(&self) -> usize {
        256
    }

    #[inline(always)]
    fn window_step(&self, w: usize) -> (usize, usize) {
        let lo = (w / 4) * 64 + (w % 4) * 8;
        (lo, lo + 32)
    }

    #[inline(always)]
    fn run_step(&self, run: usize) -> (usize, usize) {
        let o = (run / 8) * 128 + ((run % 8) / 2) * 32 + (run % 2) * 16;
        (o, o + 8)
    }

    #[inline(always)]
    fn sum16_pairs(&self, row: usize, sb: usize) -> [i32; 8] {
        // The per-16 run sums *are* the pairs: a plain load of sixteen int16.
        let mut out = [0i32; 8];
        unsafe {
            _mm256_storeu_si256(
                out.as_mut_ptr() as *mut __m256i,
                _mm256_loadu_si256(self.acts[row].bsums.as_ptr().add(sb * 16) as *const __m256i),
            );
        }
        out
    }
}

/// The four bytes at `p`, broadcast to the whole register.
///
/// The activation operand of a `vpmaddubsw`: one four-byte group of the
/// activation, repeated eight times so that it lines up with the eight rows of
/// the weight operand.
#[inline(always)]
unsafe fn bcast4(p: *const u8) -> __m256i {
    _mm256_set1_epi32(std::ptr::read_unaligned(p as *const i32))
}

/// The rows' codes of one window, in the two four-byte groups the window's
/// eight bytes split into.
///
/// The first vector holds the rows' first four bytes (the weights `8w .. w+4`),
/// the second their last four (the weights `8w+4 .. 8w+8`).
#[inline(always)]
unsafe fn window_groups(qs: *const u8, w: usize) -> (__m256i, __m256i) {
    // The window's eight rows sit side by side: rows 0..3 in the first 32
    // bytes, rows 4..7 in the next.
    let a = _mm256_loadu_si256(qs.add(w * 64) as *const __m256i);
    let b = _mm256_loadu_si256(qs.add(w * 64 + 32) as *const __m256i);
    let ctl = _mm256_loadu_si256(TRANSPOSE.as_ptr() as *const __m256i);
    let lo = _mm256_shuffle_epi8(a, ctl);
    let hi = _mm256_shuffle_epi8(b, ctl);
    // The two halves' rows have to be interleaved: the unpack puts the first
    // row of each half next to each other, which is the lane order.
    // The lane selectors: the low lane's source and the high lane's, each
    // 0 = the first operand's low lane, 1 = its high lane, 2 = the second
    // operand's low lane, 3 = its high lane.
    let x = _mm256_permute2x128_si256(lo, hi, 0x10);
    let y = _mm256_permute2x128_si256(lo, hi, 0x32);
    (_mm256_unpacklo_epi32(x, y), _mm256_unpackhi_epi32(x, y))
}

/// The eight six-bit values packed into the six bytes at `p`, one per 32-bit
/// lane, in the order the bytes hold them.
///
/// The value `i` sits at bits `6i`, so it is the low bits of byte `6i/8`
/// shifted down by `6i % 8`, with the next byte supplying what shifts in. A
/// byte-pair gather puts both source bytes in each 32-bit lane, one variable
/// shift extracts the field, and the mask drops the neighbours.
#[inline(always)]
unsafe fn unpack6(p: *const u8) -> __m256i {
    let src = _mm256_broadcastsi128_si256(_mm_loadu_si128(p as *const __m128i));
    let pairs = _mm256_shuffle_epi8(src, _mm256_loadu_si256(PAIRS.as_ptr() as *const __m256i));
    let v = _mm256_srlv_epi32(pairs, _mm256_loadu_si256(SHIFTS.as_ptr() as *const __m256i));
    _mm256_and_si256(v, _mm256_set1_epi32(63))
}

/// The eight rows' six-bit scales and mins of a whole tile, in the lane order.
///
/// The store keeps them packed — a tile is then the size of the file's own
/// bytes, which is what a decode step streams — so the kernel undoes the packing
/// once per super-block, before its windows: `sv[j]` is sub-block `j`'s scale
/// for the eight rows, each twice (the scale madd gives one lane per row), and
/// `mv[j]` is its eight mins as int32.
#[inline(always)]
unsafe fn unpack_scales(t: *const u8) -> ([__m256i; SUBS], [__m256i; SUBS]) {
    let lane = _mm256_loadu_si256(LANEPERM.as_ptr() as *const __m256i);
    let mut sv = [_mm256_setzero_si256(); SUBS];
    let mut mv = [_mm256_setzero_si256(); SUBS];
    for j in 0..SUBS {
        let at = t.add(crate::kq::q4_scm() + j * crate::kq::Q4_SCM_STRIDE);
        let sc = _mm256_permutevar8x32_epi32(unpack6(at), lane);
        let m = _mm256_permutevar8x32_epi32(unpack6(at.add(6)), lane);
        // Each row's scale twice, in the two 16-bit lanes of its accumulator lane.
        let p = _mm256_packs_epi32(sc, sc);
        sv[j] = _mm256_unpacklo_epi16(p, p);
        mv[j] = m;
    }
    (sv, mv)
}

/// The float fold of one super-block: `x = d·S − dmin·M`, `acc += x·dk`.
///
/// The same expression the ordinary Q4_K kernel folds (`simd.rs`'s `q4k_fold`),
/// so the two paths compute the same real number.
#[inline(always)]
unsafe fn fold(
    acc: __m256,
    sumi: __m256i,
    minterm: __m256,
    dv: __m256,
    dminv: __m256,
    dk: f32,
) -> __m256 {
    let x = _mm256_fnmadd_ps(dminv, minterm, _mm256_mul_ps(dv, _mm256_cvtepi32_ps(sumi)));
    _mm256_fmadd_ps(x, _mm256_set1_ps(dk), acc)
}

/// The most activation rows one pass over a tile decodes its weights for.
///
/// The activation side of the kernel is four rows per interleaved group and the
/// weight side is eight output rows, so eight activation rows (two groups) are
/// the widest block whose per-row state — one integer sum and one float
/// accumulator, two registers — still leaves room for the decoded window and
/// the scale/min vectors. Sixteen rows would need thirty-two accumulator
/// registers against the sixteen an AVX2 core has. Eight halves the number of
/// times a tile's weights are decoded per prefill pass, which is the decode the
/// four-row block repeated once per group.
const MAX_GROUP_ROWS: usize = 2 * ACT_GROUP;

/// The scale and min vectors of one super-block, in the kernel's lane order.
#[inline(always)]
unsafe fn q4k8_scale(
    t: *const u8,
    lane: __m256i,
) -> (__m256, __m256, [__m256i; SUBS], [__m256i; SUBS]) {
    // The scales and the mins come in the tile's row order; the fold wants
    // the lane order.
    let dv = _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(
        _mm256_castps_si256(_mm256_cvtph_ps(_mm_loadu_si128(
            t.add(crate::kq::q4_d()) as *const __m128i
        ))),
        lane,
    ));
    let dminv = _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(
        _mm256_castps_si256(_mm256_cvtph_ps(_mm_loadu_si128(
            t.add(crate::kq::q4_dmin()) as *const __m128i,
        ))),
        lane,
    ));
    let (sv, mv) = unpack_scales(t);
    (dv, dminv, sv, mv)
}

/// The mins packed into the even 16-bit lanes, zeros in the odd, so the min term
/// is one `vpmaddwd` per sub-block per row instead of a 32-bit multiply.
///
/// Only the sixteen-row block builds these: a decode row would spend more on
/// packing them than the multiply they save.
#[inline(always)]
unsafe fn q4k8_mins16(mv: &[__m256i; SUBS]) -> [__m256i; SUBS] {
    let zero = _mm256_setzero_si256();
    let mut mv16 = [_mm256_setzero_si256(); SUBS];
    for j in 0..SUBS {
        // `packs` puts the eight mins in both halves of each 128-bit lane; the
        // unpack then leaves each min in an even 16-bit lane.
        let p = _mm256_packs_epi32(mv[j], mv[j]);
        mv16[j] = _mm256_unpacklo_epi16(p, zero);
    }
    mv16
}

/// A window's four code vectors: its low nibbles in two four-byte groups and
/// its high nibbles in the same two.
type WindowCodes = (__m256i, __m256i, __m256i, __m256i);

/// Where a super-block's window codes come from.
///
/// The GEMV decodes a window just before using it; the sixteen-row GEMM decodes
/// the whole super-block once and hands the same vectors to both row groups.
trait CodeSrc {
    /// # Safety
    ///
    /// `w` must be a window of the super-block the source was built for.
    unsafe fn window(&self, w: usize) -> WindowCodes;
}

/// The window decode, done on demand: two loads and the nibble masks.
struct InlineCodes {
    t: *const u8,
}

impl CodeSrc for InlineCodes {
    #[inline(always)]
    unsafe fn window(&self, w: usize) -> WindowCodes {
        let lownib = _mm256_set1_epi8(0x0F);
        let (g0, g1) = window_groups(self.t.add(crate::kq::q4_qs()), w);
        (
            _mm256_and_si256(g0, lownib),
            _mm256_and_si256(g1, lownib),
            _mm256_and_si256(_mm256_srli_epi16(g0, 4), lownib),
            _mm256_and_si256(_mm256_srli_epi16(g1, 4), lownib),
        )
    }
}

/// The sixteen windows of a super-block's codes, decoded once.
#[inline(always)]
unsafe fn q4k8_codes(t: *const u8) -> [WindowCodes; WINDOWS] {
    let src = InlineCodes { t };
    let mut codes = [(
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
    ); WINDOWS];
    for w in 0..WINDOWS {
        codes[w] = src.window(w);
    }
    codes
}

/// The codes [`q4k8_codes`] decoded.
struct DecodedCodes<'a> {
    codes: &'a [WindowCodes; WINDOWS],
}

impl CodeSrc for DecodedCodes<'_> {
    #[inline(always)]
    unsafe fn window(&self, w: usize) -> WindowCodes {
        self.codes[w]
    }
}

/// One super-block of a tile against `N` activation rows, folded into `facc`.
///
/// The window and scale work does not change with the batch or with where the
/// codes come from: the sixteen-row block hands the same `codes` to both row
/// groups, the GEMV and the narrow groups decode each window in place.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn q4k8_sb<C: CodeSrc, S: ActSrc, const N: usize>(
    codes: &C,
    sb: usize,
    src: &S,
    row0: usize,
    dv: __m256,
    dminv: __m256,
    sv: &[__m256i; SUBS],
    mv: &[__m256i; SUBS],
    facc: &mut [__m256; N],
) {
    let mut sumi = [_mm256_setzero_si256(); N];
    // A window's low nibbles are the weights of sub-block 2g and its high
    // nibbles sub-block 2g+1, so one decode of the window feeds both. The
    // weights of a super-block are unpacked once, not once per sub-block.
    for g in 0..WINDOWS / 4 {
        let mut lo16 = [_mm256_setzero_si256(); N];
        let mut hi16 = [_mm256_setzero_si256(); N];
        for k in 0..4 {
            let w = g * 4 + k;
            let (vlo0, vlo1, vhi0, vhi1) = codes.window(w);
            for u in 0..N {
                let q = src.quads(row0 + u, sb, w);
                let (x1, x2) = (bcast4(q[0]), bcast4(q[1]));
                let (y1, y2) = (bcast4(q[2]), bcast4(q[3]));
                // Two `vpmaddubsw` per nibble half: one for each four-byte
                // group of the window. Their int16 lanes are the rows' two
                // products each, the rows in the lanes' order. Eight
                // `vpmaddubsw` reach one lane before the scale madd, which is
                // the int16 headroom the test below pins.
                let p = _mm256_add_epi16(
                    _mm256_maddubs_epi16(vlo0, x1),
                    _mm256_maddubs_epi16(vlo1, x2),
                );
                lo16[u] = _mm256_add_epi16(lo16[u], p);
                let p = _mm256_add_epi16(
                    _mm256_maddubs_epi16(vhi0, y1),
                    _mm256_maddubs_epi16(vhi1, y2),
                );
                hi16[u] = _mm256_add_epi16(hi16[u], p);
            }
        }
        // The scale madd: the int16 sums become the int32 sums of the
        // super-block, one lane per row.
        let (svlo, svhi) = (sv[2 * g], sv[2 * g + 1]);
        for u in 0..N {
            sumi[u] = _mm256_add_epi32(sumi[u], _mm256_madd_epi16(svlo, lo16[u]));
            sumi[u] = _mm256_add_epi32(sumi[u], _mm256_madd_epi16(svhi, hi16[u]));
        }
    }
    // The min term: the rows' six-bit mins against the activation's
    // per-sub-block sums. Every product is at most 63 · 4064, and every
    // partial sum at most 2 048 256, so all of them are integers the f32
    // can hold exactly, and the int32 accumulation and the float chain
    // round to the same bits.
    for u in 0..N {
        let mut mt = _mm256_setzero_si256();
        for j in 0..SUBS {
            mt = _mm256_add_epi32(
                mt,
                _mm256_mullo_epi32(mv[j], _mm256_set1_epi32(src.min_sum(row0 + u, sb, j))),
            );
        }
        facc[u] = fold(
            facc[u],
            sumi[u],
            _mm256_cvtepi32_ps(mt),
            dv,
            dminv,
            src.scale(row0 + u, sb),
        );
    }
}

/// The eight lanes are the eight output rows, in the lane order.
#[inline(always)]
unsafe fn q4k8_write<const N: usize>(facc: &[__m256; N], nvalid: usize, out: &mut [f32]) {
    let mut lane = [0f32; ROWS];
    for u in 0..nvalid {
        _mm256_storeu_ps(lane.as_mut_ptr(), facc[u]);
        for k in 0..ROWS {
            out[u * ROWS + LANES[k]] = lane[k];
        }
    }
}

/// Eight output rows of a repacked Q4_K tile against `N` activation rows.
///
/// The tile is `n_sb` super-blocks of eight rows; `out` receives
/// `out[b · 8 + r]` for the rows `0 .. nvalid` of the group whose first row is
/// `row0` of the activation.
///
/// `N` is a const generic rather than a parameter so that the activation loop
/// unrolls: with a runtime bound the compiler kept the loop rolled and branched
/// on the parity of the sub-block inside it (measured: the single-row GEMV cost
/// more than the row-at-a-time kernel it replaced). The rows are independent —
/// row `b`'s float chain does not involve any other row — so the instantiations
/// compute the same bits as each other.
///
/// # Safety
///
/// The caller must have checked that the CPU has AVX2, FMA and F16C. The tile
/// must hold `n_sb` tiles, and the activation must carry the per-256 layout.
/// Rows past the activation's own count must be readable (the interleaved buffer
/// pads a group with zero codes); the GEMM only ever asks for them with `N`
/// covering a padded group, whose results are discarded.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4k8_group<S: ActSrc, const N: usize>(
    tile: &[u8],
    n_sb: usize,
    src: &S,
    row0: usize,
    nvalid: usize,
    out: &mut [f32],
) {
    assert!(
        (1..=MAX_GROUP_ROWS).contains(&N),
        "one to eight activation rows"
    );
    assert!(nvalid > 0 && nvalid <= N, "the valid rows fit the group");
    assert!(
        out.len() >= nvalid * ROWS,
        "the output holds eight rows per row"
    );
    let lane = _mm256_loadu_si256(LANEPERM.as_ptr() as *const __m256i);
    let mut facc = [_mm256_setzero_ps(); N];
    for sb in 0..n_sb {
        let t = tile.as_ptr().add(sb * Q4K8::SIZE);
        let (dv, dminv, sv, mv) = q4k8_scale(t, lane);
        let codes = InlineCodes { t };
        q4k8_sb(&codes, sb, src, row0, dv, dminv, &sv, &mv, &mut facc);
    }
    q4k8_write(&facc, nvalid, &mut out[row0 * ROWS..]);
}

/// Sixteen output rows (two groups of eight) of a repacked Q4_K tile against
/// sixteen activation rows.
///
/// The prefill case: a prompt chunk is sixteen rows, and the two groups share
/// the super-block's scale and min unpack. The per-row arithmetic is
/// `q4k8_group`'s exactly — the seconds group's `row0` is just eight rows on —
/// so every row's bits are what the one-group kernel gives it.
///
/// # Safety
///
/// As [`q4k8_group`], with `nvalid <= 16`.
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4k8_pair<S: ActSrc>(
    tile: &[u8],
    n_sb: usize,
    src: &S,
    row0: usize,
    nvalid: usize,
    out: &mut [f32],
) {
    assert!(
        (9..=16).contains(&nvalid),
        "a pair covers nine to sixteen rows"
    );
    assert!(
        out.len() >= nvalid * ROWS,
        "the output holds eight rows per row"
    );
    let lane = _mm256_loadu_si256(LANEPERM.as_ptr() as *const __m256i);
    let mut fa = [_mm256_setzero_ps(); 8];
    let mut fb = [_mm256_setzero_ps(); 8];
    for sb in 0..n_sb {
        let t = tile.as_ptr().add(sb * Q4K8::SIZE);
        let (dv, dminv, sv, mv) = q4k8_scale(t, lane);
        let mv16 = q4k8_mins16(&mv);
        let decoded = q4k8_codes(t);
        let codes = DecodedCodes { codes: &decoded };
        q4k8_sb(&codes, sb, src, row0, dv, dminv, &sv, &mv16, &mut fa);
        q4k8_sb(&codes, sb, src, row0 + 8, dv, dminv, &sv, &mv16, &mut fb);
    }
    q4k8_write(&fa, nvalid.min(8), out);
    q4k8_write(&fb, nvalid - 8, &mut out[8 * ROWS..]);
}

/// Eight output rows of a repacked Q4_K tile against a batch of activations.
///
/// The interleaved activation carries four rows at a time, so the batch is
/// walked in groups of four; a group with fewer rows left is padded with zero
/// codes, whose results are discarded.
///
/// # Safety
///
/// The caller must have checked that the CPU has AVX2, FMA and F16C.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn q4k8_gemm(tile: &[u8], n_sb: usize, acts: &KqActs, nb: usize, out: &mut [f32]) {
    assert!(nb <= acts.rows, "more activations than the buffer holds");
    assert!(
        out.len() >= nb * ROWS,
        "the output holds fewer than eight rows per activation"
    );
    let src = Interleaved { acts };
    let stride = MAX_GROUP_ROWS;
    // A prompt chunk is sixteen rows: one pass per tile for both groups.
    let mut b0 = 0;
    while nb - b0 >= 2 * stride {
        q4k8_pair(tile, n_sb, &src, b0, 2 * stride, &mut out[b0 * ROWS..]);
        b0 += 2 * stride;
    }
    // The batch's groups, not the buffer's: a caller may pass a narrower `nb`
    // than the interleaved buffer holds.
    let groups = (nb - b0).div_ceil(stride);
    for g in 0..groups {
        let b0 = b0 + g * stride;
        let n = (nb - b0).min(stride);
        // A group of eight rows (two interleaved groups) is the common case; the
        // last group of a batch whose width is not a multiple of eight is narrow.
        match n {
            8 => q4k8_group::<_, 8>(tile, n_sb, &src, b0, n, out),
            7 => q4k8_group::<_, 7>(tile, n_sb, &src, b0, n, out),
            6 => q4k8_group::<_, 6>(tile, n_sb, &src, b0, n, out),
            5 => q4k8_group::<_, 5>(tile, n_sb, &src, b0, n, out),
            4 => q4k8_group::<_, 4>(tile, n_sb, &src, b0, n, out),
            3 => q4k8_group::<_, 3>(tile, n_sb, &src, b0, n, out),
            2 => q4k8_group::<_, 2>(tile, n_sb, &src, b0, n, out),
            1 => q4k8_group::<_, 1>(tile, n_sb, &src, b0, n, out),
            0 => break,
            _ => unreachable!("a group holds eight activation rows"),
        }
    }
}

/// Eight output rows of a repacked Q4_K tile against one to three activations.
///
/// The decode path: the activation is read in the plain per-row layout, one row
/// at a time, and the result is the same as the batched path's.
///
/// # Safety
///
/// The caller must have checked that the CPU has AVX2, FMA and F16C.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn q4k8_gemv(tile: &[u8], n_sb: usize, acts: &[QuantAct], nb: usize, out: &mut [f32]) {
    assert!((1..=3).contains(&nb), "the GEMV takes one to three rows");
    assert!(
        out.len() >= nb * ROWS,
        "the output holds fewer than eight rows per activation"
    );
    // The rows together: the weight side is then unpacked once for all of them.
    let src = Plain { acts };
    match nb {
        1 => q4k8_group::<_, 1>(tile, n_sb, &src, 0, nb, out),
        2 => q4k8_group::<_, 2>(tile, n_sb, &src, 0, nb, out),
        _ => q4k8_group::<_, 3>(tile, n_sb, &src, 0, nb, out),
    }
}

// ---------------------------------------------------------------------------
// The repacked Q6_K kernel (S4.9i): the same eight-row tiles, six-bit codes
// ---------------------------------------------------------------------------
//
// Q6_K is Q4_K's shape with two differences that decide the kernel: the code is
// six bits wide (0..63) and the scale changes every sixteen weights. The int16
// stage therefore holds only four products per lane — two `vpmaddubsw` — before
// the scale madd widens it to int32: 4 · 63 · 127 = 32 004, inside int16's
// 32 767; eight products would be 128 016 and wrap. The unsigned offset of 32 is
// applied once per sixteen-weight run against the activation's per-16 sum, in
// int32, exactly as `wide_q6_k` and `dot_q6k8_ref` do.

/// The eight rows' scale of run `run`, sign-extended and duplicated in the two
/// 16-bit lanes of each row's int32 lane, in the kernel's lane order.
#[inline(always)]
unsafe fn q6k8_scale(t: *const u8, run: usize, lane: __m256i) -> __m256i {
    let raw = _mm_loadl_epi64(t.add(crate::kq::q6_sc() + run * 8) as *const __m128i);
    let v = _mm256_permutevar8x32_epi32(_mm256_cvtepi8_epi32(raw), lane);
    // Each row's scale twice, in the two 16-bit lanes of its accumulator lane.
    let p = _mm256_packs_epi32(v, v);
    _mm256_unpacklo_epi16(p, p)
}

/// One four-byte group of a Q6_K run's codes: the nibble half `high` of `ql`
/// OR'd with the two high bits `shift` (2·g) of `qh`, moved into bits 4..6.
#[inline(always)]
unsafe fn q6k_codes(
    ql: __m256i,
    qh: __m256i,
    high: bool,
    g: usize,
    lownib: __m256i,
    three: __m256i,
) -> __m256i {
    let nib = if high {
        _mm256_and_si256(_mm256_srli_epi16(ql, 4), lownib)
    } else {
        _mm256_and_si256(ql, lownib)
    };
    // The shift is an immediate: `_mm256_srli_epi16` takes a constant.
    let bits = match g {
        0 => _mm256_srli_epi16(qh, 0),
        1 => _mm256_srli_epi16(qh, 2),
        2 => _mm256_srli_epi16(qh, 4),
        _ => _mm256_srli_epi16(qh, 6),
    };
    let bits = _mm256_slli_epi16(_mm256_and_si256(bits, three), 4);
    _mm256_or_si256(nib, bits)
}

/// One super-block of a repacked Q6_K tile against `N` activation rows, folded
/// onto `facc`.
///
/// The scale and the offset are per sixteen-weight run, so the run is the unit:
/// four `vpmaddubsw` (sixteen products, four per int16 lane) go through the
/// run's scale madd into int32, and the run's offset term is accumulated
/// separately as `scale · Σq` and shifted by 32 once per super-block.
#[inline(always)]
unsafe fn q6k8_sb<S: ActSrc, const N: usize>(
    t: *const u8,
    sb: usize,
    src: &S,
    row0: usize,
    lane: __m256i,
    dv: __m256,
    facc: &mut [__m256; N],
) {
    let lownib = _mm256_set1_epi8(0x0F);
    let three = _mm256_set1_epi8(0x03);
    let low16 = _mm256_set1_epi32(0xFFFF);
    let mut sumi = [_mm256_setzero_si256(); N];
    let mut bias = [_mm256_setzero_si256(); N];
    let ql = t.add(crate::kq::q6_ql());
    let qh = t.add(crate::kq::q6_qh());
    for run in 0..16 {
        let c = run / 8;
        let r = run % 8;
        let g = r / 2;
        let hf = r % 2;
        // The run's two ql windows are the nibble half's; the two qh windows
        // hold all four groups' high bits, so one load serves each pair.
        let w0 = c * 8 + (if g % 2 == 0 { 0 } else { 4 }) + 2 * hf;
        let h0 = c * 4 + 2 * hf;
        let (a0, a1) = window_groups(ql, w0);
        let (b0, b1) = window_groups(ql, w0 + 1);
        let (p0, p1) = window_groups(qh, h0);
        let (q0, q1) = window_groups(qh, h0 + 1);
        let high = g >= 2;
        let codes = [
            q6k_codes(a0, p0, high, g, lownib, three),
            q6k_codes(a1, p1, high, g, lownib, three),
            q6k_codes(b0, q0, high, g, lownib, three),
            q6k_codes(b1, q1, high, g, lownib, three),
        ];
        let scv = q6k8_scale(t, run, lane);
        for u in 0..N {
            let a = src.run_quads(row0 + u, sb, run);
            // Two `vpmaddubsw` per scale madd: four products per int16 lane,
            // 4 · 63 · 127 = 32 004 — the Q6_K bound. Eight would be 128 016
            // and would wrap.
            let p01 = _mm256_add_epi16(
                _mm256_maddubs_epi16(codes[0], bcast4(a[0])),
                _mm256_maddubs_epi16(codes[1], bcast4(a[1])),
            );
            sumi[u] = _mm256_add_epi32(sumi[u], _mm256_madd_epi16(p01, scv));
            let p23 = _mm256_add_epi16(
                _mm256_maddubs_epi16(codes[2], bcast4(a[2])),
                _mm256_maddubs_epi16(codes[3], bcast4(a[3])),
            );
            sumi[u] = _mm256_add_epi32(sumi[u], _mm256_madd_epi16(p23, scv));
            // The offset term: scale · Σq, accumulated in int32 and shifted by
            // 32 once, after the super-block. Σq fits i16 (2032), the scale
            // i16, so the madd is exact.
            let bs = src.sum16(row0 + u, sb, run);
            let b16 = _mm256_and_si256(_mm256_set1_epi32(bs), low16);
            bias[u] = _mm256_add_epi32(bias[u], _mm256_madd_epi16(scv, b16));
        }
    }
    for u in 0..N {
        let x = _mm256_sub_epi32(sumi[u], _mm256_slli_epi32(bias[u], 5));
        // `dot_q6k8_ref`'s fold, in its order: (d · dk) · sum, then an add.
        let x = _mm256_mul_ps(
            _mm256_mul_ps(dv, _mm256_set1_ps(src.scale(row0 + u, sb))),
            _mm256_cvtepi32_ps(x),
        );
        facc[u] = _mm256_add_ps(facc[u], x);
    }
}

/// Eight output rows of a repacked Q6_K tile against `N` activation rows.
///
/// # Safety
///
/// The caller must have checked that the CPU has AVX2, FMA and F16C. The tile
/// must hold `n_sb` tiles, and the activation must carry the per-256 layout.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q6k8_group<S: ActSrc, const N: usize>(
    tile: &[u8],
    n_sb: usize,
    src: &S,
    row0: usize,
    nvalid: usize,
    out: &mut [f32],
) {
    assert!(
        (1..=MAX_GROUP_ROWS).contains(&N),
        "one to eight activation rows"
    );
    assert!(nvalid > 0 && nvalid <= N, "the valid rows fit the group");
    assert!(
        out.len() >= nvalid * ROWS,
        "the output holds eight rows per row"
    );
    let lane = _mm256_loadu_si256(LANEPERM.as_ptr() as *const __m256i);
    let mut facc = [_mm256_setzero_ps(); N];
    for sb in 0..n_sb {
        let t = tile.as_ptr().add(sb * Q6K8::SIZE);
        let dv = _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(
            _mm256_castps_si256(_mm256_cvtph_ps(_mm_loadu_si128(
                t.add(crate::kq::q6_d()) as *const __m128i
            ))),
            lane,
        ));
        q6k8_sb(t, sb, src, row0, lane, dv, &mut facc);
    }
    q4k8_write(&facc, nvalid, &mut out[row0 * ROWS..]);
}

/// Eight output rows of a repacked Q6_K tile against a batch of activations.
///
/// # Safety
///
/// The caller must have checked that the CPU has AVX2, FMA and F16C.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn q6k8_gemm(tile: &[u8], n_sb: usize, acts: &KqActs, nb: usize, out: &mut [f32]) {
    assert!(nb <= acts.rows, "more activations than the buffer holds");
    assert!(
        out.len() >= nb * ROWS,
        "the output holds fewer than eight rows per activation"
    );
    let src = Interleaved { acts };
    let groups = nb.div_ceil(MAX_GROUP_ROWS);
    for g in 0..groups {
        let b0 = g * MAX_GROUP_ROWS;
        let n = (nb - b0).min(MAX_GROUP_ROWS);
        match n {
            8 => q6k8_group::<_, 8>(tile, n_sb, &src, b0, n, out),
            7 => q6k8_group::<_, 7>(tile, n_sb, &src, b0, n, out),
            6 => q6k8_group::<_, 6>(tile, n_sb, &src, b0, n, out),
            5 => q6k8_group::<_, 5>(tile, n_sb, &src, b0, n, out),
            4 => q6k8_group::<_, 4>(tile, n_sb, &src, b0, n, out),
            3 => q6k8_group::<_, 3>(tile, n_sb, &src, b0, n, out),
            2 => q6k8_group::<_, 2>(tile, n_sb, &src, b0, n, out),
            1 => q6k8_group::<_, 1>(tile, n_sb, &src, b0, n, out),
            0 => break,
            _ => unreachable!("a group holds eight activation rows"),
        }
    }
}

/// Eight output rows of a repacked Q6_K tile against one to three activations.
///
/// The decode path. It reads the tile's windows raw — four rows' eight bytes side by
/// side — and broadcasts the activation's eight codes, so one `vpmaddubsw` covers
/// four output rows × eight weights without the GEMM's transpose. The integer sums
/// and the fold are the GEMM's, so the bits are identical.
///
/// # Safety
///
/// The caller must have checked that the CPU has AVX2, FMA and F16C.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn q6k8_gemv(tile: &[u8], n_sb: usize, acts: &[QuantAct], nb: usize, out: &mut [f32]) {
    assert!((1..=3).contains(&nb), "the GEMV takes one to three rows");
    assert!(
        out.len() >= nb * ROWS,
        "the output holds fewer than eight rows per activation"
    );
    match nb {
        1 => q6k8_gemv_raw::<1>(tile, n_sb, acts, out),
        2 => q6k8_gemv_raw::<2>(tile, n_sb, acts, out),
        _ => q6k8_gemv_raw::<3>(tile, n_sb, acts, out),
    }
}

/// The eight bytes at `p`, broadcast to the whole register.
#[inline(always)]
unsafe fn bcast8_256(p: *const u8) -> __m256i {
    _mm256_set1_epi64x((p as *const i64).read_unaligned())
}

/// The even int32 lanes of `v + swap_adjacent(v)`, in the low four lanes: the
/// exact sum of each row's two partials.
static PAIR_EVEN: [i32; 8] = [0, 2, 4, 6, 0, 0, 0, 0];

#[inline(always)]
unsafe fn pair_sum4(v: __m256i) -> __m128i {
    let s = _mm256_add_epi32(v, _mm256_shuffle_epi32(v, 0xB1));
    let p =
        _mm256_permutevar8x32_epi32(s, _mm256_loadu_si256(PAIR_EVEN.as_ptr() as *const __m256i));
    _mm256_castsi256_si128(p)
}

/// The two halves of a raw Q6_K window's codes, each four rows × eight weights.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn q6k_raw_window(
    ql: *const u8,
    qh: *const u8,
    w: usize,
    h: usize,
    high: bool,
    g: usize,
    lownib: __m256i,
    three: __m256i,
) -> (__m256i, __m256i) {
    let a = _mm256_loadu_si256(ql.add(w * 64) as *const __m256i);
    let b = _mm256_loadu_si256(ql.add(w * 64 + 32) as *const __m256i);
    let p = _mm256_loadu_si256(qh.add(h * 64) as *const __m256i);
    let q = _mm256_loadu_si256(qh.add(h * 64 + 32) as *const __m256i);
    (
        q6k_codes(a, p, high, g, lownib, three),
        q6k_codes(b, q, high, g, lownib, three),
    )
}

/// Eight output rows of a repacked Q6_K tile against `N` activations, decoded
/// raw (no transpose).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q6k8_gemv_raw<const N: usize>(
    tile: &[u8],
    n_sb: usize,
    acts: &[QuantAct],
    out: &mut [f32],
) {
    assert!((1..=N).contains(&acts.len()));
    let ones = _mm256_set1_epi16(1);
    let lownib = _mm256_set1_epi8(0x0F);
    let three = _mm256_set1_epi8(0x03);
    let mut facc = [_mm256_setzero_ps(); N];
    for sb in 0..n_sb {
        let t = tile.as_ptr().add(sb * Q6K8::SIZE);
        let ql = t.add(crate::kq::q6_ql());
        let qh = t.add(crate::kq::q6_qh());
        let dv = _mm256_cvtph_ps(_mm_loadu_si128(t.add(crate::kq::q6_d()) as *const __m128i));
        let mut sumi = [_mm256_setzero_si256(); N];
        for run in 0..16 {
            let c = run / 8;
            let r = run % 8;
            let g = r / 2;
            let hf = r % 2;
            let high = g >= 2;
            let w0 = c * 8 + (if g % 2 == 0 { 0 } else { 4 }) + 2 * hf;
            let h0 = c * 4 + 2 * hf;
            let (c00, c01) = q6k_raw_window(ql, qh, w0, h0, high, g, lownib, three);
            let (c10, c11) = q6k_raw_window(ql, qh, w0 + 1, h0 + 1, high, g, lownib, three);
            let scale = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                t.add(crate::kq::q6_sc() + run * 8) as *const __m128i
            ));
            for u in 0..N {
                let o = sb * 256 + c * 128 + g * 32 + hf * 16;
                let a0 = bcast8_256(acts[u].qk.as_ptr().add(o) as *const u8);
                let a1 = bcast8_256(acts[u].qk.as_ptr().add(o + 8) as *const u8);
                // Two windows, four products per int16 lane: the Q6_K bound.
                let lo =
                    _mm256_add_epi16(_mm256_maddubs_epi16(c00, a0), _mm256_maddubs_epi16(c10, a1));
                let hi =
                    _mm256_add_epi16(_mm256_maddubs_epi16(c01, a0), _mm256_maddubs_epi16(c11, a1));
                let sl = pair_sum4(_mm256_madd_epi16(lo, ones));
                let sh = pair_sum4(_mm256_madd_epi16(hi, ones));
                let rows = _mm256_inserti128_si256(_mm256_castsi128_si256(sl), sh, 1);
                let bias = _mm256_set1_epi32(32 * acts[u].bsums[sb * 16 + run] as i32);
                let x = _mm256_sub_epi32(rows, bias);
                sumi[u] = _mm256_add_epi32(sumi[u], _mm256_mullo_epi32(scale, x));
            }
        }
        for u in 0..N {
            let x = _mm256_mul_ps(
                _mm256_mul_ps(dv, _mm256_set1_ps(acts[u].dk[sb])),
                _mm256_cvtepi32_ps(sumi[u]),
            );
            facc[u] = _mm256_add_ps(facc[u], x);
        }
    }
    for u in 0..N {
        _mm256_storeu_ps(out.as_mut_ptr().add(u * ROWS), facc[u]);
    }
}

// ---------------------------------------------------------------------------
// The repacked Q6_K ZMM kernel (S5.1 follow-up): the same tiles, 64 bytes at a time
// ---------------------------------------------------------------------------
//
// Q6_K's six-bit codes split the same way Q4_K's nibbles do — one 64-byte load is
// eight rows' eight bytes — but its scale changes every sixteen weights, so the
// run is the unit: two `vpdpbusd` (the run's two windows, 128 products) are added
// and scaled once. The `-32` offset the format carries is applied as the AVX2
// kernel applies it, `Σ scale · Σq` against the activation's per-16 sums, shifted
// by five once per super-block. `Σq` (2032) and the scale (127) are both int16,
// so the offset is eight `vpdpwssd` of paired scale sums against paired `Σq`.

/// The run's six-bit codes, eight per row: the ql bytes' nibble half `high` of
/// the nibble OR'd with the two high bits `2g` of qh, moved into bits 4..6.
#[inline(always)]
unsafe fn q6k_codes_zmm(
    ql: __m512i,
    qh: __m512i,
    high: bool,
    g: usize,
    lownib: __m512i,
    three: __m512i,
) -> __m512i {
    let nib = if high {
        _mm512_and_si512(_mm512_srli_epi16(ql, 4), lownib)
    } else {
        _mm512_and_si512(ql, lownib)
    };
    // The shift is an immediate: `_mm512_srli_epi16` takes a constant.
    let bits = match g {
        0 => _mm512_srli_epi16(qh, 0),
        1 => _mm512_srli_epi16(qh, 2),
        2 => _mm512_srli_epi16(qh, 4),
        _ => _mm512_srli_epi16(qh, 6),
    };
    let bits = _mm512_slli_epi16(_mm512_and_si512(bits, three), 4);
    _mm512_or_si512(nib, bits)
}

/// The eight rows' scale of run `run`, twice per row as int32: the operand of
/// the run's int32 scale multiply, two lanes per row.
#[inline(always)]
unsafe fn q6k8_scale_zmm(t: *const u8, run: usize) -> __m512i {
    let raw = _mm_loadl_epi64(t.add(crate::kq::q6_sc() + run * 8) as *const __m128i);
    let v = _mm256_cvtepi8_epi32(raw);
    _mm512_permutexvar_epi32(
        _mm512_loadu_si512(DUP2.as_ptr() as *const __m512i),
        _mm512_zextsi256_si512(v),
    )
}

/// Runs `2p` and `2p+1`'s scales as int16 pairs, one 32-bit lane per row: the
/// a-operand of the offset term's `vpdpwssd`.
#[inline(always)]
unsafe fn q6k8_scale_pair(t: *const u8, p: usize) -> __m256i {
    let a = _mm_loadl_epi64(t.add(crate::kq::q6_sc() + 2 * p * 8) as *const __m128i);
    let b = _mm_loadl_epi64(t.add(crate::kq::q6_sc() + (2 * p + 1) * 8) as *const __m128i);
    _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(a, b))
}

/// Eight output rows of a repacked Q6_K tile against `N` activation rows, on the
/// AVX-512 tier.
///
/// The group is eight activation rows, as in [`q4k8_group_zmm`], and the run has
/// this kernel's scale granularity, so the run loop is outside the row loop: two
/// `vpdpbusd` per row per run, then one exact int32 scale multiply.
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`]. The tile must hold `n_sb`
/// tiles, and the activation must carry the per-256 layout.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn q6k8_group_zmm<S: ActSrc, const N: usize>(
    tile: &[u8],
    n_sb: usize,
    src: &S,
    row0: usize,
    out: &mut [f32],
) {
    assert!((1..=8).contains(&N), "one to eight activation rows");
    assert!(
        out.len() >= (row0 + N) * ROWS,
        "the output holds eight rows per row"
    );
    let lownib = _mm512_set1_epi8(0x0F);
    let three = _mm512_set1_epi8(0x03);
    let mut facc = [_mm256_setzero_ps(); N];
    let mut codes = [std::ptr::null::<u8>(); N];
    for (u, c) in codes.iter_mut().enumerate() {
        *c = src.codes_at(row0 + u);
    }
    let cstride = src.codes_stride();
    for sb in 0..n_sb {
        let t = tile.as_ptr().add(sb * Q6K8::SIZE);
        // The tile's rows are in natural order, so no lane permutation is needed.
        let dv = _mm256_cvtph_ps(_mm_loadu_si128(t.add(crate::kq::q6_d()) as *const __m128i));
        let mut sumi = [_mm512_setzero_si512(); N];
        let soff = sb * cstride;
        for run in 0..16 {
            let c = run / 8;
            let r = run % 8;
            let g = r / 2;
            let hf = r % 2;
            // The run's two ql windows are the nibble half's; the two qh windows
            // hold all four groups' high bits, so one load serves each pair.
            let w0 = c * 8 + (if g % 2 == 0 { 0 } else { 4 }) + 2 * hf;
            let h0 = c * 4 + 2 * hf;
            let high = g >= 2;
            let (o0, o1) = src.run_step(run);
            let ql0 = _mm512_loadu_si512(t.add(crate::kq::q6_ql() + w0 * 64) as *const __m512i);
            let qh0 = _mm512_loadu_si512(t.add(crate::kq::q6_qh() + h0 * 64) as *const __m512i);
            let ql1 =
                _mm512_loadu_si512(t.add(crate::kq::q6_ql() + (w0 + 1) * 64) as *const __m512i);
            let qh1 =
                _mm512_loadu_si512(t.add(crate::kq::q6_qh() + (h0 + 1) * 64) as *const __m512i);
            let codes0 = q6k_codes_zmm(ql0, qh0, high, g, lownib, three);
            let codes1 = q6k_codes_zmm(ql1, qh1, high, g, lownib, three);
            let scv = q6k8_scale_zmm(t, run);
            for (u, acc) in sumi.iter_mut().enumerate() {
                let b = codes[u].add(soff);
                // The codes are 0..63 (unsigned) and the activation signed, which
                // is `vpdpbusd`'s operand order; four products per int32 lane.
                let mut x = _mm512_dpbusd_epi32(_mm512_setzero_si512(), codes0, bcast8(b.add(o0)));
                x = _mm512_dpbusd_epi32(x, codes1, bcast8(b.add(o1)));
                *acc = _mm512_add_epi32(*acc, _mm512_mullo_epi32(x, scv));
            }
        }
        // The offset term: `Σ scale · Σq` over the sixteen runs, two runs per
        // `vpdpwssd`, then `- 32 ·` it once, in int32, as the AVX2 kernel does.
        let mut bias = [_mm256_setzero_si256(); N];
        let mut pairs = [[0i32; 8]; N];
        for (u, p) in pairs.iter_mut().enumerate() {
            *p = src.sum16_pairs(row0 + u, sb);
        }
        for p in 0..8 {
            let sp = q6k8_scale_pair(t, p);
            for (u, b) in bias.iter_mut().enumerate() {
                let sq = _mm256_set1_epi32(pairs[u][p]);
                *b = _mm256_dpwssd_epi32(*b, sp, sq);
            }
        }
        for u in 0..N {
            let x = _mm256_sub_epi32(compact8(sumi[u]), _mm256_slli_epi32(bias[u], 5));
            // `dot_q6k8_ref`'s fold, in its order: (d · dk) · sum, then an add.
            let x = _mm256_mul_ps(
                _mm256_mul_ps(dv, _mm256_set1_ps(src.scale(row0 + u, sb))),
                _mm256_cvtepi32_ps(x),
            );
            facc[u] = _mm256_add_ps(facc[u], x);
        }
    }
    let mut lane = [0f32; ROWS];
    for u in 0..N {
        _mm256_storeu_ps(lane.as_mut_ptr(), facc[u]);
        out[(row0 + u) * ROWS..(row0 + u) * ROWS + ROWS].copy_from_slice(&lane);
    }
}

/// Eight output rows of a repacked Q6_K tile against a batch of activations, on
/// the AVX-512 tier. Same groups and tail handling as [`q6k8_gemm`].
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`].
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub unsafe fn q6k8_gemm_zmm(tile: &[u8], n_sb: usize, acts: &KqActs, nb: usize, out: &mut [f32]) {
    assert!(nb <= acts.rows, "more activations than the buffer holds");
    assert!(
        out.len() >= nb * ROWS,
        "the output holds fewer than eight rows per activation"
    );
    let src = Interleaved { acts };
    let mut b0 = 0;
    while nb - b0 >= 8 {
        q6k8_group_zmm::<_, 8>(tile, n_sb, &src, b0, out);
        b0 += 8;
    }
    while nb - b0 >= 4 {
        q6k8_group_zmm::<_, 4>(tile, n_sb, &src, b0, out);
        b0 += 4;
    }
    match nb - b0 {
        3 => q6k8_group_zmm::<_, 3>(tile, n_sb, &src, b0, out),
        2 => q6k8_group_zmm::<_, 2>(tile, n_sb, &src, b0, out),
        1 => q6k8_group_zmm::<_, 1>(tile, n_sb, &src, b0, out),
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// The repacked Q5_K kernel (S4.9i): Q4_K plus a fifth bit per weight
// ---------------------------------------------------------------------------
//
// The nibbles, scales and mins are Q4_K's; the fifth bit widens each code to
// 0..31, which halves the int16 stage's headroom: eight products per lane are
// 8 · 31 · 127 = 31 496, inside int16, and sixteen are 63 008, which wraps. So
// the scale madd widens to int32 after every two windows instead of every four.

/// The shuffle that spreads the eight rows' fifth-bit bytes to four bytes per
/// row: output byte `k·4 + b` takes source byte `LANES[k]`.
static Q5K_SPREAD: [u8; 32] = {
    let mut t = [0u8; 32];
    let mut k = 0;
    while k < 8 {
        let mut b = 0;
        while b < 4 {
            t[k * 4 + b] = LANES[k] as u8;
            b += 1;
        }
        k += 1;
    }
    t
};

/// The bit each of a row's four low weights is tested against.
static Q5K_BITS_LO: [u8; 32] = {
    let mut t = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        t[i] = 1 << (i % 4);
        i += 1;
    }
    t
};

/// The same for the four high weights of an eight-weight window.
static Q5K_BITS_HI: [u8; 32] = {
    let mut t = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        t[i] = 16 << (i % 4);
        i += 1;
    }
    t
};

/// The eight rows' fifth bits of one eight-weight window, spread to `0x10` or
/// zero per weight: the first four weights and the last four.
#[inline(always)]
unsafe fn q5k_spread(p: *const u8) -> (__m256i, __m256i) {
    let m = _mm256_set1_epi64x((p as *const i64).read_unaligned());
    let v = _mm256_shuffle_epi8(m, _mm256_loadu_si256(Q5K_SPREAD.as_ptr() as *const __m256i));
    let ten = _mm256_set1_epi8(0x10);
    let lo_bits = _mm256_loadu_si256(Q5K_BITS_LO.as_ptr() as *const __m256i);
    let hi_bits = _mm256_loadu_si256(Q5K_BITS_HI.as_ptr() as *const __m256i);
    let lo = _mm256_and_si256(
        _mm256_cmpeq_epi8(_mm256_and_si256(v, lo_bits), lo_bits),
        ten,
    );
    let hi = _mm256_and_si256(
        _mm256_cmpeq_epi8(_mm256_and_si256(v, hi_bits), hi_bits),
        ten,
    );
    (lo, hi)
}

/// The four code vectors of one Q5_K window: its low nibbles (sub-block 2g)
/// and high nibbles (2g+1), each OR'd with its fifth bits.
#[inline(always)]
unsafe fn q5k_window(t: *const u8, w: usize) -> WindowCodes {
    let lownib = _mm256_set1_epi8(0x0F);
    let (g0, g1) = window_groups(t.add(crate::kq::q5k_qs()), w);
    let g = w / 4;
    let grp = w % 4;
    let (lo0, lo1) = q5k_spread(t.add(crate::kq::q5k_qh() + (2 * g * 4 + grp) * 8));
    let (hi0, hi1) = q5k_spread(t.add(crate::kq::q5k_qh() + ((2 * g + 1) * 4 + grp) * 8));
    (
        _mm256_or_si256(_mm256_and_si256(g0, lownib), lo0),
        _mm256_or_si256(_mm256_and_si256(g1, lownib), lo1),
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(g0, 4), lownib), hi0),
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(g1, 4), lownib), hi1),
    )
}

/// The sixteen windows of a super-block's Q5_K codes, decoded once.
#[inline(always)]
unsafe fn q5k8_codes(t: *const u8) -> [WindowCodes; WINDOWS] {
    let zero = _mm256_setzero_si256();
    let mut codes = [(zero, zero, zero, zero); WINDOWS];
    for w in 0..WINDOWS {
        codes[w] = q5k_window(t, w);
    }
    codes
}

/// One super-block of a repacked Q5_K tile against `N` activation rows, folded
/// onto `facc`. Q4_K's min term and fold, with the int16 stage widened twice.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn q5k8_sb<C: CodeSrc, S: ActSrc, const N: usize>(
    codes: &C,
    sb: usize,
    src: &S,
    row0: usize,
    dv: __m256,
    dminv: __m256,
    sv: &[__m256i; SUBS],
    mv: &[__m256i; SUBS],
    facc: &mut [__m256; N],
) {
    let mut sumi = [_mm256_setzero_si256(); N];
    for g in 0..WINDOWS / 4 {
        let mut lo16 = [_mm256_setzero_si256(); N];
        let mut hi16 = [_mm256_setzero_si256(); N];
        for half in 0..2 {
            for k in 0..2 {
                let w = g * 4 + half * 2 + k;
                let (vlo0, vlo1, vhi0, vhi1) = codes.window(w);
                for u in 0..N {
                    let q = src.quads(row0 + u, sb, w);
                    let (x1, x2) = (bcast4(q[0]), bcast4(q[1]));
                    let (y1, y2) = (bcast4(q[2]), bcast4(q[3]));
                    let p = _mm256_add_epi16(
                        _mm256_maddubs_epi16(vlo0, x1),
                        _mm256_maddubs_epi16(vlo1, x2),
                    );
                    lo16[u] = _mm256_add_epi16(lo16[u], p);
                    let p = _mm256_add_epi16(
                        _mm256_maddubs_epi16(vhi0, y1),
                        _mm256_maddubs_epi16(vhi1, y2),
                    );
                    hi16[u] = _mm256_add_epi16(hi16[u], p);
                }
            }
            // Two windows: four maddubs, eight products per int16 lane,
            // 8 · 31 · 127 = 31 496 — the Q5_K bound.
            let (svlo, svhi) = (sv[2 * g], sv[2 * g + 1]);
            for u in 0..N {
                sumi[u] = _mm256_add_epi32(sumi[u], _mm256_madd_epi16(svlo, lo16[u]));
                sumi[u] = _mm256_add_epi32(sumi[u], _mm256_madd_epi16(svhi, hi16[u]));
                lo16[u] = _mm256_setzero_si256();
                hi16[u] = _mm256_setzero_si256();
            }
        }
    }
    for u in 0..N {
        let mut mt = _mm256_setzero_si256();
        for j in 0..SUBS {
            mt = _mm256_add_epi32(
                mt,
                _mm256_mullo_epi32(mv[j], _mm256_set1_epi32(src.min_sum(row0 + u, sb, j))),
            );
        }
        facc[u] = fold(
            facc[u],
            sumi[u],
            _mm256_cvtepi32_ps(mt),
            dv,
            dminv,
            src.scale(row0 + u, sb),
        );
    }
}

/// Eight output rows of a repacked Q5_K tile against `N` activation rows.
///
/// # Safety
///
/// The caller must have checked that the CPU has AVX2, FMA and F16C. The tile
/// must hold `n_sb` tiles, and the activation must carry the per-256 layout.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q5k8_group<S: ActSrc, const N: usize>(
    tile: &[u8],
    n_sb: usize,
    src: &S,
    row0: usize,
    nvalid: usize,
    out: &mut [f32],
) {
    assert!(
        (1..=MAX_GROUP_ROWS).contains(&N),
        "one to eight activation rows"
    );
    assert!(nvalid > 0 && nvalid <= N, "the valid rows fit the group");
    assert!(
        out.len() >= nvalid * ROWS,
        "the output holds eight rows per row"
    );
    let lane = _mm256_loadu_si256(LANEPERM.as_ptr() as *const __m256i);
    let mut facc = [_mm256_setzero_ps(); N];
    for sb in 0..n_sb {
        let t = tile.as_ptr().add(sb * Q5K8::SIZE);
        // The Q5_K tile's d, dmin and scm sit where the Q4_K tile's do.
        let (dv, dminv, sv, mv) = q4k8_scale(t, lane);
        let decoded = q5k8_codes(t);
        let codes = DecodedCodes { codes: &decoded };
        q5k8_sb(&codes, sb, src, row0, dv, dminv, &sv, &mv, &mut facc);
    }
    q4k8_write(&facc, nvalid, &mut out[row0 * ROWS..]);
}

/// Eight output rows of a repacked Q5_K tile against a batch of activations.
///
/// # Safety
///
/// The caller must have checked that the CPU has AVX2, FMA and F16C.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn q5k8_gemm(tile: &[u8], n_sb: usize, acts: &KqActs, nb: usize, out: &mut [f32]) {
    assert!(nb <= acts.rows, "more activations than the buffer holds");
    assert!(
        out.len() >= nb * ROWS,
        "the output holds fewer than eight rows per activation"
    );
    let src = Interleaved { acts };
    let groups = nb.div_ceil(MAX_GROUP_ROWS);
    for g in 0..groups {
        let b0 = g * MAX_GROUP_ROWS;
        let n = (nb - b0).min(MAX_GROUP_ROWS);
        match n {
            8 => q5k8_group::<_, 8>(tile, n_sb, &src, b0, n, out),
            7 => q5k8_group::<_, 7>(tile, n_sb, &src, b0, n, out),
            6 => q5k8_group::<_, 6>(tile, n_sb, &src, b0, n, out),
            5 => q5k8_group::<_, 5>(tile, n_sb, &src, b0, n, out),
            4 => q5k8_group::<_, 4>(tile, n_sb, &src, b0, n, out),
            3 => q5k8_group::<_, 3>(tile, n_sb, &src, b0, n, out),
            2 => q5k8_group::<_, 2>(tile, n_sb, &src, b0, n, out),
            1 => q5k8_group::<_, 1>(tile, n_sb, &src, b0, n, out),
            0 => break,
            _ => unreachable!("a group holds eight activation rows"),
        }
    }
}

/// Eight output rows of a repacked Q5_K tile against one to three activations.
///
/// The decode path, raw: the fifth bits and nibbles are spread over four rows ×
/// eight weights per `vpmaddubsw`, without the GEMM's transpose. The integer
/// sums and the fold are the GEMM's, so the bits are identical.
///
/// # Safety
///
/// The caller must have checked that the CPU has AVX2, FMA and F16C.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn q5k8_gemv(tile: &[u8], n_sb: usize, acts: &[QuantAct], nb: usize, out: &mut [f32]) {
    assert!((1..=3).contains(&nb), "the GEMV takes one to three rows");
    assert!(
        out.len() >= nb * ROWS,
        "the output holds fewer than eight rows per activation"
    );
    match nb {
        1 => q5k8_gemv_raw::<1>(tile, n_sb, acts, out),
        2 => q5k8_gemv_raw::<2>(tile, n_sb, acts, out),
        _ => q5k8_gemv_raw::<3>(tile, n_sb, acts, out),
    }
}

/// The raw-layout fifth-bit spread: output byte `k·8 + b` takes source byte `k`,
/// so one row's eight-bit mask becomes its eight weights.
static Q5K_SPREAD_RAW: [[u8; 32]; 2] = {
    let mut t = [[0u8; 32]; 2];
    let mut half = 0;
    while half < 2 {
        let mut k = 0;
        while k < 4 {
            let mut b = 0;
            while b < 8 {
                t[half][k * 8 + b] = (k + 4 * half) as u8;
                b += 1;
            }
            k += 1;
        }
        half += 1;
    }
    t
};

/// The bit each of a row's eight weights is tested against.
static Q5K_BITS_RAW: [u8; 32] = {
    let mut t = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        t[i] = 1 << (i % 8);
        i += 1;
    }
    t
};

/// The eight rows' fifth bits of one eight-weight window in the raw layout: four
/// rows × eight weights, low and high.
#[inline(always)]
unsafe fn q5k_spread_raw(p: *const u8) -> (__m256i, __m256i) {
    let m = _mm256_set1_epi64x((p as *const i64).read_unaligned());
    let bits = _mm256_loadu_si256(Q5K_BITS_RAW.as_ptr() as *const __m256i);
    let ten = _mm256_set1_epi8(0x10);
    let ctl = Q5K_SPREAD_RAW.as_ptr() as *const __m256i;
    let lo = _mm256_shuffle_epi8(m, _mm256_loadu_si256(ctl));
    let hi = _mm256_shuffle_epi8(m, _mm256_loadu_si256(ctl.add(1)));
    let lo = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(lo, bits), bits), ten);
    let hi = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hi, bits), bits), ten);
    (lo, hi)
}

/// Eight output rows of a repacked Q5_K tile against `N` activations, decoded
/// raw (no transpose).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q5k8_gemv_raw<const N: usize>(
    tile: &[u8],
    n_sb: usize,
    acts: &[QuantAct],
    out: &mut [f32],
) {
    assert!((1..=N).contains(&acts.len()));
    let ones = _mm256_set1_epi16(1);
    let lownib = _mm256_set1_epi8(0x0F);
    let mut facc = [_mm256_setzero_ps(); N];
    for sb in 0..n_sb {
        let t = tile.as_ptr().add(sb * Q5K8::SIZE);
        let dv = _mm256_cvtph_ps(_mm_loadu_si128(t.add(crate::kq::q5k_d()) as *const __m128i));
        let dminv = _mm256_cvtph_ps(_mm_loadu_si128(
            t.add(crate::kq::q5k_dmin()) as *const __m128i
        ));
        let mut mv = [_mm256_setzero_si256(); SUBS];
        for j in 0..SUBS {
            mv[j] = unpack6(t.add(crate::kq::q5k_scm() + j * crate::kq::Q4_SCM_STRIDE + 6));
        }
        let mut sumi = [_mm256_setzero_si256(); N];
        for sub in 0..SUBS {
            let high = sub % 2 == 1;
            let mut lo16 = [_mm256_setzero_si256(); N];
            let mut hi16 = [_mm256_setzero_si256(); N];
            for wi in 0..4 {
                let w = (sub / 2) * 4 + wi;
                let a = _mm256_loadu_si256(t.add(crate::kq::q5k_qs() + w * 64) as *const __m256i);
                let b =
                    _mm256_loadu_si256(t.add(crate::kq::q5k_qs() + w * 64 + 32) as *const __m256i);
                let (bits_lo, bits_hi) =
                    q5k_spread_raw(t.add(crate::kq::q5k_qh() + (sub * 4 + wi) * 8));
                let (nlo, nhi) = if high {
                    (
                        _mm256_and_si256(_mm256_srli_epi16(a, 4), lownib),
                        _mm256_and_si256(_mm256_srli_epi16(b, 4), lownib),
                    )
                } else {
                    (_mm256_and_si256(a, lownib), _mm256_and_si256(b, lownib))
                };
                let codes_lo = _mm256_or_si256(nlo, bits_lo);
                let codes_hi = _mm256_or_si256(nhi, bits_hi);
                for u in 0..N {
                    let o = sb * 256 + sub * 32 + wi * 8;
                    let av = bcast8_256(acts[u].qk.as_ptr().add(o) as *const u8);
                    // Four windows, eight products per int16 lane: the Q5_K bound.
                    lo16[u] = _mm256_add_epi16(lo16[u], _mm256_maddubs_epi16(codes_lo, av));
                    hi16[u] = _mm256_add_epi16(hi16[u], _mm256_maddubs_epi16(codes_hi, av));
                }
            }
            let sc = unpack6(t.add(crate::kq::q5k_scm() + sub * crate::kq::Q4_SCM_STRIDE));
            for u in 0..N {
                let sl = pair_sum4(_mm256_madd_epi16(lo16[u], ones));
                let sh = pair_sum4(_mm256_madd_epi16(hi16[u], ones));
                let rows = _mm256_inserti128_si256(_mm256_castsi128_si256(sl), sh, 1);
                sumi[u] = _mm256_add_epi32(sumi[u], _mm256_mullo_epi32(sc, rows));
            }
        }
        for u in 0..N {
            let mut mt = _mm256_setzero_si256();
            for j in 0..SUBS {
                let bs = acts[u].bsums[sb * 16 + 2 * j] as i32
                    + acts[u].bsums[sb * 16 + 2 * j + 1] as i32;
                mt = _mm256_add_epi32(mt, _mm256_mullo_epi32(mv[j], _mm256_set1_epi32(bs)));
            }
            facc[u] = fold(
                facc[u],
                sumi[u],
                _mm256_cvtepi32_ps(mt),
                dv,
                dminv,
                acts[u].dk[sb],
            );
        }
    }
    for u in 0..N {
        _mm256_storeu_ps(out.as_mut_ptr().add(u * ROWS), facc[u]);
    }
}

// ---------------------------------------------------------------------------
// The AVX-512 kernel (S3.4 follow-up): the same eight-row tiles, 64 bytes at a time
// ---------------------------------------------------------------------------
//
// A ZMM holds a whole window — eight rows' eight bytes — so the AVX2 kernel's
// transpose and lane permutation disappear: the tile's window is already eight
// rows side by side. `vpdpbusd` then accumulates four byte products per int32
// lane, and the eight rows fall out in natural order (two int32 lanes per row),
// with no int16 stage at all: there is no saturation question, because every
// partial sum is an int32 (`the_avx512_int32_stage_has_headroom` asserts the
// bound).
//
// The arithmetic is kept identical to the AVX2 kernel, not merely close. The
// scale multiply is exact int32 either way, the min term is exact int32 either
// way, and the float fold is the same expression with the same operands in the
// same order, so a row has the same bits on the AVX-512 tier as on the AVX2 one
// and the AVX-512 goldens do not move.

/// Whether the AVX-512 repacked kernel can run: 512-bit integer byte/dword
/// arithmetic, VNNI's byte dot product, and the AVX2 baseline the fold needs.
#[inline]
pub fn have_zmm512() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::cpu_has!("avx512f")
            && crate::cpu_has!("avx512bw")
            && crate::cpu_has!("avx512vl")
            && crate::cpu_has!("avx512vnni")
            && crate::cpu_has!("fma")
            && crate::cpu_has!("f16c")
    })
}

/// The eight bytes at `p`, broadcast to the whole register.
///
/// The activation operand of a ZMM `vpdpbusd`: one window's eight codes of an
/// activation row, repeated eight times so that it lines up with the eight rows
/// of the weight operand.
#[inline(always)]
unsafe fn bcast8(p: *const u8) -> __m512i {
    _mm512_set1_epi64(std::ptr::read_unaligned(p as *const i64))
}

/// The index that duplicates each of eight int32 values, one per 32-bit lane
/// pair: the scale operand of the int32 multiply, two lanes per row.
static DUP2: [i32; 16] = {
    let mut t = [0i32; 16];
    let mut i = 0;
    while i < 16 {
        t[i] = (i / 2) as i32;
        i += 1;
    }
    t
};

/// The eight rows' six-bit scale of sub-block `j`, twice per row, as int32.
///
/// `vpdpbusd` leaves two int32 partials per row; multiplying each by the same
/// scale and adding the pair is exact, so the scale never needs the int16 stage
/// the AVX2 kernel's `vpmaddwd` uses.
#[inline(always)]
unsafe fn scale32(t: *const u8, j: usize) -> __m512i {
    let sc = unpack6(t.add(crate::kq::q4_scm() + j * crate::kq::Q4_SCM_STRIDE));
    _mm512_permutexvar_epi32(
        _mm512_loadu_si512(DUP2.as_ptr() as *const __m512i),
        _mm512_zextsi256_si512(sc),
    )
}

/// The even int32 lanes of `v + swap_adjacent(v)`, in the low eight lanes.
///
/// `sumi` carries two int32 partials per row (the two halves of a sub-block);
/// the fold wants their exact sum, one lane per row.
static EVEN: [i32; 16] = {
    let mut t = [0i32; 16];
    let mut i = 0;
    while i < 8 {
        t[i] = (2 * i) as i32;
        i += 1;
    }
    t
};

/// The exact sum of the two int32 partials of each row, in the low eight lanes.
#[inline(always)]
unsafe fn compact8(v: __m512i) -> __m256i {
    let s = _mm512_add_epi32(v, _mm512_shuffle_epi32(v, 0xB1));
    _mm512_castsi512_si256(_mm512_permutexvar_epi32(
        _mm512_loadu_si512(EVEN.as_ptr() as *const __m512i),
        s,
    ))
}

/// The byte shuffle that pairs the two sub-blocks' mins in one 32-bit lane.
///
/// `vpackssdw` leaves each 128-bit lane as `a0 a1 a2 a3 b0 b1 b2 b3` (rows 0..3
/// of sub-block `j`, then rows 0..3 of `j+1`); this shuffle turns that into
/// `(a0 b0) (a1 b1) (a2 b2) (a3 b3)`, which is the min operand `vpdpwssd`
/// wants for two sub-blocks at once.
static PAIR16: [u8; 32] = {
    let mut t = [0u8; 32];
    let mut lane = 0;
    while lane < 2 {
        let base = lane * 16;
        let mut k = 0;
        while k < 4 {
            t[base + 4 * k] = (2 * k) as u8;
            t[base + 4 * k + 1] = (2 * k + 1) as u8;
            t[base + 4 * k + 2] = (8 + 2 * k) as u8;
            t[base + 4 * k + 3] = (9 + 2 * k) as u8;
            k += 1;
        }
        lane += 1;
    }
    t
};

/// The eight rows' mins of sub-blocks `2p` and `2p+1`, paired in one lane.
///
/// One vector per pair of sub-blocks: lane `r` holds the row's two mins as the
/// int16 pair `vpdpwssd` multiplies against [`ActSrc::min_pairs`].
#[inline(always)]
unsafe fn q4k8_minpairs(t: *const u8) -> [__m256i; 4] {
    let ctl = _mm256_loadu_si256(PAIR16.as_ptr() as *const __m256i);
    let mut out = [_mm256_setzero_si256(); 4];
    let at = crate::kq::q4_scm() + 6;
    for p in 0..4 {
        let a = unpack6(t.add(at + 2 * p * crate::kq::Q4_SCM_STRIDE));
        let b = unpack6(t.add(at + (2 * p + 1) * crate::kq::Q4_SCM_STRIDE));
        out[p] = _mm256_shuffle_epi8(_mm256_packs_epi32(a, b), ctl);
    }
    out
}

/// Where the Q4_K kernel reads a window's two eight-weight groups of codes.
///
/// The tile stores the codes as nibbles, so the narrow kernel unpacks them with
/// an `and` and a `shift` per window. A wide pass can widen them to bytes once
/// for a whole tile ([`q4k8_widen`]) and then load the two groups directly; the
/// codes are the same bytes either way, so the two sources are bit-identical
/// and only the instruction count differs.
trait Q4Codes {
    /// The low-nibble and high-nibble eight-weight groups of window `w`.
    ///
    /// # Safety
    ///
    /// The source must hold `n_sb` super-blocks.
    unsafe fn window(&self, sb: usize, w: usize) -> (__m512i, __m512i);
}

/// The tile's own nibbles.
struct Nibbles<'a> {
    tile: &'a [u8],
}

impl Q4Codes for Nibbles<'_> {
    #[inline(always)]
    unsafe fn window(&self, sb: usize, w: usize) -> (__m512i, __m512i) {
        let lownib = _mm512_set1_epi8(0x0F);
        let p = self
            .tile
            .as_ptr()
            .add(sb * Q4K8::SIZE + crate::kq::q4_qs() + w * 64);
        let v = _mm512_loadu_si512(p as *const __m512i);
        (
            _mm512_and_si512(v, lownib),
            _mm512_and_si512(_mm512_srli_epi16(v, 4), lownib),
        )
    }
}

/// A tile widened to one byte per weight by [`q4k8_widen`].
struct Widened<'a> {
    codes: &'a [u8],
}

impl Q4Codes for Widened<'_> {
    #[inline(always)]
    unsafe fn window(&self, sb: usize, w: usize) -> (__m512i, __m512i) {
        let p = self.codes.as_ptr().add(sb * Q4K8_WIDE + w * 128);
        (
            _mm512_loadu_si512(p as *const __m512i),
            _mm512_loadu_si512(p.add(64) as *const __m512i),
        )
    }
}

/// The bytes a widened Q4_K tile takes per super-block: eight rows of 256 codes.
///
/// Twice the tile's 1024 nibble bytes, and the window order is the tile's, with
/// a window's low-nibble group first and its high-nibble group second.
pub const Q4K8_WIDE: usize = 2048;

/// Widen a repacked Q4_K tile's nibbles to one byte per weight.
///
/// This is the one thing a wide pass can hoist out of the kernel without
/// touching a single bit: `q4_qs` holds the codes as nibbles and the kernel has
/// to split them on every window of every activation group, so a pass that runs
/// many groups over the same tile can do it once instead. Nothing is rescaled
/// and nothing is rounded — the code is copied, `0..15`, into its own byte.
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`]; `tile` must hold `n_sb` tiles
/// and `dst` `n_sb * Q4K8_WIDE` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub unsafe fn q4k8_widen(tile: &[u8], n_sb: usize, dst: &mut [u8]) {
    assert!(
        tile.len() >= n_sb * Q4K8::SIZE,
        "the tile holds fewer than n_sb tiles"
    );
    assert!(
        dst.len() >= n_sb * Q4K8_WIDE,
        "the widened buffer holds fewer than n_sb super-blocks"
    );
    let lownib = _mm512_set1_epi8(0x0F);
    for sb in 0..n_sb {
        let t = tile.as_ptr().add(sb * Q4K8::SIZE);
        let d = dst.as_mut_ptr().add(sb * Q4K8_WIDE);
        for w in 0..WINDOWS {
            let v = _mm512_loadu_si512(t.add(crate::kq::q4_qs() + w * 64) as *const __m512i);
            _mm512_storeu_si512(d.add(w * 128) as *mut __m512i, _mm512_and_si512(v, lownib));
            _mm512_storeu_si512(
                d.add(w * 128 + 64) as *mut __m512i,
                _mm512_and_si512(_mm512_srli_epi16(v, 4), lownib),
            );
        }
    }
}

/// Eight output rows of a repacked Q4_K tile against `N` activation rows, on the
/// AVX-512 tier.
///
/// The group is the unit that shares a super-block's decode: its weight
/// windows, its scale decode and its min pairs are done once for all `N` rows,
/// and the window loop runs outside the row loop so the `vpdpbusd` chains of
/// different rows overlap. Eight rows are the widest group that still fits the
/// sixteen int32 accumulators plus the scales in the ZMM file (twelve measured
/// no faster, sixteen slower).
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`]. The tile must hold `n_sb`
/// tiles, and the activation must carry the per-256 layout.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn q4k8_group_codes_zmm<S: ActSrc, C: Q4Codes, const N: usize>(
    tile: &[u8],
    codes: &C,
    n_sb: usize,
    src: &S,
    row0: usize,
    out: &mut [f32],
) {
    assert!((1..=8).contains(&N), "one to eight activation rows");
    assert!(
        out.len() >= (row0 + N) * ROWS,
        "the output holds eight rows per row"
    );
    let mut facc = [_mm256_setzero_ps(); N];
    // The activation's addressing is the same for every super-block and every
    // window but for two fixed strides, so it is worked out once per row here
    // rather than per (row, window) inside the kernel.
    let mut acodes = [std::ptr::null::<u8>(); N];
    for u in 0..N {
        acodes[u] = src.codes_at(row0 + u);
    }
    let cstride = src.codes_stride();
    for sb in 0..n_sb {
        let t = tile.as_ptr().add(sb * Q4K8::SIZE);
        // The tile's rows are in natural order, so no lane permutation is needed.
        let dv = _mm256_cvtph_ps(_mm_loadu_si128(t.add(crate::kq::q4_d()) as *const __m128i));
        let dminv = _mm256_cvtph_ps(_mm_loadu_si128(
            t.add(crate::kq::q4_dmin()) as *const __m128i
        ));
        let mut sumi = [_mm512_setzero_si512(); N];
        let soff = sb * cstride;
        // One window feeds two sub-blocks: its low nibbles are the weights of
        // sub-block 2g and its high nibbles sub-block 2g+1.
        for g in 0..WINDOWS / 4 {
            let mut lo32 = [_mm512_setzero_si512(); N];
            let mut hi32 = [_mm512_setzero_si512(); N];
            for k in 0..4 {
                let w = g * 4 + k;
                let (lo, hi) = src.window_step(w);
                let (vlo, vhi) = codes.window(sb, w);
                for u in 0..N {
                    let b = acodes[u].add(soff);
                    // The low nibbles pair with the activation's first eight
                    // codes of the window, the high nibbles with the second
                    // eight (32 weights further along the row). VNNI's byte dot
                    // product accumulates straight into int32: no int16 stage,
                    // no saturation, and four products per lane per window.
                    lo32[u] = _mm512_dpbusd_epi32(lo32[u], vlo, bcast8(b.add(lo)));
                    hi32[u] = _mm512_dpbusd_epi32(hi32[u], vhi, bcast8(b.add(hi)));
                }
            }
            // The scale multiply, on the int32 partials: each of a row's two
            // partials is multiplied by the same six-bit scale and added, which
            // is exact. The int32 multiply runs on a different port from the
            // byte dot product, so it does not compete with it.
            let svlo = scale32(t, 2 * g);
            let svhi = scale32(t, 2 * g + 1);
            for u in 0..N {
                sumi[u] = _mm512_add_epi32(sumi[u], _mm512_mullo_epi32(lo32[u], svlo));
                sumi[u] = _mm512_add_epi32(sumi[u], _mm512_mullo_epi32(hi32[u], svhi));
            }
        }
        // The min term: two sub-blocks at a time, with the row's two sums in
        // one lane of a `vpdpwssd` against the row's two mins. Every product is
        // at most 63 · 4064 and every partial sum at most 2 048 256, so the
        // int32 accumulation is exact and gives the same eight products in the
        // same total the eight `vpmulld`/`vpaddd` pairs gave — with a quarter of
        // the instructions and the same float chain after it.
        let minp = q4k8_minpairs(t);
        let mut mt = [_mm256_setzero_si256(); N];
        for u in 0..N {
            let p = src.min_pairs(row0 + u, sb);
            for q in 0..4 {
                mt[u] = _mm256_dpwssd_epi32(mt[u], minp[q], _mm256_set1_epi32(p[q]));
            }
        }
        for u in 0..N {
            facc[u] = fold(
                facc[u],
                compact8(sumi[u]),
                _mm256_cvtepi32_ps(mt[u]),
                dv,
                dminv,
                src.scale(row0 + u, sb),
            );
        }
    }
    // The eight lanes are the eight output rows, in the tile's own order.
    let mut lane = [0f32; ROWS];
    for u in 0..N {
        _mm256_storeu_ps(lane.as_mut_ptr(), facc[u]);
        out[(row0 + u) * ROWS..(row0 + u) * ROWS + ROWS].copy_from_slice(&lane);
    }
}

/// Eight output rows of a repacked Q4_K tile against a batch of activations, on
/// the AVX-512 tier. Same groups and tail handling as [`q4k8_gemm`].
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`].
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub unsafe fn q4k8_gemm_zmm(tile: &[u8], n_sb: usize, acts: &KqActs, nb: usize, out: &mut [f32]) {
    assert!(nb <= acts.rows, "more activations than the buffer holds");
    assert!(
        out.len() >= nb * ROWS,
        "the output holds fewer than eight rows per activation"
    );
    let src = Interleaved { acts };
    let nib = Nibbles { tile };
    // Whole eight-row groups first: they are the prefill case, and the wider
    // group shares each super-block's decode between twice as many rows.
    let mut b0 = 0;
    while nb - b0 >= 8 {
        q4k8_group_codes_zmm::<_, _, 8>(tile, &nib, n_sb, &src, b0, out);
        b0 += 8;
    }
    while nb - b0 >= 4 {
        q4k8_group_codes_zmm::<_, _, 4>(tile, &nib, n_sb, &src, b0, out);
        b0 += 4;
    }
    match nb - b0 {
        3 => q4k8_group_codes_zmm::<_, _, 3>(tile, &nib, n_sb, &src, b0, out),
        2 => q4k8_group_codes_zmm::<_, _, 2>(tile, &nib, n_sb, &src, b0, out),
        1 => q4k8_group_codes_zmm::<_, _, 1>(tile, &nib, n_sb, &src, b0, out),
        _ => {}
    }
}

/// Eight output rows of a repacked Q4_K tile against a whole pass of
/// activations, on the AVX-512 tier, with the tile's nibbles widened to bytes
/// once ([`q4k8_widen`]).
///
/// The codes are the tile's own codes — nothing is rescaled, nothing is
/// rounded — so every output row is bit-identical to [`q4k8_gemm_zmm`]'s; only
/// the `and` and `shift` that split each window's nibbles are hoisted out of
/// the pass. `scratch` holds `n_sb * Q4K8_WIDE` bytes and is reused across
/// calls; the caller owns it so the kernel allocates nothing.
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`]. The tile must hold `n_sb`
/// tiles, the activation the rows the caller says, and `scratch`
/// `n_sb * Q4K8_WIDE` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub unsafe fn q4k8_gemm_zmm_wide(
    tile: &[u8],
    n_sb: usize,
    acts: &KqActs,
    nb: usize,
    out: &mut [f32],
    scratch: &mut [u8],
) {
    assert!(nb <= acts.rows, "more activations than the buffer holds");
    assert!(
        out.len() >= nb * ROWS,
        "the output holds fewer than eight rows per activation"
    );
    q4k8_widen(tile, n_sb, scratch);
    let src = Interleaved { acts };
    let w = Widened {
        codes: &scratch[..n_sb * Q4K8_WIDE],
    };
    let mut b0 = 0;
    while nb - b0 >= 8 {
        q4k8_group_codes_zmm::<_, _, 8>(tile, &w, n_sb, &src, b0, out);
        b0 += 8;
    }
    while nb - b0 >= 4 {
        q4k8_group_codes_zmm::<_, _, 4>(tile, &w, n_sb, &src, b0, out);
        b0 += 4;
    }
    match nb - b0 {
        3 => q4k8_group_codes_zmm::<_, _, 3>(tile, &w, n_sb, &src, b0, out),
        2 => q4k8_group_codes_zmm::<_, _, 2>(tile, &w, n_sb, &src, b0, out),
        1 => q4k8_group_codes_zmm::<_, _, 1>(tile, &w, n_sb, &src, b0, out),
        _ => {}
    }
}

/// Eight output rows of a repacked Q4_K tile against one to three activations,
/// on the AVX-512 tier. Same plain activation and the same fold as the GEMM.
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`].
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub unsafe fn q4k8_gemv_zmm(
    tile: &[u8],
    n_sb: usize,
    acts: &[QuantAct],
    nb: usize,
    out: &mut [f32],
) {
    assert!((1..=3).contains(&nb), "the GEMV takes one to three rows");
    assert!(
        out.len() >= nb * ROWS,
        "the output holds fewer than eight rows per activation"
    );
    let src = Plain { acts };
    let nib = Nibbles { tile };
    match nb {
        1 => q4k8_group_codes_zmm::<_, _, 1>(tile, &nib, n_sb, &src, 0, out),
        2 => q4k8_group_codes_zmm::<_, _, 2>(tile, &nib, n_sb, &src, 0, out),
        _ => q4k8_group_codes_zmm::<_, _, 3>(tile, &nib, n_sb, &src, 0, out),
    }
}

// ---------------------------------------------------------------------------
// The repacked Q5_0 kernels
// ---------------------------------------------------------------------------

/// The lane order `vphaddd` leaves the eight row sums in.
///
/// `vphaddd(s_lo, s_hi)` sums the two int32 lanes of each row: lanes 0..3 are
/// rows 0, 1 of the low half and 0, 1 of the high half, lanes 4..7 the other
/// four. `Q5_LANES[k]` is the natural row of sum lane `k`.
#[cfg(feature = "fmt-legacy")]
static Q5_LANES: [i32; 8] = [0, 1, 4, 5, 2, 3, 6, 7];

/// The bit each of a window's eight fifth-bits is tested against.
#[cfg(feature = "fmt-legacy")]
static Q5_BITS: [u8; 32] = {
    let mut t = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        t[i] = 1u8 << (i % 8);
        i += 1;
    }
    t
};

/// The shuffle that spreads the low four rows' fifth-bit bytes across a vector.
///
/// Output byte `r * 8 + k` takes source byte `r`, so the row's eight-bit mask is
/// repeated eight times and the `Q5_BITS` test below reads one bit per byte.
#[cfg(feature = "fmt-legacy")]
static Q5_SPREAD_LO: [u8; 32] = {
    let mut t = [0u8; 32];
    let mut r = 0;
    while r < 4 {
        let mut k = 0;
        while k < 8 {
            t[r * 8 + k] = r as u8;
            k += 1;
        }
        r += 1;
    }
    t
};

/// The same for the high four rows.
#[cfg(feature = "fmt-legacy")]
static Q5_SPREAD_HI: [u8; 32] = {
    let mut t = [0u8; 32];
    let mut r = 0;
    while r < 4 {
        let mut k = 0;
        while k < 8 {
            t[r * 8 + k] = (r + 4) as u8;
            k += 1;
        }
        r += 1;
    }
    t
};

/// Eight output rows of a repacked Q5_0 tile against `N` activation rows.
///
/// One Q5_0 block is 32 weights, so the eight-row tile is one block per row: the
/// weight side is four eight-weight windows, each a 32-byte vector holding four
/// rows' eight nibbles. The fifth bits are spread with two `vpshufb`s per window
/// (`Q5_SPREAD_LO`/`_HI`) and OR'd into the nibbles to make the 5-bit codes.
///
/// The eight `vpmaddubsw` of a block accumulate in int16 and the block's row
/// sums come out in int32 with one `vphaddd`; the scale is per block, so the
/// float fold happens once per block per activation, with the same expression
/// the scalar reference uses. That is what keeps a row's bits independent of the
/// batch: there is only one path, and `N` only says how many independent rows
/// ride along.
///
/// # Safety
///
/// The caller must have checked that the CPU has AVX2, FMA and F16C. The tile
/// must hold `n_blk` tiles, and the activation must carry the per-32 layout.
#[target_feature(enable = "avx2,fma,f16c")]
#[cfg(feature = "fmt-legacy")]
unsafe fn q5_08_group<const N: usize>(
    tile: &[u8],
    n_blk: usize,
    acts: &[QuantAct],
    out: &mut [f32],
) {
    assert!((1..=4).contains(&N), "one to four activation rows");
    assert!(out.len() >= N * ROWS, "the output holds eight rows per row");
    let lownib = _mm256_set1_epi8(0x0F);
    let bits = _mm256_loadu_si256(Q5_BITS.as_ptr() as *const __m256i);
    let ten = _mm256_set1_epi8(0x10);
    let ctl_lo = _mm256_loadu_si256(Q5_SPREAD_LO.as_ptr() as *const __m256i);
    let ctl_hi = _mm256_loadu_si256(Q5_SPREAD_HI.as_ptr() as *const __m256i);
    let lanes = _mm256_loadu_si256(Q5_LANES.as_ptr() as *const __m256i);
    let ones = _mm256_set1_epi16(1);
    let mut facc = [_mm256_setzero_ps(); N];
    for t in 0..n_blk {
        let b = tile.as_ptr().add(t * Q5_08::SIZE);
        // The eight scales, in the lane order the `vphaddd` leaves the sums in.
        let dv = _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(
            _mm256_castps_si256(_mm256_cvtph_ps(_mm_loadu_si128(
                b.add(crate::kq::q5_d()) as *const __m128i
            ))),
            lanes,
        ));
        let mut acc_lo = [_mm256_setzero_si256(); N];
        let mut acc_hi = [_mm256_setzero_si256(); N];
        // The tile stores each of the sixteen nibble bytes once, so two
        // logical eight-weight groups share a physical window: the kernel loads
        // the window's two 32-byte halves once and reads them as low and then
        // high nibbles. Logical group `h = w + 2·half`.
        for w in 0..2 {
            let a = _mm256_loadu_si256(
                b.add(crate::kq::q5_qs() + w * crate::kq::Q5_WINDOW) as *const __m256i
            );
            let c = _mm256_loadu_si256(
                b.add(crate::kq::q5_qs() + w * crate::kq::Q5_WINDOW + 32) as *const __m256i
            );
            for half in 0..2 {
                let h = w + 2 * half;
                // The eight rows' fifth bits for this group, one byte each,
                // spread to one byte per weight per row and turned into 0x10/0.
                let mask = _mm256_set1_epi64x(
                    (b.add(crate::kq::q5_qh() + h * 8) as *const u64).read_unaligned() as i64,
                );
                let hi_lo = _mm256_and_si256(
                    _mm256_cmpeq_epi8(
                        _mm256_and_si256(_mm256_shuffle_epi8(mask, ctl_lo), bits),
                        bits,
                    ),
                    ten,
                );
                let hi_hi = _mm256_and_si256(
                    _mm256_cmpeq_epi8(
                        _mm256_and_si256(_mm256_shuffle_epi8(mask, ctl_hi), bits),
                        bits,
                    ),
                    ten,
                );
                let (nlo, nhi) = if half == 0 {
                    (_mm256_and_si256(a, lownib), _mm256_and_si256(c, lownib))
                } else {
                    (
                        _mm256_and_si256(_mm256_srli_epi16(a, 4), lownib),
                        _mm256_and_si256(_mm256_srli_epi16(c, 4), lownib),
                    )
                };
                let clo = _mm256_or_si256(nlo, hi_lo);
                let chi = _mm256_or_si256(nhi, hi_hi);
                for u in 0..N {
                    let av = _mm256_set1_epi64x(
                        (acts[u].q.as_ptr().add(t * Q5_0_WEIGHTS + h * 8) as *const u64)
                            .read_unaligned() as i64,
                    );
                    // Four groups of two products per int16 lane: 8 · 31 · 127 =
                    // 31 496, inside int16 (`the_q5_0_int16_stage_has_headroom`).
                    acc_lo[u] = _mm256_add_epi16(acc_lo[u], _mm256_maddubs_epi16(clo, av));
                    acc_hi[u] = _mm256_add_epi16(acc_hi[u], _mm256_maddubs_epi16(chi, av));
                }
            }
        }
        for u in 0..N {
            let s = _mm256_hadd_epi32(
                _mm256_madd_epi16(acc_lo[u], ones),
                _mm256_madd_epi16(acc_hi[u], ones),
            );
            // The bias identity: codes are 0..31 with offset 16, so subtract
            // 16·Σq once per block, exactly, in int32.
            let sum = _mm256_set1_epi32(*acts[u].sums.get_unchecked(t));
            let x = _mm256_sub_epi32(s, _mm256_slli_epi32(sum, 4));
            let dv_dk = _mm256_mul_ps(dv, _mm256_set1_ps(*acts[u].d.get_unchecked(t)));
            facc[u] = _mm256_fmadd_ps(dv_dk, _mm256_cvtepi32_ps(x), facc[u]);
        }
    }
    let mut lane = [0f32; ROWS];
    for u in 0..N {
        _mm256_storeu_ps(lane.as_mut_ptr(), facc[u]);
        for k in 0..ROWS {
            out[u * ROWS + Q5_LANES[k] as usize] = lane[k];
        }
    }
}

/// Eight output rows of a repacked Q5_0 tile against `nb` activation rows.
///
/// The activation is the ordinary per-32 `QuantAct` layout, so there is no
/// interleave to build and the GEMV and the GEMM read the same bytes. Both use
/// `q5_08_group`, so a row's result is bit-identical at every batch width.
///
/// # Safety
///
/// The caller must have checked that the CPU has AVX2, FMA and F16C.
#[target_feature(enable = "avx2,fma,f16c")]
#[cfg(feature = "fmt-legacy")]
pub unsafe fn q5_08_gemm(tile: &[u8], n_blk: usize, acts: &[QuantAct], nb: usize, out: &mut [f32]) {
    assert!(
        !acts.is_empty() && nb <= acts.len(),
        "more activations than rows"
    );
    assert!(
        out.len() >= nb * ROWS,
        "the output holds fewer than eight rows per activation"
    );
    let mut b = 0;
    while b + 4 <= nb {
        q5_08_group::<4>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]);
        b += 4;
    }
    match nb - b {
        3 => q5_08_group::<3>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]),
        2 => q5_08_group::<2>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]),
        1 => q5_08_group::<1>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]),
        _ => {}
    }
}

/// Eight output rows of a repacked Q5_0 tile against one to three activations.
///
/// The decode path. It is the batched kernel with a narrow batch — the same
/// arithmetic, so the GEMV and the GEMM agree bit for bit.
///
/// # Safety
///
/// The caller must have checked that the CPU has AVX2, FMA and F16C.
#[target_feature(enable = "avx2,fma,f16c")]
#[cfg(feature = "fmt-legacy")]
pub unsafe fn q5_08_gemv(tile: &[u8], n_blk: usize, acts: &[QuantAct], nb: usize, out: &mut [f32]) {
    assert!((1..=3).contains(&nb), "the GEMV takes one to three rows");
    q5_08_gemm(tile, n_blk, acts, nb, out)
}

/// Eight output rows of a repacked Q8_0 tile against `N` activation rows.
///
/// One Q8_0 block is 32 weights, so the tile is one block per row: two 32-byte
/// vectors hold the eight rows' signed codes for a window (four rows each), one
/// eight-byte group per row. `vpmaddubsw` is unsigned × signed, so the weights go
/// in as `|w|` and the sign moves onto the activation; the two int32 partials a
/// row gets per window accumulate in int32, and the block's row sums fall out of
/// one `vphaddd` in the lane order [`Q5_LANES`] names.
///
/// The eight int32 lane sums are exact and the per-block float fold is the same
/// expression the scalar reference uses, so the GEMV and the GEMM agree bit for
/// bit and a row's bytes do not depend on the batch width.
///
/// # Safety
///
/// The caller must have checked AVX2, FMA and F16C. The tile must hold `n_blk`
/// tiles, and the activation must carry the per-32 layout.
#[target_feature(enable = "avx2,fma,f16c")]
#[cfg(feature = "fmt-legacy")]
unsafe fn q8_08_group<const N: usize>(
    tile: &[u8],
    n_blk: usize,
    acts: &[QuantAct],
    out: &mut [f32],
) {
    assert!((1..=4).contains(&N), "one to four activation rows");
    assert!(out.len() >= N * ROWS, "the output holds eight rows per row");
    let ones = _mm256_set1_epi16(1);
    let lanes = _mm256_loadu_si256(Q5_LANES.as_ptr() as *const __m256i);
    let pf = crate::simd::rows8_prefetch();
    let mut facc = [_mm256_setzero_ps(); N];
    for t in 0..n_blk {
        let b = tile.as_ptr().add(t * Q8_08::SIZE);
        crate::simd::prefetch_ahead(b, pf, 5);
        // The eight scales, in the lane order the `vphaddd` leaves the sums in.
        let dv = _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(
            _mm256_castps_si256(_mm256_cvtph_ps(_mm_loadu_si128(
                b.add(crate::kq::q8_d()) as *const __m128i
            ))),
            lanes,
        ));
        let mut acc_lo = [_mm256_setzero_si256(); N];
        let mut acc_hi = [_mm256_setzero_si256(); N];
        for w in 0..crate::kq::Q8_0_WINDOWS {
            let lo = _mm256_loadu_si256(
                b.add(crate::kq::q8_qs() + w * crate::kq::Q8_WINDOW) as *const __m256i
            );
            let hi = _mm256_loadu_si256(
                b.add(crate::kq::q8_qs() + w * crate::kq::Q8_WINDOW + 32) as *const __m256i
            );
            // `VPMADDUBSW` multiplies unsigned bytes by signed ones: the weights
            // go in as |w| and their sign moves onto the activation.
            let absw_lo = _mm256_sign_epi8(lo, lo);
            let absw_hi = _mm256_sign_epi8(hi, hi);
            for u in 0..N {
                let av = _mm256_set1_epi64x(
                    (acts[u].q.as_ptr().add(t * crate::kq::Q8_0_WEIGHTS + w * 8) as *const i64)
                        .read_unaligned(),
                );
                let sa_lo = _mm256_sign_epi8(av, lo);
                let sa_hi = _mm256_sign_epi8(av, hi);
                // Two products per int16 lane, four weights per int32 partial.
                acc_lo[u] = _mm256_add_epi32(
                    acc_lo[u],
                    _mm256_madd_epi16(_mm256_maddubs_epi16(absw_lo, sa_lo), ones),
                );
                acc_hi[u] = _mm256_add_epi32(
                    acc_hi[u],
                    _mm256_madd_epi16(_mm256_maddubs_epi16(absw_hi, sa_hi), ones),
                );
            }
        }
        for u in 0..N {
            let s = _mm256_hadd_epi32(acc_lo[u], acc_hi[u]);
            let dv_dk = _mm256_mul_ps(dv, _mm256_set1_ps(*acts[u].d.get_unchecked(t)));
            facc[u] = _mm256_fmadd_ps(dv_dk, _mm256_cvtepi32_ps(s), facc[u]);
        }
    }
    let mut lane = [0f32; ROWS];
    for u in 0..N {
        _mm256_storeu_ps(lane.as_mut_ptr(), facc[u]);
        for k in 0..ROWS {
            out[u * ROWS + Q5_LANES[k] as usize] = lane[k];
        }
    }
}

/// Eight output rows of a repacked Q8_0 tile against `nb` activation rows.
///
/// The activation is the ordinary per-32 `QuantAct` layout, so there is no
/// interleave to build and the GEMV and the GEMM read the same bytes. Both use
/// `q8_08_group`, so a row's result is bit-identical at every batch width.
///
/// # Safety
///
/// The caller must have checked AVX2, FMA and F16C.
#[target_feature(enable = "avx2,fma,f16c")]
#[cfg(feature = "fmt-legacy")]
pub unsafe fn q8_08_gemm(tile: &[u8], n_blk: usize, acts: &[QuantAct], nb: usize, out: &mut [f32]) {
    assert!(
        !acts.is_empty() && nb <= acts.len(),
        "more activations than rows"
    );
    assert!(
        out.len() >= nb * ROWS,
        "the output holds fewer than eight rows per activation"
    );
    let mut b = 0;
    while b + 4 <= nb {
        q8_08_group::<4>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]);
        b += 4;
    }
    match nb - b {
        3 => q8_08_group::<3>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]),
        2 => q8_08_group::<2>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]),
        1 => q8_08_group::<1>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]),
        _ => {}
    }
}

/// Eight output rows of a repacked Q8_0 tile against one to three activations.
///
/// The decode path. It is the batched kernel with a narrow batch — the same
/// arithmetic, so the GEMV and the GEMM agree bit for bit.
///
/// # Safety
///
/// The caller must have checked AVX2, FMA and F16C.
#[target_feature(enable = "avx2,fma,f16c")]
#[cfg(feature = "fmt-legacy")]
pub unsafe fn q8_08_gemv(tile: &[u8], n_blk: usize, acts: &[QuantAct], nb: usize, out: &mut [f32]) {
    assert!((1..=3).contains(&nb), "the GEMV takes one to three rows");
    q8_08_gemm(tile, n_blk, acts, nb, out)
}

/// The shuffle that spreads the eight rows' fifth-bit bytes across a ZMM.
///
/// Output byte `r * 8 + k` takes source byte `r` of the 128-bit lane, and every
/// lane of the broadcast holds the same eight bytes, so one control serves all
/// eight rows.
#[cfg(feature = "fmt-legacy")]
static Q5_SPREAD_ZMM: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut lane = 0;
    while lane < 4 {
        let mut k = 0;
        while k < 8 {
            t[lane * 16 + k] = (2 * lane) as u8;
            t[lane * 16 + 8 + k] = (2 * lane + 1) as u8;
            k += 1;
        }
        lane += 1;
    }
    t
};

/// Eight output rows of a repacked Q5_0 tile against `N` activation rows, on the
/// AVX-512 tier. The group shares each block's code spread and activation
/// offset; eight rows are the widest that fits the accumulators (S5.1).
///
/// One Q5_0 block is 32 weights, so the eight-row tile is one block per row: the
/// weight side is two 64-byte windows, each holding eight rows' eight nibbles.
/// The fifth bits are spread with one `vpshufb` per group and OR'd into the
/// nibbles to make the 5-bit codes, and `vpdpbusd` accumulates the four groups
/// of a block straight into int32: no int16 stage, no saturation.
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`]. The tile must hold `n_blk`
/// tiles, and the activation must carry the per-32 layout.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[cfg(feature = "fmt-legacy")]
unsafe fn q5_08_group_zmm<const N: usize>(
    tile: &[u8],
    n_blk: usize,
    acts: &[QuantAct],
    out: &mut [f32],
) {
    assert!((1..=8).contains(&N), "one to eight activation rows");
    assert!(out.len() >= N * ROWS, "the output holds eight rows per row");
    let lownib = _mm512_set1_epi8(0x0F);
    let ten = _mm512_set1_epi8(0x10);
    let ctl = _mm512_loadu_si512(Q5_SPREAD_ZMM.as_ptr() as *const __m512i);
    // The bit each of a group's eight weights is tested against: byte `k` of a
    // row carries weight `8·group + k`, so it is tested against `1 << k`.
    let bitmask = _mm512_set1_epi64(0x8040_2010_0804_0201u64 as i64);
    let mut facc = [_mm256_setzero_ps(); N];
    for t in 0..n_blk {
        let b = tile.as_ptr().add(t * Q5_08::SIZE);
        // The tile's rows are in natural order: no lane permutation is needed.
        let dv = _mm256_cvtph_ps(_mm_loadu_si128(b.add(crate::kq::q5_d()) as *const __m128i));
        let mut acc = [_mm512_setzero_si512(); N];
        for w in 0..2 {
            let v = _mm512_loadu_si512(
                b.add(crate::kq::q5_qs() + w * crate::kq::Q5_WINDOW) as *const __m512i
            );
            let vlo = _mm512_and_si512(v, lownib);
            let vhi = _mm512_and_si512(_mm512_srli_epi16(v, 4), lownib);
            for half in 0..2 {
                let h = w + 2 * half;
                // The group's eight fifth bits, one byte per row, spread to one
                // byte per weight per row and turned into 0x10 or 0.
                let mask = _mm512_set1_epi64(
                    (b.add(crate::kq::q5_qh() + h * 8) as *const u64).read_unaligned() as i64,
                );
                let hi = _mm512_maskz_mov_epi8(
                    _mm512_cmpeq_epi8_mask(
                        _mm512_and_si512(_mm512_shuffle_epi8(mask, ctl), bitmask),
                        bitmask,
                    ),
                    ten,
                );
                let codes = if half == 0 {
                    _mm512_or_si512(vlo, hi)
                } else {
                    _mm512_or_si512(vhi, hi)
                };
                for u in 0..N {
                    let av = bcast8(acts[u].q.as_ptr().add(t * Q5_0_WEIGHTS + h * 8) as *const u8);
                    acc[u] = _mm512_dpbusd_epi32(acc[u], codes, av);
                }
            }
        }
        for u in 0..N {
            // The bias identity: codes are 0..31 with offset 16, so subtract
            // 16·Σq once per block, exactly, in int32.
            let s = compact8(acc[u]);
            let sum = _mm256_set1_epi32(*acts[u].sums.get_unchecked(t));
            let x = _mm256_sub_epi32(s, _mm256_slli_epi32(sum, 4));
            let dv_dk = _mm256_mul_ps(dv, _mm256_set1_ps(*acts[u].d.get_unchecked(t)));
            facc[u] = _mm256_fmadd_ps(dv_dk, _mm256_cvtepi32_ps(x), facc[u]);
        }
    }
    let mut lane = [0f32; ROWS];
    for u in 0..N {
        _mm256_storeu_ps(lane.as_mut_ptr(), facc[u]);
        out[u * ROWS..u * ROWS + ROWS].copy_from_slice(&lane);
    }
}

/// Eight output rows of a repacked Q5_0 tile against `nb` activation rows, on
/// the AVX-512 tier.
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`].
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[cfg(feature = "fmt-legacy")]
pub unsafe fn q5_08_gemm_zmm(
    tile: &[u8],
    n_blk: usize,
    acts: &[QuantAct],
    nb: usize,
    out: &mut [f32],
) {
    assert!(
        !acts.is_empty() && nb <= acts.len(),
        "more activations than rows"
    );
    assert!(
        out.len() >= nb * ROWS,
        "the output holds fewer than eight rows per activation"
    );
    let mut b = 0;
    // Whole eight-row groups first: the wider group shares each block's decode
    // between twice as many activation rows.
    while b + 8 <= nb {
        q5_08_group_zmm::<8>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]);
        b += 8;
    }
    match nb - b {
        7 => q5_08_group_zmm::<7>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]),
        6 => q5_08_group_zmm::<6>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]),
        5 => q5_08_group_zmm::<5>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]),
        4 => q5_08_group_zmm::<4>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]),
        3 => q5_08_group_zmm::<3>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]),
        2 => q5_08_group_zmm::<2>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]),
        1 => q5_08_group_zmm::<1>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]),
        _ => {}
    }
}

/// Eight output rows of a repacked Q5_0 tile against one to three activations,
/// on the AVX-512 tier.
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`].
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[cfg(feature = "fmt-legacy")]
pub unsafe fn q5_08_gemv_zmm(
    tile: &[u8],
    n_blk: usize,
    acts: &[QuantAct],
    nb: usize,
    out: &mut [f32],
) {
    assert!((1..=3).contains(&nb), "the GEMV takes one to three rows");
    q5_08_gemm_zmm(tile, n_blk, acts, nb, out)
}

/// Eight output rows of a repacked Q8_0 tile against `N` activation rows, on the
/// AVX-512 tier.
///
/// One Q8_0 block is 32 weights, so the tile is one block per row: a 64-byte
/// window holds the eight rows' eight signed codes, and `vpdpbusd` accumulates
/// four products per int32 lane straight into a zeroed accumulator. The signed
/// weights are handled by taking `|w|` as the unsigned operand and negating the
/// activation where the weight was negative; a zero weight contributes nothing
/// whatever the activation does. The two int32 partials a row gets are summed
/// exactly (`compact8`) and the per-block float fold is the AVX2 kernel's
/// expression, so the two tiers agree bit for bit.
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`]. The tile must hold `n_blk`
/// tiles, and the activation must carry the per-32 layout.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[cfg(feature = "fmt-legacy")]
unsafe fn q8_08_group_zmm<const N: usize>(
    tile: &[u8],
    n_blk: usize,
    acts: &[QuantAct],
    out: &mut [f32],
) {
    assert!((1..=4).contains(&N), "one to four activation rows");
    assert!(out.len() >= N * ROWS, "the output holds eight rows per row");
    let zero = _mm512_setzero_si512();
    let pf = crate::simd::rows8_prefetch();
    let mut facc = [_mm256_setzero_ps(); N];
    for t in 0..n_blk {
        let b = tile.as_ptr().add(t * Q8_08::SIZE);
        crate::simd::prefetch_ahead(b, pf, 5);
        // The tile's rows are in natural order: no lane permutation is needed.
        let dv = _mm256_cvtph_ps(_mm_loadu_si128(b.add(crate::kq::q8_d()) as *const __m128i));
        let mut acc = [_mm512_setzero_si512(); N];
        for w in 0..crate::kq::Q8_0_WINDOWS {
            let v = _mm512_loadu_si512(
                b.add(crate::kq::q8_qs() + w * crate::kq::Q8_WINDOW) as *const __m512i
            );
            let absw = _mm512_abs_epi8(v);
            let neg = _mm512_cmpgt_epi8_mask(zero, v);
            for u in 0..N {
                let av = bcast8(
                    acts[u].q.as_ptr().add(t * crate::kq::Q8_0_WEIGHTS + w * 8) as *const u8
                );
                let sa = _mm512_mask_sub_epi8(av, neg, zero, av);
                acc[u] = _mm512_dpbusd_epi32(acc[u], absw, sa);
            }
        }
        for u in 0..N {
            let s = compact8(acc[u]);
            let dv_dk = _mm256_mul_ps(dv, _mm256_set1_ps(*acts[u].d.get_unchecked(t)));
            facc[u] = _mm256_fmadd_ps(dv_dk, _mm256_cvtepi32_ps(s), facc[u]);
        }
    }
    let mut lane = [0f32; ROWS];
    for u in 0..N {
        _mm256_storeu_ps(lane.as_mut_ptr(), facc[u]);
        out[u * ROWS..u * ROWS + ROWS].copy_from_slice(&lane);
    }
}

/// Eight output rows of a repacked Q8_0 tile against `nb` activation rows, on the
/// AVX-512 tier.
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`].
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[cfg(feature = "fmt-legacy")]
pub unsafe fn q8_08_gemm_zmm(
    tile: &[u8],
    n_blk: usize,
    acts: &[QuantAct],
    nb: usize,
    out: &mut [f32],
) {
    assert!(
        !acts.is_empty() && nb <= acts.len(),
        "more activations than rows"
    );
    assert!(
        out.len() >= nb * ROWS,
        "the output holds fewer than eight rows per activation"
    );
    let mut b = 0;
    while b + 4 <= nb {
        q8_08_group_zmm::<4>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]);
        b += 4;
    }
    match nb - b {
        3 => q8_08_group_zmm::<3>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]),
        2 => q8_08_group_zmm::<2>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]),
        1 => q8_08_group_zmm::<1>(tile, n_blk, &acts[b..], &mut out[b * ROWS..]),
        _ => {}
    }
}

/// Eight output rows of a repacked Q8_0 tile against one to three activations,
/// on the AVX-512 tier.
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`].
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[cfg(feature = "fmt-legacy")]
pub unsafe fn q8_08_gemv_zmm(
    tile: &[u8],
    n_blk: usize,
    acts: &[QuantAct],
    nb: usize,
    out: &mut [f32],
) {
    assert!((1..=3).contains(&nb), "the GEMV takes one to three rows");
    q8_08_gemm_zmm(tile, n_blk, acts, nb, out)
}

// ---------------------------------------------------------------------------
// The 8-bit prompt form (S5.4a): build it, and multiply with it
// ---------------------------------------------------------------------------
//
// `crate::kq8` defines the form and its scalar twin; these are the AVX-512 bodies
// of both, asserted bit for bit equal to the twin at every width. The arithmetic
// is the fork's (`docs/design/s5.4-fast-prompt.md` §2):
//
//   * build: the block's 256 weights as f32 with the format's own formula, the
//     largest magnitude, `dq = m/127`, `id = 1/dq`, `round_to_nearest_even(w·id)`;
//   * multiply: `vpdpbusd` over the biased bytes, one int32 subtract for the 128
//     bias and one `fma` per (row, super-block).
//
// The bound on the integer sums: an int32 lane of `vpdpbusd` sees four products
// per instruction, and a super-block is 32 instructions per (row, block), so a
// lane accumulates 128 products of a byte that is at most 255 (the biased code)
// and an activation that is at most 127 in magnitude: 128 · 255 · 127 = 4 145 280.
// `vpdpbusd`'s int32 accumulation wraps rather than saturates, and the sum is six
// orders of magnitude inside 2^31, and `compact8` adds two such lanes (8 290 560).
// The 128 bias is then subtracted exactly (−128 · Σa, |Σa| ≤ 32 512), and the
// result is at most 256 · 127 · 127 = 4 129 024 in magnitude — an integer f32
// represents exactly, so the conversion to float loses nothing.

/// The `f32` at `p`, or the SIMD register holding it: the eight scales of one
/// super-block of the form.
#[inline(always)]
unsafe fn q8k_scales(t: *const u8) -> __m256 {
    _mm256_loadu_ps(t.add(crate::kq8::Q8K_D) as *const f32)
}

/// The largest of eight floats, by scalar maxes: the reduction the twin's loop does.
#[inline(always)]
unsafe fn hmax8(v: __m256) -> f32 {
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), v);
    let mut m = 0.0f32;
    for &x in lanes.iter() {
        if x > m {
            m = x;
        }
    }
    m
}

/// The 8-bit form of one (row, super-block) from its 256 f32 weights: the scale
/// and the 32 groups of codes, written into `form`.
///
/// The operations are the twin's, in the twin's order: `dq = m / 127` (a division),
/// `id = 1 / dq`, `round_to_nearest_even(w · id)` and a saturating int8 pack,
/// then the +128 bias of `vpdpbusd`'s unsigned operand.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn q8k_requant_store(
    form: &mut [u8],
    n_sb: usize,
    sb: usize,
    row: usize,
    w: &[f32; crate::kq8::Q8K_WEIGHTS],
) -> f32 {
    assert!(
        form.len() >= n_sb * crate::kq8::Q8K_SIZE,
        "the form holds fewer than n_sb super-blocks"
    );
    let sign = _mm256_set1_ps(-0.0);
    let mut vmax = _mm256_setzero_ps();
    for i in 0..crate::kq8::Q8K_GROUPS {
        let v = _mm256_loadu_ps(w.as_ptr().add(i * 8));
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign, v));
    }
    let m = hmax8(vmax);
    let dq = m / 127.0f32;
    let id = if dq != 0.0 { 1.0f32 / dq } else { 0.0 };
    let idv = _mm256_set1_ps(id);
    let bias = _mm_set1_epi8(-128);
    let p = form.as_mut_ptr();
    for i in 0..crate::kq8::Q8K_GROUPS {
        let v = _mm256_mul_ps(_mm256_loadu_ps(w.as_ptr().add(i * 8)), idv);
        // `_MM_ROUND_NEAREST` is round-to-nearest-even with no exception, which is
        // what `_mm256_cvtps_epi32` then sees as an integer.
        let r = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(v);
        let c = _mm256_cvtps_epi32(r);
        // `vpmovsdb`: the saturating pack the fork's `vpacksdw`/`vpacksswb` pair is.
        let bytes = _mm_xor_si128(_mm256_cvtsepi32_epi8(c), bias);
        _mm_storel_epi64(
            p.add(crate::kq8::code_at(sb, i, row, 0)) as *mut __m128i,
            bytes,
        );
    }
    std::ptr::write_unaligned(p.add(crate::kq8::scale_at(sb, row)) as *mut f32, dq);
    dq
}

/// The 8-bit form of `n_sb` repacked Q4_K super-blocks, on the AVX-512 tier.
///
/// The weights are the fork's: `fma((q·Ld) as f32, d, (−dmin)·Lm)` per weight,
/// which is one fma of an exact int16 product with the sub-block's min term.
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`]. The tile must hold `n_sb`
/// super-blocks and `form` `n_sb · Q8K_SIZE` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub unsafe fn q8k_build_q4k_zmm(tile: &[u8], n_sb: usize, form: &mut [u8]) {
    assert!(
        tile.len() >= n_sb * Q4K8::SIZE,
        "the tile holds fewer than n_sb super-blocks"
    );
    assert!(
        form.len() >= n_sb * crate::kq8::Q8K_SIZE,
        "the form holds fewer than n_sb super-blocks"
    );
    let lownib = _mm256_set1_epi8(0x0F);
    // The eight rows' six-bit scales and mins, unpacked once per super-block: two
    // 8-byte loads and a shift per field, where a `tile_q4k_scale` call per weight
    // group was 90 % of this conversion's time.
    let mut lds = [[0i32; 8]; 8];
    let mut lms = [[0i32; 8]; 8];
    for sb in 0..n_sb {
        let ts = &tile[sb * Q4K8::SIZE..(sb + 1) * Q4K8::SIZE];
        for sub in 0..8 {
            let at = crate::kq::q4_scm() + sub * crate::kq::Q4_SCM_STRIDE;
            let sc = u64::from_le_bytes(ts[at..at + 8].try_into().unwrap());
            let mn = u64::from_le_bytes(ts[at + 6..at + 14].try_into().unwrap());
            for row in 0..ROWS {
                lds[row][sub] = ((sc >> (6 * row)) & 63) as i32;
                lms[row][sub] = ((mn >> (6 * row)) & 63) as i32;
            }
        }
        let t = ts.as_ptr();
        let mut w = [0.0f32; crate::kq8::Q8K_WEIGHTS];
        for row in 0..ROWS {
            let d = f16(u16::from_le_bytes([
                ts[crate::kq::q4_d() + row * 2],
                ts[crate::kq::q4_d() + row * 2 + 1],
            ]));
            let dmin = f16(u16::from_le_bytes([
                ts[crate::kq::q4_dmin() + row * 2],
                ts[crate::kq::q4_dmin() + row * 2 + 1],
            ]));
            let dv = _mm256_set1_ps(d);
            for sub in 0..8 {
                let ld = lds[row][sub];
                let lm = lms[row][sub];
                // The fork's `vm = dmin * (-1)`, then `mm = vm * Lm`.
                let mm = _mm256_set1_ps((-dmin) * lm as f32);
                let ldv = _mm256_set1_epi32(ld);
                // The row's 32 nibble bytes of this sub-block: four eight-byte
                // chunks, one window apart.
                let base = crate::kq::q4_qs() + (sub / 2) * 4 * 64 + row * 8;
                let g0 = _mm_loadl_epi64(t.add(base) as *const __m128i);
                let g1 = _mm_loadl_epi64(t.add(base + 64) as *const __m128i);
                let g2 = _mm_loadl_epi64(t.add(base + 128) as *const __m128i);
                let g3 = _mm_loadl_epi64(t.add(base + 192) as *const __m128i);
                let nib = _mm256_set_m128i(_mm_unpacklo_epi64(g2, g3), _mm_unpacklo_epi64(g0, g1));
                let v = if sub % 2 == 0 {
                    _mm256_and_si256(nib, lownib)
                } else {
                    _mm256_and_si256(_mm256_srli_epi16(nib, 4), lownib)
                };
                let lo = _mm256_castsi256_si128(v);
                let hi = _mm256_extracti128_si256(v, 1);
                for (i, bytes) in [lo, _mm_srli_si128::<8>(lo), hi, _mm_srli_si128::<8>(hi)]
                    .iter()
                    .enumerate()
                {
                    let q = _mm256_cvtepu8_epi32(*bytes);
                    let qld = _mm256_mullo_epi32(q, ldv);
                    let f = _mm256_cvtepi32_ps(qld);
                    let wv = _mm256_fmadd_ps(f, dv, mm);
                    _mm256_storeu_ps(w.as_mut_ptr().add(sub * 32 + i * 8), wv);
                }
            }
            q8k_requant_store(form, n_sb, sb, row, &w);
        }
    }
}

/// The 8-bit form of `n_sb` repacked Q5_0 super-blocks (eight blocks each), on
/// the AVX-512 tier.
///
/// The format's own formula is `w = d · (q − 16)`; the requantisation that
/// follows is Q4_K's, so the same kernel multiplies with the result.
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`], and `n_blk` must be a multiple of
/// eight. The tile must hold `n_blk` blocks and `form` as many super-blocks.
#[cfg(feature = "fmt-legacy")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub unsafe fn q8k_build_q5_0_zmm(tile: &[u8], n_blk: usize, form: &mut [u8]) {
    assert!(
        tile.len() >= n_blk * Q5_08::SIZE,
        "the tile holds fewer than n_blk blocks"
    );
    let n_sb = n_blk.div_ceil(crate::kq8::Q8K_WEIGHTS / Q5_0_WEIGHTS);
    assert!(
        form.len() >= n_sb * crate::kq8::Q8K_SIZE,
        "the form holds fewer than n_blk blocks"
    );
    let lownib = _mm_set1_epi8(0x0F);
    // The bit each of a row's eight codes is tested against, and the value a set
    // bit adds: `qh`'s bit `k` is the fifth bit of weight `8h + k`.
    let bit = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0);
    let fifth = _mm_set1_epi8(16);
    for sb in 0..n_sb {
        let b0 = sb * 8;
        let nb = (n_blk - b0).min(8);
        let ts = &tile[b0 * Q5_08::SIZE..(b0 + nb) * Q5_08::SIZE];
        let t = ts.as_ptr();
        for row in 0..ROWS {
            let mut w = [0.0f32; crate::kq8::Q8K_WEIGHTS];
            for b in 0..nb {
                let at = b * Q5_08::SIZE;
                let d = f16(u16::from_le_bytes([
                    ts[at + crate::kq::q5_d() + row * 2],
                    ts[at + crate::kq::q5_d() + row * 2 + 1],
                ]));
                let dv = _mm256_set1_ps(d);
                for h in 0..4 {
                    let qs = t.add(
                        at + crate::kq::q5_qs()
                            + (h % 2) * crate::kq::Q5_WINDOW
                            + row * crate::kq::Q5_QS_ROW,
                    );
                    let bytes = _mm_loadl_epi64(qs as *const __m128i);
                    let nib = if h < 2 {
                        _mm_and_si128(bytes, lownib)
                    } else {
                        _mm_and_si128(_mm_srli_epi16(bytes, 4), lownib)
                    };
                    let qh = _mm_set1_epi8(*t.add(at + crate::kq::q5_qh() + h * 8 + row) as i8);
                    // `0xFF` where the bit is set, then 16 there.
                    let set = _mm_cmpeq_epi8(_mm_and_si128(qh, bit), bit);
                    let code = _mm_or_si128(nib, _mm_and_si128(set, fifth));
                    let c = _mm256_cvtepu8_epi32(code);
                    let v = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_sub_epi32(c, _mm256_set1_epi32(16))),
                        dv,
                    );
                    _mm256_storeu_ps(w.as_mut_ptr().add(b * 32 + h * 8), v);
                }
            }
            q8k_requant_store(form, n_sb, sb, row, &w);
        }
    }
}

/// The 8-bit form of `n_sb` repacked Q6_K super-blocks, on the AVX-512 tier.
///
/// Q6_K's own arithmetic is the int16 product `(q − 32)·L`, exact and never
/// multiplied by `d`; the form's scale is `d · max|p| / 127` (or exactly `d` in
/// the exact case), so the products are what is requantised.
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`]. The tile must hold `n_sb`
/// super-blocks and `form` `n_sb · Q8K_SIZE` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub unsafe fn q8k_build_q6k_zmm(tile: &[u8], n_sb: usize, form: &mut [u8]) {
    assert!(
        tile.len() >= n_sb * Q6K8::SIZE,
        "the tile holds fewer than n_sb super-blocks"
    );
    assert!(
        form.len() >= n_sb * crate::kq8::Q8K_SIZE,
        "the form holds fewer than n_sb super-blocks"
    );
    let lownib = _mm_set1_epi8(0x0F);
    let three = _mm_set1_epi8(0x03);
    for sb in 0..n_sb {
        let ts = &tile[sb * Q6K8::SIZE..(sb + 1) * Q6K8::SIZE];
        let t = ts.as_ptr();
        for row in 0..ROWS {
            let d = f16(u16::from_le_bytes([
                ts[crate::kq::q6_d() + row * 2],
                ts[crate::kq::q6_d() + row * 2 + 1],
            ]));
            let mut p = [0i32; crate::kq8::Q8K_WEIGHTS];
            for run in 0..16 {
                let c = run / 8;
                let g = (run % 8) / 2;
                let hf = run % 2;
                let nib_at = if g % 2 == 0 { 0 } else { 32 };
                let high = g >= 2;
                let ql = crate::kq::q6_ql() + (c * 8 + nib_at / 8 + hf * 2) * 64 + row * 8;
                let qh = crate::kq::q6_qh() + (c * 4 + hf * 2) * 64 + row * 8;
                let l = _mm_unpacklo_epi64(
                    _mm_loadl_epi64(t.add(ql) as *const __m128i),
                    _mm_loadl_epi64(t.add(ql + 64) as *const __m128i),
                );
                let nib = if high {
                    _mm_and_si128(_mm_srli_epi16(l, 4), lownib)
                } else {
                    _mm_and_si128(l, lownib)
                };
                let hbits = _mm_unpacklo_epi64(
                    _mm_loadl_epi64(t.add(qh) as *const __m128i),
                    _mm_loadl_epi64(t.add(qh + 64) as *const __m128i),
                );
                // `_mm_srlv_epi32` is variable but works on 32-bit lanes; the
                // high bits are two per byte, so a 16-bit shift is what we want
                // and `g` is a loop constant: pick it with a match.
                let shifted = match g {
                    0 => hbits,
                    1 => _mm_srli_epi16(hbits, 2),
                    2 => _mm_srli_epi16(hbits, 4),
                    _ => _mm_srli_epi16(hbits, 6),
                };
                let mask = _mm_and_si128(shifted, three);
                let code = _mm_or_si128(nib, _mm_slli_epi16(mask, 4));
                let sc = ts[crate::kq::q6_sc() + run * 8 + row] as i8 as i32;
                let pv = _mm512_mullo_epi32(
                    _mm512_sub_epi32(_mm512_cvtepu8_epi32(code), _mm512_set1_epi32(32)),
                    _mm512_set1_epi32(sc),
                );
                _mm512_storeu_si512(p.as_mut_ptr().add(run * 16) as *mut __m512i, pv);
            }
            // `m = max |p|`, as the twin's int loop.
            let mut vmax = _mm512_setzero_si512();
            for i in 0..16 {
                let v = _mm512_loadu_si512(p.as_ptr().add(i * 16) as *const __m512i);
                vmax = _mm512_max_epi32(vmax, _mm512_abs_epi32(v));
            }
            let mut lanes = [0i32; 16];
            _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, vmax);
            let mut m = 0i32;
            for &x in lanes.iter() {
                if x > m {
                    m = x;
                }
            }
            let dnew = m as f32 * (1.0f32 / 127.0f32);
            // The fork's exact case: `dnew < 1` keeps the products and the scale
            // `d · 1`. Otherwise the codes are `round(p / dnew)` and the scale is
            // `d · dnew`.
            let exact = dnew < 1.0;
            let id = if exact {
                0.0
            } else if dnew.abs() > 1e-9 {
                1.0f32 / dnew
            } else {
                0.0
            };
            let scale = if exact { d } else { d * dnew };
            let idv = _mm256_set1_ps(id);
            let bias = _mm_set1_epi8(-128);
            let ptr = form.as_mut_ptr();
            for gi in 0..crate::kq8::Q8K_GROUPS {
                let v = _mm256_loadu_si256(p.as_ptr().add(gi * 8) as *const __m256i);
                // The exact case stores the products, as the fork's `vpacksdw` does;
                // the rounding case is `round(p · 1/dnew)` and the same saturating pack.
                let c = if exact {
                    v
                } else {
                    _mm256_cvtps_epi32(_mm256_round_ps::<
                        { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
                    >(_mm256_mul_ps(
                        _mm256_cvtepi32_ps(v),
                        idv,
                    )))
                };
                let bytes = _mm_xor_si128(_mm256_cvtsepi32_epi8(c), bias);
                _mm_storel_epi64(
                    ptr.add(crate::kq8::code_at(sb, gi, row, 0)) as *mut __m128i,
                    bytes,
                );
            }
            std::ptr::write_unaligned(ptr.add(crate::kq8::scale_at(sb, row)) as *mut f32, scale);
        }
    }
}

/// Eight output rows of an 8-bit form against `N` activation rows, on the
/// AVX-512 tier.
///
/// The group is eight activation rows, as in [`q4k8_group_codes_zmm`]: eight
/// integer sums and eight float accumulators fill sixteen registers, and the
/// weight operand and its scale need the rest. The weight load is shared by the
/// rows; the activation broadcast is one per (row, group of eight weights).
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`]. The form must hold `n_sb`
/// super-blocks, the activation at least as many, and `out` `(row0+N)·8` floats.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn q8k_group_zmm<const N: usize>(
    form: &[u8],
    n_sb: usize,
    groups: usize,
    acts: &KqActs,
    row0: usize,
    out: &mut [f32],
) {
    assert!((1..=8).contains(&N), "one to eight activation rows");
    assert!(
        out.len() >= (row0 + N) * ROWS,
        "the output holds eight rows per row"
    );
    let mut facc = [_mm256_setzero_ps(); N];
    let mut acodes = [std::ptr::null::<u8>(); N];
    for (u, c) in acodes.iter_mut().enumerate() {
        let row = row0 + u;
        *c = acts
            .q
            .as_ptr()
            .add((row / ACT_GROUP) * n_sb * 1024 + (row % ACT_GROUP) * 8)
            .cast::<u8>();
    }
    for sb in 0..n_sb {
        let t = form.as_ptr().add(sb * crate::kq8::Q8K_SIZE);
        let dv = q8k_scales(t);
        let mut sumi = [_mm512_setzero_si512(); N];
        let soff = sb * 1024;
        // One 512-bit weight operand per (group of eight weights), shared by every
        // activation row; `vpdpbusd` gives two int32 partials per row. Only the
        // last super-block can be short; earlier ones always have all 32 groups.
        let gend = if sb + 1 == n_sb {
            groups
        } else {
            crate::kq8::Q8K_GROUPS
        };
        for g in 0..gend {
            let w = _mm512_loadu_si512(t.add(g * 64) as *const __m512i);
            for (u, s) in sumi.iter_mut().enumerate() {
                let b = acodes[u].add(soff + g * 32);
                *s = _mm512_dpbusd_epi32(*s, w, bcast8(b));
            }
        }
        for u in 0..N {
            let row = row0 + u;
            let at = ((row / ACT_GROUP) * n_sb + sb) * ACT_GROUP + row % ACT_GROUP;
            // The +128 bias of the stored bytes: `Σ (code+128)·a = Σ code·a + 128·Σa`,
            // so the bias is 128·Σa and it comes off in int32 lanes.
            let bias = _mm256_set1_epi32(128 * acts.sum256[at]);
            let s = _mm256_sub_epi32(compact8(sumi[u]), bias);
            let dk = _mm256_set1_ps(acts.d[at]);
            // One multiply (`d·dk`) and one fused multiply-add per (row, block).
            facc[u] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_mul_ps(dv, dk), facc[u]);
        }
    }
    let mut lane = [0f32; ROWS];
    for (u, acc) in facc.iter().enumerate() {
        _mm256_storeu_ps(lane.as_mut_ptr(), *acc);
        out[(row0 + u) * ROWS..(row0 + u) * ROWS + ROWS].copy_from_slice(&lane);
    }
}

/// Eight output rows of an 8-bit form against a batch of activations, on the
/// AVX-512 tier. Same group widths and tail handling as [`q4k8_gemm_zmm`].
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`]. The form must hold `n_sb`
/// super-blocks, the activation at least as many and at least `nb` rows.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub unsafe fn q8k_gemm_zmm(form: &[u8], n_sb: usize, acts: &KqActs, nb: usize, out: &mut [f32]) {
    q8k_gemm_zmm_cols(form, n_sb, crate::kq8::Q8K_GROUPS, acts, nb, out)
}

/// [`q8k_gemm_zmm`] with the last super-block limited to `groups` eight-weight
/// groups. Every skipped group would multiply a zero (padded) weight code by a
/// zero (padded) activation code and add nothing to `sumi`, and the `+128·Σa` bias
/// already reads `sum256`'s zero padded lanes, so the bits cannot move.
///
/// # Safety
/// As [`q8k_gemm_zmm`], with `groups` in `1..=32`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub unsafe fn q8k_gemm_zmm_cols(
    form: &[u8],
    n_sb: usize,
    groups: usize,
    acts: &KqActs,
    nb: usize,
    out: &mut [f32],
) {
    assert!(
        (1..=crate::kq8::Q8K_GROUPS).contains(&groups),
        "1..=32 groups"
    );
    assert!(
        form.len() >= n_sb * crate::kq8::Q8K_SIZE,
        "the form holds fewer than n_sb super-blocks"
    );
    assert!(nb <= acts.rows, "more activations than the buffer holds");
    assert!(
        acts.super_blocks() >= n_sb,
        "the activation is shorter than the weights"
    );
    assert!(
        out.len() >= nb * ROWS,
        "the output holds fewer than eight rows per activation"
    );
    let mut b0 = 0;
    while nb - b0 >= 8 {
        q8k_group_zmm::<8>(form, n_sb, groups, acts, b0, out);
        b0 += 8;
    }
    while nb - b0 >= 4 {
        q8k_group_zmm::<4>(form, n_sb, groups, acts, b0, out);
        b0 += 4;
    }
    match nb - b0 {
        3 => q8k_group_zmm::<3>(form, n_sb, groups, acts, b0, out),
        2 => q8k_group_zmm::<2>(form, n_sb, groups, acts, b0, out),
        1 => q8k_group_zmm::<1>(form, n_sb, groups, acts, b0, out),
        _ => {}
    }
}

/// Sixteen output rows of the 8-bit form — two adjacent eight-row tiles — against
/// `N` activation rows, on the AVX-512 tier.
///
/// The fork's `q8_k_r16` kernel works sixteen weight rows per activation broadcast,
/// and this is the same trade: one activation broadcast (`vpbroadcastq`) and one
/// activation cache line feed two `vpdpbusd`, one per tile, so the loop issues
/// `2 + N + 2N` instructions for `16 · N · 8` products where two calls of
/// [`q8k_group_zmm`] issue `2 · (1 + N + N)`. The byte dot is unchanged: each
/// row's integer sums are exact, and each row's epilogue is
/// [`q8k_group_zmm`]'s, operation for operation, on the same operands.
///
/// Four activation rows is the widest group that keeps sixteen accumulators (two
/// int32 and two float per activation row) plus the two weight operands and their
/// scales in the ZMM file.
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`]. `form` must hold two tiles of
/// `n_sb` super-blocks (the second tile first at `n_sb * Q8K_SIZE`), the activation
/// at least as many super-blocks and at least `row0 + N` rows, and `out`
/// `(row0 + N) · 16` floats.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn q8k_group16_zmm<const N: usize>(
    form: &[u8],
    n_sb: usize,
    acts: &KqActs,
    row0: usize,
    out: &mut [f32],
) {
    assert!((1..=4).contains(&N), "one to four activation rows");
    assert!(
        out.len() >= (row0 + N) * 2 * ROWS,
        "the output holds sixteen rows per activation"
    );
    let stride = n_sb * crate::kq8::Q8K_SIZE;
    let mut facc = [[_mm256_setzero_ps(); 2]; 4];
    let mut acodes = [std::ptr::null::<u8>(); N];
    for (u, c) in acodes.iter_mut().enumerate() {
        let row = row0 + u;
        *c = acts
            .q
            .as_ptr()
            .add((row / ACT_GROUP) * n_sb * 1024 + (row % ACT_GROUP) * 8)
            .cast::<u8>();
    }
    for sb in 0..n_sb {
        let t1 = form.as_ptr().add(sb * crate::kq8::Q8K_SIZE);
        let t2 = t1.add(stride);
        let dv1 = q8k_scales(t1);
        let dv2 = q8k_scales(t2);
        let mut s1 = [_mm512_setzero_si512(); 4];
        let mut s2 = [_mm512_setzero_si512(); 4];
        let soff = sb * 1024;
        // One 512-bit weight operand per tile per group of eight weights, and **one**
        // activation broadcast for both tiles.
        for g in 0..crate::kq8::Q8K_GROUPS {
            let w1 = _mm512_loadu_si512(t1.add(g * 64) as *const __m512i);
            let w2 = _mm512_loadu_si512(t2.add(g * 64) as *const __m512i);
            for (u, a) in acodes.iter().enumerate().take(N) {
                let b = bcast8(a.add(soff + g * 32));
                s1[u] = _mm512_dpbusd_epi32(s1[u], w1, b);
                s2[u] = _mm512_dpbusd_epi32(s2[u], w2, b);
            }
        }
        for u in 0..N {
            let row = row0 + u;
            let at = ((row / ACT_GROUP) * n_sb + sb) * ACT_GROUP + row % ACT_GROUP;
            // The +128 bias of the stored bytes, paid back once per (row, block).
            let bias = _mm256_set1_epi32(128 * acts.sum256[at]);
            let dk = _mm256_set1_ps(acts.d[at]);
            let s = [s1[u], s2[u]];
            let dv = [dv1, dv2];
            for h in 0..2 {
                let v = _mm256_sub_epi32(compact8(s[h]), bias);
                facc[u][h] =
                    _mm256_fmadd_ps(_mm256_cvtepi32_ps(v), _mm256_mul_ps(dv[h], dk), facc[u][h]);
            }
        }
    }
    let mut lane = [0f32; ROWS];
    for u in 0..N {
        for h in 0..2 {
            _mm256_storeu_ps(lane.as_mut_ptr(), facc[u][h]);
            let row = (row0 + u) * 2 * ROWS + h * ROWS;
            out[row..row + ROWS].copy_from_slice(&lane);
        }
    }
}

/// Sixteen output rows of two adjacent tiles of the 8-bit form against a batch of
/// activations, on the AVX-512 tier.
///
/// `out` is activation-major: `out[b · 16 + row]` is tile 0's row `row` for
/// `row < 8` and tile 1's row `row - 8` otherwise — the layout two calls of
/// [`q8k_gemm_zmm`] into one buffer of sixteen rows produce.
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`]. The form must hold the two tiles'
/// `2 · n_sb` super-blocks, the activation at least as many and at least `nb` rows,
/// and `out` `nb · 16` floats.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub unsafe fn q8k_gemm16_zmm(form: &[u8], n_sb: usize, acts: &KqActs, nb: usize, out: &mut [f32]) {
    assert!(
        form.len() >= 2 * n_sb * crate::kq8::Q8K_SIZE,
        "the pair holds fewer than two tiles of super-blocks"
    );
    assert!(nb <= acts.rows, "more activations than the buffer holds");
    assert!(
        acts.super_blocks() >= n_sb,
        "the activation is shorter than the weights"
    );
    assert!(
        out.len() >= nb * 2 * ROWS,
        "the output holds fewer than sixteen rows per activation"
    );
    let mut b0 = 0;
    while nb - b0 >= 4 {
        q8k_group16_zmm::<4>(form, n_sb, acts, b0, out);
        b0 += 4;
    }
    match nb - b0 {
        3 => q8k_group16_zmm::<3>(form, n_sb, acts, b0, out),
        2 => q8k_group16_zmm::<2>(form, n_sb, acts, b0, out),
        1 => q8k_group16_zmm::<1>(form, n_sb, acts, b0, out),
        _ => {}
    }
}

/// One group of activation rows against eight output rows of the per-32 form
/// (S5.4i, `crate::p32`): the same `vpdpbusd` chain as [`q8k_group_zmm`], with the
/// epilogue run once per 32 weights instead of once per 256.
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`]. The form holds `n_blk` blocks of eight
/// rows, the activation at least `n_blk` blocks and `row0 + N` rows, and `out`
/// `(row0 + N) · 8` floats.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn p32_group_zmm<const N: usize>(
    form: &[u8],
    n_blk: usize,
    acts: &crate::p32::P32Acts,
    row0: usize,
    out: &mut [f32],
) {
    use crate::p32::{P32_ACTS, P32_D, P32_GROUPS, P32_ROWS, P32_SIZE};
    assert!((1..=8).contains(&N), "one to eight activation rows");
    assert!(
        out.len() >= (row0 + N) * P32_ROWS,
        "the output holds eight rows per row"
    );
    let mut facc = [_mm256_setzero_ps(); N];
    let mut acodes = [std::ptr::null::<i8>(); N];
    for (u, c) in acodes.iter_mut().enumerate() {
        let row = row0 + u;
        *c = acts
            .q
            .as_ptr()
            .add((row / ACT_GROUP) * n_blk * P32_ACTS + (row % ACT_GROUP) * 32);
    }
    for blk in 0..n_blk {
        let t = form.as_ptr().add(blk * P32_SIZE);
        let dv = _mm256_loadu_ps(t.add(P32_D) as *const f32);
        let mut sumi = [_mm512_setzero_si512(); N];
        for j in 0..P32_GROUPS {
            let w = _mm512_loadu_si512(t.add(j * 64) as *const __m512i);
            for (u, s) in sumi.iter_mut().enumerate() {
                let b = acodes[u].add(blk * P32_ACTS + j * 8).cast::<u8>();
                *s = _mm512_dpbusd_epi32(*s, w, bcast8(b));
            }
        }
        for u in 0..N {
            let row = row0 + u;
            let at = ((row / ACT_GROUP) * n_blk + blk) * ACT_GROUP + row % ACT_GROUP;
            // The +128 bias of the stored bytes, off in int32 lanes: 128 · Σa.
            let bias = _mm256_set1_epi32(128 * acts.sums[at]);
            let s = _mm256_sub_epi32(compact8(sumi[u]), bias);
            let dk = _mm256_set1_ps(acts.d[at]);
            // One multiply (`d · dk`) and one fused multiply-add per (row, 32 weights).
            facc[u] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_mul_ps(dv, dk), facc[u]);
        }
    }
    let mut lane = [0f32; P32_ROWS];
    for (u, acc) in facc.iter().enumerate() {
        _mm256_storeu_ps(lane.as_mut_ptr(), *acc);
        out[(row0 + u) * P32_ROWS..(row0 + u) * P32_ROWS + P32_ROWS].copy_from_slice(&lane);
    }
}

/// Eight output rows of the per-32 form against a batch of activations, on the AVX-512
/// tier (S5.4i). Experimental: nothing in the engine dispatches this.
///
/// # Safety
///
/// The caller must have checked [`have_zmm512`]. The form must hold `n_blk` blocks (a
/// whole number of 256-weight super-blocks), the activation at least as many blocks and
/// at least `nb` rows, and `out` `nb · 8` floats.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub unsafe fn gemm_p32_zmm(
    form: &[u8],
    n_blk: usize,
    acts: &crate::p32::P32Acts,
    nb: usize,
    out: &mut [f32],
) {
    assert!(
        form.len() >= crate::p32::form_size(n_blk),
        "the form holds fewer than n_blk blocks"
    );
    assert!(nb <= acts.rows, "more activations than the buffer holds");
    assert!(
        nb * crate::p32::P32_ROWS <= out.len(),
        "the output holds eight rows"
    );
    let mut b0 = 0;
    while nb - b0 >= 8 {
        p32_group_zmm::<8>(form, n_blk, acts, b0, out);
        b0 += 8;
    }
    while nb - b0 >= 4 {
        p32_group_zmm::<4>(form, n_blk, acts, b0, out);
        b0 += 4;
    }
    match nb - b0 {
        3 => p32_group_zmm::<3>(form, n_blk, acts, b0, out),
        2 => p32_group_zmm::<2>(form, n_blk, acts, b0, out),
        1 => p32_group_zmm::<1>(form, n_blk, acts, b0, out),
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// The 8-bit prompt form on the AVX2 tier (S5.4d): the same integers, in 256 bits
// ---------------------------------------------------------------------------
//
// The AVX-512 body is one `vpdpbusd` per (eight-weight group, activation row):
// eight rows × eight codes × one activation row = 64 products per instruction.
// AVX2 has no byte dot product, and `vpmaddubsw` *saturates* at int16 — the trap
// `docs/design/s5.4-fast-prompt.md` §5d works out. The bound there is
//
//   `vpmaddubsw` sums two products of an unsigned byte and a signed byte into one
//   int16, so its largest magnitude is `2 · 255 · 127 = 64 770`, which does not
//   fit. The AVX-512 kernel's `vpdpbusd` does not saturate, so its bound does not
//   carry over; this body needs a formulation whose intermediate sums fit.
//
// The formulation is the `vpsignb` trick llama.cpp uses for its int8 × int8 dot
// product, and it is exact: with `c` the signed code and `a` the activation code,
//
//   1. `ws = w − 128` recovers `c` from the form's biased byte (an int8 add, exact
//      because the stored byte is `c + 128` and the bias is 128 mod 256);
//   2. `wa = |c|` as a *signed* int8, so `wa` is 0..=127 except that `c = −128`
//      leaves `wa = −128`, which is the unsigned byte 128 — still inside the bound;
//   3. `sa = sign(a, c)`, the activation with the code's sign applied to it;
//   4. `wa · sa = |c| · sign(c) · a = c · a`, and
//      `|Σ_pairs| ≤ 2 · 128 · 127 = 32 512 < 32 767`, so `vpmaddubsw` never
//      saturates even at the form's most negative code.
//
// One `vpmaddwd` against ones widens the four int16 of each (row, group) to two
// int32 lanes; 32 groups of 4 · 128 · 127 leave `2 · 32 · 4 · 128 · 127 =
// 4 161 536` in a lane, six hundred times inside int32. The +128 bias is paid
// back with `−128 · Σa` (`KqActs::sum256`) exactly as the AVX-512 body pays it,
// and the epilogue is that body's, operation for operation: one multiply `d · dk`
// and one fused multiply-add per (row, super-block), so the two tiers agree bit
// for bit.

/// Whether the AVX2 8-bit body can run: the AVX2 + FMA rung of the tier ladder
/// (`PEREGRINE_ISA=scalar` turns it off, `avx2` caps at it).
#[inline]
pub fn have_avx2() -> bool {
    crate::simd::have_batched()
}

/// The 8-bit form of one (row, super-block) from its 256 f32 weights, on the AVX2
/// tier: the scale and the 32 groups of codes, written into `form`.
///
/// The operations are the twin's, in the twin's order (`dq = m / 127`,
/// `id = 1 / dq`, `round_to_nearest_even(w · id)`, a saturating int8 pack, the
/// +128 bias), so the bytes are `crate::kq8`'s: the packing is `vpackssdw` +
/// `vpacksswb`, which clamp to the same int8 the AVX-512 body's `vpmovsdb` does.
#[inline(always)]
unsafe fn q8k_requant_store_avx2(
    form: &mut [u8],
    n_sb: usize,
    sb: usize,
    row: usize,
    w: &[f32; crate::kq8::Q8K_WEIGHTS],
) -> f32 {
    assert!(
        form.len() >= n_sb * crate::kq8::Q8K_SIZE,
        "the form holds fewer than n_sb super-blocks"
    );
    let sign = _mm256_set1_ps(-0.0);
    let mut vmax = _mm256_setzero_ps();
    for i in 0..crate::kq8::Q8K_GROUPS {
        let v = _mm256_loadu_ps(w.as_ptr().add(i * 8));
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign, v));
    }
    let m = hmax8(vmax);
    let dq = m / 127.0f32;
    let id = if dq != 0.0 { 1.0f32 / dq } else { 0.0 };
    let idv = _mm256_set1_ps(id);
    let bias = _mm_set1_epi8(-128);
    let p = form.as_mut_ptr();
    for i in 0..crate::kq8::Q8K_GROUPS {
        let v = _mm256_mul_ps(_mm256_loadu_ps(w.as_ptr().add(i * 8)), idv);
        let r = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(v);
        let c = _mm256_cvtps_epi32(r);
        // The saturating pack the fork's `vpacksdw`/`vpacksswb` pair is: two
        // saturations agree with one, because a value outside int16 is outside
        // int8 too.
        // `vpackssdw` + `vpacksswb` saturate to int8 exactly as `vpmovsdb` does; the
        // eight codes land in the low 32 bits of each 128-bit lane, four and four.
        let s16 = _mm256_packs_epi32(c, c);
        let s8 = _mm256_packs_epi16(s16, s16);
        let lo = _mm_cvtsi128_si32(_mm256_castsi256_si128(s8));
        let hi = _mm_cvtsi128_si32(_mm256_extracti128_si256(s8, 1));
        let bytes = _mm_xor_si128(
            _mm_unpacklo_epi32(_mm_cvtsi32_si128(lo), _mm_cvtsi32_si128(hi)),
            bias,
        );
        _mm_storel_epi64(
            p.add(crate::kq8::code_at(sb, i, row, 0)) as *mut __m128i,
            bytes,
        );
    }
    std::ptr::write_unaligned(p.add(crate::kq8::scale_at(sb, row)) as *mut f32, dq);
    dq
}

/// The 8-bit form of `n_sb` repacked Q4_K super-blocks, on the AVX2 tier.
///
/// # Safety
///
/// The caller must have checked [`have_avx2`]. The tile must hold `n_sb`
/// super-blocks and `form` `n_sb · Q8K_SIZE` bytes.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn q8k_build_q4k_avx2(tile: &[u8], n_sb: usize, form: &mut [u8]) {
    assert!(
        tile.len() >= n_sb * Q4K8::SIZE,
        "the tile holds fewer than n_sb super-blocks"
    );
    assert!(
        form.len() >= n_sb * crate::kq8::Q8K_SIZE,
        "the form holds fewer than n_sb super-blocks"
    );
    let lownib = _mm256_set1_epi8(0x0F);
    let mut lds = [[0i32; 8]; 8];
    let mut lms = [[0i32; 8]; 8];
    for sb in 0..n_sb {
        let ts = &tile[sb * Q4K8::SIZE..(sb + 1) * Q4K8::SIZE];
        for sub in 0..8 {
            let at = crate::kq::q4_scm() + sub * crate::kq::Q4_SCM_STRIDE;
            let sc = u64::from_le_bytes(ts[at..at + 8].try_into().unwrap());
            let mn = u64::from_le_bytes(ts[at + 6..at + 14].try_into().unwrap());
            for row in 0..ROWS {
                lds[row][sub] = ((sc >> (6 * row)) & 63) as i32;
                lms[row][sub] = ((mn >> (6 * row)) & 63) as i32;
            }
        }
        let t = ts.as_ptr();
        let mut w = [0.0f32; crate::kq8::Q8K_WEIGHTS];
        for row in 0..ROWS {
            let d = f16(u16::from_le_bytes([
                ts[crate::kq::q4_d() + row * 2],
                ts[crate::kq::q4_d() + row * 2 + 1],
            ]));
            let dmin = f16(u16::from_le_bytes([
                ts[crate::kq::q4_dmin() + row * 2],
                ts[crate::kq::q4_dmin() + row * 2 + 1],
            ]));
            let dv = _mm256_set1_ps(d);
            for sub in 0..8 {
                let ld = lds[row][sub];
                let lm = lms[row][sub];
                let mm = _mm256_set1_ps((-dmin) * lm as f32);
                let ldv = _mm256_set1_epi32(ld);
                let base = crate::kq::q4_qs() + (sub / 2) * 4 * 64 + row * 8;
                let g0 = _mm_loadl_epi64(t.add(base) as *const __m128i);
                let g1 = _mm_loadl_epi64(t.add(base + 64) as *const __m128i);
                let g2 = _mm_loadl_epi64(t.add(base + 128) as *const __m128i);
                let g3 = _mm_loadl_epi64(t.add(base + 192) as *const __m128i);
                let nib = _mm256_set_m128i(_mm_unpacklo_epi64(g2, g3), _mm_unpacklo_epi64(g0, g1));
                let v = if sub % 2 == 0 {
                    _mm256_and_si256(nib, lownib)
                } else {
                    _mm256_and_si256(_mm256_srli_epi16(nib, 4), lownib)
                };
                let lo = _mm256_castsi256_si128(v);
                let hi = _mm256_extracti128_si256(v, 1);
                for (i, bytes) in [lo, _mm_srli_si128::<8>(lo), hi, _mm_srli_si128::<8>(hi)]
                    .iter()
                    .enumerate()
                {
                    let q = _mm256_cvtepu8_epi32(*bytes);
                    let qld = _mm256_mullo_epi32(q, ldv);
                    let f = _mm256_cvtepi32_ps(qld);
                    let wv = _mm256_fmadd_ps(f, dv, mm);
                    _mm256_storeu_ps(w.as_mut_ptr().add(sub * 32 + i * 8), wv);
                }
            }
            q8k_requant_store_avx2(form, n_sb, sb, row, &w);
        }
    }
}

/// The 8-bit form of `n_sb` repacked Q6_K super-blocks, on the AVX2 tier.
///
/// # Safety
///
/// The caller must have checked [`have_avx2`]. The tile must hold `n_sb`
/// super-blocks and `form` `n_sb · Q8K_SIZE` bytes.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn q8k_build_q6k_avx2(tile: &[u8], n_sb: usize, form: &mut [u8]) {
    assert!(
        tile.len() >= n_sb * Q6K8::SIZE,
        "the tile holds fewer than n_sb super-blocks"
    );
    assert!(
        form.len() >= n_sb * crate::kq8::Q8K_SIZE,
        "the form holds fewer than n_sb super-blocks"
    );
    let lownib = _mm_set1_epi8(0x0F);
    let three = _mm_set1_epi8(0x03);
    let thirty2 = _mm256_set1_epi32(32);
    for sb in 0..n_sb {
        let ts = &tile[sb * Q6K8::SIZE..(sb + 1) * Q6K8::SIZE];
        let t = ts.as_ptr();
        for row in 0..ROWS {
            let d = f16(u16::from_le_bytes([
                ts[crate::kq::q6_d() + row * 2],
                ts[crate::kq::q6_d() + row * 2 + 1],
            ]));
            let mut p = [0i32; crate::kq8::Q8K_WEIGHTS];
            for run in 0..16 {
                let c = run / 8;
                let g = (run % 8) / 2;
                let hf = run % 2;
                let nib_at = if g % 2 == 0 { 0 } else { 32 };
                let high = g >= 2;
                let ql = crate::kq::q6_ql() + (c * 8 + nib_at / 8 + hf * 2) * 64 + row * 8;
                let qh = crate::kq::q6_qh() + (c * 4 + hf * 2) * 64 + row * 8;
                let l = _mm_unpacklo_epi64(
                    _mm_loadl_epi64(t.add(ql) as *const __m128i),
                    _mm_loadl_epi64(t.add(ql + 64) as *const __m128i),
                );
                let nib = if high {
                    _mm_and_si128(_mm_srli_epi16(l, 4), lownib)
                } else {
                    _mm_and_si128(l, lownib)
                };
                let hbits = _mm_unpacklo_epi64(
                    _mm_loadl_epi64(t.add(qh) as *const __m128i),
                    _mm_loadl_epi64(t.add(qh + 64) as *const __m128i),
                );
                let shifted = match g {
                    0 => hbits,
                    1 => _mm_srli_epi16(hbits, 2),
                    2 => _mm_srli_epi16(hbits, 4),
                    _ => _mm_srli_epi16(hbits, 6),
                };
                let mask = _mm_and_si128(shifted, three);
                let code = _mm_or_si128(nib, _mm_slli_epi16(mask, 4));
                let sc = ts[crate::kq::q6_sc() + run * 8 + row] as i8 as i32;
                let scv = _mm256_set1_epi32(sc);
                let lo =
                    _mm256_mullo_epi32(_mm256_sub_epi32(_mm256_cvtepu8_epi32(code), thirty2), scv);
                let hi = _mm256_mullo_epi32(
                    _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(code)), thirty2),
                    scv,
                );
                _mm256_storeu_si256(p.as_mut_ptr().add(run * 16) as *mut __m256i, lo);
                _mm256_storeu_si256(p.as_mut_ptr().add(run * 16 + 8) as *mut __m256i, hi);
            }
            let mut vmax = _mm256_setzero_si256();
            for i in 0..32 {
                let v = _mm256_loadu_si256(p.as_ptr().add(i * 8) as *const __m256i);
                vmax = _mm256_max_epi32(vmax, _mm256_abs_epi32(v));
            }
            let mut lanes = [0i32; 8];
            _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, vmax);
            let mut m = 0i32;
            for &x in lanes.iter() {
                if x > m {
                    m = x;
                }
            }
            let dnew = m as f32 * (1.0f32 / 127.0f32);
            let exact = dnew < 1.0;
            let id = if exact {
                0.0
            } else if dnew.abs() > 1e-9 {
                1.0f32 / dnew
            } else {
                0.0
            };
            let scale = if exact { d } else { d * dnew };
            let idv = _mm256_set1_ps(id);
            let bias = _mm_set1_epi8(-128);
            let ptr = form.as_mut_ptr();
            for gi in 0..crate::kq8::Q8K_GROUPS {
                let v = _mm256_loadu_si256(p.as_ptr().add(gi * 8) as *const __m256i);
                let c = if exact {
                    v
                } else {
                    _mm256_cvtps_epi32(_mm256_round_ps::<
                        { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
                    >(_mm256_mul_ps(
                        _mm256_cvtepi32_ps(v),
                        idv,
                    )))
                };
                let s16 = _mm256_packs_epi32(c, c);
                let s8 = _mm256_packs_epi16(s16, s16);
                let lo = _mm_cvtsi128_si32(_mm256_castsi256_si128(s8));
                let hi = _mm_cvtsi128_si32(_mm256_extracti128_si256(s8, 1));
                let bytes = _mm_xor_si128(
                    _mm_unpacklo_epi32(_mm_cvtsi32_si128(lo), _mm_cvtsi32_si128(hi)),
                    bias,
                );
                _mm_storel_epi64(
                    ptr.add(crate::kq8::code_at(sb, gi, row, 0)) as *mut __m128i,
                    bytes,
                );
            }
            std::ptr::write_unaligned(ptr.add(crate::kq8::scale_at(sb, row)) as *mut f32, scale);
        }
    }
}

/// The 8-bit form of `n_blk` repacked Q5_0 blocks, eight to a 256-weight
/// super-block, on the AVX2 tier (S5.4f).
///
/// The format's own formula is `w = d · (q − 16)`; the requantisation that
/// follows is Q4_K's, so the same kernel multiplies with the result. A short last
/// super-block (a row whose width is not a multiple of 256) has zero weights where
/// the row ends, exactly as `crate::kq8::build_q5_0` does.
///
/// # Safety
///
/// The caller must have checked [`have_avx2`]. The tile must hold `n_blk` blocks
/// and `form` `ceil(n_blk/8) · Q8K_SIZE` bytes.
#[cfg(feature = "fmt-legacy")]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn q8k_build_q5_0_avx2(tile: &[u8], n_blk: usize, form: &mut [u8]) {
    assert!(
        tile.len() >= n_blk * Q5_08::SIZE,
        "the tile holds fewer than n_blk blocks"
    );
    let n_sb = n_blk.div_ceil(crate::kq8::Q8K_WEIGHTS / Q5_0_WEIGHTS);
    assert!(
        form.len() >= n_sb * crate::kq8::Q8K_SIZE,
        "the form holds fewer than n_blk blocks"
    );
    let lownib = _mm_set1_epi8(0x0F);
    // The bit each of a row's eight codes is tested against, and the value a set
    // bit adds: `qh`'s bit `k` is the fifth bit of weight `8h + k`.
    let bit = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0);
    let fifth = _mm_set1_epi8(16);
    for sb in 0..n_sb {
        let b0 = sb * 8;
        let nb = (n_blk - b0).min(8);
        let ts = &tile[b0 * Q5_08::SIZE..(b0 + nb) * Q5_08::SIZE];
        let t = ts.as_ptr();
        for row in 0..ROWS {
            let mut w = [0.0f32; crate::kq8::Q8K_WEIGHTS];
            for b in 0..nb {
                let at = b * Q5_08::SIZE;
                let d = f16(u16::from_le_bytes([
                    ts[at + crate::kq::q5_d() + row * 2],
                    ts[at + crate::kq::q5_d() + row * 2 + 1],
                ]));
                let dv = _mm256_set1_ps(d);
                for h in 0..4 {
                    let qs = t.add(
                        at + crate::kq::q5_qs()
                            + (h % 2) * crate::kq::Q5_WINDOW
                            + row * crate::kq::Q5_QS_ROW,
                    );
                    let bytes = _mm_loadl_epi64(qs as *const __m128i);
                    let nib = if h < 2 {
                        _mm_and_si128(bytes, lownib)
                    } else {
                        _mm_and_si128(_mm_srli_epi16(bytes, 4), lownib)
                    };
                    let qh = _mm_set1_epi8(*t.add(at + crate::kq::q5_qh() + h * 8 + row) as i8);
                    // `0xFF` where the bit is set, then 16 there.
                    let set = _mm_cmpeq_epi8(_mm_and_si128(qh, bit), bit);
                    let code = _mm_or_si128(nib, _mm_and_si128(set, fifth));
                    let c = _mm256_cvtepu8_epi32(code);
                    let v = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_sub_epi32(c, _mm256_set1_epi32(16))),
                        dv,
                    );
                    _mm256_storeu_ps(w.as_mut_ptr().add(b * 32 + h * 8), v);
                }
            }
            q8k_requant_store_avx2(form, n_sb, sb, row, &w);
        }
    }
}

/// Eight output rows of an 8-bit form against `N` activation rows, on the AVX2
/// tier.
///
/// The form's group window is 64 bytes — eight rows of eight codes — so a 256-bit
/// register holds four of the eight rows and the super-block is walked twice, one
/// half of the window at a time. `N` accumulates one int32 vector per activation
/// row for the four rows in hand; a vector's eight int32 are four rows' two
/// partial sums, which `pair_sum4` reduces to the four rows.
///
/// # Safety
///
/// The caller must have checked [`have_avx2`]. The form must hold `n_sb`
/// super-blocks, the activation at least as many, and `out` `(row0+N)·8` floats.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q8k_group_avx2<const N: usize>(
    form: &[u8],
    n_sb: usize,
    groups: usize,
    acts: &KqActs,
    row0: usize,
    out: &mut [f32],
) {
    assert!((1..=8).contains(&N), "one to eight activation rows");
    assert!(
        out.len() >= (row0 + N) * ROWS,
        "the output holds eight rows per row"
    );
    let ones = _mm256_set1_epi16(1);
    let bias = _mm256_set1_epi8(-128);
    let mut facc = [[_mm_setzero_ps(); 2]; N];
    // The activation's eight codes of (row, group-of-eight-weights), at the
    // super-block's base: `q[g·n_sb + sb] · 1024 + g·32 + row%4·8`.
    let mut acodes = [std::ptr::null::<u8>(); N];
    for (u, c) in acodes.iter_mut().enumerate() {
        let row = row0 + u;
        *c = acts
            .q
            .as_ptr()
            .add((row / ACT_GROUP) * n_sb * 1024 + (row % ACT_GROUP) * 8)
            .cast::<u8>();
    }
    for sb in 0..n_sb {
        let t = form.as_ptr().add(sb * crate::kq8::Q8K_SIZE);
        let dv = _mm256_loadu_ps(t.add(crate::kq8::Q8K_D) as *const f32);
        for half in 0..2 {
            let dv4 = if half == 0 {
                _mm256_castps256_ps128(dv)
            } else {
                _mm256_extractf128_ps(dv, 1)
            };
            let mut sumi = [_mm256_setzero_si256(); N];
            // One 256-bit weight operand per (four rows, eight weights), shared by
            // every activation row in the group: `vpsignb` and `vpmaddubsw` then
            // produce 32 products per instruction, four int16 per row. The last
            // super-block may have fewer than 32 live groups.
            let gend = if sb + 1 == n_sb {
                groups
            } else {
                crate::kq8::Q8K_GROUPS
            };
            for g in 0..gend {
                let w = _mm256_loadu_si256(t.add(g * 64 + half * 32) as *const __m256i);
                let ws = _mm256_sub_epi8(w, bias);
                let wa = _mm256_abs_epi8(ws);
                for (u, c) in acodes.iter().enumerate() {
                    let a = _mm256_set1_epi64x(
                        (c.add(sb * 1024 + g * 32) as *const i64).read_unaligned(),
                    );
                    let sa = _mm256_sign_epi8(a, ws);
                    let p = _mm256_maddubs_epi16(wa, sa);
                    sumi[u] = _mm256_add_epi32(sumi[u], _mm256_madd_epi16(p, ones));
                }
            }
            for u in 0..N {
                let row = row0 + u;
                let at = ((row / ACT_GROUP) * n_sb + sb) * ACT_GROUP + row % ACT_GROUP;
                // No bias term here: the sign trick already multiplies the *signed*
                // code, so unlike the AVX-512 body (`vpdpbusd`'s unsigned operand)
                // there is no `128 · Σa` to pay back.
                let si = pair_sum4(sumi[u]);
                let dk = _mm_set1_ps(acts.d[at]);
                facc[u][half] =
                    _mm_fmadd_ps(_mm_cvtepi32_ps(si), _mm_mul_ps(dv4, dk), facc[u][half]);
            }
        }
    }
    let mut lane = [0f32; 4];
    for (u, f) in facc.iter().enumerate() {
        for (half, v) in f.iter().enumerate() {
            _mm_storeu_ps(lane.as_mut_ptr(), *v);
            let at = (row0 + u) * ROWS + half * 4;
            out[at..at + 4].copy_from_slice(&lane);
        }
    }
}

/// Eight output rows of an 8-bit form against a batch of activations, on the AVX2
/// tier. Same group widths and tail handling as [`q8k_gemm_zmm`].
///
/// # Safety
///
/// The caller must have checked [`have_avx2`]. The form must hold `n_sb`
/// super-blocks, the activation at least as many and at least `nb` rows.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn q8k_gemm_avx2(form: &[u8], n_sb: usize, acts: &KqActs, nb: usize, out: &mut [f32]) {
    q8k_gemm_avx2_cols(form, n_sb, crate::kq8::Q8K_GROUPS, acts, nb, out)
}

/// [`q8k_gemm_avx2`] with the last super-block limited to `groups` live groups.
///
/// # Safety
/// As [`q8k_gemm_avx2`], with `groups` in `1..=32`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn q8k_gemm_avx2_cols(
    form: &[u8],
    n_sb: usize,
    groups: usize,
    acts: &KqActs,
    nb: usize,
    out: &mut [f32],
) {
    assert!(
        (1..=crate::kq8::Q8K_GROUPS).contains(&groups),
        "1..=32 groups"
    );
    assert!(
        form.len() >= n_sb * crate::kq8::Q8K_SIZE,
        "the form holds fewer than n_sb super-blocks"
    );
    assert!(nb <= acts.rows, "more activations than the buffer holds");
    assert!(
        acts.super_blocks() >= n_sb,
        "the activation is shorter than the weights"
    );
    assert!(
        out.len() >= nb * ROWS,
        "the output holds fewer than eight rows per activation"
    );
    let mut b0 = 0;
    while nb - b0 >= 8 {
        q8k_group_avx2::<8>(form, n_sb, groups, acts, b0, out);
        b0 += 8;
    }
    while nb - b0 >= 4 {
        q8k_group_avx2::<4>(form, n_sb, groups, acts, b0, out);
        b0 += 4;
    }
    match nb - b0 {
        3 => q8k_group_avx2::<3>(form, n_sb, groups, acts, b0, out),
        2 => q8k_group_avx2::<2>(form, n_sb, groups, acts, b0, out),
        1 => q8k_group_avx2::<1>(form, n_sb, groups, acts, b0, out),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A seeded generator, so a failure is reproducible.
    pub struct Rng(pub u64);

    impl Rng {
        pub fn next_u8(&mut self) -> u8 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 24) as u8
        }

        pub fn bytes(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| self.next_u8()).collect()
        }
    }

    /// One Q4_K super-block with sane scales and random codes.
    pub fn q4k_block(rng: &mut Rng) -> Vec<u8> {
        let mut b = rng.bytes(144);
        // The two f16 scales: small positive numbers, so the products stay in
        // the range the float fold can hold.
        b[0..2].copy_from_slice(&crate::quant::f32_to_f16(0.01).to_le_bytes());
        b[2..4].copy_from_slice(&crate::quant::f32_to_f16(0.005).to_le_bytes());
        // The six-bit scales and mins: the file's own packing, so the tile's
        // unpacked ones are the values the format means.
        for i in 0..12 {
            b[4 + i] = rng.next_u8() & 0x3F;
        }
        b
    }

    /// A tile of eight rows and `n_sb` super-blocks.
    pub fn q4k8_tile(rng: &mut Rng, n_sb: usize) -> Vec<u8> {
        let mut tile = vec![0u8; n_sb * Q4K8::SIZE];
        for sb in 0..n_sb {
            let rows: Vec<Vec<u8>> = (0..8).map(|_| q4k_block(rng)).collect();
            let refs: Vec<&[u8]> = rows.iter().map(|r| r.as_slice()).collect();
            crate::kq::repack_q4k8(&refs, &mut tile[sb * Q4K8::SIZE..(sb + 1) * Q4K8::SIZE]);
        }
        tile
    }

    /// One Q5_0 block with a sane scale and random codes.
    #[cfg(feature = "fmt-legacy")]
    pub fn q5_0_block(rng: &mut Rng) -> Vec<u8> {
        let mut b = rng.bytes(crate::kq::Q5_0_BLOCK);
        // A small positive scale, so the products stay in a sane float range.
        b[0..2].copy_from_slice(&crate::quant::f32_to_f16(0.01).to_le_bytes());
        b
    }

    /// A tile of eight rows and `n_blk` Q5_0 blocks.
    #[cfg(feature = "fmt-legacy")]
    pub fn q5_08_tile(rng: &mut Rng, n_blk: usize) -> Vec<u8> {
        let mut tile = vec![0u8; n_blk * Q5_08::SIZE];
        for t in 0..n_blk {
            let rows: Vec<Vec<u8>> = (0..8).map(|_| q5_0_block(rng)).collect();
            let refs: Vec<&[u8]> = rows.iter().map(|r| r.as_slice()).collect();
            crate::kq::repack_q5_08(&refs, &mut tile[t * Q5_08::SIZE..(t + 1) * Q5_08::SIZE]);
        }
        tile
    }

    /// One Q8_0 block with a sane scale and random signed codes.
    #[cfg(feature = "fmt-legacy")]
    pub fn q8_0_block(rng: &mut Rng) -> Vec<u8> {
        let mut b = rng.bytes(crate::kq::Q8_0_BLOCK);
        // A small positive scale, so the products stay in a sane float range.
        b[0..2].copy_from_slice(&crate::quant::f32_to_f16(0.01).to_le_bytes());
        b
    }

    /// A tile of eight rows and `n_blk` Q8_0 blocks.
    #[cfg(feature = "fmt-legacy")]
    pub fn q8_08_tile(rng: &mut Rng, n_blk: usize) -> Vec<u8> {
        let mut tile = vec![0u8; n_blk * Q8_08::SIZE];
        for t in 0..n_blk {
            let rows: Vec<Vec<u8>> = (0..8).map(|_| q8_0_block(rng)).collect();
            let refs: Vec<&[u8]> = rows.iter().map(|r| r.as_slice()).collect();
            crate::kq::repack_q8_08(&refs, &mut tile[t * Q8_08::SIZE..(t + 1) * Q8_08::SIZE]);
        }
        tile
    }

    /// An activation of `rows` rows and `n` weights.
    pub fn acts(rng: &mut Rng, rows: usize, n: usize) -> Vec<QuantAct> {
        (0..rows)
            .map(|_| {
                let x: Vec<f32> = (0..n)
                    .map(|_| (rng.next_u8() as f32 / 127.0 - 1.0) * 3.0)
                    .collect();
                let mut a = QuantAct::with_capacity(n);
                a.fill(&x);
                a
            })
            .collect()
    }

    /// The distance between two floats, in units in the last place.
    pub fn ulps(a: f32, b: f32) -> i64 {
        if a == b {
            return 0;
        }
        if a.is_nan() || b.is_nan() {
            return i64::MAX;
        }
        let key = |x: f32| -> i64 {
            let bits = x.to_bits() as i64;
            if bits < 0 {
                i64::MIN - bits
            } else {
                bits
            }
        };
        (key(a) - key(b)).abs()
    }

    /// The int16 stage's bound: eight `vpmaddubsw` reach an int16 lane before
    /// the scale madd, i.e. sixteen products of a 15 code and a 127 activation.
    ///
    /// The doc comment above `q4k8_group` rests on this: if the bound were over
    /// int16's range, `vpaddw` would wrap and the kernel would be wrong for some
    /// inputs.
    #[test]
    fn the_int16_stage_has_headroom() {
        let bound = 16 * 15 * 127;
        assert!(bound <= i16::MAX as i32, "the int16 lanes would wrap");
        assert!(-bound >= i16::MIN as i32);
        if !crate::simd::have_batched() {
            return;
        }
        unsafe {
            // The weights at their largest code (15) against the activation at
            // the largest magnitude in both directions, eight madds deep.
            let codes = _mm256_set1_epi8(0x0F);
            for a in [127i8, -127] {
                let acts = _mm256_set1_epi8(a);
                let one = _mm256_maddubs_epi16(codes, acts);
                let mut acc = _mm256_setzero_si256();
                for _ in 0..8 {
                    acc = _mm256_add_epi16(acc, one);
                }
                let mut lanes = [0i16; 16];
                _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
                let want = 16 * 15 * a as i32;
                assert!(
                    lanes.iter().all(|&l| l as i32 == want),
                    "the int16 lane is {lanes:?}, not {want}"
                );
            }
        }
    }

    /// The min term is the same value in int32 and in the float chain the
    /// kernel used to run: every product and partial sum is an integer below
    /// 2^24, so neither rounds.
    #[test]
    fn the_min_term_is_exact_in_int32_and_in_float() {
        let mut rng = Rng(0x00D1_5EA5_E000_0001);
        for _ in 0..2000 {
            let mut int = 0i32;
            let mut chain = 0.0f32;
            for _ in 0..8 {
                // A six-bit min and a sub-block sum of a 32-code run (at most
                // 4064 in magnitude).
                let m = (rng.next_u8() & 0x3F) as i32;
                let s = (rng.next_u8() as i32 - 128) * 32;
                int += m * s;
                // `mul_add` is the kernel's `vfmadd` step, in order.
                chain = (m as f32).mul_add(s as f32, chain);
            }
            assert!(int.abs() <= 1 << 24, "the min term left the exact range");
            assert_eq!(
                int as f32, chain,
                "the float chain rounds where the int32 does not"
            );
        }
    }

    /// Every batch width, against the scalar reference: one activation row, a
    /// group of four, and the narrow group a batch whose width is not a multiple
    /// of four ends with — and every width of activation, which is the
    /// super-block count the store can hold.
    #[test]
    fn every_batch_width_agrees_with_the_reference() {
        if !crate::simd::have_batched() {
            return;
        }
        for n_sb in [1usize, 3, 4, 10, 32] {
            let n = n_sb * 256;
            let mut rng = Rng(0x5EED_1234_ABCD_9876 ^ n_sb as u64);
            let tile = q4k8_tile(&mut rng, n_sb);
            let batch = acts(&mut rng, 8, n);
            for nb in 1..=8usize {
                // The interleaved layout is what a batch of four or more uses;
                // a narrower batch reads the plain one.
                let mut kq = KqActs::default();
                kq.fill(&batch[..nb]);
                let mut got = vec![0.0f32; nb * 8];
                unsafe {
                    if nb < 4 {
                        q4k8_gemv(&tile, n_sb, &batch[..nb], nb, &mut got)
                    } else {
                        q4k8_gemm(&tile, n_sb, &kq, nb, &mut got)
                    }
                }
                for b in 0..nb {
                    for r in 0..8 {
                        let want = crate::kq::dot_q4k8_ref(&tile, n_sb, r, &batch[b]);
                        assert!(
                            ulps(got[b * 8 + r], want) <= 1,
                            "n_sb {n_sb} nb {nb}: row {r} of batch {b} is {} not {want}",
                            got[b * 8 + r]
                        );
                    }
                }
            }
        }
    }

    /// The repacked GEMM against the scalar reference, and the GEMV against the
    /// GEMM: the two paths have to agree bit for bit, because a row's result
    /// must not depend on the batch it ran in.
    #[test]
    fn the_repacked_kernels_match_the_reference_and_each_other() {
        if !crate::simd::have_batched() {
            return;
        }
        let n_sb = 4;
        let n = n_sb * 256;
        let mut rng = Rng(0x5EED_1234_ABCD_9876);
        let tile = q4k8_tile(&mut rng, n_sb);

        // The batch: four rows for the GEMM, and the same rows one at a time
        // for the GEMV.
        let batch = acts(&mut rng, 4, n);
        let mut kq = KqActs::default();
        kq.fill(&batch);
        let mut gemm = vec![0.0f32; 4 * 8];
        unsafe { q4k8_gemm(&tile, n_sb, &kq, 4, &mut gemm) };
        for b in 0..4 {
            for r in 0..8 {
                let want = crate::kq::dot_q4k8_ref(&tile, n_sb, r, &batch[b]);
                let got = gemm[b * 8 + r];
                assert!(
                    ulps(got, want) <= 1,
                    "row {r} of the batch {b}: {got} against {want}"
                );
            }
        }

        // The GEMV, one to three rows at a time.
        for nb in 1..=3 {
            let mut gemv = vec![0.0f32; 3 * 8];
            unsafe { q4k8_gemv(&tile, n_sb, &batch[..nb], nb, &mut gemv) };
            for b in 0..nb {
                for r in 0..8 {
                    assert_eq!(
                        gemv[b * 8 + r].to_bits(),
                        gemm[b * 8 + r].to_bits(),
                        "the GEMV and the GEMM disagree on row {r} of the batch {b}"
                    );
                }
            }
        }
    }

    /// The interleaved activation holds the codes the plain layout holds, four
    /// rows side by side.
    #[test]
    fn the_interleaved_activation_holds_the_same_codes() {
        let n = 512;
        let mut rng = Rng(0x0BAD_C0DE_1234_5678);
        let batch = acts(&mut rng, 6, n);
        let mut kq = KqActs::default();
        kq.fill(&batch);
        assert_eq!(kq.rows, 6);
        assert_eq!(kq.n, n);
        // Six rows: two groups, the second with two rows short.
        assert_eq!(kq.groups(), 2);
        let n_sb = n / 256;
        for g in 0..2 {
            for sb in 0..n_sb {
                for j in 0..32 {
                    for t in 0..4 {
                        let b = g * 4 + t;
                        if b >= 6 {
                            continue;
                        }
                        let at = (g * n_sb + sb) * 1024 + j * 32 + t * 8;
                        let want = &batch[b].qk[sb * 256 + j * 8..sb * 256 + j * 8 + 8];
                        assert_eq!(
                            &kq.q[at..at + 8],
                            want,
                            "group {g} super-block {sb} window {j}"
                        );
                    }
                }
            }
        }
    }

    /// The AVX-512 kernel against the AVX2 one and the scalar reference: the
    /// same bits, at every batch width, because the fold is the same expression.
    #[test]
    fn the_avx512_kernel_agrees_with_the_avx2_one_bit_for_bit() {
        if !crate::simd::have_batched() || !have_zmm512() {
            return;
        }
        for n_sb in [1usize, 3, 8, 32] {
            let n = n_sb * 256;
            let mut rng = Rng(0x5EED_512A_1234_0001 ^ n_sb as u64);
            let tile = q4k8_tile(&mut rng, n_sb);
            let batch = acts(&mut rng, 40, n);
            let mut kq = KqActs::default();
            kq.fill_padded(&batch, true);
            // Every width from one row to five whole eight-row groups, so each
            // group size and each remainder the dispatcher hands out is walked.
            for nb in 1..=40usize {
                let mut avx2 = vec![0.0f32; nb * 8];
                let mut zmm = vec![0.0f32; nb * 8];
                unsafe {
                    if nb < 4 {
                        q4k8_gemv(&tile, n_sb, &batch[..nb], nb, &mut avx2);
                        q4k8_gemv_zmm(&tile, n_sb, &batch[..nb], nb, &mut zmm);
                    } else {
                        q4k8_gemm(&tile, n_sb, &kq, nb, &mut avx2);
                        q4k8_gemm_zmm(&tile, n_sb, &kq, nb, &mut zmm);
                    }
                }
                for i in 0..nb * 8 {
                    assert_eq!(
                        avx2[i].to_bits(),
                        zmm[i].to_bits(),
                        "n_sb {n_sb} nb {nb} element {i}: {} against {}",
                        zmm[i],
                        avx2[i]
                    );
                }
            }
        }
    }

    /// The widened-codes wide pass against the tile's own nibbles: the same
    /// bits, at every batch width, and the widened buffer holds the nibbles'
    /// codes. This is the S5.2 experiment's claim — the widening is exact — and
    /// the reason it is not wired in is the register file, not the arithmetic.
    #[test]
    fn the_widened_wide_pass_is_bit_identical_to_the_narrow_one() {
        if !crate::simd::have_batched() || !have_zmm512() {
            return;
        }
        for n_sb in [1usize, 3, 8] {
            let n = n_sb * 256;
            let mut rng = Rng(0x5EED_1D1D_2468_0007 ^ n_sb as u64);
            let tile = q4k8_tile(&mut rng, n_sb);
            let batch = acts(&mut rng, 40, n);
            let mut kq = KqActs::default();
            kq.fill_padded(&batch, true);
            let mut scratch = vec![0u8; n_sb * Q4K8_WIDE];
            for nb in 4..=40usize {
                let mut narrow = vec![0.0f32; nb * 8];
                let mut wide = vec![0.0f32; nb * 8];
                unsafe {
                    q4k8_gemm_zmm(&tile, n_sb, &kq, nb, &mut narrow);
                    q4k8_gemm_zmm_wide(&tile, n_sb, &kq, nb, &mut wide, &mut scratch);
                }
                for i in 0..nb * 8 {
                    assert_eq!(
                        narrow[i].to_bits(),
                        wide[i].to_bits(),
                        "n_sb {n_sb} nb {nb} element {i}: {} against {}",
                        wide[i],
                        narrow[i]
                    );
                }
            }
            // The widened buffer is the tile's own bytes, one nibble per byte:
            // window `w`'s 64 bytes with the low nibbles first, then the same 64
            // bytes with the high nibbles.
            unsafe { q4k8_widen(&tile, n_sb, &mut scratch) };
            for sb in 0..n_sb {
                for w in 0..16 {
                    for i in 0..64 {
                        let byte = tile[sb * Q4K8::SIZE + crate::kq::q4_qs() + w * 64 + i];
                        let at = sb * Q4K8_WIDE + w * 128;
                        assert_eq!(scratch[at + i], byte & 0x0F, "sb {sb} window {w} low {i}");
                        assert_eq!(
                            scratch[at + 64 + i],
                            byte >> 4,
                            "sb {sb} window {w} high {i}"
                        );
                    }
                }
            }
        }
    }

    /// The AVX-512 Q6_K kernel against the AVX2 one and the scalar reference: the
    /// same bits, at every batch width.
    #[test]
    fn the_avx512_q6_k_kernel_agrees_with_the_avx2_one_bit_for_bit() {
        if !crate::simd::have_batched() || !have_zmm512() {
            return;
        }
        for n_sb in [1usize, 3, 8, 32] {
            let n = n_sb * 256;
            let mut rng = Rng(0x5EED_6C6C_5A5A_0005 ^ n_sb as u64);
            let tile = q6k8_tile(&mut rng, n_sb);
            let batch = acts(&mut rng, 40, n);
            let mut kq = KqActs::default();
            kq.fill_padded(&batch, true);
            for nb in 4..=40usize {
                let mut avx2 = vec![0.0f32; nb * 8];
                let mut zmm = vec![0.0f32; nb * 8];
                unsafe {
                    q6k8_gemm(&tile, n_sb, &kq, nb, &mut avx2);
                    q6k8_gemm_zmm(&tile, n_sb, &kq, nb, &mut zmm);
                }
                for i in 0..nb * 8 {
                    assert_eq!(
                        avx2[i].to_bits(),
                        zmm[i].to_bits(),
                        "n_sb {n_sb} nb {nb} element {i}: {} against {}",
                        zmm[i],
                        avx2[i]
                    );
                }
                let want = crate::kq::dot_q6k8_ref(&tile, n_sb, 3, &batch[nb - 1]);
                assert!(
                    ulps(zmm[(nb - 1) * 8 + 3], want) <= 1,
                    "the reference disagrees at nb {nb}: {} against {want}",
                    zmm[(nb - 1) * 8 + 3]
                );
            }
        }
    }

    /// A mid-batch start: rows 5..9 as their own batch agree with the wide run,
    /// which is what the dynamic row claiming relies on.
    #[test]
    fn the_avx512_kernel_has_no_cross_row_state() {
        if !crate::simd::have_batched() || !have_zmm512() {
            return;
        }
        let n_sb = 4;
        let n = n_sb * 256;
        let mut rng = Rng(0x5EED_512A_ABCD_0002);
        let tile = q4k8_tile(&mut rng, n_sb);
        let batch = acts(&mut rng, 40, n);
        let mut kq = KqActs::default();
        kq.fill(&batch);
        let mut wide = vec![0.0f32; 40 * 8];
        unsafe { q4k8_gemm_zmm(&tile, n_sb, &kq, 40, &mut wide) };
        // Starts inside a four-row group and inside an eight-row group, with
        // widths either side of the wide group's boundary.
        for (start, nb) in [
            (0usize, 4usize),
            (5, 4),
            (7, 5),
            (9, 3),
            (1, 8),
            (3, 9),
            (5, 17),
            (13, 8),
        ] {
            // A worker's range can begin inside a batch: the caller rebuilds the
            // interleaved buffer from its slice (the GEMV reads the plain rows
            // directly).
            let mut sub = KqActs::default();
            sub.fill(&batch[start..]);
            let mut part = vec![0.0f32; nb * 8];
            unsafe {
                if nb < 4 {
                    q4k8_gemv_zmm(&tile, n_sb, &batch[start..], nb, &mut part)
                } else {
                    q4k8_gemm_zmm(&tile, n_sb, &sub, nb, &mut part)
                }
            }
            for b in 0..nb {
                for r in 0..8 {
                    assert_eq!(
                        part[b * 8 + r].to_bits(),
                        wide[(b + start) * 8 + r].to_bits(),
                        "start {start} nb {nb}: row {r} of batch {b}"
                    );
                }
            }
        }
    }

    /// The AVX-512 int32 stage's bound: with `vpdpbusd` the partial sums are
    /// int32, so the only question is whether a lane can overflow.
    ///
    /// A sub-block's int32 lane holds sixteen products of a 15 code and a 127
    /// activation (four windows, four products each): 16 · 15 · 127 = 30 480,
    /// times the six-bit scale 63 gives 1 920 240, and the eight sub-blocks of a
    /// super-block sum to 15 361 920 — 0.7 % of int32's range. No saturation is
    /// possible, unlike the int16 stage the AVX2 kernel needs.
    #[test]
    fn the_avx512_int32_stage_has_headroom() {
        let lane = 16 * 15 * 127;
        let scaled = lane * 63;
        let super_block = 8 * scaled;
        assert!(super_block < i32::MAX as i64, "the int32 lane would wrap");
        // The min term: 8 sub-blocks of 63 · 4064.
        assert!(8 * 63 * 4064 < i32::MAX as i64);
        // And the float conversion the fold does is exact for the int32 sums.
        assert!(super_block < 1 << 24, "the fold would round an integer");
        if !crate::simd::have_batched() || !have_zmm512() {
            return;
        }
        unsafe {
            // The largest code against the largest activation, sixteen products
            // deep, in both directions.
            let codes = _mm512_set1_epi8(0x0F);
            for a in [127i8, -127] {
                let av = _mm512_set1_epi8(a);
                let one = _mm512_dpbusd_epi32(_mm512_setzero_si512(), codes, av);
                let mut acc = _mm512_setzero_si512();
                for _ in 0..4 {
                    acc = _mm512_add_epi32(acc, one);
                }
                let mut lanes = [0i32; 16];
                _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, acc);
                let want = 16 * 15 * a as i32;
                assert!(
                    lanes.iter().all(|&l| l == want),
                    "the int32 lane is {lanes:?}, not {want}"
                );
            }
        }
    }

    /// The AVX-512 Q5_0 kernel against the AVX2 one and the reference: the same
    /// bits, at every batch width.
    #[test]
    #[cfg(feature = "fmt-legacy")]
    fn the_avx512_q5_0_kernel_agrees_with_the_avx2_one_bit_for_bit() {
        if !crate::simd::have_batched() || !have_zmm512() {
            return;
        }
        for n_blk in [1usize, 3, 4, 10, 28] {
            let n = n_blk * 32;
            let mut rng = Rng(0x5EED_512A_5A5A_0003 ^ n_blk as u64);
            let tile = q5_08_tile(&mut rng, n_blk);
            let batch = acts(&mut rng, 40, n);
            // Every width from one row to five whole eight-row groups, so each
            // group size and each remainder the dispatcher hands out is walked.
            for nb in 1..=40usize {
                let mut avx2 = vec![0.0f32; nb * 8];
                let mut zmm = vec![0.0f32; nb * 8];
                unsafe {
                    if nb < 4 {
                        q5_08_gemv(&tile, n_blk, &batch[..nb], nb, &mut avx2);
                        q5_08_gemv_zmm(&tile, n_blk, &batch[..nb], nb, &mut zmm);
                    } else {
                        q5_08_gemm(&tile, n_blk, &batch[..nb], nb, &mut avx2);
                        q5_08_gemm_zmm(&tile, n_blk, &batch[..nb], nb, &mut zmm);
                    }
                }
                for b in 0..nb {
                    for r in 0..8 {
                        assert_eq!(
                            avx2[b * 8 + r].to_bits(),
                            zmm[b * 8 + r].to_bits(),
                            "n_blk {n_blk} nb {nb}: row {r} of batch {b} is {} not {}",
                            zmm[b * 8 + r],
                            avx2[b * 8 + r]
                        );
                        let want = crate::kq::dot_q5_08_ref(&tile, n_blk, r, &batch[b]);
                        assert!(
                            ulps(zmm[b * 8 + r], want) <= 1,
                            "the reference disagrees: {} against {want}",
                            zmm[b * 8 + r]
                        );
                    }
                }
            }
        }
    }

    /// The AVX-512 Q5_0 kernel has no cross-row state: a batch that starts in
    /// the middle of a group agrees with the wide run.
    #[test]
    #[cfg(feature = "fmt-legacy")]
    fn the_avx512_q5_0_kernel_has_no_cross_row_state() {
        if !crate::simd::have_batched() || !have_zmm512() {
            return;
        }
        let n_blk = 28;
        let n = n_blk * 32;
        let mut rng = Rng(0x5EED_512A_5A5A_0004);
        let tile = q5_08_tile(&mut rng, n_blk);
        let batch = acts(&mut rng, 40, n);
        let mut wide = vec![0.0f32; 40 * 8];
        unsafe { q5_08_gemm_zmm(&tile, n_blk, &batch, 40, &mut wide) };
        for (start, nb) in [
            (0usize, 4usize),
            (5, 4),
            (7, 5),
            (9, 3),
            (1, 8),
            (3, 9),
            (5, 17),
            (13, 8),
        ] {
            let mut part = vec![0.0f32; nb * 8];
            unsafe {
                if nb < 4 {
                    q5_08_gemv_zmm(&tile, n_blk, &batch[start..], nb, &mut part)
                } else {
                    q5_08_gemm_zmm(&tile, n_blk, &batch[start..], nb, &mut part)
                }
            }
            for b in 0..nb {
                for r in 0..8 {
                    assert_eq!(
                        part[b * 8 + r].to_bits(),
                        wide[(b + start) * 8 + r].to_bits(),
                        "start {start} nb {nb}: row {r} of batch {b}"
                    );
                }
            }
        }
    }

    /// The AVX-512 Q5_0 int32 stage's bound: four byte products per lane per
    /// block, and a block is 32 weights — at most 32 · 31 · 127 = 125 984, and
    /// the code is at most 31, so nothing can overflow.
    #[test]
    #[cfg(feature = "fmt-legacy")]
    fn the_avx512_q5_0_int32_stage_has_headroom() {
        let bound = 32 * 31 * 127;
        assert!(bound < i32::MAX as i64);
        assert!(bound < 1 << 24, "the fold would round an integer");
        if !crate::simd::have_batched() || !have_zmm512() {
            return;
        }
        unsafe {
            let codes = _mm512_set1_epi8(31);
            for a in [127i8, -127] {
                let av = _mm512_set1_epi8(a);
                let one = _mm512_dpbusd_epi32(_mm512_setzero_si512(), codes, av);
                let mut acc = _mm512_setzero_si512();
                for _ in 0..4 {
                    acc = _mm512_add_epi32(acc, one);
                }
                let mut lanes = [0i32; 16];
                _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, acc);
                let want = 16 * 31 * a as i32;
                assert!(
                    lanes.iter().all(|&l| l == want),
                    "the int32 lane is {lanes:?}, not {want}"
                );
            }
        }
    }

    #[test]
    fn the_transpose_control_takes_two_rows_out_of_a_lane() {
        // The lane holds two rows' eight bytes; the control brings the first
        // four bytes of each row to the front. The control is checked here as
        // the bytes it is, because the kernel's correctness rests on it.
        for k in 0..4 {
            assert_eq!(TRANSPOSE[k], k as u8, "the first row's byte {k}");
            assert_eq!(TRANSPOSE[4 + k], (8 + k) as u8, "the second row's byte {k}");
            assert_eq!(
                TRANSPOSE[8 + k],
                (4 + k) as u8,
                "the first row's byte {}",
                4 + k
            );
            assert_eq!(
                TRANSPOSE[12 + k],
                (12 + k) as u8,
                "the second row's byte {}",
                4 + k
            );
        }
        // The high lane's control is the same: each lane holds two rows in the
        // same shape.
        assert_eq!(&TRANSPOSE[0..16], &TRANSPOSE[16..32]);
        // The six-bit unpack reads byte `6i/8` and its neighbour, and shifts by
        // `6i % 8`: the field never crosses more than two bytes.
        for i in 0..8 {
            let k = 6 * i / 8;
            assert_eq!(PAIRS[4 * i], k as u8, "the low byte of value {i}");
            assert_eq!(
                PAIRS[4 * i + 1],
                (k + 1) as u8,
                "the high byte of value {i}"
            );
            assert_eq!(SHIFTS[i], (6 * i % 8) as i32, "the shift of value {i}");
        }
    }

    /// The packed scales round-trip through the kernel's unpack exactly.
    #[test]
    fn the_packed_scales_unpack_to_the_values_the_tile_holds() {
        if !crate::simd::have_batched() {
            return;
        }
        let mut rng = Rng(0x005C_A1E5_0000_0001);
        for _ in 0..64 {
            let mut tile = vec![0u8; Q4K8::SIZE];
            // Every six bits of every field a different value, so a shift of one
            // bit anywhere shows up.
            for j in 0..SUBS {
                let mut sc = 0u64;
                let mut m = 0u64;
                for r in 0..8 {
                    sc |= ((rng.next_u8() & 63) as u64) << (6 * r);
                    m |= ((rng.next_u8() & 63) as u64) << (6 * r);
                }
                let at = crate::kq::q4_scm() + j * crate::kq::Q4_SCM_STRIDE;
                tile[at..at + 6].copy_from_slice(&sc.to_le_bytes()[..6]);
                tile[at + 6..at + 12].copy_from_slice(&m.to_le_bytes()[..6]);
                for r in 0..8 {
                    assert_eq!(
                        crate::kq::tile_q4k_scale(&tile, j, r) as u64,
                        (sc >> (6 * r)) & 63
                    );
                    assert_eq!(
                        crate::kq::tile_q4k_min(&tile, j, r) as u64,
                        (m >> (6 * r)) & 63
                    );
                }
            }
            let (sv, mv) = unsafe { unpack_scales(tile.as_ptr()) };
            for j in 0..SUBS {
                let mut sl = [0i16; 16];
                let mut ml = [0i32; 8];
                unsafe {
                    _mm256_storeu_si256(sl.as_mut_ptr() as *mut __m256i, sv[j]);
                    _mm256_storeu_si256(ml.as_mut_ptr() as *mut __m256i, mv[j]);
                }
                for k in 0..8 {
                    let want = crate::kq::tile_q4k_scale(&tile, j, LANES[k]) as i16;
                    assert_eq!(sl[2 * k], want, "scale of lane {k} of sub-block {j}");
                    assert_eq!(sl[2 * k + 1], want, "the scale twice");
                    assert_eq!(
                        ml[k],
                        crate::kq::tile_q4k_min(&tile, j, LANES[k]) as i32,
                        "min of lane {k} of sub-block {j}"
                    );
                }
            }
        }
    }

    /// The Q5_0 int16 stage's bound: four `vpmaddubsw` reach an int16 lane
    /// before the widening, i.e. eight products of a 31 code and a 127
    /// activation.
    #[test]
    #[cfg(feature = "fmt-legacy")]
    fn the_q5_0_int16_stage_has_headroom() {
        let bound = 8 * 31 * 127;
        assert!(bound <= i16::MAX as i32, "the int16 lanes would wrap");
        assert!(-bound >= i16::MIN as i32);
        if !crate::simd::have_batched() {
            return;
        }
        unsafe {
            // The weights at their largest code (31) against the activation at
            // the largest magnitude in both directions, four madds deep.
            let codes = _mm256_set1_epi8(31);
            for a in [127i8, -127] {
                let av = _mm256_set1_epi8(a);
                let one = _mm256_maddubs_epi16(codes, av);
                let mut acc = _mm256_setzero_si256();
                for _ in 0..4 {
                    acc = _mm256_add_epi16(acc, one);
                }
                let mut lanes = [0i16; 16];
                _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
                let want = 8 * 31 * a as i32;
                assert!(
                    lanes.iter().all(|&l| l as i32 == want),
                    "the int16 lane is {lanes:?}, not {want}"
                );
            }
        }
    }

    /// Every batch width, against the scalar reference — and every width of
    /// activation, so the block count the store can hold is covered too.
    #[test]
    #[cfg(feature = "fmt-legacy")]
    fn every_q5_0_batch_width_agrees_with_the_reference() {
        if !crate::simd::have_batched() {
            return;
        }
        for n_blk in [1usize, 3, 4, 10, 28, 32] {
            let n = n_blk * 32;
            let mut rng = Rng(0x5EED_5A5A_1234_9876 ^ n_blk as u64);
            let tile = q5_08_tile(&mut rng, n_blk);
            let batch = acts(&mut rng, 20, n);
            for nb in 1..=20usize {
                let mut got = vec![0.0f32; nb * 8];
                unsafe {
                    if nb < 4 {
                        q5_08_gemv(&tile, n_blk, &batch[..nb], nb, &mut got)
                    } else {
                        q5_08_gemm(&tile, n_blk, &batch[..nb], nb, &mut got)
                    }
                }
                for b in 0..nb {
                    for r in 0..8 {
                        let want = crate::kq::dot_q5_08_ref(&tile, n_blk, r, &batch[b]);
                        assert!(
                            ulps(got[b * 8 + r], want) <= 1,
                            "n_blk {n_blk} nb {nb}: row {r} of batch {b} is {} not {want}",
                            got[b * 8 + r]
                        );
                    }
                }
            }
        }
    }

    /// The GEMV and the GEMM agree bit for bit, including a row that starts in
    /// the middle of a group (the linear layer computes whole tiles, so a
    /// worker's range can begin inside one).
    #[test]
    #[cfg(feature = "fmt-legacy")]
    fn the_q5_0_gemv_and_gemm_agree_bit_for_bit() {
        if !crate::simd::have_batched() {
            return;
        }
        let n_blk = 28;
        let n = n_blk * 32;
        let mut rng = Rng(0x5EED_5A5A_ABCD_0001);
        let tile = q5_08_tile(&mut rng, n_blk);
        let batch = acts(&mut rng, 12, n);

        let mut gemm = vec![0.0f32; 12 * 8];
        unsafe { q5_08_gemm(&tile, n_blk, &batch, 12, &mut gemm) };
        for nb in 1..=3 {
            let mut gemv = vec![0.0f32; 3 * 8];
            unsafe { q5_08_gemv(&tile, n_blk, &batch[..nb], nb, &mut gemv) };
            for b in 0..nb {
                for r in 0..8 {
                    assert_eq!(
                        gemv[b * 8 + r].to_bits(),
                        gemm[b * 8 + r].to_bits(),
                        "the GEMV and the GEMM disagree on row {r} of batch {b}"
                    );
                }
            }
        }
        // A mid-batch start: rows 5..9 as their own batch agree with the wide
        // run. The kernel has no cross-row state, so this is the property the
        // dynamic row claiming relies on.
        let mut part = vec![0.0f32; 4 * 8];
        unsafe { q5_08_gemm(&tile, n_blk, &batch[5..], 4, &mut part) };
        for b in 0..4 {
            for r in 0..8 {
                assert_eq!(
                    part[b * 8 + r].to_bits(),
                    gemm[(b + 5) * 8 + r].to_bits(),
                    "the mid-batch start disagrees on row {r} of batch {b}"
                );
            }
        }
    }

    /// The repacked tile, unrepacked, is the same weights as the file: the
    /// ordinary scalar kernel and the repacked one compute the same real
    /// number, to the last bit or two.
    #[test]
    #[cfg(feature = "fmt-legacy")]
    fn the_q5_0_tile_matches_the_ordinary_scalar_kernel() {
        if !crate::simd::have_batched() {
            return;
        }
        let n_blk = 4;
        let n = n_blk * 32;
        let mut rng = Rng(0x5EED_5A5A_0DDF_0001);
        let tile = q5_08_tile(&mut rng, n_blk);
        let batch = acts(&mut rng, 2, n);
        // The file's bytes, eight rows, for the scalar kernel.
        let mut blocks = vec![0u8; 8 * n_blk * crate::kq::Q5_0_BLOCK];
        for t in 0..n_blk {
            let mut back = vec![0u8; Q5_08::SOURCE];
            crate::kq::unrepack_q5_08(&tile[t * Q5_08::SIZE..(t + 1) * Q5_08::SIZE], &mut back);
            for r in 0..8 {
                let at = (r * n_blk + t) * crate::kq::Q5_0_BLOCK;
                blocks[at..at + crate::kq::Q5_0_BLOCK]
                    .copy_from_slice(&back[r * crate::kq::Q5_0_BLOCK..][..crate::kq::Q5_0_BLOCK]);
            }
        }
        let mut got = vec![0.0f32; 2 * 8];
        unsafe { q5_08_gemm(&tile, n_blk, &batch, 2, &mut got) };
        for b in 0..2 {
            for r in 0..8 {
                let row =
                    &blocks[r * n_blk * crate::kq::Q5_0_BLOCK..][..n_blk * crate::kq::Q5_0_BLOCK];
                let want = crate::quant::dot_scalar(crate::format::Format::Q5_0, row, &batch[b]);
                // The ordinary kernel sums a non-fused `d·dk·s` per block; the
                // tile folds with an FMA. Four blocks of cancellation put the
                // two real numbers at most a handful of ULP apart.
                assert!(
                    ulps(got[b * 8 + r], want) <= 16,
                    "row {r} of batch {b}: {} against the scalar kernel's {want}",
                    got[b * 8 + r]
                );
            }
        }
    }

    /// The Q8_0 pair stage's bound: `vpmaddubsw` sums two products of an 8-bit
    /// magnitude (at most 128, the `|−128|` code) and a 127 activation, which is
    /// 32 512 — inside int16. The int32 partial then holds four such pairs, and
    /// a block's lane sum at most 32 · 128 · 127 = 520 192, below the 2^24 where
    /// the float conversion would round.
    #[test]
    #[cfg(feature = "fmt-legacy")]
    fn the_q8_0_int16_stage_and_the_fold_have_headroom() {
        let pair = 2 * 128 * 127;
        assert!(pair <= i16::MAX as i32, "the int16 pair lane would wrap");
        let block = 32 * 128 * 127;
        assert!(block < 1 << 24, "the fold would round an integer");
        assert!(4 * pair < i32::MAX);
        if !crate::simd::have_batched() {
            return;
        }
        unsafe {
            // The weight at its largest magnitude (|−128|) against the activation
            // at the largest magnitude in both directions, four windows deep.
            let codes = _mm256_set1_epi8(-128);
            let absw = _mm256_sign_epi8(codes, codes);
            for a in [127i8, -127] {
                let av = _mm256_set1_epi8(a);
                let sa = _mm256_sign_epi8(av, codes);
                let one = _mm256_maddubs_epi16(absw, sa);
                let mut lanes = [0i16; 16];
                _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, one);
                // `sign_epi8(av, codes)` moves the weight's sign onto the
                // activation, so both activation signs give the same magnitude.
                let want = 2 * 128 * 127;
                assert!(
                    lanes.iter().all(|&l| l.unsigned_abs() as i32 == want),
                    "the int16 lane is {lanes:?}, not ±{want}"
                );
            }
        }
    }

    /// The AVX-512 Q8_0 int32 stage: four products per int32 lane per window and four
    /// windows per block, so one lane holds 16 products of a 128-magnitude weight and
    /// a 127 activation — at most 16 · 128 · 127 = 260 096. `compact8` sums the two
    /// lanes a row owns, 520 192. Both are exact in int32 and in the float the fold
    /// converts them to (< 2^24).
    ///
    /// The kernel takes `|w|` as the unsigned operand and negates the activation where
    /// the weight was negative, so the lane's sign follows the product. This exercises
    /// both weight signs and both activation signs, and checks the magnitude against
    /// the bound as well as the value.
    #[test]
    #[cfg(feature = "fmt-legacy")]
    fn the_avx512_q8_0_int32_stage_has_headroom() {
        let per_lane = 16 * 128 * 127; // 260_096
        let per_row = 2 * per_lane; // what compact8 sums for one row
        assert!(per_row < i32::MAX as i64, "the int32 lane would wrap");
        assert!(per_row < 1 << 24, "the fold would round an integer");
        if !crate::simd::have_batched() || !have_zmm512() {
            return;
        }
        unsafe {
            for w in [-128i8, 127] {
                let codes = _mm512_set1_epi8(w);
                let absw = _mm512_abs_epi8(codes);
                let neg = _mm512_cmpgt_epi8_mask(_mm512_setzero_si512(), codes);
                let mag = i32::from(w.unsigned_abs());
                for a in [127i8, -127] {
                    let av = _mm512_set1_epi8(a);
                    let sa = _mm512_mask_sub_epi8(av, neg, _mm512_setzero_si512(), av);
                    let one = _mm512_dpbusd_epi32(_mm512_setzero_si512(), absw, sa);
                    let mut acc = _mm512_setzero_si512();
                    for _ in 0..4 {
                        acc = _mm512_add_epi32(acc, one);
                    }
                    let mut lanes = [0i32; 16];
                    _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, acc);
                    // |w| · (±a), summed over 16 products: the kernel's own math.
                    let magnitude = 16 * mag * i32::from(a.abs());
                    let want = 16 * mag * i32::from(a) * if w < 0 { -1 } else { 1 };
                    assert!(
                        lanes.iter().all(|&l| l == want),
                        "w {w}, a {a}: the int32 lane is {lanes:?}, not {want}"
                    );
                    assert!(
                        lanes.iter().all(|&l| l.unsigned_abs() == magnitude as u32),
                        "w {w}, a {a}: the magnitude is not {magnitude}"
                    );
                    assert!(magnitude <= per_lane as i32, "w {w}: bound exceeded");
                }
            }
        }
    }

    /// Every batch width, against the scalar reference — and every width of
    /// activation, so the block count the store can hold is covered too.
    #[test]
    #[cfg(feature = "fmt-legacy")]
    fn every_q8_0_batch_width_agrees_with_the_reference() {
        if !crate::simd::have_batched() {
            return;
        }
        for n_blk in [1usize, 3, 4, 10, 28, 32, 36] {
            let n = n_blk * 32;
            let mut rng = Rng(0x5EED_8080_1234_9876 ^ n_blk as u64);
            let tile = q8_08_tile(&mut rng, n_blk);
            let batch = acts(&mut rng, 20, n);
            for nb in 1..=20usize {
                let mut got = vec![0.0f32; nb * 8];
                unsafe {
                    if nb < 4 {
                        q8_08_gemv(&tile, n_blk, &batch[..nb], nb, &mut got)
                    } else {
                        q8_08_gemm(&tile, n_blk, &batch[..nb], nb, &mut got)
                    }
                }
                for b in 0..nb {
                    for r in 0..8 {
                        let want = crate::kq::dot_q8_08_ref(&tile, n_blk, r, &batch[b]);
                        assert!(
                            ulps(got[b * 8 + r], want) <= 1,
                            "n_blk {n_blk} nb {nb}: row {r} of batch {b} is {} not {want}",
                            got[b * 8 + r]
                        );
                    }
                }
            }
        }
    }

    /// The GEMV and the GEMM agree bit for bit, including a row that starts in
    /// the middle of a group (the linear layer computes whole tiles, so a
    /// worker's range can begin inside one).
    #[test]
    #[cfg(feature = "fmt-legacy")]
    fn the_q8_0_gemv_and_gemm_agree_bit_for_bit() {
        if !crate::simd::have_batched() {
            return;
        }
        let n_blk = 36;
        let n = n_blk * 32;
        let mut rng = Rng(0x5EED_8080_ABCD_0001);
        let tile = q8_08_tile(&mut rng, n_blk);
        let batch = acts(&mut rng, 12, n);

        let mut gemm = vec![0.0f32; 12 * 8];
        unsafe { q8_08_gemm(&tile, n_blk, &batch, 12, &mut gemm) };
        for nb in 1..=3 {
            let mut gemv = vec![0.0f32; 3 * 8];
            unsafe { q8_08_gemv(&tile, n_blk, &batch[..nb], nb, &mut gemv) };
            for b in 0..nb {
                for r in 0..8 {
                    assert_eq!(
                        gemv[b * 8 + r].to_bits(),
                        gemm[b * 8 + r].to_bits(),
                        "the GEMV and the GEMM disagree on row {r} of batch {b}"
                    );
                }
            }
        }
        let mut part = vec![0.0f32; 4 * 8];
        unsafe { q8_08_gemm(&tile, n_blk, &batch[5..], 4, &mut part) };
        for b in 0..4 {
            for r in 0..8 {
                assert_eq!(
                    part[b * 8 + r].to_bits(),
                    gemm[(b + 5) * 8 + r].to_bits(),
                    "the mid-batch start disagrees on row {r} of batch {b}"
                );
            }
        }
    }

    /// The AVX-512 Q8_0 kernel against the AVX2 one and the reference: the same
    /// bits, at every batch width.
    #[test]
    #[cfg(feature = "fmt-legacy")]
    fn the_avx512_q8_0_kernel_agrees_with_the_avx2_one_bit_for_bit() {
        if !crate::simd::have_batched() || !have_zmm512() {
            return;
        }
        for n_blk in [1usize, 3, 4, 10, 28, 36] {
            let n = n_blk * 32;
            let mut rng = Rng(0x5EED_512A_8080_0005 ^ n_blk as u64);
            let tile = q8_08_tile(&mut rng, n_blk);
            let batch = acts(&mut rng, 20, n);
            for nb in 1..=20usize {
                let mut avx2 = vec![0.0f32; nb * 8];
                let mut zmm = vec![0.0f32; nb * 8];
                unsafe {
                    if nb < 4 {
                        q8_08_gemv(&tile, n_blk, &batch[..nb], nb, &mut avx2);
                        q8_08_gemv_zmm(&tile, n_blk, &batch[..nb], nb, &mut zmm);
                    } else {
                        q8_08_gemm(&tile, n_blk, &batch[..nb], nb, &mut avx2);
                        q8_08_gemm_zmm(&tile, n_blk, &batch[..nb], nb, &mut zmm);
                    }
                }
                for b in 0..nb {
                    for r in 0..8 {
                        assert_eq!(
                            avx2[b * 8 + r].to_bits(),
                            zmm[b * 8 + r].to_bits(),
                            "n_blk {n_blk} nb {nb}: row {r} of batch {b} is {} not {}",
                            zmm[b * 8 + r],
                            avx2[b * 8 + r]
                        );
                        let want = crate::kq::dot_q8_08_ref(&tile, n_blk, r, &batch[b]);
                        assert!(
                            ulps(zmm[b * 8 + r], want) <= 1,
                            "the reference disagrees: {} against {want}",
                            zmm[b * 8 + r]
                        );
                    }
                }
            }
        }
    }

    /// The AVX-512 Q8_0 kernel has no cross-row state: a batch that starts in
    /// the middle of a group agrees with the wide run.
    #[test]
    #[cfg(feature = "fmt-legacy")]
    fn the_avx512_q8_0_kernel_has_no_cross_row_state() {
        if !crate::simd::have_batched() || !have_zmm512() {
            return;
        }
        let n_blk = 36;
        let n = n_blk * 32;
        let mut rng = Rng(0x5EED_512A_8080_0006);
        let tile = q8_08_tile(&mut rng, n_blk);
        let batch = acts(&mut rng, 12, n);
        let mut wide = vec![0.0f32; 12 * 8];
        unsafe { q8_08_gemm_zmm(&tile, n_blk, &batch, 12, &mut wide) };
        for (start, nb) in [(0usize, 4usize), (5, 4), (7, 5), (9, 3)] {
            let mut part = vec![0.0f32; nb * 8];
            unsafe {
                if nb < 4 {
                    q8_08_gemv_zmm(&tile, n_blk, &batch[start..], nb, &mut part)
                } else {
                    q8_08_gemm_zmm(&tile, n_blk, &batch[start..], nb, &mut part)
                }
            }
            for b in 0..nb {
                for r in 0..8 {
                    assert_eq!(
                        part[b * 8 + r].to_bits(),
                        wide[(b + start) * 8 + r].to_bits(),
                        "start {start} nb {nb}: row {r} of batch {b}"
                    );
                }
            }
        }
    }

    /// The repacked tile, unrepacked, is the same weights as the file: the
    /// ordinary scalar kernel and the repacked one compute the same real
    /// number, to the last bit or two.
    #[test]
    #[cfg(feature = "fmt-legacy")]
    fn the_q8_0_tile_matches_the_ordinary_scalar_kernel() {
        if !crate::simd::have_batched() {
            return;
        }
        let n_blk = 4;
        let n = n_blk * 32;
        let mut rng = Rng(0x5EED_8080_0DDF_0001);
        let tile = q8_08_tile(&mut rng, n_blk);
        let batch = acts(&mut rng, 2, n);
        // The file's bytes, eight rows, for the scalar kernel.
        let mut blocks = vec![0u8; 8 * n_blk * crate::kq::Q8_0_BLOCK];
        for t in 0..n_blk {
            let mut back = vec![0u8; Q8_08::SOURCE];
            crate::kq::unrepack_q8_08(&tile[t * Q8_08::SIZE..(t + 1) * Q8_08::SIZE], &mut back);
            for r in 0..8 {
                let at = (r * n_blk + t) * crate::kq::Q8_0_BLOCK;
                blocks[at..at + crate::kq::Q8_0_BLOCK]
                    .copy_from_slice(&back[r * crate::kq::Q8_0_BLOCK..][..crate::kq::Q8_0_BLOCK]);
            }
        }
        let mut got = vec![0.0f32; 2 * 8];
        unsafe { q8_08_gemm(&tile, n_blk, &batch, 2, &mut got) };
        for b in 0..2 {
            for r in 0..8 {
                let row =
                    &blocks[r * n_blk * crate::kq::Q8_0_BLOCK..][..n_blk * crate::kq::Q8_0_BLOCK];
                let want = crate::quant::dot_scalar(crate::format::Format::Q8_0, row, &batch[b]);
                // The ordinary kernel sums a non-fused `d·dk·s` per block; the
                // tile folds with an FMA. Four blocks of cancellation put the
                // two real numbers at most a handful of ULP apart.
                assert!(
                    ulps(got[b * 8 + r], want) <= 16,
                    "row {r} of batch {b}: {} against the scalar kernel's {want}",
                    got[b * 8 + r]
                );
            }
        }
    }

    /// One Q5_K super-block with sane scales and random codes.
    pub fn q5k_block(rng: &mut Rng) -> Vec<u8> {
        let mut b = rng.bytes(crate::kq::Q5K_BLOCK);
        b[0..2].copy_from_slice(&crate::quant::f32_to_f16(0.01).to_le_bytes());
        b[2..4].copy_from_slice(&crate::quant::f32_to_f16(0.005).to_le_bytes());
        for i in 0..12 {
            b[4 + i] = rng.next_u8() & 0x3F;
        }
        b
    }

    /// A tile of eight rows and `n_sb` Q5_K super-blocks.
    pub fn q5k8_tile(rng: &mut Rng, n_sb: usize) -> Vec<u8> {
        let mut tile = vec![0u8; n_sb * Q5K8::SIZE];
        for sb in 0..n_sb {
            let rows: Vec<Vec<u8>> = (0..8).map(|_| q5k_block(rng)).collect();
            let refs: Vec<&[u8]> = rows.iter().map(|r| r.as_slice()).collect();
            crate::kq::repack_q5k8(&refs, &mut tile[sb * Q5K8::SIZE..(sb + 1) * Q5K8::SIZE]);
        }
        tile
    }

    /// One Q6_K super-block with a sane super-block scale and random codes.
    pub fn q6k_block(rng: &mut Rng) -> Vec<u8> {
        let mut b = rng.bytes(crate::kq::Q6K_BLOCK);
        b[208..210].copy_from_slice(&crate::quant::f32_to_f16(0.01).to_le_bytes());
        // The run scales: small magnitudes, so the products stay in a sane range.
        for i in 0..16 {
            b[192 + i] = rng.next_u8() % 64;
        }
        b
    }

    /// A tile of eight rows and `n_sb` Q6_K super-blocks.
    pub fn q6k8_tile(rng: &mut Rng, n_sb: usize) -> Vec<u8> {
        let mut tile = vec![0u8; n_sb * Q6K8::SIZE];
        for sb in 0..n_sb {
            let rows: Vec<Vec<u8>> = (0..8).map(|_| q6k_block(rng)).collect();
            let refs: Vec<&[u8]> = rows.iter().map(|r| r.as_slice()).collect();
            crate::kq::repack_q6k8(&refs, &mut tile[sb * Q6K8::SIZE..(sb + 1) * Q6K8::SIZE]);
        }
        tile
    }

    /// The Q5_K int16 stage's bound: two windows, four `vpmaddubsw`, eight
    /// products per int16 lane: 8 · 31 · 127 = 31 496, inside int16. Four
    /// windows would be 63 008 and would wrap.
    #[test]
    fn the_q5_k_int16_stage_has_headroom() {
        let bound = 8 * 31 * 127;
        assert!(bound <= i16::MAX as i32, "the int16 lanes would wrap");
        assert!(-bound >= i16::MIN as i32);
        if !crate::simd::have_batched() {
            return;
        }
        unsafe {
            let codes = _mm256_set1_epi8(31);
            for a in [127i8, -127] {
                let av = _mm256_set1_epi8(a);
                let one = _mm256_maddubs_epi16(codes, av);
                let mut acc = _mm256_setzero_si256();
                for _ in 0..4 {
                    acc = _mm256_add_epi16(acc, one);
                }
                let mut lanes = [0i16; 16];
                _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
                let want = 8 * 31 * a as i32;
                assert!(
                    lanes.iter().all(|&l| l as i32 == want),
                    "the int16 lane is {lanes:?}, not {want}"
                );
            }
        }
    }

    /// The Q6_K int16 stage's bound: one window, two `vpmaddubsw`, four
    /// products per int16 lane: 4 · 63 · 127 = 32 004, inside int16's 32 767
    /// by 763. The next maddubs would be 64 008 and would wrap.
    #[test]
    fn the_q6_k_int16_stage_has_headroom() {
        let bound = 4 * 63 * 127;
        assert!(bound <= i16::MAX as i32, "the int16 lanes would wrap");
        assert!(-bound >= i16::MIN as i32);
        if !crate::simd::have_batched() {
            return;
        }
        unsafe {
            let codes = _mm256_set1_epi8(63);
            for a in [127i8, -127] {
                let av = _mm256_set1_epi8(a);
                let one = _mm256_maddubs_epi16(codes, av);
                let mut acc = _mm256_setzero_si256();
                for _ in 0..2 {
                    acc = _mm256_add_epi16(acc, one);
                }
                let mut lanes = [0i16; 16];
                _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
                let want = 4 * 63 * a as i32;
                assert!(
                    lanes.iter().all(|&l| l as i32 == want),
                    "the int16 lane is {lanes:?}, not {want}"
                );
            }
        }
    }

    /// Every batch width of Q5_K, against the scalar reference.
    #[test]
    fn every_q5_k_batch_width_agrees_with_the_reference() {
        if !crate::simd::have_batched() {
            return;
        }
        for n_sb in [1usize, 3, 4, 10, 32] {
            let n = n_sb * 256;
            let mut rng = Rng(0x5EED_5C5C_1234_9876 ^ n_sb as u64);
            let tile = q5k8_tile(&mut rng, n_sb);
            let batch = acts(&mut rng, 8, n);
            for nb in 1..=8usize {
                let mut kq = KqActs::default();
                kq.fill(&batch[..nb]);
                let mut got = vec![0.0f32; nb * 8];
                unsafe {
                    if nb < 4 {
                        q5k8_gemv(&tile, n_sb, &batch[..nb], nb, &mut got)
                    } else {
                        q5k8_gemm(&tile, n_sb, &kq, nb, &mut got)
                    }
                }
                for b in 0..nb {
                    for r in 0..8 {
                        let want = crate::kq::dot_q5k8_ref(&tile, n_sb, r, &batch[b]);
                        assert!(
                            ulps(got[b * 8 + r], want) <= 1,
                            "n_sb {n_sb} nb {nb}: row {r} of batch {b} is {} not {want}",
                            got[b * 8 + r]
                        );
                    }
                }
            }
        }
    }

    /// The Q5_K GEMV and GEMM agree bit for bit.
    #[test]
    fn the_q5_k_gemv_and_gemm_agree_bit_for_bit() {
        if !crate::simd::have_batched() {
            return;
        }
        let n_sb = 4;
        let n = n_sb * 256;
        let mut rng = Rng(0x5EED_5C5C_ABCD_0001);
        let tile = q5k8_tile(&mut rng, n_sb);
        let batch = acts(&mut rng, 12, n);
        let mut kq = KqActs::default();
        kq.fill(&batch);
        let mut gemm = vec![0.0f32; 12 * 8];
        unsafe { q5k8_gemm(&tile, n_sb, &kq, 12, &mut gemm) };
        for nb in 1..=3 {
            let mut gemv = vec![0.0f32; 3 * 8];
            unsafe { q5k8_gemv(&tile, n_sb, &batch[..nb], nb, &mut gemv) };
            for b in 0..nb {
                for r in 0..8 {
                    assert_eq!(
                        gemv[b * 8 + r].to_bits(),
                        gemm[b * 8 + r].to_bits(),
                        "the GEMV and the GEMM disagree on row {r} of batch {b}"
                    );
                }
            }
        }
        let mut sub = KqActs::default();
        sub.fill(&batch[5..]);
        let mut part = vec![0.0f32; 4 * 8];
        unsafe { q5k8_gemm(&tile, n_sb, &sub, 4, &mut part) };
        for b in 0..4 {
            for r in 0..8 {
                assert_eq!(
                    part[b * 8 + r].to_bits(),
                    gemm[(b + 5) * 8 + r].to_bits(),
                    "the mid-batch start disagrees on row {r} of batch {b}"
                );
            }
        }
    }

    /// Every batch width of Q6_K, against the scalar reference: the kernel
    /// computes the reference's integers and folds them in the reference's
    /// order, so the bits agree exactly.
    #[test]
    fn every_q6_k_batch_width_agrees_with_the_reference() {
        if !crate::simd::have_batched() {
            return;
        }
        for n_sb in [1usize, 3, 4, 10, 32] {
            let n = n_sb * 256;
            let mut rng = Rng(0x5EED_6C6C_1234_9876 ^ n_sb as u64);
            let tile = q6k8_tile(&mut rng, n_sb);
            let batch = acts(&mut rng, 8, n);
            for nb in 1..=8usize {
                let mut kq = KqActs::default();
                kq.fill(&batch[..nb]);
                let mut got = vec![0.0f32; nb * 8];
                unsafe {
                    if nb < 4 {
                        q6k8_gemv(&tile, n_sb, &batch[..nb], nb, &mut got)
                    } else {
                        q6k8_gemm(&tile, n_sb, &kq, nb, &mut got)
                    }
                }
                for b in 0..nb {
                    for r in 0..8 {
                        let want = crate::kq::dot_q6k8_ref(&tile, n_sb, r, &batch[b]);
                        assert_eq!(
                            got[b * 8 + r].to_bits(),
                            want.to_bits(),
                            "n_sb {n_sb} nb {nb}: row {r} of batch {b} is {} not {want}",
                            got[b * 8 + r]
                        );
                    }
                }
            }
        }
    }

    /// The Q6_K GEMV and GEMM agree bit for bit.
    #[test]
    fn the_q6_k_gemv_and_gemm_agree_bit_for_bit() {
        if !crate::simd::have_batched() {
            return;
        }
        let n_sb = 4;
        let n = n_sb * 256;
        let mut rng = Rng(0x5EED_6C6C_ABCD_0001);
        let tile = q6k8_tile(&mut rng, n_sb);
        let batch = acts(&mut rng, 12, n);
        let mut kq = KqActs::default();
        kq.fill(&batch);
        let mut gemm = vec![0.0f32; 12 * 8];
        unsafe { q6k8_gemm(&tile, n_sb, &kq, 12, &mut gemm) };
        for nb in 1..=3 {
            let mut gemv = vec![0.0f32; 3 * 8];
            unsafe { q6k8_gemv(&tile, n_sb, &batch[..nb], nb, &mut gemv) };
            for b in 0..nb {
                for r in 0..8 {
                    assert_eq!(
                        gemv[b * 8 + r].to_bits(),
                        gemm[b * 8 + r].to_bits(),
                        "the GEMV and the GEMM disagree on row {r} of batch {b}"
                    );
                }
            }
        }
        let mut sub = KqActs::default();
        sub.fill(&batch[5..]);
        let mut part = vec![0.0f32; 4 * 8];
        unsafe { q6k8_gemm(&tile, n_sb, &sub, 4, &mut part) };
        for b in 0..4 {
            for r in 0..8 {
                assert_eq!(
                    part[b * 8 + r].to_bits(),
                    gemm[(b + 5) * 8 + r].to_bits(),
                    "the mid-batch start disagrees on row {r} of batch {b}"
                );
            }
        }
    }

    /// The Q5_K tile against the ordinary scalar kernel: the same real number,
    /// re-rounded by the fold.
    #[test]
    fn the_q5_k_tile_matches_the_ordinary_scalar_kernel() {
        if !crate::simd::have_batched() {
            return;
        }
        let n_sb = 4;
        let n = n_sb * 256;
        let mut rng = Rng(0x5EED_5C5C_0DDF_0001);
        let tile = q5k8_tile(&mut rng, n_sb);
        let batch = acts(&mut rng, 2, n);
        let mut blocks = vec![0u8; 8 * n_sb * crate::kq::Q5K_BLOCK];
        for t in 0..n_sb {
            let mut back = vec![0u8; Q5K8::SOURCE];
            crate::kq::unrepack_q5k8(&tile[t * Q5K8::SIZE..(t + 1) * Q5K8::SIZE], &mut back);
            for r in 0..8 {
                let at = (r * n_sb + t) * crate::kq::Q5K_BLOCK;
                blocks[at..at + crate::kq::Q5K_BLOCK]
                    .copy_from_slice(&back[r * crate::kq::Q5K_BLOCK..][..crate::kq::Q5K_BLOCK]);
            }
        }
        let mut got = vec![0.0f32; 2 * 8];
        unsafe { q5k8_gemv(&tile, n_sb, &batch, 2, &mut got) };
        for b in 0..2 {
            for r in 0..8 {
                let row = &blocks[r * n_sb * crate::kq::Q5K_BLOCK..][..n_sb * crate::kq::Q5K_BLOCK];
                let want = crate::quant::dot_scalar(crate::format::Format::Q5_K, row, &batch[b]);
                assert!(
                    ulps(got[b * 8 + r], want) <= 16,
                    "row {r} of batch {b}: {} against the scalar kernel's {want}",
                    got[b * 8 + r]
                );
            }
        }
    }

    /// The Q6_K tile against the ordinary scalar kernel: the reference is that
    /// kernel's expression, so the bits agree exactly.
    #[test]
    fn the_q6_k_tile_matches_the_ordinary_scalar_kernel() {
        if !crate::simd::have_batched() {
            return;
        }
        let n_sb = 4;
        let n = n_sb * 256;
        let mut rng = Rng(0x5EED_6C6C_0DDF_0001);
        let tile = q6k8_tile(&mut rng, n_sb);
        let batch = acts(&mut rng, 2, n);
        let mut blocks = vec![0u8; 8 * n_sb * crate::kq::Q6K_BLOCK];
        for t in 0..n_sb {
            let mut back = vec![0u8; Q6K8::SOURCE];
            crate::kq::unrepack_q6k8(&tile[t * Q6K8::SIZE..(t + 1) * Q6K8::SIZE], &mut back);
            for r in 0..8 {
                let at = (r * n_sb + t) * crate::kq::Q6K_BLOCK;
                blocks[at..at + crate::kq::Q6K_BLOCK]
                    .copy_from_slice(&back[r * crate::kq::Q6K_BLOCK..][..crate::kq::Q6K_BLOCK]);
            }
        }
        let mut got = vec![0.0f32; 2 * 8];
        unsafe { q6k8_gemv(&tile, n_sb, &batch, 2, &mut got) };
        for b in 0..2 {
            for r in 0..8 {
                let row = &blocks[r * n_sb * crate::kq::Q6K_BLOCK..][..n_sb * crate::kq::Q6K_BLOCK];
                let want = crate::quant::dot_scalar(crate::format::Format::Q6_K, row, &batch[b]);
                assert_eq!(
                    got[b * 8 + r].to_bits(),
                    want.to_bits(),
                    "row {r} of batch {b}: {} against the scalar kernel's {want}",
                    got[b * 8 + r]
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // The 8-bit prompt form (S5.4a): the AVX-512 bodies against the twin
    // -----------------------------------------------------------------------

    /// The AVX-512 build of the 8-bit form is the twin's, byte for byte, on random
    /// tiles and on every edge tile: all-zero, one huge weight, the six-bit limits,
    /// exact halves, and Q6_K's exact case and one just outside it.
    #[test]
    fn the_eight_bit_build_is_bit_identical_to_the_twin() {
        if !have_zmm512() {
            return;
        }
        let mut rng = crate::kq8::tiles::Rng(0x8A8A_1111);
        let mut q4: Vec<(Vec<u8>, usize)> = vec![
            (crate::kq8::tiles::zero_tile(), 1),
            (crate::kq8::tiles::huge_tile(), 1),
            (crate::kq8::tiles::limits_tile(), 1),
            (crate::kq8::tiles::tie_tile(), 1),
            (crate::kq8::tiles::q4k_tile(&mut rng, 1), 1),
            (crate::kq8::tiles::q4k_tile(&mut rng, 3), 3),
        ];
        for (tile, n_sb) in q4.iter_mut() {
            let n_sb = *n_sb;
            let mut want = vec![0u8; n_sb * crate::kq8::Q8K_SIZE];
            let mut got = vec![0u8; n_sb * crate::kq8::Q8K_SIZE];
            crate::kq8::build_q4k(tile, n_sb, &mut want);
            unsafe { q8k_build_q4k_zmm(tile, n_sb, &mut got) };
            assert_eq!(want, got, "the Q4_K build differs on {n_sb} super-blocks");
        }
        let mut q6: Vec<(Vec<u8>, usize)> = vec![
            (crate::kq8::tiles::exact_q6k_tile(), 1),
            (crate::kq8::tiles::outside_q6k_tile(), 1),
            (crate::kq8::tiles::q6k_tile(&mut rng, 3), 3),
        ];
        for (tile, n_sb) in q6.iter_mut() {
            let n_sb = *n_sb;
            let mut want = vec![0u8; n_sb * crate::kq8::Q8K_SIZE];
            let mut got = vec![0u8; n_sb * crate::kq8::Q8K_SIZE];
            crate::kq8::build_q6k(tile, n_sb, &mut want);
            unsafe { q8k_build_q6k_zmm(tile, n_sb, &mut got) };
            assert_eq!(want, got, "the Q6_K build differs on {n_sb} super-blocks");
        }
        #[cfg(feature = "fmt-legacy")]
        {
            let n_blk = 16;
            let tile = crate::kq8::tiles::q5_08_tile(&mut rng, n_blk);
            let mut want = vec![0u8; n_blk / 8 * crate::kq8::Q8K_SIZE];
            let mut got = vec![0u8; n_blk / 8 * crate::kq8::Q8K_SIZE];
            crate::kq8::build_q5_0(&tile, n_blk, &mut want);
            unsafe { q8k_build_q5_0_zmm(&tile, n_blk, &mut got) };
            assert_eq!(want, got, "the Q5_0 build differs");
        }
    }

    /// The multiply is the twin's, bit for bit, at every activation width: the row
    /// counts of the design note's table, every width from one to forty, and the
    /// rows either side of the eight-row group and of the 512-row pass.
    #[test]
    fn the_eight_bit_kernel_is_bit_identical_to_the_twin() {
        if !have_zmm512() {
            return;
        }
        let mut rng = Rng(0x8A8A_2222);
        let n_sb = 2;
        let n = n_sb * 256;
        // A random tile, the tie tile and the Q6_K block just outside the exact case
        // (its codes include ±127 and a rounded scale).
        let mut forms: Vec<Vec<u8>> = Vec::new();
        let mut trng = crate::kq8::tiles::Rng(0x8A8A_4444);
        let tile = crate::kq8::tiles::q4k_tile(&mut trng, n_sb);
        let mut f = vec![0u8; crate::kq8::form_size(n_sb)];
        crate::kq8::build_q4k(&tile, n_sb, &mut f);
        forms.push(f);
        let tie = crate::kq8::tiles::tie_tile();
        let mut f = vec![0u8; crate::kq8::form_size(1)];
        crate::kq8::build_q4k(&tie, 1, &mut f);
        forms.push(f);
        let out6 = crate::kq8::tiles::outside_q6k_tile();
        let mut f = vec![0u8; crate::kq8::form_size(1)];
        crate::kq8::build_q6k(&out6, 1, &mut f);
        forms.push(f);

        let mut widths: Vec<usize> = (1..=40).collect();
        widths.extend_from_slice(&[63, 64, 65, 127, 128, 129, 511, 512, 513]);
        for &nb in widths.iter() {
            let batch = acts(&mut rng, nb, n);
            let mut kq = KqActs::default();
            kq.fill_padded(&batch, true);
            for form in forms.iter() {
                let sb = form.len() / crate::kq8::Q8K_SIZE;
                let mut got = vec![0.0f32; nb * 8];
                unsafe { q8k_gemm_zmm(form, sb, &kq, nb, &mut got) };
                for b in 0..nb {
                    for r in 0..8 {
                        let want = crate::kq8::dot_q8k(form, sb, r, &kq, b);
                        assert_eq!(
                            got[b * 8 + r].to_bits(),
                            want.to_bits(),
                            "width {nb}, row {r}, activation {b}: {} against {want}",
                            got[b * 8 + r]
                        );
                    }
                }
            }
        }
    }

    /// The unpadded last super-block must be *exactly* the padded loop: the form's
    /// missing weights are zero codes (stored biased as 128) and the padded
    /// activation codes are zero, so `128 · 0 = 0` and `sum256`'s padded lanes are
    /// zero too. A Q5_0 matrix (Qwen 2.5 0.5B is 896 wide) is the case that has a
    /// short last super-block; this sweeps every partial width, including the
    /// whole-super-block ones where nothing may be skipped.
    #[test]
    #[cfg(all(feature = "fmt-legacy", target_arch = "x86_64"))]
    fn the_short_last_super_block_is_bit_identical_to_the_full_one() {
        if !have_zmm512() {
            return;
        }
        let mut rng = Rng(0x7A5B_1000);
        let mut trng = crate::kq8::tiles::Rng(0x7A5B_2000);
        for cols in [32usize, 96, 128, 224, 384, 896, 256, 512, 1024] {
            let n_sb = cols.div_ceil(crate::kq8::Q8K_WEIGHTS);
            let n_blk = cols / Q5_0_WEIGHTS;
            let tile = crate::kq8::tiles::q5_08_tile(&mut trng, n_blk);
            let mut form = vec![0u8; crate::kq8::form_size(n_sb)];
            crate::kq8::build_q5_0(&tile, n_blk, &mut form);
            // The engine's padded per-256 layout: `qk` covers n_sb · 256 codes and
            // the lanes past `cols` are zero.
            let batch: Vec<QuantAct> = (0..9)
                .map(|_| {
                    let x: Vec<f32> = (0..cols)
                        .map(|_| (rng.next_u8() as f32 / 127.0 - 1.0) * 3.0)
                        .collect();
                    let mut a = QuantAct::with_capacity(n_sb * 256);
                    a.set_pad_k_layout(true);
                    a.fill(&x);
                    a
                })
                .collect();
            let mut kq = KqActs::default();
            kq.fill_padded(&batch, true);
            let groups = crate::kq8::last_groups(cols);
            assert_eq!(groups, ((cols - 1) % 256) / 8 + 1);
            for nb in [1usize, 4, 9] {
                let mut full = vec![0.0f32; nb * 8];
                let mut short = vec![0.0f32; nb * 8];
                // SAFETY: the tier is checked; the form holds n_sb super-blocks,
                // the activation at least as many and at least nb rows.
                unsafe {
                    q8k_gemm_zmm(&form, n_sb, &kq, nb, &mut full);
                    q8k_gemm_zmm_cols(&form, n_sb, groups, &kq, nb, &mut short);
                }
                for b in 0..nb {
                    for row in 0..8 {
                        let want = crate::kq8::dot_q8k(&form, n_sb, row, &kq, b);
                        let want_short =
                            crate::kq8::dot_q8k_groups(&form, n_sb, groups, row, &kq, b);
                        assert_eq!(full[b * 8 + row].to_bits(), want.to_bits());
                        assert_eq!(short[b * 8 + row].to_bits(), want_short.to_bits());
                        assert_eq!(
                            short[b * 8 + row].to_bits(),
                            full[b * 8 + row].to_bits(),
                            "cols {cols} groups {groups} width {nb} row {row}"
                        );
                    }
                }
            }
        }
    }

    /// The multiply's int32 lanes cannot overflow, which is what makes the
    /// `vpdpbusd` accumulation exact rather than wrapping.
    /// A lane sees four products per instruction and a super-block is 32
    /// instructions, so 128 products of a 255 byte and a 127 activation. The
    /// activation is a q8 code, and the biased code is at most 255 by construction
    /// (the form stores `code + 128` with `code ≤ 127`).
    /// The sixteen-row body of `q8k_gemm16_zmm` is checked against the twin
    /// (`crate::kq8::gemm_q8k_pair`, which *is* two calls of the definition) and
    /// against two calls of the eight-row SIMD body, into one buffer of sixteen
    /// rows. The body exists only on x86-64, so this test lives in this module and
    /// runs wherever the module is built; the identity it asserts is the tier's.
    #[test]
    fn the_sixteen_row_kernel_is_bit_identical_to_two_eight_row_ones() {
        if !have_zmm512() {
            return;
        }
        let mut rng = Rng(0x8A8A_1616);
        let mut trng = crate::kq8::tiles::Rng(0x8A8A_2626);
        for &n_sb in &[1usize, 2, 3] {
            let n = n_sb * 256;
            let mut pair = vec![0u8; 2 * crate::kq8::form_size(n_sb)];
            let tile = crate::kq8::tiles::q4k_tile(&mut trng, n_sb);
            crate::kq8::build_q4k(&tile, n_sb, &mut pair[..n_sb * crate::kq8::Q8K_SIZE]);
            let tile = crate::kq8::tiles::q6k_tile(&mut trng, n_sb);
            crate::kq8::build_q6k(&tile, n_sb, &mut pair[n_sb * crate::kq8::Q8K_SIZE..]);
            let mut widths: Vec<usize> = (1..=13).collect();
            widths.extend_from_slice(&[16, 17, 31, 32, 63, 64, 65, 127, 128, 129]);
            for &nb in widths.iter() {
                let batch = acts(&mut rng, nb, n);
                let mut kq = KqActs::default();
                kq.fill_padded(&batch, true);
                let mut twin = vec![0.0f32; nb * 16];
                crate::kq8::gemm_q8k_pair(&pair, n_sb, &kq, nb, &mut twin);
                let mut eight = vec![0.0f32; nb * 8];
                let mut two = vec![0.0f32; nb * 16];
                unsafe {
                    q8k_gemm_zmm(
                        &pair[..n_sb * crate::kq8::Q8K_SIZE],
                        n_sb,
                        &kq,
                        nb,
                        &mut eight,
                    );
                }
                for b in 0..nb {
                    two[b * 16..b * 16 + 8].copy_from_slice(&eight[b * 8..b * 8 + 8]);
                }
                unsafe {
                    q8k_gemm_zmm(
                        &pair[n_sb * crate::kq8::Q8K_SIZE..],
                        n_sb,
                        &kq,
                        nb,
                        &mut eight,
                    );
                }
                for b in 0..nb {
                    two[b * 16 + 8..b * 16 + 16].copy_from_slice(&eight[b * 8..b * 8 + 8]);
                }
                let mut got = vec![0.0f32; nb * 16];
                unsafe { q8k_gemm16_zmm(&pair, n_sb, &kq, nb, &mut got) };
                for i in 0..nb * 16 {
                    assert_eq!(
                        got[i].to_bits(),
                        twin[i].to_bits(),
                        "width {nb}, n_sb {n_sb}: index {i} against the twin"
                    );
                    assert_eq!(
                        got[i].to_bits(),
                        two[i].to_bits(),
                        "width {nb}, n_sb {n_sb}: index {i} against two row calls"
                    );
                }
            }
        }
    }

    #[test]
    fn the_eight_bit_lanes_cannot_overflow() {
        let bound = 128i64 * 255 * 127;
        assert!(bound < 1 << 31, "a vpdpbusd lane would wrap: {bound}");
        assert!(2 * bound - 128 * 256 * 127 > -(1 << 31));
        // And the activation code's own bound: `quantize32` scales by amax/127.
        let mut rng = Rng(0x8A8A_3333);
        let batch = acts(&mut rng, 4, 512);
        for a in batch.iter() {
            assert!(a.qk.iter().all(|&c| (-127..=127).contains(&(c as i32))));
        }
    }

    // -----------------------------------------------------------------------
    // The 8-bit prompt form on AVX2 (S5.4d): the bodies against the same twin
    // -----------------------------------------------------------------------

    /// The AVX2 build of the 8-bit form is the twin's, byte for byte, on random
    /// tiles and on every edge tile: all-zero, one huge weight, the six-bit limits,
    /// exact halves, and Q6_K's exact case and one just outside it.
    #[test]
    fn the_eight_bit_avx2_build_is_bit_identical_to_the_twin() {
        if !have_avx2() {
            return;
        }
        let mut rng = crate::kq8::tiles::Rng(0x8A8A_5555);
        let mut q4: Vec<(Vec<u8>, usize)> = vec![
            (crate::kq8::tiles::zero_tile(), 1),
            (crate::kq8::tiles::huge_tile(), 1),
            (crate::kq8::tiles::limits_tile(), 1),
            (crate::kq8::tiles::tie_tile(), 1),
            (crate::kq8::tiles::q4k_tile(&mut rng, 1), 1),
            (crate::kq8::tiles::q4k_tile(&mut rng, 3), 3),
            (crate::kq8::tiles::q4k_tile(&mut rng, 5), 5),
        ];
        for (tile, n_sb) in q4.iter_mut() {
            let n_sb = *n_sb;
            let mut want = vec![0u8; n_sb * crate::kq8::Q8K_SIZE];
            let mut got = vec![0u8; n_sb * crate::kq8::Q8K_SIZE];
            crate::kq8::build_q4k(tile, n_sb, &mut want);
            unsafe { q8k_build_q4k_avx2(tile, n_sb, &mut got) };
            assert_eq!(want, got, "the Q4_K build differs on {n_sb} super-blocks");
        }
        let mut q6: Vec<(Vec<u8>, usize)> = vec![
            (crate::kq8::tiles::exact_q6k_tile(), 1),
            (crate::kq8::tiles::outside_q6k_tile(), 1),
            (crate::kq8::tiles::q6k_tile(&mut rng, 1), 1),
            (crate::kq8::tiles::q6k_tile(&mut rng, 3), 3),
            (crate::kq8::tiles::q6k_tile(&mut rng, 5), 5),
        ];
        for (tile, n_sb) in q6.iter_mut() {
            let n_sb = *n_sb;
            let mut want = vec![0u8; n_sb * crate::kq8::Q8K_SIZE];
            let mut got = vec![0u8; n_sb * crate::kq8::Q8K_SIZE];
            crate::kq8::build_q6k(tile, n_sb, &mut want);
            unsafe { q8k_build_q6k_avx2(tile, n_sb, &mut got) };
            assert_eq!(want, got, "the Q6_K build differs on {n_sb} super-blocks");
        }
        #[cfg(feature = "fmt-legacy")]
        {
            // Q5_0 (S5.4f): whole super-blocks and the short last one a 896-wide
            // row (Qwen 2.5) ends with.
            for n_blk in [1usize, 7, 8, 9, 12, 28] {
                let tile = crate::kq8::tiles::q5_08_tile(&mut rng, n_blk);
                let n_sb = n_blk.div_ceil(8);
                let mut want = vec![0u8; n_sb * crate::kq8::Q8K_SIZE];
                let mut got = vec![0u8; n_sb * crate::kq8::Q8K_SIZE];
                crate::kq8::build_q5_0(&tile, n_blk, &mut want);
                unsafe { q8k_build_q5_0_avx2(&tile, n_blk, &mut got) };
                assert_eq!(want, got, "the Q5_0 build differs on {n_blk} blocks");
            }
        }
    }

    /// A Q5_0 form whose row stops inside its last super-block (Qwen 2.5's
    /// 896-wide matrices) against the twin, through the padded activation layout
    /// (`KqActs::fill_padded`): the padded super-block's activation codes meet the
    /// form's zero codes and change nothing (S5.4f).
    #[test]
    fn a_q5_0_form_on_a_padded_row_is_the_twin() {
        if !have_avx2() {
            return;
        }
        #[cfg(feature = "fmt-legacy")]
        {
            let n_blk = 28usize; // 896 weights, three and a half super-blocks
            let n_sb = n_blk.div_ceil(8);
            let mut trng = crate::kq8::tiles::Rng(0x8A8A_4444);
            let tile = crate::kq8::tiles::q5_08_tile(&mut trng, n_blk);
            let mut form = vec![0u8; crate::kq8::form_size(n_sb)];
            crate::kq8::build_q5_0(&tile, n_blk, &mut form);
            let mut arng = Rng(0x8A8A_4545);
            let batch: Vec<QuantAct> = (0..7)
                .map(|_| {
                    let mut a = QuantAct::with_capacity(n_sb * 256);
                    let x: Vec<f32> = (0..n_sb * 256)
                        .map(|_| arng.next_u8() as f32 / 64.0 - 2.0)
                        .collect();
                    a.fill(&x);
                    // The real row is 896 wide; its per-256 layout is padded.
                    a.n = 896;
                    a
                })
                .collect();
            let mut kq = KqActs::default();
            kq.fill_padded(&batch, true);
            assert_eq!(kq.super_blocks(), n_sb);
            let mut got = vec![0.0f32; batch.len() * 8];
            unsafe { q8k_gemm_avx2(&form, n_sb, &kq, batch.len(), &mut got) };
            for b in 0..batch.len() {
                for r in 0..8 {
                    let want = crate::kq8::dot_q8k(&form, n_sb, r, &kq, b);
                    assert_eq!(
                        got[b * 8 + r].to_bits(),
                        want.to_bits(),
                        "activation {b}, row {r}: {} against {want}",
                        got[b * 8 + r]
                    );
                }
            }
        }
    }

    /// One hand-built form of `n_sb` super-blocks whose codes are all `code` — the
    /// form the builder's own construction never quite reaches (`−128` everywhere,
    /// or `127`), written straight into the layout so the multiply is tested past
    /// the builder.
    fn form_of_code(n_sb: usize, code: i8, scale: f32, seed: u64) -> Vec<u8> {
        let mut rng = Rng(seed);
        let mut form = vec![0u8; crate::kq8::form_size(n_sb)];
        for sb in 0..n_sb {
            for row in 0..crate::kq8::Q8K_ROWS {
                // Eight distinct, finite scales per super-block, in both signs.
                let d = scale
                    * (1.0 + rng.next_u8() as f32 / 512.0)
                    * if rng.next_u8() & 1 == 0 { 1.0 } else { -1.0 };
                let at = crate::kq8::scale_at(sb, row);
                form[at..at + 4].copy_from_slice(&d.to_le_bytes());
                for g in 0..crate::kq8::Q8K_GROUPS {
                    for k in 0..8 {
                        form[crate::kq8::code_at(sb, g, row, k)] = (code as u8) ^ 0x80;
                    }
                }
            }
        }
        form
    }

    /// The multiply is the twin's, bit for bit, at every activation width the
    /// design note's test list names and at every super-block count, on random
    /// forms and on the two extreme ones: every code `−128` (the value that would
    /// saturate a naive `vpmaddubsw`) and every code `127`.
    #[test]
    fn the_eight_bit_avx2_kernel_is_bit_identical_to_the_twin() {
        if !have_avx2() {
            return;
        }
        let widths = [
            1usize, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 128, 129, 256, 511, 512,
        ];
        let n_sb = 3;
        // The activation is as wide as the widest form below, so a form of any
        // super-block count runs against it.
        let n = 5 * 256;
        let mut rng = Rng(0x8A8A_6666);
        let mut trng = crate::kq8::tiles::Rng(0x8A8A_7777);
        let mut forms: Vec<Vec<u8>> = Vec::new();
        // Random Q4_K, the tie tile, Q6_K just outside its exact case, and two
        // super-block counts beside the three-wide batch the widths assume.
        for (tile, sb, kind) in [
            (crate::kq8::tiles::q4k_tile(&mut trng, n_sb), n_sb, 4u8),
            (crate::kq8::tiles::tie_tile(), 1, 4),
            (crate::kq8::tiles::outside_q6k_tile(), 1, 6),
            (crate::kq8::tiles::q4k_tile(&mut trng, 1), 1, 4),
            (crate::kq8::tiles::q6k_tile(&mut trng, 5), 5, 6),
        ] {
            let mut f = vec![0u8; crate::kq8::form_size(sb)];
            if kind == 4 {
                crate::kq8::build_q4k(&tile, sb, &mut f);
            } else {
                crate::kq8::build_q6k(&tile, sb, &mut f);
            }
            forms.push(f);
        }
        forms.push(form_of_code(2, -128, 0.25, 0x1234));
        forms.push(form_of_code(2, 127, -0.5, 0x5678));
        // The activation extremes: every code `−127`, every code `127`, and an
        // alternating pattern that puts the largest products next to each other.
        let mut extremes: Vec<Vec<QuantAct>> = Vec::new();
        for c in [-127i8, 127] {
            extremes.push(extreme_acts(widths[widths.len() - 1], n, c));
        }
        let mut alt = extreme_acts(widths[widths.len() - 1], n, 127);
        for (i, a) in alt.iter_mut().enumerate() {
            for (j, v) in a.qk.iter_mut().enumerate() {
                *v = if (j + i) % 2 == 0 { 127 } else { -127 };
            }
            let mut s = 0i16;
            for (j, &v) in a.qk.iter().enumerate() {
                s += v as i16;
                if j % 16 == 15 {
                    a.bsums[j / 16] = s;
                    s = 0;
                }
            }
        }
        extremes.push(alt);
        for &nb in widths.iter() {
            let mut batches = vec![acts(&mut rng, nb, n)];
            // The extreme activations at every width too, narrowed to the batch.
            for e in extremes.iter() {
                batches.push(e.iter().take(nb.min(e.len())).cloned().collect());
            }
            for batch in batches.iter() {
                if batch.is_empty() || batch.len() < nb {
                    continue;
                }
                let mut kq = KqActs::default();
                kq.fill(&batch[..nb]);
                for form in forms.iter() {
                    let sb = form.len() / crate::kq8::Q8K_SIZE;
                    let mut got = vec![0.0f32; nb * 8];
                    unsafe { q8k_gemm_avx2(form, sb, &kq, nb, &mut got) };
                    for b in 0..nb {
                        for r in 0..8 {
                            let want = crate::kq8::dot_q8k(form, sb, r, &kq, b);
                            assert_eq!(
                                got[b * 8 + r].to_bits(),
                                want.to_bits(),
                                "width {nb}, super-blocks {sb}, row {r}, activation {b}: \
                                 {} against {want}",
                                got[b * 8 + r]
                            );
                        }
                    }
                }
            }
        }
    }

    /// `rows` activation rows of `n` codes, every code `c`, with the layout's sums
    /// consistent with it (so the twin's bias term is the same number).
    fn extreme_acts(rows: usize, n: usize, c: i8) -> Vec<QuantAct> {
        let mut out = Vec::with_capacity(rows);
        for _ in 0..rows {
            let mut a = QuantAct::with_capacity(n);
            let x = vec![c as f32 / 64.0; n];
            a.fill(&x);
            a.qk.fill(c);
            a.dk.fill(0.75);
            for j in 0..n / 16 {
                a.bsums[j] = 16 * c as i16;
            }
            out.push(a);
        }
        out
    }

    /// The dispatch reaches this tier's body, and what it reaches gives the twin's
    /// bits: `q8k_gemm` and `q8k_build` are the entries the engine calls, so this is
    /// the same claim as the tests above one level up.
    #[test]
    fn the_tier_dispatches_a_body_that_is_the_twin() {
        let want = if have_zmm512() {
            Some("AVX-512")
        } else if have_avx2() {
            Some("AVX2")
        } else {
            None
        };
        let mk = crate::table::MatKernels::get();
        assert_eq!(mk.q8k_body(), want);
        assert_eq!(mk.q8k_simd(), want.is_some());
        let mut trng = crate::kq8::tiles::Rng(0x8A8A_8888);
        let n_sb = 2;
        let tile = crate::kq8::tiles::q4k_tile(&mut trng, n_sb);
        let mut want_form = vec![0u8; crate::kq8::form_size(n_sb)];
        crate::kq8::build_q4k(&tile, n_sb, &mut want_form);
        let mut got_form = vec![0u8; crate::kq8::form_size(n_sb)];
        mk.q8k_build(crate::format::Format::Q4_K, &tile, n_sb, &mut got_form);
        assert_eq!(
            want_form, got_form,
            "the dispatched builder is not the twin"
        );
        // Q5_0's build path (S5.4f) is the twin's too, whole blocks and a short
        // last super-block alike.
        #[cfg(feature = "fmt-legacy")]
        for n_blk in [8usize, 12, 28] {
            let tile5 = crate::kq8::tiles::q5_08_tile(&mut trng, n_blk);
            let sb5 = n_blk.div_ceil(8);
            let mut want5 = vec![0u8; crate::kq8::form_size(sb5)];
            crate::kq8::build_q5_0(&tile5, n_blk, &mut want5);
            let mut got5 = vec![0u8; crate::kq8::form_size(sb5)];
            mk.q8k_build(crate::format::Format::Q5_0, &tile5, n_blk, &mut got5);
            assert_eq!(want5, got5, "the dispatched Q5_0 builder is not the twin");
        }
        let n = n_sb * 256;
        let mut rng = Rng(0x8A8A_9999);
        let batch = acts(&mut rng, 9, n);
        let mut kq = KqActs::default();
        kq.fill(&batch);
        let mut got = vec![0.0f32; 9 * 8];
        mk.q8k_gemm(&got_form, n_sb, &kq, 9, &mut got);
        for b in 0..9 {
            for r in 0..8 {
                let want = crate::kq8::dot_q8k(&got_form, n_sb, r, &kq, b);
                assert_eq!(
                    got[b * 8 + r].to_bits(),
                    want.to_bits(),
                    "row {r}, activation {b}: {} against {want}",
                    got[b * 8 + r]
                );
            }
        }
    }

    /// The per-format table is the tier's measured set, not a list duplicated in
    /// the engine (S5.4f).
    #[test]
    fn the_tiers_form_table_is_the_measured_set() {
        let mk = crate::table::MatKernels::get();
        let (q4, q6, q5) = (
            mk.q8k_uses_form(crate::format::Format::Q4_K),
            mk.q8k_uses_form(crate::format::Format::Q6_K),
            mk.q8k_uses_form(crate::format::Format::Q5_0),
        );
        match mk.q8k_body() {
            Some("AVX-512") => {
                assert!(q4 && q6, "AVX-512's Q4_K/Q6_K set changed");
                #[cfg(feature = "fmt-legacy")]
                {
                    assert!(q5, "X01: the form beats the exact Q5_0 kernel on this tier");
                    assert_eq!(
                        mk.q8k_formats(),
                        [
                            crate::format::Format::Q4_K,
                            crate::format::Format::Q6_K,
                            crate::format::Format::Q5_0,
                        ]
                        .as_slice()
                    );
                }
                #[cfg(not(feature = "fmt-legacy"))]
                {
                    assert!(!q5, "Q5_0 has no form when fmt-legacy is off");
                    assert_eq!(
                        mk.q8k_formats(),
                        [crate::format::Format::Q4_K, crate::format::Format::Q6_K].as_slice()
                    );
                }
            }
            Some("AVX2") => {
                assert!(!q4, "Q4_K's exact kernel is faster than the form on AVX2");
                assert!(q6, "Q6_K's form is the AVX2 tier's win");
                assert!(!q5, "Q5_0 is level, and 0.88x at a 896-wide row");
                assert_eq!(mk.q8k_formats(), [crate::format::Format::Q6_K].as_slice());
            }
            None => assert!(!q4 && !q6 && !q5 && mk.q8k_formats().is_empty()),
            other => panic!("unexpected q8k body {other:?}"),
        }
        for f in [
            crate::format::Format::Q4_K,
            crate::format::Format::Q6_K,
            crate::format::Format::Q5_0,
        ] {
            assert_eq!(mk.q8k_uses_form(f), mk.q8k_formats().contains(&f));
        }
    }

    /// The AVX2 body's int16 stage cannot saturate, which is what makes
    /// `vpmaddubsw` an exact byte dot product here.
    ///
    /// The trap is that `vpmaddubsw` *saturates*: two products of an unsigned byte
    /// and a signed byte go into one int16, so the unbiased form (`code + 128`, up
    /// to 255) against a `127` activation reaches `2 · 255 · 127 = 64 770` and
    /// would clamp. The body applies the sign trick instead — `|code|` (0..=128,
    /// the `−128` case included, which `vpsignb` sends to the unsigned byte 128)
    /// times `sign(code) · a` — so the largest magnitude is
    /// `2 · 128 · 127 = 32 512`, inside int16.
    #[test]
    fn the_eight_bit_avx2_int16_stage_cannot_saturate() {
        let bound = 2i64 * 128 * 127;
        assert!(
            bound <= i16::MAX as i64,
            "a vpmaddubsw lane would clamp: {bound}"
        );
        // The naive formulation would not fit: that is why the body is not it.
        assert!(2i64 * 255 * 127 > i16::MAX as i64);
        // And the int32 accumulation either side of the reduction: 32 groups of
        // four products per lane, then two lanes per row.
        let lane = 32i64 * 4 * 128 * 127;
        assert!(lane < 1 << 31, "a vpmaddwd lane would wrap: {lane}");
        assert!(2 * lane - 128 * 256 * 127 > -(1 << 31));
        // The form's most negative code is inside the argument: `vpsignb` of −128
        // against a non-negative `|code|` operand is exact (the test above runs the
        // all-`−128` form through the kernel).
        assert_eq!(-128i8 as u8, 128u8);
    }
}
