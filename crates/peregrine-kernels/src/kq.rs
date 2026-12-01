//! The repacked k-quant layout: eight output rows of a matrix interleaved into one tile.
//!
//! The repacked GEMM of S3.4 (`docs/design/s3.4.md`) multiplies eight output rows at
//! once, so the weights of eight rows have to sit side by side: the kernel loads one
//! 32-byte chunk that holds four rows' worth of codes and pairs it with four
//! activation rows. This module defines that layout for the k-quant formats the engine
//! reads in bulk — Q4_K, Q5_K and Q6_K — and the two functions that move between the
//! file's layout and the repacked one.
//!
//! # The Q4_K tile
//!
//! One tile holds eight Q4_K super-blocks: one per row, at the same position in the
//! row. Its bytes are
//!
//! ```text
//! 0    d      the eight rows' f16 super-block scales      16 bytes
//! 16   dmin   the eight rows' f16 super-block min scales  16 bytes
//! 32   scm    the eight rows' 6-bit scales and mins       96 bytes
//! 128  qs     the eight rows' nibbles                   1024 bytes
//! ```
//!
//! The scales and mins are *packed*: `scm[sub_block * 12 ..][..6]` holds the eight
//! rows' six-bit scales for that sub-block and `.. + 6` their mins. The tile is then
//! exactly the 8 × 144 = 1152 bytes of the file's own blocks. An unpacked tile would
//! be 32 bytes larger, and decode streams every byte of every tile once per token —
//! the 2.8 % would come straight off the decode rate, which the design note's
//! decision 9 does not allow. The kernel undoes the packing once per super-block,
//! before its window loop (`kqsimd::unpack_scales`), so the inner loop still reads a
//! ready scale and min vector per sub-block.
//!
//! `qs` is sixteen windows of eight bytes per row, side by side:
//! `qs[window * 64 + row * 8 + k]` is row `row`'s byte `k` of window `window`. A
//! 32-byte load at `qs + window * 64` therefore holds rows 0 to 3's eight bytes, and
//! one at `qs + window * 64 + 32` holds rows 4 to 7's.
//!
//! # The Q6_K tile
//!
//! ```text
//! 0    d      the eight rows' f16 super-block scales      16 bytes
//! 16   sc     the eight rows' 8-bit scales, unpacked      128 bytes
//! 144  ql     the eight rows' low nibbles                1024 bytes
//! 1168 qh     the eight rows' high bits                  512 bytes
//! ```
//!
//! Q6_K's codes are six bits wide and stored as four bits in `ql` and two in `qh`, so
//! the tile keeps them in the file's own encoding: expanding them to bytes would cost
//! 30 % more memory than the format itself. `sc` is indexed `sc[sub * 8 + row]`, with
//! one scale per sixteen weights, and `ql` and `qh` are windowed like `qs` above.
//!
//! # The Q5_K tile
//!
//! ```text
//! 0    d      the eight rows' f16 super-block scales      16 bytes
//! 16   dmin   the eight rows' f16 super-block min scales  16 bytes
//! 32   scm    the eight rows' 6-bit scales and mins       96 bytes
//! 128  qh     the eight rows' fifth bits                 256 bytes
//! 384  qs     the eight rows' nibbles                   1024 bytes
//! ```
//!
//! Q5_K is Q4_K plus a fifth bit per weight. `d`, `dmin`, `scm` and `qs` are the
//! Q4_K tile's, at the same offsets; `qh` holds the fifth bits grouped by
//! sub-block and eight-weight window, one byte per row:
//! `qh[(sub * 4 + window) * 8 + row]`, bit `k` is the fifth bit of weight
//! `sub * 32 + window * 8 + k`. The file stores the bits the other way round —
//! bit `sub` of byte `l` — so the repack transposes them once, at load, and the
//! kernel's spread is one shuffle and one bit test per four weights. The tile is
//! 1408 bytes, exactly 8 × 176, so it is size-neutral like the others.
//!
//! # The Q5_0 tile
//!
//! ```text
//! 0    d      the eight rows' f16 block scales       16 bytes
//! 16   qh     the eight rows' fifth bits             32 bytes
//! 48   qs     the eight rows' nibbles               128 bytes
//! ```
//!
//! A Q5_0 block is only 32 weights, so the tile is built per block rather than per
//! super-block. The block's 32 weights are four logical eight-weight groups:
//! `h = 0` and `1` are the low nibbles of the row's `qs` bytes `0..8` and `8..16`
//! (weights `0..16`), and `h = 2` and `3` are the high nibbles of the same bytes
//! (weights `16..32`). The tile stores each of the sixteen `qs` bytes once —
//! `qs[(h % 2) * 64 + row * 8 + k]` — so two logical groups share a physical
//! window, and the kernel loads it once and reads it as low and then high
//! nibbles. `qh[h * 8 + row]` holds row `row`'s eight fifth bits for the logical
//! group `h` (bit `k` is weight `8h + k`).
//!
//! The fifth bits are stored *by weight group* — one byte per row per group —
//! rather than in the file's per-row 32-bit word. That is what lets the kernel
//! spread eight rows' bits with two `vpshufb`s per group instead of one full
//! 32-bit expansion per row: the byte a row needs is already the byte the shuffle
//! selects.
//!
//! # The Q8_0 tile
//!
//! ```text
//! 0    d      the eight rows' f16 block scales       16 bytes
//! 16   qs     the eight rows' signed codes           256 bytes
//! ```
//!
//! Q8_0's block is 32 weights, like Q5_0's, so the tile is built per block. The
//! codes are stored window by window: `qs[window * 64 + row * 8 + k]` is row
//! `row`'s code for weight `8·window + k`, one eight-byte group per row. A
//! 32-byte load at `qs + window * 64` therefore holds the four low rows' eight
//! codes each, and one at `+ 32` the four high rows' — the same shape the Q5_0
//! kernel reads, without the nibble unpacking or the fifth-bit spread.
//!
//! The interesting consequence is streaming, not arithmetic: the file's layout
//! puts the eight rows of a tile a whole row apart, so the eight-row row-major
//! GEMV reads eight separate streams. The tile puts them side by side, and a
//! decode step streams one contiguous run instead (the same fix as Q5_0's).
//!
//! # Sizes
//!
//! A Q4_K tile is 1152 bytes against 8 × 144 = 1152 bytes of the file's bytes, a
//! Q5_K tile is 1408 against 8 × 176 = 1408, a Q6_K tile is 1680 against
//! 8 × 210 = 1680, a Q5_0 tile is 176 against 8 × 22 = 176, and a Q8_0 tile is 272
//! against 8 × 34 = 272: every one is exactly the size of the blocks it holds, so the
//! repacked store is size-neutral and a decode step streams the same bytes either way.

use std::mem::{offset_of, size_of};

use crate::format::f16;
use crate::quant::QuantAct;

/// The bytes one Q4_K super-block takes (ggml's `block_q4_K`).
pub const Q4K_BLOCK: usize = 144;
/// The bytes one Q5_K super-block takes (ggml's `block_q5_K`).
pub const Q5K_BLOCK: usize = 176;
/// The bytes one Q6_K super-block takes (ggml's `block_q6_K`).
pub const Q6K_BLOCK: usize = 210;
/// The bytes one Q5_0 block takes (ggml's `block_q5_0`).
pub const Q5_0_BLOCK: usize = 22;
/// The weights one Q5_0 block holds.
pub const Q5_0_WEIGHTS: usize = 32;
/// The eight-weight groups one Q5_0 block splits into.
pub const Q5_0_WINDOWS: usize = 4;
/// The bytes one Q8_0 block takes (ggml's `block_q8_0`).
pub const Q8_0_BLOCK: usize = 34;
/// The weights one Q8_0 block holds.
pub const Q8_0_WEIGHTS: usize = 32;
/// The eight-weight windows one Q8_0 block splits into.
pub const Q8_0_WINDOWS: usize = 4;

/// The rows one interleaved activation group holds.
pub const ACT_GROUP: usize = 4;

/// Eight Q4_K super-blocks — eight output rows — interleaved for the repacked GEMM.
///
/// The byte offsets are the ones the file's own layout implies: the scales first,
/// then the codes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4K8 {
    /// The eight rows' super-block scales, as the f16 bit patterns the file holds.
    pub d: [u16; 8],
    /// The eight rows' super-block min scales, as f16 bit patterns.
    pub dmin: [u16; 8],
    /// The eight rows' six-bit scales and mins, packed as the file packs them:
    /// `scm[sub_block * 12 ..][..6]` holds the eight rows' scales, `.. + 6` their
    /// mins, eight six-bit fields each.
    pub scm: [u8; 96],
    /// The eight rows' nibbles: `qs[window * 64 + row * 8 + k]`.
    pub qs: [u8; 1024],
}

/// Eight Q6_K super-blocks — eight output rows — interleaved for the repacked GEMM.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q6K8 {
    /// The eight rows' super-block scales, as the f16 bit patterns the file holds.
    pub d: [u16; 8],
    /// The eight rows' eight-bit scales, one per sixteen weights: `sc[sub * 8 + row]`.
    pub sc: [i8; 128],
    /// The eight rows' low nibbles: `ql[window * 64 + row * 8 + k]`.
    pub ql: [u8; 1024],
    /// The eight rows' high bits: `qh[window * 64 + row * 8 + k]`.
    pub qh: [u8; 512],
}

/// Eight Q5_K super-blocks — eight output rows — interleaved for the repacked GEMM.
///
/// The scales, mins and nibbles are the Q4_K tile's; `qh` adds the fifth bits,
/// grouped by sub-block and eight-weight window (`qh[(sub * 4 + window) * 8 + row]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q5K8 {
    /// The eight rows' super-block scales, as the f16 bit patterns the file holds.
    pub d: [u16; 8],
    /// The eight rows' super-block min scales, as f16 bit patterns.
    pub dmin: [u16; 8],
    /// The eight rows' six-bit scales and mins, packed as the file packs them:
    /// `scm[sub_block * 12 ..][..6]` holds the eight rows' scales, `.. + 6` their
    /// mins, eight six-bit fields each.
    pub scm: [u8; 96],
    /// The eight rows' fifth bits: `qh[(sub * 4 + window) * 8 + row]`, bit `k` is
    /// weight `sub * 32 + window * 8 + k`.
    pub qh: [u8; 256],
    /// The eight rows' nibbles: `qs[window * 64 + row * 8 + k]`.
    pub qs: [u8; 1024],
}

/// Eight Q5_0 blocks — eight output rows — interleaved for the repacked GEMM.
///
/// Q5_0's block is 32 weights, so the tile holds one block per row rather than a
/// whole 256-weight super-block. The fifth bits are grouped by eight-weight
/// window (`qh[h * 8 + row]`), which is what makes the kernel's spread cheap.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q5_08 {
    /// The eight rows' block scales, as the f16 bit patterns the file holds.
    pub d: [u16; 8],
    /// The eight rows' fifth bits, by eight-weight group:
    /// `qh[group * 8 + row]`, bit `k` is weight `8·group + k`.
    pub qh: [u8; 32],
    /// The eight rows' nibbles, two physical windows of eight bytes per row:
    /// `qs[window * 64 + row * 8 + k]`. Logical groups `window` and `window + 2`
    /// are the low and high nibbles of the same bytes.
    pub qs: [u8; 128],
}

/// Eight Q8_0 blocks — eight output rows — interleaved for the repacked GEMM.
///
/// Q8_0's block is 32 weights, so the tile holds one block per row. The codes are
/// signed bytes, one eight-weight group per row per window.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8_08 {
    /// The eight rows' block scales, as the f16 bit patterns the file holds.
    pub d: [u16; 8],
    /// The eight rows' signed codes: `qs[window * 64 + row * 8 + k]`.
    pub qs: [i8; 256],
}

impl Q4K8 {
    /// The tile's size in bytes.
    pub const SIZE: usize = size_of::<Q4K8>();
    /// The bytes the eight super-blocks it holds take in the file.
    pub const SOURCE: usize = 8 * Q4K_BLOCK;
}

impl Q6K8 {
    /// The tile's size in bytes.
    pub const SIZE: usize = size_of::<Q6K8>();
    /// The bytes the eight super-blocks it holds take in the file.
    pub const SOURCE: usize = 8 * Q6K_BLOCK;
}

impl Q5K8 {
    /// The tile's size in bytes.
    pub const SIZE: usize = size_of::<Q5K8>();
    /// The bytes the eight super-blocks it holds take in the file.
    pub const SOURCE: usize = 8 * Q5K_BLOCK;
}

impl Q5_08 {
    /// The tile's size in bytes.
    pub const SIZE: usize = size_of::<Q5_08>();
    /// The bytes the eight blocks it holds take in the file.
    pub const SOURCE: usize = 8 * Q5_0_BLOCK;
}

impl Q8_08 {
    /// The tile's size in bytes.
    pub const SIZE: usize = size_of::<Q8_08>();
    /// The bytes the eight blocks it holds take in the file.
    pub const SOURCE: usize = 8 * Q8_0_BLOCK;
}

// The byte offsets of the fields, taken from the layout itself: the tile's bytes and
// the struct's fields cannot drift apart.
const Q4_D: usize = offset_of!(Q4K8, d);
const Q4_DMIN: usize = offset_of!(Q4K8, dmin);
const Q4_SCM: usize = offset_of!(Q4K8, scm);
const Q4_QS: usize = offset_of!(Q4K8, qs);
const Q6_D: usize = offset_of!(Q6K8, d);
const Q6_SC: usize = offset_of!(Q6K8, sc);
const Q6_QL: usize = offset_of!(Q6K8, ql);
const Q6_QH: usize = offset_of!(Q6K8, qh);
const Q5K_D: usize = offset_of!(Q5K8, d);
const Q5K_DMIN: usize = offset_of!(Q5K8, dmin);
const Q5K_SCM: usize = offset_of!(Q5K8, scm);
const Q5K_QH: usize = offset_of!(Q5K8, qh);
const Q5K_QS: usize = offset_of!(Q5K8, qs);
const Q5_D: usize = offset_of!(Q5_08, d);
const Q5_QH: usize = offset_of!(Q5_08, qh);
const Q5_QS: usize = offset_of!(Q5_08, qs);
const Q8_D: usize = offset_of!(Q8_08, d);
const Q8_QS: usize = offset_of!(Q8_08, qs);

/// The byte offset of the eight rows' super-block scales in a Q4_K tile.
pub const fn q4_d() -> usize {
    Q4_D
}
/// The byte offset of the eight rows' super-block min scales in a Q4_K tile.
pub const fn q4_dmin() -> usize {
    Q4_DMIN
}
/// The byte offset of the eight rows' six-bit sub-block scales and mins in a
/// Q4_K tile.
pub const fn q4_scm() -> usize {
    Q4_SCM
}
/// The bytes one sub-block's packed scales and mins take: six for the eight
/// rows' scales, six for their mins.
pub const Q4_SCM_STRIDE: usize = 12;
/// The byte offset of the eight rows' nibbles in a Q4_K tile.
pub const fn q4_qs() -> usize {
    Q4_QS
}

/// The byte offset of the eight rows' block scales in a Q5_0 tile.
pub const fn q5_d() -> usize {
    Q5_D
}
/// The byte offset of the eight rows' fifth bits in a Q5_0 tile.
pub const fn q5_qh() -> usize {
    Q5_QH
}
/// The byte offset of the eight rows' nibbles in a Q5_0 tile.
pub const fn q5_qs() -> usize {
    Q5_QS
}
/// The bytes one row's nibbles take in one window of a Q5_0 tile.
pub const Q5_QS_ROW: usize = 8;
/// The bytes one window of a Q5_0 tile takes.
pub const Q5_WINDOW: usize = 64;

/// The byte offset of the eight rows' block scales in a Q8_0 tile.
pub const fn q8_d() -> usize {
    Q8_D
}
/// The byte offset of the eight rows' signed codes in a Q8_0 tile.
pub const fn q8_qs() -> usize {
    Q8_QS
}
/// The bytes one row's codes take in one window of a Q8_0 tile.
pub const Q8_QS_ROW: usize = 8;
/// The bytes one window of a Q8_0 tile takes.
pub const Q8_WINDOW: usize = 64;
/// The byte offset of the eight rows' super-block scales in a Q6_K tile.
pub const fn q6_d() -> usize {
    Q6_D
}
/// The byte offset of the eight rows' eight-bit scales in a Q6_K tile.
pub const fn q6_sc() -> usize {
    Q6_SC
}
/// The byte offset of the eight rows' low nibbles in a Q6_K tile.
pub const fn q6_ql() -> usize {
    Q6_QL
}
/// The byte offset of the eight rows' high bits in a Q6_K tile.
pub const fn q6_qh() -> usize {
    Q6_QH
}

/// The byte offset of the eight rows' super-block scales in a Q5_K tile.
pub const fn q5k_d() -> usize {
    Q5K_D
}
/// The byte offset of the eight rows' super-block min scales in a Q5_K tile.
pub const fn q5k_dmin() -> usize {
    Q5K_DMIN
}
/// The byte offset of the eight rows' six-bit sub-block scales and mins in a
/// Q5_K tile.
pub const fn q5k_scm() -> usize {
    Q5K_SCM
}
/// The byte offset of the eight rows' fifth bits in a Q5_K tile.
pub const fn q5k_qh() -> usize {
    Q5K_QH
}
/// The byte offset of the eight rows' nibbles in a Q5_K tile.
pub const fn q5k_qs() -> usize {
    Q5K_QS
}

/// The six-bit scale of row `row` for sub-block `sub` of a repacked Q4_K tile.
pub fn tile_q4k_scale(t: &[u8], sub: usize, row: usize) -> u8 {
    let at = Q4_SCM + sub * Q4_SCM_STRIDE;
    let v = u64::from_le_bytes(t[at..at + 8].try_into().unwrap());
    ((v >> (6 * row)) & 63) as u8
}

/// The six-bit min of row `row` for sub-block `sub` of a repacked Q4_K tile.
pub fn tile_q4k_min(t: &[u8], sub: usize, row: usize) -> u8 {
    let at = Q4_SCM + sub * Q4_SCM_STRIDE + 6;
    let v = u64::from_le_bytes(t[at..at + 8].try_into().unwrap());
    ((v >> (6 * row)) & 63) as u8
}

/// The eight rows' six-bit scales and mins, unpacked from a Q4_K super-block's twelve
/// scale bytes.
///
/// This is ggml's `get_scale_min_k4`, one field at a time: the first four scales and
/// mins live in the low six bits of eight bytes, the last four are split over the
/// high two bits of the first eight bytes and the low four bits of the last four.
fn q4k_scales(q: &[u8]) -> ([u8; 8], [u8; 8]) {
    let mut sc = [0u8; 8];
    let mut m = [0u8; 8];
    for j in 0..4 {
        sc[j] = q[j] & 63;
        m[j] = q[j + 4] & 63;
    }
    for j in 4..8 {
        sc[j] = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
    (sc, m)
}

/// The inverse of [`q4k_scales`]: eight six-bit scales and mins back into the twelve
/// bytes a Q4_K super-block holds them in.
///
/// Every bit of the twelve bytes carries a field, so this is a bijection: the round
/// trip gives the file's bytes back exactly, whatever they were.
fn q4k_pack_scales(sc: &[u8; 8], m: &[u8; 8]) -> [u8; 12] {
    let mut q = [0u8; 12];
    for i in 0..4 {
        // q[i]: the low six bits are sc[i], the high two the top of sc[i + 4].
        q[i] = (sc[i] & 63) | (((sc[i + 4] >> 4) & 3) << 6);
        // q[i + 4]: the low six bits are m[i], the high two the top of m[i + 4].
        q[i + 4] = (m[i] & 63) | (((m[i + 4] >> 4) & 3) << 6);
        // q[i + 8]: the low four bits are the bottom of sc[i + 4], the high four the
        // bottom of m[i + 4].
        q[i + 8] = (sc[i + 4] & 0x0F) | ((m[i + 4] & 0x0F) << 4);
    }
    q
}

/// Repack eight Q4_K super-blocks — one per row — into one tile.
///
/// The blocks are given one by one because a matrix's rows are not adjacent: the
/// eighth row of a tile is a whole row away from the first. `dst` takes
/// [`Q4K8::SIZE`] bytes.
///
/// # Panics
///
/// If `src` does not hold eight blocks of [`Q4K_BLOCK`] bytes, or `dst` is shorter
/// than a tile.
pub fn repack_q4k8(src: &[&[u8]], dst: &mut [u8]) {
    assert_eq!(src.len(), 8, "a Q4_K tile holds eight rows");
    assert!(dst.len() >= Q4K8::SIZE);
    // The scales and mins are packed one field per row per sub-block: the tile
    // is then exactly the size of the eight blocks it holds, so a decode step
    // streams the same bytes as the file's own layout does.
    let mut sc = [0u64; 8];
    let mut m = [0u64; 8];
    for (r, b) in src.iter().enumerate() {
        assert!(b.len() >= Q4K_BLOCK, "a Q4_K super-block is 144 bytes");
        dst[Q4_D + r * 2..Q4_D + r * 2 + 2].copy_from_slice(&b[0..2]);
        dst[Q4_DMIN + r * 2..Q4_DMIN + r * 2 + 2].copy_from_slice(&b[2..4]);
        let (s, mn) = q4k_scales(&b[4..16]);
        for j in 0..8 {
            sc[j] |= (s[j] as u64) << (6 * r);
            m[j] |= (mn[j] as u64) << (6 * r);
        }
        for c in 0..16 {
            let at = Q4_QS + c * 64 + r * 8;
            dst[at..at + 8].copy_from_slice(&b[16 + c * 8..16 + c * 8 + 8]);
        }
    }
    for j in 0..8 {
        let at = Q4_SCM + j * Q4_SCM_STRIDE;
        dst[at..at + 6].copy_from_slice(&sc[j].to_le_bytes()[..6]);
        dst[at + 6..at + 12].copy_from_slice(&m[j].to_le_bytes()[..6]);
    }
}

/// The inverse of [`repack_q4k8`]: one tile back into eight Q4_K super-blocks.
///
/// The blocks are written in order: row `r`'s block at `r * 144`.
///
/// # Panics
///
/// If `src` is shorter than a tile, or `dst` is shorter than
/// [`Q4K8::SOURCE`] bytes.
pub fn unrepack_q4k8(src: &[u8], dst: &mut [u8]) {
    assert!(src.len() >= Q4K8::SIZE);
    assert!(dst.len() >= Q4K8::SOURCE);
    for r in 0..8 {
        let b = &mut dst[r * Q4K_BLOCK..r * Q4K_BLOCK + Q4K_BLOCK];
        b[0..2].copy_from_slice(&src[Q4_D + r * 2..Q4_D + r * 2 + 2]);
        b[2..4].copy_from_slice(&src[Q4_DMIN + r * 2..Q4_DMIN + r * 2 + 2]);
        let mut sc = [0u8; 8];
        let mut m = [0u8; 8];
        for j in 0..8 {
            sc[j] = tile_q4k_scale(src, j, r);
            m[j] = tile_q4k_min(src, j, r);
        }
        b[4..16].copy_from_slice(&q4k_pack_scales(&sc, &m));
        for c in 0..16 {
            let at = 16 + c * 8;
            b[at..at + 8].copy_from_slice(&src[Q4_QS + c * 64 + r * 8..Q4_QS + c * 64 + r * 8 + 8]);
        }
    }
}

/// Repack eight Q5_K super-blocks — one per row — into one tile.
///
/// The fifth bits are transposed at load: the file stores bit `sub` of byte `l`,
/// the tile stores bit `l % 8` of the byte for sub-block `sub` and window `l / 8`.
///
/// # Panics
///
/// If `src` does not hold eight blocks of [`Q5K_BLOCK`] bytes, or `dst` is shorter
/// than a tile.
pub fn repack_q5k8(src: &[&[u8]], dst: &mut [u8]) {
    assert_eq!(src.len(), 8, "a Q5_K tile holds eight rows");
    assert!(dst.len() >= Q5K8::SIZE);
    let mut sc = [0u64; 8];
    let mut m = [0u64; 8];
    for (r, b) in src.iter().enumerate() {
        assert!(b.len() >= Q5K_BLOCK, "a Q5_K super-block is 176 bytes");
        dst[Q5K_D + r * 2..Q5K_D + r * 2 + 2].copy_from_slice(&b[0..2]);
        dst[Q5K_DMIN + r * 2..Q5K_DMIN + r * 2 + 2].copy_from_slice(&b[2..4]);
        let (s, mn) = q4k_scales(&b[4..16]);
        for j in 0..8 {
            sc[j] |= (s[j] as u64) << (6 * r);
            m[j] |= (mn[j] as u64) << (6 * r);
        }
        for sub in 0..8 {
            for w in 0..4 {
                let mut v = 0u8;
                for k in 0..8 {
                    if (b[16 + w * 8 + k] >> sub) & 1 != 0 {
                        v |= 1 << k;
                    }
                }
                dst[Q5K_QH + (sub * 4 + w) * 8 + r] = v;
            }
        }
        for c in 0..16 {
            let at = Q5K_QS + c * 64 + r * 8;
            dst[at..at + 8].copy_from_slice(&b[48 + c * 8..48 + c * 8 + 8]);
        }
    }
    for j in 0..8 {
        let at = Q5K_SCM + j * Q4_SCM_STRIDE;
        dst[at..at + 6].copy_from_slice(&sc[j].to_le_bytes()[..6]);
        dst[at + 6..at + 12].copy_from_slice(&m[j].to_le_bytes()[..6]);
    }
}

/// The inverse of [`repack_q5k8`]: one tile back into eight Q5_K super-blocks.
///
/// # Panics
///
/// If `src` is shorter than a tile, or `dst` is shorter than
/// [`Q5K8::SOURCE`] bytes.
pub fn unrepack_q5k8(src: &[u8], dst: &mut [u8]) {
    assert!(src.len() >= Q5K8::SIZE);
    assert!(dst.len() >= Q5K8::SOURCE);
    for r in 0..8 {
        let b = &mut dst[r * Q5K_BLOCK..r * Q5K_BLOCK + Q5K_BLOCK];
        b[0..2].copy_from_slice(&src[Q5K_D + r * 2..Q5K_D + r * 2 + 2]);
        b[2..4].copy_from_slice(&src[Q5K_DMIN + r * 2..Q5K_DMIN + r * 2 + 2]);
        let mut sc = [0u8; 8];
        let mut m = [0u8; 8];
        for j in 0..8 {
            sc[j] = tile_q4k_scale(src, j, r);
            m[j] = tile_q4k_min(src, j, r);
        }
        b[4..16].copy_from_slice(&q4k_pack_scales(&sc, &m));
        for l in 0..32 {
            let mut v = 0u8;
            for sub in 0..8 {
                let qh = src[Q5K_QH + (sub * 4 + l / 8) * 8 + r];
                v |= ((qh >> (l % 8)) & 1) << sub;
            }
            b[16 + l] = v;
        }
        for c in 0..16 {
            let at = 48 + c * 8;
            b[at..at + 8]
                .copy_from_slice(&src[Q5K_QS + c * 64 + r * 8..Q5K_QS + c * 64 + r * 8 + 8]);
        }
    }
}

/// Repack eight Q6_K super-blocks — one per row — into one tile.
///
/// # Panics
///
/// If `src` does not hold eight blocks of [`Q6K_BLOCK`] bytes, or `dst` is shorter
/// than a tile.
pub fn repack_q6k8(src: &[&[u8]], dst: &mut [u8]) {
    assert_eq!(src.len(), 8, "a Q6_K tile holds eight rows");
    assert!(dst.len() >= Q6K8::SIZE);
    for (r, b) in src.iter().enumerate() {
        assert!(b.len() >= Q6K_BLOCK, "a Q6_K super-block is 210 bytes");
        dst[Q6_D + r * 2..Q6_D + r * 2 + 2].copy_from_slice(&b[208..210]);
        for s in 0..16 {
            dst[Q6_SC + s * 8 + r] = b[192 + s];
        }
        for c in 0..16 {
            let at = Q6_QL + c * 64 + r * 8;
            dst[at..at + 8].copy_from_slice(&b[c * 8..c * 8 + 8]);
        }
        for c in 0..8 {
            let at = Q6_QH + c * 64 + r * 8;
            dst[at..at + 8].copy_from_slice(&b[128 + c * 8..128 + c * 8 + 8]);
        }
    }
}

/// The inverse of [`repack_q6k8`]: one tile back into eight Q6_K super-blocks.
///
/// The blocks are written in order: row `r`'s block at `r * 210`.
///
/// # Panics
///
/// If `src` is shorter than a tile, or `dst` is shorter than
/// [`Q6K8::SOURCE`] bytes.
pub fn unrepack_q6k8(src: &[u8], dst: &mut [u8]) {
    assert!(src.len() >= Q6K8::SIZE);
    assert!(dst.len() >= Q6K8::SOURCE);
    for r in 0..8 {
        let b = &mut dst[r * Q6K_BLOCK..r * Q6K_BLOCK + Q6K_BLOCK];
        // The scales sit one sub-block apart: the tile holds them for all eight
        // rows side by side, the file holds one row's sixteen in a row.
        for s in 0..16 {
            b[192 + s] = src[Q6_SC + s * 8 + r];
        }
        b[208..210].copy_from_slice(&src[Q6_D + r * 2..Q6_D + r * 2 + 2]);
        for c in 0..16 {
            let at = Q6_QL + c * 64 + r * 8;
            b[c * 8..c * 8 + 8].copy_from_slice(&src[at..at + 8]);
        }
        for c in 0..8 {
            let at = Q6_QH + c * 64 + r * 8;
            b[128 + c * 8..128 + c * 8 + 8].copy_from_slice(&src[at..at + 8]);
        }
    }
}

/// Repack eight Q5_0 blocks — one per row — into one tile.
///
/// # Panics
///
/// If `src` does not hold eight blocks of [`Q5_0_BLOCK`] bytes, or `dst` is
/// shorter than a tile.
pub fn repack_q5_08(src: &[&[u8]], dst: &mut [u8]) {
    assert_eq!(src.len(), 8, "a Q5_0 tile holds eight rows");
    assert!(dst.len() >= Q5_08::SIZE);
    for (r, b) in src.iter().enumerate() {
        assert!(b.len() >= Q5_0_BLOCK, "a Q5_0 block is 22 bytes");
        dst[Q5_D + r * 2..Q5_D + r * 2 + 2].copy_from_slice(&b[0..2]);
        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        for h in 0..Q5_0_WINDOWS {
            // The group's eight bits, one byte for this row.
            dst[Q5_QH + h * 8 + r] = (qh >> (8 * h)) as u8;
        }
        // The sixteen nibble bytes, once each: the two physical windows are the
        // file's `qs[0..8]` and `qs[8..16]`.
        for w in 0..2 {
            for k in 0..8 {
                dst[Q5_QS + w * Q5_WINDOW + r * Q5_QS_ROW + k] = b[6 + w * 8 + k];
            }
        }
    }
}

/// The inverse of [`repack_q5_08`]: one tile back into eight Q5_0 blocks.
///
/// The blocks are written in order: row `r`'s block at `r * 22`.
///
/// # Panics
///
/// If `src` is shorter than a tile, or `dst` is shorter than
/// [`Q5_08::SOURCE`] bytes.
pub fn unrepack_q5_08(src: &[u8], dst: &mut [u8]) {
    assert!(src.len() >= Q5_08::SIZE);
    assert!(dst.len() >= Q5_08::SOURCE);
    for r in 0..8 {
        let b = &mut dst[r * Q5_0_BLOCK..r * Q5_0_BLOCK + Q5_0_BLOCK];
        b[0..2].copy_from_slice(&src[Q5_D + r * 2..Q5_D + r * 2 + 2]);
        let mut qh = 0u32;
        for h in 0..Q5_0_WINDOWS {
            qh |= (src[Q5_QH + h * 8 + r] as u32) << (8 * h);
        }
        b[2..6].copy_from_slice(&qh.to_le_bytes());
        for w in 0..2 {
            for k in 0..8 {
                b[6 + w * 8 + k] = src[Q5_QS + w * Q5_WINDOW + r * Q5_QS_ROW + k];
            }
        }
    }
}

/// Repack eight Q8_0 blocks — one per row — into one tile.
///
/// # Panics
///
/// If `src` does not hold eight blocks of [`Q8_0_BLOCK`] bytes, or `dst` is
/// shorter than a tile.
pub fn repack_q8_08(src: &[&[u8]], dst: &mut [u8]) {
    assert_eq!(src.len(), 8, "a Q8_0 tile holds eight rows");
    assert!(dst.len() >= Q8_08::SIZE);
    for (r, b) in src.iter().enumerate() {
        assert!(b.len() >= Q8_0_BLOCK, "a Q8_0 block is 34 bytes");
        dst[Q8_D + r * 2..Q8_D + r * 2 + 2].copy_from_slice(&b[0..2]);
        for w in 0..Q8_0_WINDOWS {
            for k in 0..8 {
                dst[Q8_QS + w * Q8_WINDOW + r * Q8_QS_ROW + k] = b[2 + w * 8 + k];
            }
        }
    }
}

/// The inverse of [`repack_q8_08`]: one tile back into eight Q8_0 blocks.
///
/// The blocks are written in order: row `r`'s block at `r * 34`.
///
/// # Panics
///
/// If `src` is shorter than a tile, or `dst` is shorter than
/// [`Q8_08::SOURCE`] bytes.
pub fn unrepack_q8_08(src: &[u8], dst: &mut [u8]) {
    assert!(src.len() >= Q8_08::SIZE);
    assert!(dst.len() >= Q8_08::SOURCE);
    for r in 0..8 {
        let b = &mut dst[r * Q8_0_BLOCK..r * Q8_0_BLOCK + Q8_0_BLOCK];
        b[0..2].copy_from_slice(&src[Q8_D + r * 2..Q8_D + r * 2 + 2]);
        for w in 0..Q8_0_WINDOWS {
            for k in 0..8 {
                b[2 + w * 8 + k] = src[Q8_QS + w * Q8_WINDOW + r * Q8_QS_ROW + k];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The interleaved activation
// ---------------------------------------------------------------------------

/// The k-quant interleaved activation: four rows side by side.
///
/// The repacked GEMM multiplies eight output rows at once and reads four
/// activation rows at a time, so the four rows' codes have to sit side by side:
/// one 32-byte group holds one window of eight codes of each of the four rows.
/// This is llama.cpp's `block_q8_Kx4` layout, and it is what the kernel's loads
/// expect — the four rows of a window share a cache line, which the plain
/// per-row layout does not.
///
/// The buffer is filled once per layer, from the activation that was quantised
/// for that layer's matmul group, and read by every output row of the group: the
/// quantisation is not repeated per matrix.
///
/// # The layout
///
/// For a group of four rows and one super-block of 256 weights:
///
/// ```text
/// q[(sb · 32 + j) · 32 + t · 8 + k]   row t's code for the weight sb·256 + 8j + k
/// ```
///
/// so the 32 groups of a super-block each hold eight codes of the four rows,
/// side by side, and one 32-byte load is one window of all four rows.
///
/// The scales and the run sums are kept per row rather than interleaved: the
/// kernel reads one row's scale and one row's run sums at a time, and the
/// interleaving would only spread them out.
#[derive(Default, Clone)]
pub struct KqActs {
    /// The interleaved codes: `groups · super_blocks · 1024` bytes.
    pub q: Vec<i8>,
    /// The per-256 scale of every row: `groups · super_blocks · 4`.
    pub d: Vec<f32>,
    /// The per-32-weight sum of every row: `groups · super_blocks · 4 · 8`.
    ///
    /// The min term of the Q4_K format is the row's mins against the
    /// activation's sums, one per sub-block — and every product and partial sum
    /// of it is an integer below 2^24 (63 · 4064 · 8 = 2 048 256), so it is
    /// exact in either domain and the kernel folds it in int32 lanes.
    pub bs: Vec<i32>,
    /// The per-16-weight sum of every row: `groups · super_blocks · 4 · 16`.
    ///
    /// Q6_K changes its scale every sixteen weights, and its offset is applied
    /// once per run, so the tile kernel needs the finer partition that
    /// [`QuantAct::bsums`] already holds. The Q4_K kernels keep using `bs`.
    pub bs16: Vec<i32>,
    /// `bs` packed for `vpdpwssd`: `groups · super_blocks · 4 · 4`, where entry
    /// `p` of a row is `S[2p]` in the low 16 bits and `S[2p+1]` in the high,
    /// both as int16.
    ///
    /// The AVX-512 kernel's min term multiplies a row's paired mins by a paired
    /// sum and sums two sub-blocks per int32 lane. The pairs are built here
    /// because the same ones are read by every output row of a tile, and `|S|`
    /// is at most 4 064, so the narrowing is exact.
    pub bsp: Vec<i32>,
    /// The whole-super-block sum of every row: `groups · super_blocks · 4`.
    ///
    /// The 8-bit prompt form of S5.4 (`crate::kq8`) stores its weights biased by
    /// 128 so that `vpdpbusd` can take them as its unsigned operand, and pays the
    /// bias back with `-128 · Σ a` over the block. `Σ a` is this field: the exact
    /// int32 sum of the row's 256 activation codes, `|Σ| ≤ 32 512`. The exact
    /// k-quant kernels do not read it.
    pub sum256: Vec<i32>,
    /// The rows filled.
    pub rows: usize,
    /// The activation width.
    pub n: usize,
    /// The super-blocks per row the buffers hold: `n / 256`, or one more when the
    /// fast prompt mode padded a row whose width is not a whole number of them
    /// (S5.4f, Q5_0 at 896).
    pub n_sb: usize,
}

impl KqActs {
    /// The super-blocks one activation holds.
    pub fn super_blocks(&self) -> usize {
        if self.n_sb > 0 {
            self.n_sb
        } else {
            self.n / 256
        }
    }

    /// The groups of four rows the buffer holds.
    pub fn groups(&self) -> usize {
        self.rows.div_ceil(ACT_GROUP)
    }

    /// The interleaved activation of `acts`, four rows at a time.
    ///
    /// A batch whose width is not a multiple of four is padded with zero codes:
    /// a zero code contributes nothing to any dot product, and the padded rows'
    /// results are discarded.
    ///
    /// # Panics
    ///
    /// If the activations are not a whole number of super-blocks, or do not carry
    /// the per-256 layout a k-quant matmul needs.
    pub fn fill(&mut self, acts: &[QuantAct]) {
        self.fill_with(acts, true)
    }

    /// [`KqActs::fill`], with the whole-super-block sums built only when asked.
    ///
    /// `sum256` is read only by the 8-bit prompt form (`crate::kq8`). With the
    /// fast prompt mode off — the default — the engine passes `false` and the
    /// exact kernels do exactly the work they did before S5.4a, which is what
    /// keeps the option off free of any slowdown.
    pub fn fill_with(&mut self, acts: &[QuantAct], sum256: bool) {
        self.fill_impl(acts, sum256, false)
    }

    /// [`KqActs::fill_with`] for a row whose per-256 layout was padded to a whole
    /// super-block (`QuantAct::fill`'s `pad_k_layout`, S5.4f).
    ///
    /// `acts` must carry `ceil(n/256)` super-blocks of `qk`, `dk` and `bsums`; the
    /// padded codes are zero, so they contribute nothing to any sum.
    ///
    /// # Panics
    ///
    /// If the activations are not padded to a whole number of super-blocks.
    pub fn fill_padded(&mut self, acts: &[QuantAct], sum256: bool) {
        self.fill_impl(acts, sum256, true)
    }

    fn fill_impl(&mut self, acts: &[QuantAct], sum256: bool, padded: bool) {
        self.size_for(acts, sum256, padded);
        let n_sb = self.n_sb;
        for g in 0..self.groups() {
            fill_group(
                &mut self.q[g * n_sb * 1024..(g + 1) * n_sb * 1024],
                &mut self.d[g * n_sb * ACT_GROUP..(g + 1) * n_sb * ACT_GROUP],
                &mut self.bs[g * n_sb * ACT_GROUP * 8..(g + 1) * n_sb * ACT_GROUP * 8],
                &mut self.bs16[g * n_sb * ACT_GROUP * 16..(g + 1) * n_sb * ACT_GROUP * 16],
                &mut self.bsp[g * n_sb * ACT_GROUP * 4..(g + 1) * n_sb * ACT_GROUP * 4],
                sum256.then(|| &mut self.sum256[g * n_sb * ACT_GROUP..(g + 1) * n_sb * ACT_GROUP]),
                acts,
                g,
                n_sb,
            );
        }
    }

    /// The activation's width and its number of 256-weight super-blocks, checked
    /// once for both sizing paths (X04).
    fn layout(acts: &[QuantAct], padded: bool) -> (usize, usize) {
        assert!(!acts.is_empty(), "no activation to interleave");
        let n = acts[0].n;
        let n_sb = if n.is_multiple_of(256) {
            n / 256
        } else {
            assert!(
                padded,
                "a k-quant activation is a whole number of super-blocks"
            );
            n.div_ceil(256)
        };
        assert!(
            acts.iter().all(|a| a.n == n && a.qk.len() == n_sb * 256),
            "the activations are not in the per-256 layout"
        );
        (n, n_sb)
    }

    /// The sizing half of `KqActs::fill_with`: sets `rows`, `n` and `n_sb` and sizes
    /// the six buffers.
    ///
    /// Split out so a fill split across a pool can size the buffer once, on the caller,
    /// and then have each worker write only its own groups (S5.4o). The bytes are the
    /// same as the serial fill's.
    ///
    /// There is deliberately no `clear()` before the `resize()` calls: `resize` grows
    /// a buffer with zeros but leaves already-allocated elements alone, and
    /// [`fill_group`] overwrites every element it will read — including the tail
    /// lanes of a partial last group, which it now zeroes explicitly. Zeroing an
    /// allocated buffer here, single-threaded on the caller, only to overwrite it
    /// on the pool is wasted work (X04).
    pub fn size_for(&mut self, acts: &[QuantAct], sum256: bool, padded: bool) {
        let (n, n_sb) = Self::layout(acts, padded);
        let groups = acts.len().div_ceil(ACT_GROUP);
        self.rows = acts.len();
        self.n = n;
        self.n_sb = n_sb;
        self.q.resize(groups * n_sb * 1024, 0);
        self.d.resize(groups * n_sb * ACT_GROUP, 0.0);
        self.bs.resize(groups * n_sb * ACT_GROUP * 8, 0);
        self.bs16.resize(groups * n_sb * ACT_GROUP * 16, 0);
        self.bsp.resize(groups * n_sb * ACT_GROUP * 4, 0);
        if sum256 {
            self.sum256.resize(groups * n_sb * ACT_GROUP, 0);
        } else {
            self.sum256.clear();
        }
    }

    /// [`KqActs::size_for`] for the 8-bit prompt form's own use: sizes only `q`, `d`
    /// and `sum256`, leaving `bs`, `bs16` and `bsp` at whatever size a previous fill
    /// gave them (X04).
    ///
    /// `q8k_gemm` reads exactly `q`, `d` and `sum256` — the exact k-quant tile
    /// kernels that read the three skipped buffers never share a batch with a
    /// form-only fill — so not writing them changes no result. On a 512-token pass
    /// that is ~1.8 MiB of interleaving a layer does not have to do.
    ///
    /// [`fill_group_q8_only`] writes every element of the three owned buffers,
    /// including explicit zeros in the tail lanes of a partial last group, so a
    /// shrink from a wider batch cannot leak stale bytes into this one.
    pub fn size_for_q8_only(&mut self, acts: &[QuantAct], padded: bool) {
        let (n, _) = Self::layout(acts, padded);
        self.size_for_q8_only_dims(acts.len(), n, padded);
    }

    /// [`KqActs::size_for_q8_only`] from the dimensions alone, before the
    /// activations have been quantised (X05). The fused quantise+fill pass sizes
    /// the three buffers once on the caller and then has each worker write only
    /// the four-row groups it owns, while those rows are still in L1.
    ///
    /// The layout checks that need filled activations are the caller's job here:
    /// it has already decided `padded` from the matrix width and knows `n`.
    pub fn size_for_q8_only_dims(&mut self, rows: usize, n: usize, padded: bool) {
        assert!(rows > 0, "no activation to interleave");
        let n_sb = if n.is_multiple_of(256) {
            n / 256
        } else {
            assert!(
                padded,
                "a k-quant activation is a whole number of super-blocks"
            );
            n.div_ceil(256)
        };
        let groups = rows.div_ceil(ACT_GROUP);
        self.rows = rows;
        self.n = n;
        self.n_sb = n_sb;
        self.q.resize(groups * n_sb * 1024, 0);
        self.d.resize(groups * n_sb * ACT_GROUP, 0.0);
        self.sum256.resize(groups * n_sb * ACT_GROUP, 0);
    }
}

/// Interleaves one group — [`ACT_GROUP`] activation rows — into the six buffers, whose
/// slices are this group's own (offset 0 is group `g`'s first super-block).
///
/// The whole layout definition; `KqActs`'s serial fill calls it group by group, and a
/// fill split across a pool calls it once per group per worker (S5.4o). `sum256` is
/// `Some` only for the 8-bit form, which reads the whole-super-block sums.
#[allow(clippy::too_many_arguments)]
pub fn fill_group(
    q: &mut [i8],
    d: &mut [f32],
    bs: &mut [i32],
    bs16: &mut [i32],
    bsp: &mut [i32],
    mut sum256: Option<&mut [i32]>,
    acts: &[QuantAct],
    g: usize,
    n_sb: usize,
) {
    for sb in 0..n_sb {
        let base = sb * 1024;
        for j in 0..32 {
            let dst = base + j * 32;
            for t in 0..ACT_GROUP {
                let b = g * ACT_GROUP + t;
                let at = dst + t * 8;
                if b >= acts.len() {
                    // A partial last group must not leave the codes of a wider
                    // previous batch in the lanes with no activation (X04).
                    q[at..at + 8].fill(0);
                    continue;
                }
                let src = &acts[b].qk[sb * 256 + j * 8..sb * 256 + j * 8 + 8];
                q[at..at + 8].copy_from_slice(src);
            }
        }
        let dbase = sb * ACT_GROUP;
        let bbase = sb * ACT_GROUP * 8;
        let bbase16 = sb * ACT_GROUP * 16;
        let pbase = sb * ACT_GROUP * 4;
        for t in 0..ACT_GROUP {
            let b = g * ACT_GROUP + t;
            if b >= acts.len() {
                // Likewise every scale and sum lane of a padded row is zero, so
                // a zero code contributes nothing and stale bytes cannot leak.
                d[dbase + t] = 0.0;
                bs[bbase + t * 8..bbase + (t + 1) * 8].fill(0);
                bs16[bbase16 + t * 16..bbase16 + (t + 1) * 16].fill(0);
                bsp[pbase + t * 4..pbase + (t + 1) * 4].fill(0);
                if let Some(s) = sum256.as_deref_mut() {
                    s[dbase + t] = 0;
                }
                continue;
            }
            d[dbase + t] = acts[b].dk[sb];
            // The per-32-weight sums, from the per-16 run sums.
            let rs = &acts[b].bsums[sb * 16..sb * 16 + 16];
            for j in 0..8 {
                bs[bbase + t * 8 + j] = rs[2 * j] as i32 + rs[2 * j + 1] as i32;
            }
            // The same sums, two to a lane, for the AVX-512 min term.
            for p in 0..4 {
                let lo = bs[bbase + t * 8 + 2 * p] & 0xFFFF;
                let hi = bs[bbase + t * 8 + 2 * p + 1] << 16;
                bsp[pbase + t * 4 + p] = lo | hi;
            }
            // The per-16 run sums themselves, for Q6_K's offset and scale.
            for (j, &s) in rs.iter().enumerate() {
                bs16[bbase16 + t * 16 + j] = s as i32;
            }
            // The whole super-block's sum of codes, for the 8-bit form's 128 bias
            // (`crate::kq8`). Eight int32 adds per (row, block), and the exact
            // k-quant kernels never read it — so it is built only when the fast
            // prompt mode is on.
            if let Some(s) = sum256.as_deref_mut() {
                let mut total = 0i32;
                for j in 0..8 {
                    total += bs[bbase + t * 8 + j];
                }
                s[dbase + t] = total;
            }
        }
    }
}

/// Interleaves one group for the fast prompt form alone (X04): only `q`, `d` and
/// `sum256` are written. `bs`, `bs16` and `bsp` are left untouched because the
/// only kernel reading this buffer on this path, `q8k_gemm`, never reads them.
///
/// The whole-super-block sum is taken straight from the sixteen `i16` run sums
/// in `QuantAct::bsums`. The full [`fill_group`] reaches the same integer by
/// first pairing them into eight `bs` lanes and then adding those: every
/// partial sum is exact in `i32`, so the two orders give identical bits.
///
/// A partial last group's lanes with no activation are zeroed in all three
/// buffers, so shrinking from a wider batch cannot leak stale bytes.
#[allow(clippy::too_many_arguments)]
pub fn fill_group_q8_only(
    q: &mut [i8],
    d: &mut [f32],
    sum256: &mut [i32],
    acts: &[QuantAct],
    g: usize,
    n_sb: usize,
) {
    fill_group_q8_only_with(q, d, sum256, n_sb, |t| {
        let b = g * ACT_GROUP + t;
        acts.get(b)
    });
}

/// [`fill_group_q8_only`] when `rows` is *only* this group's rows (a partial last
/// group has fewer than [`ACT_GROUP`]). Used by the fused quantise pass (X05),
/// whose worker already owns that slice exclusively: it can hand the rows to the
/// interleaver without forming a shared reference over the whole activation
/// buffer while other workers are writing their own rows.
#[allow(clippy::too_many_arguments)]
pub fn fill_group_q8_only_rows(
    q: &mut [i8],
    d: &mut [f32],
    sum256: &mut [i32],
    rows: &[QuantAct],
    n_sb: usize,
) {
    fill_group_q8_only_with(q, d, sum256, n_sb, |t| rows.get(t));
}

/// The one layout definition of the q8-only fill, parameterised by how row `t`
/// of the group is found. A `None` row is a padded tail lane and is zeroed.
fn fill_group_q8_only_with<'a>(
    q: &mut [i8],
    d: &mut [f32],
    sum256: &mut [i32],
    n_sb: usize,
    mut row: impl FnMut(usize) -> Option<&'a QuantAct>,
) {
    for sb in 0..n_sb {
        let base = sb * 1024;
        for j in 0..32 {
            let dst = base + j * 32;
            for t in 0..ACT_GROUP {
                let at = dst + t * 8;
                match row(t) {
                    None => q[at..at + 8].fill(0),
                    // SAFETY: the group's own `qk` slice is read only here; the
                    // caller owns these rows for the duration of this call.
                    Some(a) => {
                        q[at..at + 8].copy_from_slice(&a.qk[sb * 256 + j * 8..sb * 256 + j * 8 + 8])
                    }
                }
            }
        }
        let dbase = sb * ACT_GROUP;
        for t in 0..ACT_GROUP {
            match row(t) {
                None => {
                    d[dbase + t] = 0.0;
                    sum256[dbase + t] = 0;
                }
                Some(a) => {
                    d[dbase + t] = a.dk[sb];
                    let rs = &a.bsums[sb * 16..sb * 16 + 16];
                    let mut total = 0i32;
                    for &s in rs {
                        total += s as i32;
                    }
                    sum256[dbase + t] = total;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Wave B: direct f32 → q8k group fill
// ---------------------------------------------------------------------------

/// The per-256 arithmetic of [`QuantAct::fill`]'s `qk`/`dk`/`bsums` path, shared by
/// the direct fill below. `x` holds a whole super-block, except that a short last
/// one holds only its real floats (the rest are zero-filled here, exactly as
/// `fill_avx2`/`fill_scalar` pad it).
///
/// The scale comes from the same absmax reduction the ordinary fill uses — the 8-wide
/// AVX2 fold on x86, NEON's on aarch64, the scalar fold otherwise — so `d`, `inv`,
/// every code and every run sum are the very same bits.
#[inline]
fn quantize_256(x: &[f32], codes: &mut [i8; 256], bsums: &mut [i16; 16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    let amax = if crate::simd::have_avx2() {
        // SAFETY: `have_avx2` checked; `x` holds at most 256 readable floats.
        unsafe { crate::simd::absmax(x) }
    } else {
        x.iter().fold(0.0f32, |m, &v| m.max(v.abs()))
    };
    #[cfg(target_arch = "aarch64")]
    let amax = if crate::cpu::have_neon() {
        // SAFETY: NEON checked; `x` holds at most 256 readable floats.
        unsafe { crate::neon::absmax(x) }
    } else {
        x.iter().fold(0.0f32, |m, &v| m.max(v.abs()))
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let amax = x.iter().fold(0.0f32, |m, &v| m.max(v.abs()));

    let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
    let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
    let mut halves = 0;
    for (h, half) in x.chunks_exact(32).enumerate() {
        quantize_32_dispatch(half, inv, &mut codes[h * 32..h * 32 + 32]);
        for (i, run) in codes[h * 32..h * 32 + 32].chunks_exact(16).enumerate() {
            bsums[h * 2 + i] = run.iter().map(|&q| q as i16).sum();
        }
        halves += 1;
    }
    for c in codes[halves * 32..].iter_mut() {
        *c = 0;
    }
    for s in bsums[halves * 2..].iter_mut() {
        *s = 0;
    }
    d
}

/// One 32-float block through the widest tier available, with `quantize32`'s exact
/// half-away-from-zero arithmetic on every tier.
#[inline]
fn quantize_32_dispatch(x: &[f32], inv: f32, out: &mut [i8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::cpu_has!("avx512f") {
            // SAFETY: AVX-512F checked; 16 readable floats and 16 writable bytes
            // per call, and `out` is a 32-byte slice.
            unsafe {
                crate::simd::quantize16_zmm(x.as_ptr(), inv, out.as_mut_ptr());
                crate::simd::quantize16_zmm(x.as_ptr().add(16), inv, out.as_mut_ptr().add(16));
            }
            return;
        }
        if crate::simd::have_avx2() {
            // SAFETY: AVX2 checked; 32 readable floats and 32 writable bytes.
            unsafe { crate::simd::quantize32(x.as_ptr(), inv, out.as_mut_ptr()) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if crate::cpu::have_neon() {
            // SAFETY: NEON checked; 32 readable floats and 32 writable bytes.
            unsafe { crate::neon::quantize32(x.as_ptr(), inv, out.as_mut_ptr()) };
            return;
        }
    }
    for (o, &v) in out.iter_mut().zip(x) {
        *o = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
}

/// Build a group's interleaved q8 form straight from the group's f32 activation rows,
/// skipping `QuantAct::fill`'s per-32 pass and the separate q8k copy entirely (Wave B).
///
/// Row `t` of the group is found by `row(t)`; a `None` row is a padded tail lane and
/// is zeroed in all three buffers. The written layout, the scale and the code bytes
/// are identical to `a.fill(x)` followed by [`fill_group_q8_only_rows`] — see
/// the `direct_q8_fill_is_bit_identical_to_fill_then_interleave` unit test.
#[allow(clippy::too_many_arguments)]
pub fn fill_q8_only_from_f32<'a>(
    q: &mut [i8],
    d: &mut [f32],
    sum256: &mut [i32],
    n_sb: usize,
    mut row: impl FnMut(usize) -> Option<&'a [f32]>,
) {
    let mut codes = [0i8; 256];
    let mut bsums = [0i16; 16];
    for sb in 0..n_sb {
        let base = sb * 1024;
        for t in 0..ACT_GROUP {
            let at_row = sb * ACT_GROUP + t;
            match row(t) {
                None => {
                    d[at_row] = 0.0;
                    sum256[at_row] = 0;
                    for j in 0..32 {
                        q[base + j * 32 + t * 8..base + j * 32 + t * 8 + 8].fill(0);
                    }
                }
                Some(x) => {
                    let lo = sb * 256;
                    let blk = if lo < x.len() {
                        &x[lo..(lo + 256).min(x.len())]
                    } else {
                        &[]
                    };
                    let scale = quantize_256(blk, &mut codes, &mut bsums);
                    for j in 0..32 {
                        let dst = base + j * 32 + t * 8;
                        q[dst..dst + 8].copy_from_slice(&codes[j * 8..j * 8 + 8]);
                    }
                    d[at_row] = scale;
                    sum256[at_row] = bsums.iter().map(|&s| s as i32).sum();
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The scalar reference for the repacked layout
// ---------------------------------------------------------------------------

/// The value of one row of a repacked Q4_K tile against one activation row.
///
/// This is the specification the AVX2 kernel is checked against, and it is the
/// same real number the ordinary Q4_K kernel computes:
///
/// ```text
/// value = Σ_sb dk[sb] · ( d[sb] · S − dmin[sb] · M )
/// ```
///
/// with `S` the integer sum of the scaled products of the super-block and `M`
/// the integer sum of the scaled activation sums (the min term). Both are exact
/// integers, so the only difference from the ordinary kernel is where the eight
/// lanes are reduced: the ordinary kernel reduces them in float at the very end,
/// the repacked one reduces them in int32 inside the super-block.
///
/// # Panics
///
/// If the tile is shorter than `n_sb` tiles, or the activation does not carry
/// the per-256 layout.
pub fn dot_q4k8_ref(tile: &[u8], n_sb: usize, row: usize, act: &QuantAct) -> f32 {
    assert!(row < 8, "a tile holds eight rows");
    assert!(
        tile.len() >= n_sb * Q4K8::SIZE,
        "the tile is shorter than its super-blocks"
    );
    assert!(
        !act.qk.is_empty(),
        "a k-quant row needs the per-256 activation"
    );
    let mut acc = 0.0f32;
    for sb in 0..n_sb {
        let t = &tile[sb * Q4K8::SIZE..(sb + 1) * Q4K8::SIZE];
        let d = f16(u16::from_le_bytes([
            t[Q4_D + row * 2],
            t[Q4_D + row * 2 + 1],
        ]));
        let dmin = f16(u16::from_le_bytes([
            t[Q4_DMIN + row * 2],
            t[Q4_DMIN + row * 2 + 1],
        ]));
        let aq = &act.qk[sb * 256..sb * 256 + 256];
        let rs = &act.bsums[sb * 16..sb * 16 + 16];
        let mut sumi = 0i64;
        let mut summ = 0i64;
        for j in 0..8 {
            let sc = tile_q4k_scale(t, j, row) as i64;
            let mn = tile_q4k_min(t, j, row) as i64;
            // The sub-block's 32 weights: the low nibbles of the row's bytes
            // 32·(j/2) .. +32 when j is even, the high nibbles when it is odd.
            let qbase = (j / 2) * 32;
            let mut s = 0i64;
            for l in 0..32 {
                let byte = t[Q4_QS + (qbase + l) / 8 * 64 + row * 8 + (qbase + l) % 8];
                let code = if j % 2 == 0 {
                    (byte & 0x0F) as i64
                } else {
                    (byte >> 4) as i64
                };
                s += code * aq[j * 32 + l] as i64;
            }
            sumi += sc * s;
            summ += mn * (rs[2 * j] as i64 + rs[2 * j + 1] as i64);
        }
        // The same expression the kernel folds: the products rounded first, the
        // difference and the accumulation in one rounding each.
        let x = (-dmin).mul_add(summ as f32, d * sumi as f32);
        acc = x.mul_add(act.dk[sb], acc);
    }
    acc
}

/// The value of one row of a repacked Q5_K tile against one activation row.
///
/// Q5_K is Q4_K plus a fifth bit per weight, so the expression is Q4_K's with the
/// codes widened to `0..31`:
///
/// ```text
/// value = Σ_sb dk[sb] · ( d[sb] · S − dmin[sb] · M )
/// ```
///
/// with `S = Σ_sub sc·(Σ_l code·q)` and `M = Σ_sub m·(Σ_l q)` the exact integer
/// sums of the super-block. The fifth bits are the tile's, the nibbles are the
/// file's, and the fold is [`dot_q4k8_ref`]'s, so the AVX2 kernel is checked
/// against the same real number the Q4_K tile computes.
///
/// # Panics
///
/// If the tile is shorter than `n_sb` tiles, or the activation does not carry
/// the per-256 layout.
pub fn dot_q5k8_ref(tile: &[u8], n_sb: usize, row: usize, act: &QuantAct) -> f32 {
    assert!(row < 8, "a tile holds eight rows");
    assert!(
        tile.len() >= n_sb * Q5K8::SIZE,
        "the tile is shorter than its super-blocks"
    );
    assert!(
        !act.qk.is_empty(),
        "a k-quant row needs the per-256 activation"
    );
    let mut acc = 0.0f32;
    for sb in 0..n_sb {
        let t = &tile[sb * Q5K8::SIZE..(sb + 1) * Q5K8::SIZE];
        let d = f16(u16::from_le_bytes([
            t[Q5K_D + row * 2],
            t[Q5K_D + row * 2 + 1],
        ]));
        let dmin = f16(u16::from_le_bytes([
            t[Q5K_DMIN + row * 2],
            t[Q5K_DMIN + row * 2 + 1],
        ]));
        let aq = &act.qk[sb * 256..sb * 256 + 256];
        let rs = &act.bsums[sb * 16..sb * 16 + 16];
        let mut sumi = 0i64;
        let mut summ = 0i64;
        for sub in 0..8 {
            let sc = tile_q4k_scale(t, sub, row) as i64;
            let mn = tile_q4k_min(t, sub, row) as i64;
            // The sub-block's 32 weights: the low nibbles of the row's bytes
            // 32·(sub/2) .. +32 when sub is even, the high nibbles when it is odd.
            let base = (sub / 2) * 32;
            let mut s = 0i64;
            for l in 0..32 {
                let at = Q5K_QS + (base + l) / 8 * 64 + row * 8 + (base + l) % 8;
                let nib = if sub % 2 == 0 {
                    (t[at] & 0x0F) as i64
                } else {
                    (t[at] >> 4) as i64
                };
                let qh = t[Q5K_QH + (sub * 4 + l / 8) * 8 + row];
                let hi = if (qh >> (l % 8)) & 1 != 0 { 16 } else { 0 };
                s += (nib | hi) * aq[sub * 32 + l] as i64;
            }
            sumi += sc * s;
            summ += mn * (rs[2 * sub] as i64 + rs[2 * sub + 1] as i64);
        }
        // The same expression the kernel folds.
        let x = (-dmin).mul_add(summ as f32, d * sumi as f32);
        acc = x.mul_add(act.dk[sb], acc);
    }
    acc
}

/// The value of one row of a repacked Q5_0 tile against one activation row.
///
/// This is the specification the AVX2 kernel is checked against. Q5_0 has one
/// scale per 32-weight block, so the fold is per block:
///
/// ```text
/// value = Σ_b (d[b] · dk[b]) · ( Σ_j code_j·q_j − 16·Σ_j q_j )
/// ```
///
/// with the integer sums exact. The expression is the kernel's, so the two agree
/// bit for bit; the existing scalar kernel uses the same real number with a
/// non-fused multiply-add, which differs by at most one rounding per block.
///
/// # Panics
///
/// If the tile is shorter than `n_blk` tiles, or the activation does not carry
/// the per-32 layout.
pub fn dot_q5_08_ref(tile: &[u8], n_blk: usize, row: usize, act: &QuantAct) -> f32 {
    assert!(row < 8, "a tile holds eight rows");
    assert!(
        tile.len() >= n_blk * Q5_08::SIZE,
        "the tile is shorter than its blocks"
    );
    assert!(
        !act.q.is_empty() && act.q.len() >= n_blk * Q5_0_WEIGHTS,
        "a Q5_0 row needs the per-32 activation"
    );
    let mut acc = 0.0f32;
    for t in 0..n_blk {
        let b = &tile[t * Q5_08::SIZE..(t + 1) * Q5_08::SIZE];
        let d = f16(u16::from_le_bytes([
            b[Q5_D + row * 2],
            b[Q5_D + row * 2 + 1],
        ]));
        let mut s = 0i64;
        for h in 0..Q5_0_WINDOWS {
            let qh = b[Q5_QH + h * 8 + row];
            let qs = Q5_QS + (h % 2) * Q5_WINDOW + row * Q5_QS_ROW;
            for k in 0..8 {
                let nib = if h < 2 {
                    b[qs + k] & 0x0F
                } else {
                    b[qs + k] >> 4
                };
                let bit = (qh >> k) & 1;
                let code = (nib + 16 * bit) as i64;
                s += code * act.q[t * Q5_0_WEIGHTS + h * 8 + k] as i64;
            }
        }
        let x = (s - 16 * act.sums[t] as i64) as f32;
        acc = (d * act.d[t]).mul_add(x, acc);
    }
    acc
}

/// The value of one row of a repacked Q8_0 tile against one activation row.
///
/// This is the specification the AVX2 and AVX-512 kernels are checked against.
/// Q8_0 has one scale per 32-weight block and no offset, so the fold is per block:
///
/// ```text
/// value = Σ_b (d[b] · dk[b]) · ( Σ_j code_j·q_j )
/// ```
///
/// with the integer sum exact and the accumulate an FMA, the expression the
/// kernels run. The ordinary scalar Q8_0 kernel computes the same real number
/// with a non-fused multiply-add, which differs by at most one rounding per block.
///
/// # Panics
///
/// If the tile is shorter than `n_blk` tiles, or the activation does not carry
/// the per-32 layout.
pub fn dot_q8_08_ref(tile: &[u8], n_blk: usize, row: usize, act: &QuantAct) -> f32 {
    assert!(row < 8, "a tile holds eight rows");
    assert!(
        tile.len() >= n_blk * Q8_08::SIZE,
        "the tile is shorter than its blocks"
    );
    assert!(
        !act.q.is_empty() && act.q.len() >= n_blk * Q8_0_WEIGHTS,
        "a Q8_0 row needs the per-32 activation"
    );
    let mut acc = 0.0f32;
    for t in 0..n_blk {
        let b = &tile[t * Q8_08::SIZE..(t + 1) * Q8_08::SIZE];
        let d = f16(u16::from_le_bytes([
            b[Q8_D + row * 2],
            b[Q8_D + row * 2 + 1],
        ]));
        let mut s = 0i64;
        for w in 0..Q8_0_WINDOWS {
            let qs = Q8_QS + w * Q8_WINDOW + row * Q8_QS_ROW;
            for k in 0..8 {
                s += b[qs + k] as i8 as i64 * act.q[t * Q8_0_WEIGHTS + w * 8 + k] as i64;
            }
        }
        acc = (d * act.d[t]).mul_add(s as f32, acc);
    }
    acc
}

/// The value of one row of a repacked Q6_K tile against one activation row.
///
/// This is the specification the NEON tile kernel is checked against, and it is exactly
/// [`crate::quant::dot_scalar`]'s Q6_K expression: the six-bit codes are unscaled
/// integers, the run's unsigned offset is applied once per sixteen weights against the
/// activation's run sum, the eight-bit scales and the super-block scale are applied in
/// the reference's order, and the integer sums are exact.
///
/// # Panics
///
/// If the tile is shorter than `n_sb` tiles, or the activation does not carry the per-256
/// layout.
pub fn dot_q6k8_ref(tile: &[u8], n_sb: usize, row: usize, act: &QuantAct) -> f32 {
    assert!(row < 8, "a tile holds eight rows");
    assert!(
        tile.len() >= n_sb * Q6K8::SIZE,
        "the tile is shorter than its super-blocks"
    );
    assert!(
        !act.qk.is_empty(),
        "a k-quant row needs the per-256 activation"
    );
    let mut acc = 0.0f32;
    for sb in 0..n_sb {
        let t = &tile[sb * Q6K8::SIZE..(sb + 1) * Q6K8::SIZE];
        let d = f16(u16::from_le_bytes([
            t[Q6_D + row * 2],
            t[Q6_D + row * 2 + 1],
        ]));
        let mut sumi = 0i32;
        for c in 0..2 {
            let obase = sb * 256 + c * 128;
            for g in 0..4 {
                let nib_at = if g % 2 == 0 { 0 } else { 32 };
                let high = g >= 2;
                for hf in 0..2 {
                    let o = obase + g * 32 + hf * 16;
                    let mut s = 0i32;
                    for l in 0..16 {
                        let li = hf * 16 + l;
                        let ql =
                            Q6_QL + (c * 8 + (nib_at + li) / 8) * 64 + row * 8 + (nib_at + li) % 8;
                        let qh = Q6_QH + (c * 4 + li / 8) * 64 + row * 8 + li % 8;
                        let nib = if high { t[ql] >> 4 } else { t[ql] & 0x0F };
                        let code = (nib | (((t[qh] >> (2 * g)) & 3) << 4)) as i32;
                        s += code * act.qk[o + l] as i32;
                    }
                    let scale = t[Q6_SC + (c * 8 + 2 * g + hf) * 8 + row] as i8 as i32;
                    let bias = 32 * act.bsums[o / 16] as i32;
                    sumi += scale * (s - bias);
                }
            }
        }
        acc += d * act.dk[sb] * sumi as f32;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A seeded generator, so a failure is reproducible.
    struct Rng(u64);

    impl Rng {
        fn next_u8(&mut self) -> u8 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 24) as u8
        }

        fn bytes(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| self.next_u8()).collect()
        }
    }

    /// Eight blocks of the given size, as the tile's rows.
    fn group(src: &[u8]) -> Vec<&[u8]> {
        src.chunks_exact(144).take(8).collect()
    }

    fn group6(src: &[u8]) -> Vec<&[u8]> {
        src.chunks_exact(210).take(8).collect()
    }

    #[test]
    fn the_tiles_have_the_sizes_the_layout_says() {
        assert_eq!(Q4K8::SIZE, 1152);
        assert_eq!(Q4K8::SOURCE, 1152);
        assert_eq!(Q5K8::SIZE, 1408);
        assert_eq!(Q5K8::SOURCE, 1408);
        assert_eq!(Q6K8::SIZE, 1680);
        assert_eq!(Q6K8::SOURCE, 1680);
        assert_eq!(Q5_08::SIZE, 176);
        assert_eq!(Q5_08::SOURCE, 176);
        assert_eq!(Q8_08::SIZE, 272);
        assert_eq!(Q8_08::SOURCE, 272);
        // Size-neutral: the store replaces the file's bytes, it does not add to
        // them. Decode streams every byte of the store once per token.
        assert_eq!(Q4K8::SIZE, Q4K8::SOURCE);
        assert_eq!(Q5K8::SIZE, Q5K8::SOURCE);
        assert_eq!(Q6K8::SIZE, Q6K8::SOURCE);
        assert_eq!(Q5_08::SIZE, Q5_08::SOURCE);
        assert_eq!(Q8_08::SIZE, Q8_08::SOURCE);
    }

    #[test]
    fn a_q4_k_tile_gives_the_blocks_back() {
        let mut rng = Rng(0x1234_5678_9abc_def0);
        for case in 0..8 {
            // The edge cases: all zeros, all ones, and the scale bytes at their
            // extremes, where the six-bit fields are 0 and 63.
            let src: Vec<u8> = match case {
                0 => vec![0u8; 8 * Q4K_BLOCK],
                1 => vec![0xffu8; 8 * Q4K_BLOCK],
                2 => {
                    let mut v = vec![0u8; 8 * Q4K_BLOCK];
                    for b in v.iter_mut().skip(4).step_by(12) {
                        *b = 0x3f;
                    }
                    v
                }
                3 => {
                    let mut v = vec![0u8; 8 * Q4K_BLOCK];
                    for b in v.iter_mut().skip(4).step_by(12) {
                        *b = 0xc0;
                    }
                    v
                }
                _ => rng.bytes(8 * Q4K_BLOCK),
            };
            let mut tile = vec![0u8; Q4K8::SIZE];
            repack_q4k8(&group(&src), &mut tile);
            let mut back = vec![0u8; Q4K8::SOURCE];
            unrepack_q4k8(&tile, &mut back);
            assert_eq!(&back[..], &src[..], "case {case}");
        }
    }

    #[test]
    fn a_q6_k_tile_gives_the_blocks_back() {
        let mut rng = Rng(0x0fed_cba9_8765_4321);
        for case in 0..4 {
            let src: Vec<u8> = match case {
                0 => vec![0u8; 8 * Q6K_BLOCK],
                1 => vec![0xffu8; 8 * Q6K_BLOCK],
                2 => {
                    // The scales at both ends of their range.
                    let mut v = vec![0u8; 8 * Q6K_BLOCK];
                    for (i, b) in v[192..208].iter_mut().enumerate() {
                        *b = if i % 2 == 0 { 0x80 } else { 0x7f };
                    }
                    v
                }
                _ => rng.bytes(8 * Q6K_BLOCK),
            };
            let mut tile = vec![0u8; Q6K8::SIZE];
            repack_q6k8(&group6(&src), &mut tile);
            let mut back = vec![0u8; Q6K8::SOURCE];
            unrepack_q6k8(&tile, &mut back);
            assert_eq!(&back[..], &src[..], "case {case}");
        }
    }

    fn group5(src: &[u8]) -> Vec<&[u8]> {
        src.chunks_exact(Q5_0_BLOCK).take(8).collect()
    }

    #[test]
    fn a_q5_0_tile_gives_the_blocks_back() {
        let mut rng = Rng(0x0bad_f00d_5a5a_1234);
        for case in 0..8 {
            // All zeros, all ones, both fifth-bit extremes, and random bytes.
            let src: Vec<u8> = match case {
                0 => vec![0u8; 8 * Q5_0_BLOCK],
                1 => vec![0xffu8; 8 * Q5_0_BLOCK],
                2 => {
                    let mut v = vec![0u8; 8 * Q5_0_BLOCK];
                    for r in 0..8 {
                        v[r * Q5_0_BLOCK + 2..r * Q5_0_BLOCK + 6].copy_from_slice(&[0, 0, 0, 0]);
                    }
                    v
                }
                3 => {
                    let mut v = vec![0u8; 8 * Q5_0_BLOCK];
                    for r in 0..8 {
                        v[r * Q5_0_BLOCK + 2..r * Q5_0_BLOCK + 6]
                            .copy_from_slice(&[0xff, 0xff, 0xff, 0xff]);
                    }
                    v
                }
                _ => rng.bytes(8 * Q5_0_BLOCK),
            };
            let mut tile = vec![0u8; Q5_08::SIZE];
            repack_q5_08(&group5(&src), &mut tile);
            let mut back = vec![0u8; Q5_08::SOURCE];
            unrepack_q5_08(&tile, &mut back);
            assert_eq!(&back[..], &src[..], "case {case}");
        }
    }

    #[test]
    fn the_q5_0_tile_holds_each_row_where_the_layout_says() {
        let mut rng = Rng(0xfeed_5a5a_dead_0001);
        let src = rng.bytes(8 * Q5_0_BLOCK);
        let mut tile = vec![0u8; Q5_08::SIZE];
        repack_q5_08(&group5(&src), &mut tile);
        for r in 0..8 {
            assert_eq!(
                &tile[Q5_D + r * 2..Q5_D + r * 2 + 2],
                &src[r * Q5_0_BLOCK..r * Q5_0_BLOCK + 2]
            );
            let qh = u32::from_le_bytes([
                src[r * Q5_0_BLOCK + 2],
                src[r * Q5_0_BLOCK + 3],
                src[r * Q5_0_BLOCK + 4],
                src[r * Q5_0_BLOCK + 5],
            ]);
            for h in 0..Q5_0_WINDOWS {
                assert_eq!(
                    tile[Q5_QH + h * 8 + r],
                    (qh >> (8 * h)) as u8,
                    "row {r} group {h}'s fifth bits"
                );
            }
            for w in 0..2 {
                for k in 0..8 {
                    assert_eq!(
                        tile[Q5_QS + w * Q5_WINDOW + r * Q5_QS_ROW + k],
                        src[r * Q5_0_BLOCK + 6 + w * 8 + k],
                        "row {r} window {w} byte {k}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_q5_k_tile_gives_the_blocks_back() {
        let mut rng = Rng(0x5a5a_1c0f_0bad_9001);
        for case in 0..8 {
            let src: Vec<u8> = match case {
                0 => vec![0u8; 8 * Q5K_BLOCK],
                1 => vec![0xffu8; 8 * Q5K_BLOCK],
                2 => {
                    // The fifth bits all set, the six-bit fields at 63.
                    let mut v = vec![0u8; 8 * Q5K_BLOCK];
                    for r in 0..8 {
                        for b in v[r * Q5K_BLOCK + 16..r * Q5K_BLOCK + 48].iter_mut() {
                            *b = 0xff;
                        }
                        for b in v[r * Q5K_BLOCK + 4..r * Q5K_BLOCK + 16].iter_mut() {
                            *b = 0x3f;
                        }
                    }
                    v
                }
                3 => {
                    // The fifth bits clear, the mins at 63.
                    let mut v = vec![0u8; 8 * Q5K_BLOCK];
                    for r in 0..8 {
                        for b in v[r * Q5K_BLOCK + 4..r * Q5K_BLOCK + 16].iter_mut() {
                            *b = 0xc0;
                        }
                    }
                    v
                }
                _ => rng.bytes(8 * Q5K_BLOCK),
            };
            let mut tile = vec![0u8; Q5K8::SIZE];
            let refs: Vec<&[u8]> = src.chunks_exact(Q5K_BLOCK).take(8).collect();
            repack_q5k8(&refs, &mut tile);
            let mut back = vec![0u8; Q5K8::SOURCE];
            unrepack_q5k8(&tile, &mut back);
            assert_eq!(&back[..], &src[..], "case {case}");
        }
    }

    #[test]
    fn the_q5_k_tile_holds_each_row_where_the_layout_says() {
        let mut rng = Rng(0xfeed_5c5c_dead_0003);
        let src = rng.bytes(8 * Q5K_BLOCK);
        let mut tile = vec![0u8; Q5K8::SIZE];
        let refs: Vec<&[u8]> = src.chunks_exact(Q5K_BLOCK).take(8).collect();
        repack_q5k8(&refs, &mut tile);
        for r in 0..8 {
            assert_eq!(
                &tile[Q5K_D + r * 2..Q5K_D + r * 2 + 2],
                &src[r * Q5K_BLOCK..r * Q5K_BLOCK + 2]
            );
            assert_eq!(
                &tile[Q5K_DMIN + r * 2..Q5K_DMIN + r * 2 + 2],
                &src[r * Q5K_BLOCK + 2..r * Q5K_BLOCK + 4]
            );
            for sub in 0..8 {
                for w in 0..4 {
                    let mut want = 0u8;
                    for k in 0..8 {
                        if (src[r * Q5K_BLOCK + 16 + w * 8 + k] >> sub) & 1 != 0 {
                            want |= 1 << k;
                        }
                    }
                    assert_eq!(
                        tile[Q5K_QH + (sub * 4 + w) * 8 + r],
                        want,
                        "row {r} sub-block {sub} window {w}"
                    );
                }
            }
            for c in 0..16 {
                let at = Q5K_QS + c * 64 + r * 8;
                assert_eq!(
                    &tile[at..at + 8],
                    &src[r * Q5K_BLOCK + 48 + c * 8..r * Q5K_BLOCK + 48 + c * 8 + 8]
                );
            }
        }
    }

    fn group8(src: &[u8]) -> Vec<&[u8]> {
        src.chunks_exact(Q8_0_BLOCK).take(8).collect()
    }

    #[test]
    fn a_q8_0_tile_gives_the_blocks_back() {
        let mut rng = Rng(0x0bad_f00d_8080_1234);
        for case in 0..8 {
            // All zeros, all 0xFF, the signed extremes, and random bytes.
            let src: Vec<u8> = match case {
                0 => vec![0u8; 8 * Q8_0_BLOCK],
                1 => vec![0xffu8; 8 * Q8_0_BLOCK],
                2 => {
                    let mut v = vec![0u8; 8 * Q8_0_BLOCK];
                    for r in 0..8 {
                        for k in 2..Q8_0_BLOCK {
                            v[r * Q8_0_BLOCK + k] = 0x80;
                        }
                    }
                    v
                }
                3 => {
                    let mut v = vec![0u8; 8 * Q8_0_BLOCK];
                    for r in 0..8 {
                        for k in 2..Q8_0_BLOCK {
                            v[r * Q8_0_BLOCK + k] = 0x7f;
                        }
                    }
                    v
                }
                _ => rng.bytes(8 * Q8_0_BLOCK),
            };
            let mut tile = vec![0u8; Q8_08::SIZE];
            repack_q8_08(&group8(&src), &mut tile);
            let mut back = vec![0u8; Q8_08::SOURCE];
            unrepack_q8_08(&tile, &mut back);
            assert_eq!(&back[..], &src[..], "case {case}");
        }
    }

    #[test]
    fn the_q8_0_tile_holds_each_row_where_the_layout_says() {
        let mut rng = Rng(0xfeed_8080_dead_0002);
        let src = rng.bytes(8 * Q8_0_BLOCK);
        let mut tile = vec![0u8; Q8_08::SIZE];
        repack_q8_08(&group8(&src), &mut tile);
        for r in 0..8 {
            assert_eq!(
                &tile[Q8_D + r * 2..Q8_D + r * 2 + 2],
                &src[r * Q8_0_BLOCK..r * Q8_0_BLOCK + 2]
            );
            for w in 0..4 {
                for k in 0..8 {
                    assert_eq!(
                        tile[Q8_QS + w * Q8_WINDOW + r * Q8_QS_ROW + k] as u8,
                        src[r * Q8_0_BLOCK + 2 + w * 8 + k],
                        "row {r} window {w} byte {k}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_unpacked_scales_are_the_ones_ggml_reads() {
        // The file packs eight six-bit scales and eight six-bit mins into twelve
        // bytes; the tile holds them one byte each. The packing has to be ggml's,
        // or the kernel would multiply by the wrong scale.
        let q: Vec<u8> = (0..12).map(|i| (i * 17 + 3) as u8).collect();
        let (sc, m) = q4k_scales(&q);
        for j in 0..4 {
            assert_eq!(sc[j], q[j] & 63);
            assert_eq!(m[j], q[j + 4] & 63);
        }
        for j in 4..8 {
            assert_eq!(sc[j], (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
            assert_eq!(m[j], (q[j + 4] >> 4) | ((q[j] >> 6) << 4));
        }
        // And the packing is the inverse.
        assert_eq!(q4k_pack_scales(&sc, &m).to_vec(), q);
    }

    #[test]
    fn the_tile_holds_each_row_where_the_layout_says() {
        let mut rng = Rng(0xfeed_face_dead_beef);
        let src = rng.bytes(8 * Q4K_BLOCK);
        let mut tile = vec![0u8; Q4K8::SIZE];
        repack_q4k8(&group(&src), &mut tile);
        for r in 0..8 {
            // The scales.
            assert_eq!(
                &tile[Q4_D + r * 2..Q4_D + r * 2 + 2],
                &src[r * 144..r * 144 + 2]
            );
            assert_eq!(
                &tile[Q4_DMIN + r * 2..Q4_DMIN + r * 2 + 2],
                &src[r * 144 + 2..r * 144 + 4]
            );
            // The six-bit scales and mins, at the row's six bits of each
            // sub-block's packed fields.
            let (sc, m) = q4k_scales(&src[r * 144 + 4..r * 144 + 16]);
            for j in 0..8 {
                assert_eq!(tile_q4k_scale(&tile, j, r), sc[j], "scale {j} of row {r}");
                assert_eq!(tile_q4k_min(&tile, j, r), m[j], "min {j} of row {r}");
            }
            // The codes: window by window, the row's own bytes.
            for c in 0..16 {
                let at = Q4_QS + c * 64 + r * 8;
                assert_eq!(
                    &tile[at..at + 8],
                    &src[r * 144 + 16 + c * 8..r * 144 + 16 + c * 8 + 8]
                );
            }
        }
    }

    /// An activation with a deterministic per-256 layout, built directly so the
    /// test does not depend on the process's fast-prompt option (which decides
    /// whether `QuantAct::fill` pads a 896-wide row).
    fn laid_out_act(rng: &mut Rng, n: usize) -> QuantAct {
        let sb = n.div_ceil(256);
        QuantAct {
            n,
            prompt: true,
            qk: (0..sb * 256).map(|_| rng.next_u8() as i8).collect(),
            dk: (0..sb)
                .map(|_| rng.next_u8() as f32 / 255.0 - 0.5)
                .collect(),
            bsums: (0..sb * 16)
                .map(|_| (rng.next_u8() as i32 - 128) as i16)
                .collect(),
            ..Default::default()
        }
    }

    /// The serial half of the form-only fill, as `linear::fill_form` runs it when
    /// there is no pool to split groups over.
    fn fill_only(kq: &mut KqActs, acts: &[QuantAct], padded: bool) {
        kq.size_for_q8_only(acts, padded);
        let groups = acts.len().div_ceil(ACT_GROUP);
        let n_sb = kq.n_sb;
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
    }

    /// Wave B's direct f32 → q8k fill must produce every code, scale and sum bit for
    /// bit what `QuantAct::fill` plus `fill_group_q8_only` produced before it. The
    /// widths include Q5_0's short padded last super-block (896 = 3½ × 256) and a
    /// batch that does not fill its last four-row group.
    #[test]
    fn direct_q8_fill_is_bit_identical_to_fill_then_interleave() {
        let mut rng = Rng(0x5EED_B001_A512_C0DE);
        for n in [256usize, 896, 2048, 4864, 8192] {
            let padded = !n.is_multiple_of(256);
            let n_sb = n.div_ceil(256);
            for nb in [1usize, 3, 4, 5, 16, 17] {
                let rows: Vec<Vec<f32>> = (0..nb)
                    .map(|b| {
                        (0..n)
                            .map(|i| {
                                let r = (rng.next_u8() as u32 * 17 % 4001) as f32;
                                (r - 2000.0) / 1024.0 + (b * 7 + i % 13) as f32 * 1e-4
                            })
                            .collect()
                    })
                    .collect();
                let mut acts: Vec<QuantAct> = rows
                    .iter()
                    .map(|_| {
                        let mut a = QuantAct::with_capacity(n);
                        a.set_pad_k_layout(true);
                        a.prompt = true;
                        a
                    })
                    .collect();
                for (a, x) in acts.iter_mut().zip(&rows) {
                    a.fill(x);
                }
                let mut want = KqActs::default();
                fill_only(&mut want, &acts, padded);

                let mut got = KqActs::default();
                got.size_for_q8_only(&acts, padded);
                for g in 0..nb.div_ceil(ACT_GROUP) {
                    let b0 = g * ACT_GROUP;
                    fill_q8_only_from_f32(
                        &mut got.q[g * n_sb * 1024..(g + 1) * n_sb * 1024],
                        &mut got.d[g * n_sb * ACT_GROUP..(g + 1) * n_sb * ACT_GROUP],
                        &mut got.sum256[g * n_sb * ACT_GROUP..(g + 1) * n_sb * ACT_GROUP],
                        n_sb,
                        |t| rows.get(b0 + t).map(|v| v.as_slice()),
                    );
                }
                assert_eq!(got.q, want.q, "n {n} nb {nb}: codes");
                assert_eq!(
                    got.d.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.d.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "n {n} nb {nb}: scales"
                );
                assert_eq!(got.sum256, want.sum256, "n {n} nb {nb}: sums");
                assert_eq!(got.n_sb, n_sb);
            }
        }
    }

    #[test]
    fn fill_group_q8_only_matches_full_fill_and_clears_tail() {
        let mut rng = Rng(0xFACE_0FF1_CECA_FEED);
        for n in [256usize, 512, 896] {
            let padded = !n.is_multiple_of(256);
            let n_sb = n.div_ceil(256);
            let wide: Vec<QuantAct> = (0..17).map(|_| laid_out_act(&mut rng, n)).collect();
            for nb in [1usize, 3, 4, 5, 16, 17] {
                let acts = &wide[..nb];
                let mut full = KqActs::default();
                full.fill_impl(acts, true, padded);
                // Start from a buffer that held a *wider* batch: its last group's
                // unused lanes hold non-zero codes, scales and sums. Shrinking
                // must zero every one of them, not leave a stale byte behind.
                let mut only = KqActs::default();
                only.fill_impl(&wide[..16], true, padded);
                fill_only(&mut only, acts, padded);

                assert_eq!(only.q, full.q, "n {n} nb {nb}: codes differ");
                assert_eq!(only.d, full.d, "n {n} nb {nb}: scales differ");
                assert_eq!(only.sum256, full.sum256, "n {n} nb {nb}: sums differ");
                assert_eq!(only.n, n);
                assert_eq!(only.n_sb, n_sb);

                let groups = nb.div_ceil(ACT_GROUP);
                assert_eq!(only.q.len(), groups * n_sb * 1024);
                assert_eq!(only.d.len(), groups * n_sb * ACT_GROUP);
                assert_eq!(only.sum256.len(), groups * n_sb * ACT_GROUP);
                if nb % ACT_GROUP != 0 {
                    let g = nb / ACT_GROUP;
                    for sb in 0..n_sb {
                        for t in nb % ACT_GROUP..ACT_GROUP {
                            let row = (g * n_sb + sb) * ACT_GROUP + t;
                            for j in 0..32 {
                                let at = g * n_sb * 1024 + sb * 1024 + j * 32 + t * 8;
                                assert!(
                                    only.q[at..at + 8].iter().all(|&c| c == 0),
                                    "n {n} nb {nb}: stale codes at q[{at}]"
                                );
                            }
                            assert_eq!(only.d[row], 0.0, "n {n} nb {nb}: stale scale");
                            assert_eq!(only.sum256[row], 0, "n {n} nb {nb}: stale sum");
                        }
                    }
                }
            }
        }
    }
}
