//! The load-time k-quant repack (S3.4, step 1): the Q4_K and Q6_K matrices of a
//! model file, rewritten into eight-row tiles, and the Q5_0 and Q8_0 matrices of a
//! model whose shape forces the legacy format (the small-model fixes).
//!
//! The repacked GEMM of S3.4 multiplies eight output rows at once, so the weights of
//! eight rows have to sit side by side; the layout is [`peregrine_kernels::kq`]'s.
//! This module is the load-time half: it picks the matrices, lays the tiles out and
//! fills the store.
//!
//! # Which matrices
//!
//! Every Q4_K, Q6_K, Q5_0 and Q8_0 matrix of the file, except:
//!
//! * the token embedding, which is gathered row by row and never multiplied, so the
//!   repacked layout would mean nothing to it — unless the embedding *is* the output
//!   head (a tied-head model), which is the one place a Q8_0 embedding is read as a
//!   matrix; then the file's bytes still feed the gather and the store holds the
//!   head's tiles;
//! * a matrix that is not two-dimensional — unless the family asks for its expert
//!   banks ([`layout_with`]'s `experts`): a three-dimensional
//!   `[d_in, d_out, n_expert]` tensor is then packed **per expert**, each expert a
//!   two-dimensional matrix of its own (T05). Every other mixture-of-experts family
//!   keeps the per-row path and its exact bytes.
//!
//! The tied-head copy is limited to Q8_0: it costs the embedding's bytes again in
//! resident memory, and the Q8_0 head is the one the decode profile showed below the
//! memory-bandwidth limit. The other formats' tied heads keep the row kernel they
//! have today.
//!
//! # Which rows
//!
//! A tile holds eight rows, so a matrix's rows are repacked eight at a time and the
//! rows past the last whole group of eight stay on the file's own bytes: they are
//! multiplied by today's kernels, which is also what keeps a row's result dependent
//! on its index alone.
//!
//! # The store
//!
//! The tiles of one matrix sit together, group by group and super-block by
//! super-block, so a matrix's repacked bytes are one contiguous run and a group of
//! eight rows is one contiguous run inside it.

use crate::gguf::{Format, Gguf, TensorInfo};
use crate::model::KqStore;

/// The rows one tile holds.
pub const TILE_ROWS: usize = 8;

/// The token embedding: gathered row by row, never multiplied, so it is not repacked.
const EMBEDDING: &str = "token_embd.weight";

/// The bytes one repacked tile of the given format takes, or `None` for the formats
/// that have no repacked layout.
pub fn tile_size(kind: Format) -> Option<usize> {
    match kind {
        Format::Q4_K => Some(peregrine_kernels::kq::Q4K8::SIZE),
        Format::Q5_K => Some(peregrine_kernels::kq::Q5K8::SIZE),
        Format::Q6_K => Some(peregrine_kernels::kq::Q6K8::SIZE),
        Format::Q5_0 => Some(peregrine_kernels::kq::Q5_08::SIZE),
        Format::Q8_0 => Some(peregrine_kernels::kq::Q8_08::SIZE),
        _ => None,
    }
}

/// One matrix's place in the k-quant store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KqEntry {
    /// The tensor's name in the file. A three-dimensional expert bank writes one
    /// entry per expert under this name; `expert` says which one.
    pub name: String,
    /// The expert of a three-dimensional bank this entry is, `None` for a matrix.
    /// The pack cache puts this in its key, so two experts of one bank can never
    /// share a cache identity even though they share a file name.
    pub expert: Option<usize>,
    /// The matrix's format: one of the four the store repacks.
    pub kind: Format,
    /// Where the matrix's repacked bytes start in the store.
    pub offset: usize,
    /// How many bytes they take.
    pub len: usize,
    /// The rows the store holds: a whole number of groups of eight. The rows past
    /// them stay on the file's bytes.
    pub rows: usize,
    /// The matrix's input width.
    pub cols: usize,
}

impl KqEntry {
    /// The super-blocks a row of this matrix holds.
    pub fn super_blocks(&self) -> usize {
        self.cols / self.kind.block()
    }
}

/// The matrices the k-quant store holds, in store order.
///
/// The order is the file's own: the matrices are laid out by their offset in the
/// data section, so a file always produces the same store.
pub fn layout(g: &Gguf) -> Vec<KqEntry> {
    layout_with(g, false, false)
}

/// [`layout`], leaving out the Q8_0 matrices [`crate::fpack::convertible`] converts
/// into f32 panels when `q8_as_f32` is set (S4.9m): their bytes are never read as
/// int8 tiles, so a second store of them would be dead weight. `experts` adds every
/// three-dimensional bank of a family that takes the expert packs, one entry per
/// expert (T05).
pub fn layout_with(g: &Gguf, q8_as_f32: bool, experts: bool) -> Vec<KqEntry> {
    // A file with no `output.weight` uses its token embedding as the output head.
    // The embedding is normally left out — it is gathered, not multiplied — but a
    // tied Q8_0 head is a matrix the repacked kernel should read, so it is added.
    // The file's bytes still serve the gather: the store is a second copy of the
    // same weights, reordered.
    let tied_q8_head = !g.tensors.contains_key("output.weight");
    let mut mats: Vec<(&String, &TensorInfo, Option<usize>)> = Vec::new();
    for (name, t) in &g.tensors {
        if (eligible(t) || (tied_q8_head && name.as_str() == EMBEDDING && t.kind == Format::Q8_0))
            && !(q8_as_f32 && crate::fpack::convertible(t))
        {
            mats.push((name, t, None));
        } else if experts
            && expert_eligible(t)
            && !(q8_as_f32 && crate::fpack::expert_convertible(t))
        {
            for e in 0..t.dims[2] as usize {
                mats.push((name, t, Some(e)));
            }
        }
    }
    // The expert index is the last sort key: the entries of one bank stay together,
    // in expert order, and two experts never share a store offset.
    mats.sort_by_key(|(name, t, e)| (t.offset, name.as_str(), *e));
    let mut entries = Vec::with_capacity(mats.len());
    let mut at = 0usize;
    for (name, t, expert) in mats {
        let rows = (t.dims[1] as usize / TILE_ROWS) * TILE_ROWS;
        let cols = t.dims[0] as usize;
        let n_sb = cols / t.kind.block();
        let len = (rows / TILE_ROWS) * n_sb * tile_size(t.kind).unwrap_or(0);
        entries.push(KqEntry {
            name: name.clone(),
            expert,
            kind: t.kind,
            offset: at,
            len,
            rows,
            cols,
        });
        at += len;
    }
    entries
}

/// Whether a tensor is one of the matrices the store takes.
fn eligible(t: &TensorInfo) -> bool {
    tile_size(t.kind).is_some()
        && t.dims.len() == 2
        && t.name != EMBEDDING
        && t.dims[1] as usize >= TILE_ROWS
        && t.dims[0] as usize % t.kind.block() == 0
}

/// Whether one expert of a three-dimensional bank can be repacked as a matrix of its
/// own: a format with a tile layout, three dimensions, whole blocks per row, and a
/// whole number of rows per tile group at the bank's top (a bank with fewer than
/// eight rows per expert has no tiles to read).
pub fn expert_eligible(t: &TensorInfo) -> bool {
    tile_size(t.kind).is_some()
        && t.dims.len() == 3
        && t.dims[0] > 0
        && t.dims[1] as usize >= TILE_ROWS
        && t.dims[2] > 0
        && t.dims[0] % t.kind.block() as u64 == 0
        && (t.dims[0] * t.dims[1]).is_multiple_of(t.kind.block() as u64)
}

/// The bytes one expert's repacked matrix takes, or 0 when the bank cannot be packed.
/// The same arithmetic [`crate::blocks::moe::expert_view`] uses to find a view's offset.
pub fn expert_len(t: &TensorInfo) -> usize {
    if !expert_eligible(t) {
        return 0;
    }
    let rows = (t.dims[1] as usize / TILE_ROWS) * TILE_ROWS;
    let n_sb = t.dims[0] as usize / t.kind.block();
    (rows / TILE_ROWS) * n_sb * tile_size(t.kind).unwrap_or(0)
}

/// Repack a model file's k-quant matrices into the store, and record in the file's
/// tensor directory where each matrix's repacked bytes are (`TensorInfo::kq_off`).
///
/// The families read the file after this, so every matrix they hold carries the
/// offset of its repacked bytes.
pub fn repack(g: &mut Gguf) -> KqStore {
    repack_with(g, false, false)
}

/// [`repack`], leaving out the Q8_0 matrices converted into f32 panels (S4.9m) and
/// packing three-dimensional expert banks per expert when `experts` is set (T05).
/// An expert bank carries the **first expert's** offset: a family that holds 2D views
/// of the bank ([`crate::blocks::moe::expert_view`]) computes each view's offset from
/// it, one packed expert apart.
pub fn repack_with(g: &mut Gguf, q8_as_f32: bool, experts: bool) -> KqStore {
    let entries = layout_with(g, q8_as_f32, experts);
    let total: usize = entries.iter().map(|e| e.len).sum();
    let mut store = KqStore::new(total);
    {
        let dst = store.bytes_mut();
        for e in &entries {
            let t = g
                .tensor(&e.name)
                .expect("the matrix is in the file's own directory");
            repack_matrix(g, e, t, &mut dst[e.offset..e.offset + e.len]);
        }
    }
    apply(&mut g.tensors, &entries);
    store
}

/// Record in the tensor directory where each packed matrix sits, for a store that is
/// already in memory or was mapped from the pack cache.
pub fn apply(tensors: &mut std::collections::HashMap<String, TensorInfo>, entries: &[KqEntry]) {
    for e in entries {
        let Some(t) = tensors.get_mut(&e.name) else {
            continue;
        };
        if e.expert.is_none_or(|x| x == 0) {
            t.kq_off = Some(e.offset);
        }
    }
}

/// Write one matrix's repacked tiles.
///
/// The matrix's rows are read from the file, a group of eight at a time, rather
/// than through the engine's mapping: the mapping's pages for them are then
/// never faulted in, and the model does not cost twice what it should (S3.4,
/// decision 2). An expert's rows are a contiguous run of the bank's rows, so its
/// base is the bank's offset plus one expert's worth of bytes.
fn repack_matrix(file: &Gguf, e: &KqEntry, t: &TensorInfo, dst: &mut [u8]) {
    let tile = match tile_size(e.kind) {
        Some(t) => t,
        None => return,
    };
    let blk = e.kind.block_bytes();
    let n_sb = e.super_blocks();
    let rb = n_sb * blk;
    let groups = e.rows / TILE_ROWS;
    let per_expert = e.expert.map_or(0, |_| {
        t.dims[0] * t.dims[1] / t.kind.block() as u64 * blk as u64
    });
    let base = t.offset + e.expert.unwrap_or(0) as u64 * per_expert;
    let mut rows = vec![0u8; TILE_ROWS * rb];
    for g in 0..groups {
        // The group's eight rows are consecutive in the file.
        let at = base as usize + g * TILE_ROWS * rb;
        file.read_data(at, &mut rows)
            .expect("the matrix's bytes are in the file");
        for s in 0..n_sb {
            let at = (g * n_sb + s) * tile;
            let mut blocks: [&[u8]; TILE_ROWS] = [&[]; TILE_ROWS];
            for (r, b) in blocks.iter_mut().enumerate() {
                *b = &rows[r * rb + s * blk..r * rb + s * blk + blk];
            }
            let out = &mut dst[at..at + tile];
            match e.kind {
                Format::Q4_K => peregrine_kernels::kq::repack_q4k8(&blocks, out),
                Format::Q5_K => peregrine_kernels::kq::repack_q5k8(&blocks, out),
                Format::Q5_0 => peregrine_kernels::kq::repack_q5_08(&blocks, out),
                Format::Q8_0 => peregrine_kernels::kq::repack_q8_08(&blocks, out),
                _ => peregrine_kernels::kq::repack_q6k8(&blocks, out),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tile_sizes_are_the_layouts_own() {
        assert_eq!(tile_size(Format::Q4_K), Some(1152));
        assert_eq!(tile_size(Format::Q6_K), Some(1680));
        assert_eq!(tile_size(Format::Q5_0), Some(176));
        assert_eq!(tile_size(Format::Q8_0), Some(272));
        assert_eq!(tile_size(Format::F16), None);
        assert_eq!(tile_size(Format::Q4_0), None);
    }
}
