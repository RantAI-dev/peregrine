# M4 SME2 / Accelerate matrix probe (N03)

- Machine: `MacBook Air Alifia`, Apple M4 (4 P-cores), 16 GB unified memory,
  `FEAT_SME2=1`, `FEAT_I8MM=1` (`sysctl hw.optional.arm.FEAT_SME2 hw.optional.arm.FEAT_I8MM hw.perflevel0.logicalcpu` → `1, 1, 4`).
- OS/toolchain: macOS 26.7.1 (25G241), rustc/cargo 1.99.1, Apple clang 21.0.0 (`clang-2100.3.34.2`).
- Date of measurement: 2026-11-27. All Peregrine numbers are `--release` (`opt-level = 3`).
- Scope: measurement only. The default build, `peregrine-core`, `peregrine-kernels` and all `.golden`
  files are untouched; the Accelerate backend lives behind `npu-accelerate` on macOS.

## 1. What was measured

Three layers of the same matrix-multiply stack on one physical M4:

1. **Peregrine `neon-i8mm` kernels** — the engine's real Q4_K / Q8_0 int8 paths, 1 thread and
   4 P-core workers (`PEREGRINE_ISA=neon-i8mm`).
2. **`AccelerateDevice::sgemm`** — the new safe wrapper around `cblas_sgemm` from
   `Accelerate.framework`, which on Apple Silicon dispatches to Apple's hardware matrix engine.
3. **Raw SME2 instructions** — single-thread `SMOPA` (int8 → ZA32) and `FMOPA` (FP32 → ZA32)
   rooflines, plus `FMLA vg1x4` as a second FP32 roof.

"MAC" is one multiply-accumulate; FLOP/s = 2 × MAC/s. Peregrine's bench examples report GMAC/s,
so those figures are compared directly with the int8 column; the FP32 columns are doubled for FLOP/s.

## 2. Peregrine `neon-i8mm` (existing bench examples)

### 2.1 One thread — `neonbench`

```sh
export PATH="$HOME/.cargo/bin:$PATH"
PEREGRINE_ISA=neon-i8mm cargo run --release -p peregrine-bench --example neonbench -- 8192 512 100
```

`n=8192` weights per output row (`K=8192`), `rows=512`, `reps=100`, tier `aarch64-neon-i8mm`.
The "8-bit form" section runs `n_tiles=64` copies of the Q4_K form (8 output rows each) against
`nb` activation rows, i.e. `512 × 8192 × nb` MACs per call. Selected GMAC/s:

| `nb` (M/activation rows) | Q4_K exact `i8mm` | Q4_K 8-bit form `i8mm`/`smmla` | Q8_0 tile `i8mm`/`smmla` (8 rows) |
|---:|---:|---:|---:|
| 1   | 50.4  | 90.4  | 33.2  |
| 8   | 102.8 | 160.8 | 108.1 |
| 16  | 102.7 | 162.6 | —     |
| 64  | 103.4 | 161.4 | 108.1 |
| 128 | 102.1 | 160.7 | —     |
| 512 | 96.6  | 158.7 | 108.1 |

The raw `neonbench` entry point exposes `Q8_0 tile i8mm` only at `nb ∈ {1, 8, 64, 512}` and the
4-thread table only at `nb ∈ {8, 64, 128, 512}`; `—` means the example has no such bucket, not a
failed measurement. Neighbouring buckets (8/16 and 64/128) are within 2 % of each other, so those
gaps are not load-bearing.

### 2.2 Four P-cores — `neonbench table`

```sh
PEREGRINE_ISA=neon-i8mm cargo run --release -p peregrine-bench --example neonbench -- table 8 5 4 both
```

Output header: `tier=aarch64-neon-i8mm body=NEON smmla n_sb=8 reps=5 threads=4 shape=both`.
`exact` is the MatKernels exact tile kernel selected on `neon-i8mm`; `form` is the 8-bit form on
`smmla`. Aggregate GMAC/s across 4 independent workers (each owns its own tile/form copy, matching
the engine's output-row split):

| `nb` | Q4_K exact | Q4_K form | Q6_K exact | Q6_K form | Q5_0 exact | Q5_0 form |
|---:|---:|---:|---:|---:|---:|---:|
| 8   | 405.9 | 648.6 | 286.0 | 648.7 | 203.6 | 648.7 |
| 64  | 411.2 | 652.0 | 268.9 | 653.6 | 180.7 | 652.8 |
| 128 | 408.9 | 653.7 | 274.3 | 653.7 | 177.2 | 653.7 |
| 512 | 407.3 | 644.7 | 279.2 | 651.9 | 184.6 | 648.0 |

The `row896` shape (Qwen 2.5's 896-wide row, padded to 1024 form codes) gives form 561.6–569.7
GMAC/s and exact 196.1–208.5 GMAC/s.

### 2.3 Packed float GEMM — `fpbench`

```sh
PEREGRINE_ISA=neon-i8mm cargo run --release -p peregrine-bench --example fpbench
```

One thread, `GMAC/s`. The `2048 × 8192` shape (the one used for Accelerate below):

| activation rows | F32 packed (`f32 new`) | F16 packed (`f16 new`) |
|---:|---:|---:|
| 1   | 12.3 | 9.3  |
| 6   | 37.3 | 28.0 |
| 16  | 50.5 | 38.0 |
| 64  | 48.7 | 38.4 |
| 128 | 49.3 | 37.7 |

The example is deliberately single-threaded (its own banner says "one thread"). For a 4-thread
number a temporary wrapper example was used: four `std::thread::scope` workers each ran the
example's own `format_row` on the same shape and their rates were averaged (aggregate). This is a
naive harness — each worker re-creates and re-packs its own copy of the 2048 × 8192 weights — so it
is memory-bound and **not** an engine thread-pool measurement:

| activation rows | F32 packed, 4 workers | F16 packed, 4 workers |
|---:|---:|---:|
| 1   | 5.9  | 6.6  |
| 6   | 23.3 | 19.6 |
| 16  | 34.0 | 25.9 |
| 64  | 31.0 | 22.5 |
| 128 | 27.7 | 22.0 |

The temporary example was deleted; no file outside `crates/peregrine-npu/` is committed.

## 3. Accelerate `cblas_sgemm` (new backend)

Measured with a temporary integration harness using the committed safe API
(`AccelerateDevice::open`, `sgemm`), deleted after recording the numbers. Shape `N=2048, K=8192`
("2048 × 8192"), 3 timing rounds of ≥50 ms each, minimum ns/call retained:

```sh
cargo test --release -p peregrine-npu --features npu-accelerate --test accelerate_bench_tmp -- --nocapture
```

| `M` | ns/call | GMAC/s | GFLOP/s |
|---:|---:|---:|---:|
| 1   | 978,918  | 17.14  | 34.28   |
| 16  | 1,870,823 | 143.49 | 286.97  |
| 64  | 2,306,191 | 465.59 | 931.18  |
| 128 | 3,379,545 | 635.44 | 1,270.87 |
| 256 | 6,006,106 | 715.10 | 1,430.20 |
| 512 | 11,216,192 | 765.85 | 1,531.70 |

Correctness of the same wrapper against an f32 scalar reference (`tests/accelerate_gemm.rs`):

| shape (`M × K × N`) | max abs error | cosine |
|---|---:|---:|
| 1 × 256 × 256   | 5.722e-6 | 1.000000000000 |
| 16 × 256 × 256  | 5.722e-6 | 1.000000000000 |
| 64 × 256 × 256  | 5.722e-6 | 1.000000000000 |
| 128 × 256 × 256 | 5.722e-6 | 1.000000000000 |
| 256 × 256 × 256 | 5.722e-6 | 1.000000000000 |
| 512 × 256 × 256 | 5.722e-6 | 1.000000000000 |
| 17 × 64 × 96 (odd) | 1.907e-6 | 1.000000000000 |

Both gates of the task are met with margin (`< 1e-3`, `>= 0.999999`). Short slices and
out-of-`i32` dimensions return `Err` without panicking; zero-sized work is a checked no-op.

## 4. Raw SME2 roof (single core)

```sh
clang -O3 -arch arm64 -march=armv9-a+sme2 -o /tmp/m4_sme2_bench /tmp/m4_sme2_bench.c
/tmp/m4_sme2_bench
```

`SVL = 64 bytes` → 64 int8 lanes (`VL/8`) and 16 fp32 lanes (`VL/32`) per vector.
One `SMOPA za0.s, Z.B` consumes `64² = 4096` int8 MACs; one `FMOPA za0.s, Z.S` consumes `16² =
256` fp32 MACs; one `FMLA za.s[w8,0,vgx4]` consumes `4 × 16² = 1024` fp32 MACs.
Three rounds of 20,000,000 instructions (best two rounds shown):

| instruction | MACs/instr | GMAC/s | GFLOP/s |
|---|---:|---:|---:|
| `SMOPA` s8 → ZA32 (`svmopa_za32_s8_m`) | 4096 | ~4,023 | — |
| `FMOPA` f32 → ZA32 (`svmopa_za32_f32_m`) | 256 | ~251 | ~503 |
| `FMLA` f32 vg1x4 (`svmla_za32_f32_vg1x4`) | 1024 | ~1,006 | ~2,012 |

**Toolchain caveat.** `<arm_sme.h>` is included and the ACLE intrinsics
`svmopa_za32_s8_m` / `svmopa_za32_f32_m` / `svmla_za32_f32_vg1x4` compile cleanly in
`__arm_streaming` + `__arm_locally_streaming` functions (`clang -c` emits exactly `smopa za0.s`,
`fmopa za0.s` and `fmla za.s[...,vgx4]`). However, on macOS 26 Apple clang 21's generated ABI
code issues `cntd` / `rdvl` *before* entering streaming mode, and macOS leaves SVE disabled at
EL0 until `smstart`; a directly called ACLE wrapper therefore dies with SIGILL. The measured loops
issue the identical instructions via inline asm with explicit `smstart sm` / `smstart za` /
`smstop` (disassembled with `otool -tv` to confirm `smopa`, `fmopa`, `fmla`). This is a property of
the macOS userland SVE state, not of the M4 Silicon: the raw instructions run correctly and give
the roof numbers above. The temporary C sources/binaries/logs were removed after measurement.

## 5. Summary and conclusions

| backend (shape) | int8 GMAC/s | fp32 GFLOP/s |
|---|---:|---:|
| Peregrine Q4_K form `neon-i8mm`, 1 thread (512 × 8192 × 1) | 90.4 | — |
| Peregrine Q4_K form `neon-i8mm`, 4 threads (512 × 8192 × 8) | 648.6 | — |
| Peregrine Q8_0 tile `i8mm`, 1 thread (8 × 8192 × 1) | 33.2 | — |
| Peregrine packed `fpack::gemm` F32, 1 thread (2048 × 8192 × 16 rows) | ~50.5 | ~101 |
| Accelerate `cblas_sgemm` FP32, `M=512` (2048 × 8192) | 765.9 | 1,531.7 |
| Raw M4 SME2 `SMOPA` s8 (theoretical roof, register-resident) | ~4,023 | — |
| Raw M4 SME2 `FMOPA` f32 (roof) | ~251 | ~503 |
| Raw M4 SME2 `FMLA` f32 vg1x4 (roof) | ~1,006 | ~2,012 |

- **Accelerate is real and fast on M4.** Its FP32 `sgemm` reaches ~1.53 TFLOP/s at `M=512`
  on the 2048 × 8192 shape — roughly 15× Peregrine's packed FP32 path (~50 GMAC/s ≈
  100 GFLOP/s) and ~3× the single-instruction `FMOPA` roof measured here. That is consistent with
  Apple's engine sustaining several `FMOPA`-class operations per cycle across ZA tiles, while the
  hand-written `FMOPA` loop measures one ZA slice. For FP32-heavy encoder layers, opting into
  Accelerate is a genuine speedup; it remains off by default (ADR 0002 / ADR 0009).
- **Int8 has large headroom.** Peregrine's best quantized kernel (Q4_K 8-bit form, `smmla`,
  4 workers) reaches ~650 GMAC/s, about one sixth of the raw `SMOPA` roof (~4,000 GMAC/s).
  The gap is dominated by form unpacking, activation quantisation and cache traffic, not by the
  `smmla` instruction itself. A future SME2 kernel track (M01) should target that gap, not
  Accelerate FP32.
- **Scaling is real on the P-cores.** The 4-worker `neonbench table` reaches ~4× the 1-thread
  Q4_K exact rate (408 vs ~103 GMAC/s) and ~4× the 1-thread form rate (650 vs ~160 GMAC/s).
  The naive 4-thread `fpbench` wrapper is *slower* than 1 thread because each worker re-packs its
  own 2048 × 8192 weights; it must not be read as an engine scaling result.
- **No default-build impact and no accuracy regression.** `npu-accelerate` is a macOS-only opt-in
  feature with no crate dependencies; the wrapper is FP32 and matches the scalar reference to
  `5.7e-6` max absolute error / cosine 1.0. No `.golden` file was touched.

## 6. Reproduction commands (all synchronous)

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cargo fmt --check
cargo xclippy
cargo test --release -p peregrine-npu --features npu-accelerate
cargo hack --each-feature check -p peregrine-npu
cargo deny check
git diff --name-status -- '*.golden'

PEREGRINE_ISA=neon-i8mm cargo run --release -p peregrine-bench --example neonbench -- 8192 512 100
PEREGRINE_ISA=neon-i8mm cargo run --release -p peregrine-bench --example neonbench -- table 8 5 4 both
PEREGRINE_ISA=neon-i8mm cargo run --release -p peregrine-bench --example fpbench

clang -O3 -arch arm64 -march=armv9-a+sme2 -o /tmp/m4_sme2_bench /tmp/m4_sme2_bench.c
/tmp/m4_sme2_bench
rm -f /tmp/m4_sme2_bench /tmp/m4_sme2_bench.c /tmp/m4_sme2_bench.log
```

## 7. End-to-End Prefill A/B (N04)

`AccelerateLlamaPrefill` dequantises a synthetic dense Llama F16 file once at
construction, then runs Q/K/V/O, gate/up/down and both attention GEMMs through
`AccelerateDevice::sgemm_nt` / `sgemm_nn` (one call for the whole chunk). The
model shape is `d_model = 1024, n_layers = 8, n_heads = 16, n_kv_heads = 4,
n_ff = 2816`, written at test time by the shared synthetic GGUF builder. The
engine prefills with its normal chunking (64 rows with no other slot decoding);
CPU decode of 8 tokens follows the same K/V cache in every cell.

TTFT is measured from `Engine::admit` to the first emitted token, i.e. all the
prefill chunks plus the first decode step; prompt tok/s = `prompt_len / TTFT`.
Three runs per cell, median reported. The Accelerate column is a single
`Arc<AccelerateLlamaPrefill>` attached to a 4-thread engine; BLAS itself is
called from the engine's calling thread.

| prompt | backend | TTFT (ms) | prompt tok/s | speedup vs CPU 1t |
|---:|---|---:|---:|---:|
| 512  | CPU, 1 thread  | 1232.001 | 415.58  | 1.000× |
| 512  | CPU, 4 threads | 389.578  | 1314.24 | 3.162× |
| 512  | CPU, 8 threads | 290.979  | 1759.58 | 4.233× |
| 512  | Accelerate (AMX/SME2) | **205.284** | **2494.11** | **6.001×** |
| 2048 | CPU, 1 thread  | 5900.036 | 347.12  | 1.000× |
| 2048 | CPU, 4 threads | 1908.405 | 1073.15 | 3.091× |
| 2048 | CPU, 8 threads | 1457.031 | 1405.60 | 4.050× |
| 2048 | Accelerate (AMX/SME2) | **1376.705** | **1487.61** | **4.286×** |

Accuracy gates on the same benchmarked shape and the full prompt:

| prompt | `last_hidden` cosine vs CPU | 8 decoded tokens |
|---:|---:|---|
| 512  | 0.999999999872 | identical |
| 2048 | 0.999999999954 | identical |

`last_hidden` is the post-`output_norm` (`result_norm`) row per token, compared
against `Model::forward_marked` with `want_hidden = true`; K/V bytes written
into the shared cache are compared in the small-shape integration test. The
8-token CPU decode after the offloaded prefill is bit-identical to CPU-only
prefill in both cells.

**Reading of the numbers.** The win is largest against one CPU thread (6.0× at
512, 4.3× at 2048). Against all eight logical CPUs the long prompt is close to
parity (1.06×), because the GEMMs are large enough for Peregrine's quantized
workers while Accelerate pays for f32 panels and a scalar softmax/rope path.
The backend is still opt-in (`PEREGRINE_NPU=accelerate`, feature
`npu-accelerate`) and off by default; it never changes the CPU path (ADR 0003).

```sh
cargo test --release -p peregrine-npu --features npu-accelerate \
  --test accelerate_prefill -- --ignored --nocapture
```

The benchmark writes its synthetic GGUF into a per-process temporary directory
and removes it on exit; no file outside `crates/peregrine-npu/` and
`docs/design/` was changed by N04.

## 8. End-to-End Prefill A/B — N05 (Parallel Tiled Attention)

N04's long prompt flattened to 1.06× CPU 8t because the score mask/softmax,
RoPE, RMSNorm and SwiGLU were scalar loops on the engine's calling thread. N05
keeps the same BLAS projections but parallelises the rest in 100 % safe Rust:

- Each query head runs its own `Q_h · K_kv^T` → causal mask + softmax → `P_h ·
  V_kv` chain on one of at most four `std::thread::scope` workers (the M4 has
  four P-cores). `k_ctx`/`v_ctx` are decoded once per KV head and shared
  read-only; workers only write disjoint output slices.
- Scores are tiled at 256 query rows per head, so the `tile × pos_end` panel
  stays L2-resident instead of allocating a `rows × gqa × pos_end` matrix.
- Row-wise RMSNorm, RoPE and SwiGLU are sharded across row chunks once a chunk
  reaches 64 rows; below that the sequential body avoids thread-start cost.

Same shape, same three-run median TTFT, same 8-token CPU decode as section 7.
The CPU cells were re-measured in the N05 run; the N04 cells are the section 7
numbers kept for an apples-to-apples comparison on the same machine.

| prompt | backend | TTFT (ms) | prompt tok/s | speedup vs CPU 1t | speedup vs CPU 8t |
|---:|---|---:|---:|---:|---:|
| 512  | CPU, 1 thread  | 1232.947 | 415.27  | 1.000× | — |
| 512  | CPU, 4 threads | 350.800  | 1459.52 | 3.513× | — |
| 512  | CPU, 8 threads | 281.305  | 1820.09 | 4.382× | 1.000× |
| 512  | N04 Accelerate | 205.284  | 2494.11 | 6.001× | 1.371× |
| 512  | N05 Accelerate | **178.376** | **2870.34** | **6.912×** | **1.577×** |
| 2048 | CPU, 1 thread  | 5884.406 | 348.04  | 1.000× | — |
| 2048 | CPU, 4 threads | 1810.971 | 1130.88 | 3.250× | — |
| 2048 | CPU, 8 threads | 1426.530 | 1435.65 | 4.126× | 1.000× |
| 2048 | N04 Accelerate | 1376.705 | 1487.61 | 4.286× | 1.036× |
| 2048 | N05 Accelerate | **942.926** | **2171.96** | **6.241×** | **1.513×** |

Accuracy gates on the benchmarked shape and the full prompt:

| prompt | N05 `last_hidden` cosine vs CPU | N04 cosine | 8 decoded tokens |
|---:|---:|---:|---|
| 512  | 0.999999999872 | 0.999999999872 | identical (8/8) |
| 2048 | 0.999999999954 | 0.999999999954 | identical (8/8) |

**Reading of the numbers.** Parallel tiled attention removes the N04 long-prompt
collapse: 2048 goes from 1487.61 to 2171.96 prompt tok/s (1.46× over N04) and
from 1.04× to 1.51× against all eight logical CPUs. The short prompt also gains
1.15× over N04 (2870.34 vs 2494.11 tok/s). The win is largest against one CPU
thread (6.9× at 512, 6.2× at 2048). The result is bit-for-bit the same forward:
hidden cosine and token parity are unchanged from N04 to the last printed digit,
so the parallelism is a scheduling change only. The backend remains opt-in
(`--npu accelerate`, feature `npu-accelerate`, wired into `peregrine run` and
`peregrine bench` by N05) and off by default; it never changes the CPU path
(ADR 0003). No `.golden` file was touched.

```sh
cargo test --release -p peregrine-npu --features npu-accelerate \
  --test accelerate_prefill m4_end_to_end_prefill_ab -- --ignored --nocapture
```

The synthetic GGUF is written into a per-process temporary directory and
removed on exit; no file outside `crates/peregrine-npu/`, `crates/peregrine/`,
`crates/peregrine-core/`, `docs/design/` and the two Cargo manifests was changed
by N05.
