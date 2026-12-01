# Roadmap

Structure first, then breadth, then speed: breadth is cheap only once the structure is right, and speed
work needs the measurement harness to be trusted. Each item becomes a GitHub issue with the same ID;
estimates are in person-weeks (pw).

Every item keeps the invariants in `ARCHITECTURE.md`: identical tokens and the accuracy gate in
`docs/targets.md`.

## Stage 0: groundwork (~1.5 pw)

| ID | Item | pw |
|---|---|---|
| S0.1 | `EngineOptions`: every `PEREGRINE_*` switch parsed once (env, then CLI), printed at startup, reported in `/metrics` and benchmark JSON, passed down explicitly — done | 0.5 |
| S0.2 | Synthetic test models: tiny random llama, qwen3 and qwen35 (with MTP) GGUFs in every format, checked against the exact reference forward in CI — done | 0.5 |
| S0.3 | Forced kernel tier (`scalar` / `avx2` / `avx512`) through `EngineOptions`; Intel SDE job in CI for the AVX-512, VNNI and GFNI paths — done | 0.25 |
| S0.4 | Measure the `quick` profile against `release` (rebuild time, kernel speed); record the result — done | 0.1 |
| S0.5 | The AVX2-only host (H2) runs the full test suite on every release candidate — done: the release step and the gate are written down in `docs/dev/releasing.md` | 0.1 |
| S0.6 | Presence, frequency and repetition penalties; unknown sampling fields rejected instead of ignored — done | 0.5 |

## Stage 1: structure (~5-6 pw, ADR 0005; to be discussed before starting)

| ID | Item | pw | Needs |
|---|---|---|---|
| S1.1 | `peregrine-kernels`: the kernel table per (format, ISA) chosen once at load, a scalar reference beside every kernel, all SIMD `unsafe` moved here; removes the 14 CPU checks and 9 format branches from model code — done | 1.5 | S0.2, S0.3 |
| S1.2 | `Architecture` interface and shared layer blocks (norm, RoPE, attention, FFN, recurrent, head) in `peregrine-core`; dense and hybrid forwards rewritten as two families in `peregrine-models`; `model.rs` / `hybrid.rs` split — done (ADR 0006) | 2.0 | S1.1 |
| S1.3 | One checked helper that hands workers disjoint row ranges; `unsafe` leaves the model code — done | 0.5 | S1.2 |
| S1.4 | One runtime: `Session` becomes a one-slot `Engine`; one drafter interface for MTP, DSpark and suffix speculation — done (ADR 0007) | 1.5 | S1.2 |
| S1.5 | Features (`arch-*`, `fmt-*`, `mtp`, `dspark`, `littlebit`, `server`), the `peregrine` facade crate with the CLI and server, `cargo hack --each-feature` in CI — done | 0.5 | S1.2 |
| S1.6 | `peregrine-bench` for examples and the harness; stale docs fixed — done | 0.25 | |
| S1.7 | `peregrine tune` and tuning profiles (CPU, version and model hash recorded; mismatch falls back to defaults) — done | 0.5 | S1.1, S0.1 |

Guards on every step: greedy tokens and KL identical; a before/after benchmark for each code move (cross-crate
inlining); small cross-crate helpers marked `#[inline]`.

Exit: identical tokens and KL; synthetic models pass on every kernel tier and feature set; `ARCHITECTURE.md`
matches the code.

## Stage 2: breadth (~6-8 pw)

| ID | Item | pw |
|---|---|---|
| S2.1 | Formats: Q5_K, Q4_0, then IQ4_XS / IQ4_NL, then Q2_K / Q3_K; BF16 in matrix multiplies — done (also MXFP4) | 1.5 |
| S2.2 | Plain Qwen 3.5 (rotation optional); check Llama 3.x and Mistral on real files — done | 1.0 |
| S2.3 | SentencePiece tokenizer; chat templates rendered from the model file's own template — done | 1.0 |
| S2.4 | Gemma 3 (sliding-window attention, its norms) and Phi-4 — done | 1.0 |
| S2.5 | Mixture of experts: qwen3moe, then gpt-oss (MXFP4) — qwen3moe done; gpt-oss synthetic, its harmony template and the harmony reasoning split done, real-file check open | 1.5 |
| S2.6 | Every format on AVX2; AVX-VNNI-256 tier; startup calibration of thread count and spin window — every format has an AVX2 kernel; the VNNI-256 tier is in, its kernels on hold (#77); calibration open (#80) | 1.0 |
| S2.7 | Support table generated from the kernel table and the architecture registry, checked in CI — done | 0.25 |
| S2.8 | ARM NEON/SDOT/i8mm tier — done (`aarch64-neon`, `aarch64-neon-dotprod`, `aarch64-neon-i8mm`, plus Bonsai 2 on NEON, #127–#132, #137, #141) | 2-4 |

Each model is checked against llama.cpp on the same file before it is listed.

## Stage 3: speed and proof (~6-8 pw)

| ID | Item | pw |
|---|---|---|
| S3.1 | Benchmark harness (`benchmarks/`): one script per engine at pinned versions, the four numbers at three contexts, fraction-of-ceiling, raw JSON — done | 1.0 |
| S3.2 | Competitor baselines on H1, H2 and H3 — desktop (H1), bluefin (H2), and Spark ARM (H3) baselines done, incl. the Bonsai 2/PrismML comparisons (#116, #134, #141) and the 2026-11-09 re-measurement — done | 1.0 |
| S3.3 | Task-accuracy gate against the reference engine (GSM8K, HumanEval+, MMLU subset), batch and speculation invariance on 500+ prompts — KL against llama.cpp per model (`docs/targets.md`), task-accuracy gate and 520-prompt batch/speculation invariance passed on all three hosts (bluefin AVX2 #144, desktop AVX-512 #145, Spark ARM #142; `docs/dev/accuracy.md`, `benchmarks/accuracy/`) — done | 1.0 |
| S3.4 | Faster k-quant kernels (repacked row tiles, int8 dot products) — repacked store (#86), AVX2 Q4_K (#88), Q5_0 (#103–#105), AVX-512 Q4_K/Q5_0 (#108, #111), wide Q6_K (#118), wide Q5_K (#133), Q8_0 tiles (#122), Q5_K/Q6_K x86 tiles (S4.9i) — done | 1.5 |
| S3.5 | Batched ternary GEMM toward the int8 compute roof; prompt path (large tiles, chunked Gated DeltaNet scan) — prefill chunk tuning (`PEREGRINE_PREFILL_CHUNK`, #87, #92) and batched ternary GEMM (#138; chunked scan design in `docs/design/s3.5-delta-scan.md`) — done | 1.5 |
| S3.6 | Faster PTQ1_0 for the 27B | 0.5 |
| S3.7 | Long context: split-K attention per length; q8 KV as an opt-in with its own accuracy report — attention split into more tasks at short context (#94), F16-direct register-block attention (#109), query×position prefill tiles (#113), the F16 K/V prefill path (#115) and the AVX-512 attention mix (#121) done; q8 KV open | 1.0 |
| S3.8 | Serving: first token at 10 users, MTP at 2-3 users, server overhead — multi-user attention region (#114) and adaptive spin-wait on busy hosts (#125) — done | 1.0 |
| S3.9 | Build profile A/B (`dist`: fat LTO, one codegen unit, then PGO); thread pinning and first-touch placement — `dist` profile A/B (`docs/dev/build-profiles.md`) and `PEREGRINE_AFFINITY` thread pinning (#139) — done | 0.5 |
| S3.10 | Published report: method, raw data, wins and losses — published benchmark and accuracy report (`docs/benchmark.md`, `docs/dev/accuracy.md`, `benchmarks/results/`) — done | 0.5 |

## Stage 4: embeddings and decision models

Design: [`docs/design/s4-embeddings-decisions.md`](design/s4-embeddings-decisions.md); the decision
models are specified in [`docs/reference/systemone.md`](reference/systemone.md). Embedding models
(`/v1/embeddings`) and decision models: native System One models on `/v1/systemone` (typed `choice`,
`score` and `noul` questions about a state), rerankers and classifier heads, each one forward pass
with no decode.

| ID | Item | pw |
|---|---|---|
| S4.1 | Pooled outputs on causal models; `/v1/embeddings`, `peregrine embed`; Qwen3-Embedding against llama.cpp — done (#158) | 0.5 |
| S4.2 | Benchmark harness modes for embeddings, rerank and System One; competitor baselines (llama.cpp, text-embeddings-inference, fastembed, OpenVINO) on H1 and H2 | 1.0 |
| S4.3 | System One, part 1: `/v1/systemone`, the answer math, the label-logit types on Qwen 3.5 (OpenJev, Lev, Nimble, pplx-decider, H2O Lightning) | 1.5 |
| S4.4 | Bidirectional forward; `gemma-embedding` (EmbeddingGemma) — `Architecture::forward_texts` over whole texts with no KV cache, symmetric sliding-window attention, mean/cls pooling and the `dense_2`/`dense_3` head (#162); EmbeddingGemma 300M checked against llama.cpp v0.9.0 — done | 1.0 |
| S4.5 | WordPiece and SentencePiece-unigram tokenizers — done (#157) | 0.5 |
| S4.6 | `bert` family and the classifier head: MiniLM, bge, e5, bge-m3, bge-reranker; `/v1/classify` — part a, the family (post-norm blocks, absolute positions, token types, biases everywhere, LayerNorm, the exact GELU, cls/mean pooling; WordPiece and the XLM-R unigram vocabulary) with the defined `erf`/`gelu_erf`/`layer_norm` kernels: MiniLM-L6-v2, bge-small-en-v1.5 and bge-m3 checked against llama.cpp v0.9.0 and the fp32 PyTorch reference — done; part b, the head: `cls`/`cls.output` with the file's activation and labels, `Want::Head`, `/v1/rerank` (four routes) and `/v1/classify`, `peregrine rerank`, bge-reranker-v2-m3 and bge-reranker-base checked against llama.cpp v0.9.0 (pair ids identical, document order identical, scores within the measured Q8_0 bound) — done | 1.5 |
| S4.7 | `modern-bert` and labelled classifier heads (guards, routers) — part a, the family: pre-norm blocks with weight-only LayerNorms, fused q/k/v, RoPE with separate local/global bases, alternating 128-token local and global attention, the gated feed-forward (erf GeGLU, tanh GeGLU or SwiGLU), the `modern-bert` GPT-2 pre-tokenizer and cls/mean pooling; gte-modernbert-base and Granite Embedding R2 F16 and Q8_0 checked against llama.cpp v0.9.0, on 200 texts of 16–6976 tokens. Part b, the head: `cls`→erf GELU→`cls.norm`→`cls.output` over the mean (or row 0), served on `/v1/rerank` and `/v1/classify`, with the `[bos] q [eos] [sep] d [eos]` pair; gte-reranker-modernbert-base F16 and Q8_0 on 100 pairs up to 445 tokens, ids identical and F16 order identical — done | 1.0 |
| S4.8 | `nomic-bert`, `jina-bert-v2/v3` — part a, the `nomic-bert` family: token type 0, an embedding LayerNorm with a bias, post-norm blocks with a fused q/k/v, NeoX RoPE at base 1000, the SwiGLU feed-forward, mean pooling and no final norm; nomic-embed-text v1.5 F16 and Q8_0 checked against llama.cpp v0.9.0 on 200 texts of 20–2040 tokens (ids identical; F16 0.9999995 min, Q8_0 0.99830 mean vs the F16 reference, llama.cpp's own Q8_0 0.99830) — done; part b, **jina-bert-v2 done (S4.8c)**: ALiBi attention, the GEGLU pair (separate or fused), the two-residual norm layout and the token-type row; jina-embeddings-v2-base-en F16 and Q8_0 against llama.cpp v0.9.0 on 200 texts of 16–8180 tokens (ids identical; F16 min 0.9999999; Q8_0 vs the F16 reference min 0.9993389 / mean 0.9996382, no further than llama.cpp's own Q8_0 within 1e-4); server and CLI cases, the three tier goldens and the no-allocation pass; part b2, **nomic-bert-moe done (S4.8b)**: the same post-norm graph with a plain GELU feed-forward on the even layers and a mixture of 8 experts (top 2, softmax gating, no renormalisation, GELU experts) on the odd ones, plus the XLM-R unigram tokenizer; nomic-embed-text-v2-moe F16 and Q8_0 against llama.cpp v0.9.0 on 200 texts of 17–511 tokens in 24 languages (ids identical; F16 min 0.9997738 / mean 0.9999977; Q8_0 vs the F16 reference min 0.9625625 / mean 0.9991114, measured below the siblings' bounds because the last MoE layer's top-2 choice near a boundary amplifies the ordinary f32 difference — `docs/reference/nomic-bert-moe.md` records it, and F16 speed is 0.62–0.99× until the 3D expert banks join the float pack); part c, `jina-bert-v3` (RoPE + plain GELU + LoRA adapters), not built — `docs/reference/jina-bert.md` says what it would take | 1.0 |
| S4.9 | State of the art for embeddings and decision models against every engine (OpenVINO, ONNX Runtime, llama.cpp): the plan and its steps S4.9a-l are in [`docs/design/s4.9-sota.md`](design/s4.9-sota.md): token-budget passes with no padding, the batch-invariant float GEMM, the encoder attention strip, state forking for decision models, threading for small work, and the proof run on three machines. S4.9s accounts for the one cell still behind (Qwen3-Embedding 0.6B F16 at one 2 000-token text: 24 % of the pass in the value mix at 19 % of the f32 roof) and fixes it with the same bits: the aarch64 mix now shares each loaded V half across two query rows and keeps both rows' outputs in registers, −39.7 % on the mix, −10.3 % on the one-thread pass, no golden moved; the quiet-host re-read of the cell is owed; S4.9u (2026-11-13) puts the two newest encoder families through the same proof: nomic-embed-text v1.5 and jina-embeddings-v2-base-en against llama.cpp, ONNX Runtime, OpenVINO, fastembed and TEI on bluefin, 16/128/512/2 000 tokens x batch 1/8/32 and the mixed batch, three interleaved rounds, cache off, accuracy beside speed. Peregrine is fastest at equal accuracy in 24 of the 36 cells they add (21 before S4.8b's wider float pass landed and the batch cells were re-read on the merged build), 1.04-1.11x at 512 and 1.07-1.09x at 2 000 for nomic, 1.00-1.06x and 1.01-1.21x for jina, 1.7x on the mixed batch; the 12 behind are the 128-token and 16-token batch cells, where the GEMM is 89-90 % of the pass and MLAS's 128-row path is 12 % faster (180-181 against 202-206 GMAC/s). Jina's scalar ALiBi bias (48.8 -> 37.3 ms of attention) and both families' single-thread bias/residual walks were closed with every vector bit-identical. | 6.0 |
| S4.10 | Several models in one server: `-m` repeated, routed by the request's `model`, one engine per model and one weight pass at a time for the process | 1.0 |
| S4.11 | System One, part 2: Kev (pointer head) and vLLM D3 (non-causal Qwen 3.5) | 1.0 |
| S4.12 | System One, part 3: Laya and Julia-1 on `modern-bert` | 0.5 |
| S4.13 | Generative rerankers (Qwen3-Reranker) on `/v1/rerank` | 0.5 |
| S4.14 | `mistral3` embedders: Nemotron 3.5 Embed 1B and Nemotron 3 Embed 1B (text input), with the Tekken tokenizer | 1.0 |

Each model is checked against llama.cpp on the same file before it is listed; a text's output is
bit-identical alone and in any batch.

Ideas that are not scheduled yet are kept in the [backlog](backlog.md).

## Stage 5: prompt speed on AVX-512

The ik_llama.cpp fork processes prompts about twice as fast as Peregrine on the AVX-512 desktop
([benchmark.md](benchmark.md)). The study and the list of what to build are in
[`docs/design/s5-prefill-avx512.md`](design/s5-prefill-avx512.md).

| ID | Item | pw |
|---|---|---|
| S5.1 | The k-quant prefill kernels on AVX-512: the Q4_K and Q5_0 epilogue per group of rows, a 512-bit Q6_K tile, a write-out that makes a wide pass pay | 2.0 |
| S5.1a | A wide prefill pass when no slot is decoding: the chunk is chosen per pass, 64 wide on both measured tiers | 0.3 |
| S5.1b | The Q4_K and Q6_K kernels at ik_llama.cpp's instruction mix: measured, both are at the core's byte-dot roof (77–81 and 58–61 of 106–117 GMAC/s) and the fork is not ahead | 1.0 |
| S5.2a | Is ik_llama.cpp's fast wide pass exact? No: it requantises each 256-weight row-block onto one 8-bit grid (worst case 0.394 % of the block's largest weight), its `-ub 512` logits differ from `-ub 16` by 0.0011 mean KLD and 97.9 % top-1, and the same conversion done exactly — widen, keep the per-32 scale and the min — measures +0.2 % at 128 rows and +1 % at 512, so nothing was ported. Q5_0's gap to Q4_K is its 32-weight fold; two exact variants measured slower and were withdrawn | 1.5 |
| S5.2 | A 512-bit attention score kernel; thread scaling past 12 threads. Partly answered by S5.2b: the score kernel stays 256-bit (a 16-lane reduction measured 30-70 % slower), and the 24-thread collapse is the pool on a shared host, not a kernel | 1.5 |
| S5.2b | Where a prompt pass spends its time: attention is 8–10 % of a 512-token pass and 35–45 % of a 4096 one (the value mix twice the score stage), the matmul is the stage that stops scaling (7.1× of 12 against attention's 8–9×), and 6–10 % of a pass is on the calling thread. The prefill value mix now mixes two rows per V pass (+5.7 % at 4096, twelve threads, both models; the bits do not move) and runs at 16 % of the f32 roof instead of 13 %. A 512-bit score row stays unbuilt (a 16-lane reduction measured 30–70 % slower) and the 24-thread collapse is the pool, not a kernel | 1.5 |
| S5.2c | The widened f32 tile (the 512-token prompt) takes the same two-row value mix: +2.7–3.3 % at one thread, the mix bucket 0.78–0.86 as long, and no measurable change at six or twelve threads (the bucket is 4–6 % of that pass); the bits do not move. The pass's "6–10 % serial remainder" is named step by step: only the KV write is serial (0.9–1.8 %), the rest is pool work paying one fork–join, and the 13–24 % wait is workers parked by the OS on a shared host (12 385 joins a pass at 4096, 0.17 ms each, 6.3 k parks of 1–5 ms), not imbalance or the spin window. The mix body is at 32–36 % of the f32 roof (39 % of its bucket is the softmax, and the two-row shape is the same-bits ceiling at head_dim 64), so no further body was built | 1.0 |
| S5.3 | The same questions on AVX2 and NEON; ik_llama.cpp measured on bluefin and ARM | 1.0 |
| S5.4 | An opt-in fast prompt mode (`--fast-prompt`, off by default): prompt passes read Q4_K and Q6_K weights re-rounded to 8 bits per 256-weight block, the trade ik_llama.cpp makes by default; decode stays exact; ships with an accuracy report. Design: [`s5.4-fast-prompt.md`](design/s5.4-fast-prompt.md). S5.4a (the kernel, its twin and its table): the resident form runs at 91.9 GMAC/s against the exact kernel's 66.2 at 512 rows, and the codes and scales are identical to the fork's on 1.44 M real weights. S5.4b (the option, the row split, the resident form, the invariance tests and the fast-mode goldens) is built: the form costs 957 MiB on Llama 3.2 1B and is built in 0.52 s, and the first look puts the fast mode at ~1.3× the default's prompt speed at a 512-token chunk. **S5.4d's AVX2 body is built** (§5d): bit-identical to the twin (the width classes 1-512, the code and activation extremes), 37× the twin's 1.6 GMAC/s at 59.7, but 0.77× this tier's *exact* Q4_K kernel (the 8-bit dot needs four instructions per 32 products on AVX2; the 4-bit kernel chains eight deep) and 1.30× its Q6_K kernel, so on bluefin the fast mode is 0.88-0.92 of exact on Llama 3.2 1B and level on Qwen 2.5 0.5B (mostly Q5_0, no form). S5.4d's NEON bodies and S5.4e (the aarch64 dispatch, its cross-tier goldens and the ARM numbers) are built: Llama 3.2 1B is 1.45–2.54× the exact default, Qwen 2.5 0.5B 1.07–1.91×, the fast wide chunk on ARM is 512, and the mode's bits are the same under every cap.  **S5.4f (§5g) makes the format set a property of the tier**: AVX2 takes Q6_K only, AVX-512 keeps Q4_K/Q6_K, aarch64 keeps S5.4e's Q4_K/Q6_K, and a tier with no SIMD body takes none, so on bluefin the mode is now **1.05-1.08× the exact engine on Llama 3.2 1B** (was 0.88-0.92) and 1.00-1.04× on Qwen 2.5 0.5B (one cell level, none below); the 1B's form is 140.2 MiB instead of 957.0, and Q5_0 has a form, its build path and an AVX2 builder (no x86 tier selects it: level on whole blocks, 0.88× at Qwen's 896-wide rows). **S5.4c (the accuracy report and the speed table) is done**, on the AVX-512 desktop: fast against exact is 0.0026-0.0171 nats of mean KL on the five gate models (0.0035 on the 1B, median 0.0025, 96.75 % same top token), the option adds 1.16 % of the 1B's own distance from F16 (two models' share is negative, i.e. not measurable), no task score moves significantly (largest +7.5 points at n = 80, every McNemar p ≥ 0.15), and the prompt speed is 1.18-1.46× the exact default, 0.94-1.01× ik_llama.cpp at its defaults and 0.74-0.94× its `-rtr` path. The design's 0.0015 bound on the 1B is **missed for a calibration reason**: it was taken from the fork's default wide path (`Q8_1`/`Q8_0`, 0.000945 on the same file and corpus), while the `q8_k_r16` arithmetic the form implements is the fork's `-rtr` path and measures 0.003401 against Peregrine's 0.003514; the owner has to re-baseline it or widen the form. **S5.4h (§5h) gives Q5_0 the form on ARM**, where the file that needs it lives: with its NEON multiply (S5.4d) the form is 4.86-4.91× the exact Q5_0 kernel at Qwen 2.5 0.5B's real 896-wide shape and 5.50-5.67× on whole rows, so aarch64's `dotprod`/`i8mm` caps (`neon-dotprod`, `neon-i8mm`) select it and the `neon`/`scalar` caps keep S5.4e's two formats (the twin is no faster than exact). On Qwen the mode goes from 1.09-1.63× exact to **1.72-2.73×**, 99.4 % of the bytes a prompt pass multiplies now take the form, and the 1B guard is level; the form is 385.9 MiB on Qwen (was 102.9) and the 4 096-token cells remain 0.86-0.91× ik_llama.cpp, which streams the file's own compact bytes. **S5.4i (the account against the fork's `-rtr` path, and the per-32 prototype) is measured**: the fast pass's 8-bit kernel is *not* where it loses — in situ it runs at 96.2 GMAC/s (Q4_K) and 103.9 (Q6_K) on Llama 3.2 1B at one thread, against the fork's own `q8_k_r16` at 94.9 (512 activation rows) called through the fork's library, and against a 121 GMAC/s byte-dot roof. At 512 tokens and 12 threads 36 % of the fast pass is not the kernel (barrier wait 10.4 %, the caller's serial steps 13.5 %, attention 9.1 %); at 4096 tokens attention is 38 % of it against 20.5 % of the fork's own (`-fa 0`), i.e. 2.1× the fork's absolute time. The eight cells are now 0.80-0.95× ik's `-rtr` (was 0.74-0.94 in S5.4c's window) and 0.99-1.21× its defaults, with one cell below 1.0 against the defaults (Qwen3 4096/12, 0.99, level). A sixteen-output-row kernel (the fork's `r16` shape) and a 128-row chunk were built and measured and neither ships (+4-6 % and +2-5 % at one thread, -2 to -4 % where the mode is behind). The per-32 form (the fork's default wide path) is a kernel prototype only: **0.61-0.63× the per-256 form's speed**, 1.25 bytes per weight, and a per-weight RMS only 1.39× smaller — a per-32 fast pass would be 0.86× the *exact* engine. The decision between the two arithmetics is the owner's. **S5.4j (§5k/§5l) gives a prompt row of the mode its own attention order on AVX-512** — a written definition (a 16-lane score tree, a 16-key denominator fold, the exact mix formula) implemented twice, bit-identically, with up to four rows sharing each pass over K and V — which makes attention 16.8 % faster at 512 tokens and 12 threads and 3.0 % at 4 096 in situ, i.e. 2-6 % of a pass, and moves the accuracy by nothing measurable (0.003514 → 0.003464 nats, 96.75 → 96.67 % same top token); the mode's bound is re-baselined to 0.0040 (the owner's confirmation pending, so the option stays Experimental). It also takes the pass's non-kernel share apart and makes the pool's spin window follow the measured gap between joins, a prompt pass's being 1-5 ms against a 1 ms configured window (+3.3 % on the fast 512-token 12-thread cell, the exact engine level). The eight cells are 0.82-0.97× ik's `-rtr` and 1.04-1.22× its defaults, 1.26-1.46× the exact engine and 1.58-1.99× llama.cpp. The gap that is left is the fork's int8 dot product in flash attention, which is a different arithmetic **S5.4k (§5m) is the account of the 4 096-token cell and corrects S5.4h's suspect**: the form's matmul runs at the same 204-279 GMAC/s at 512 and 4 096 tokens (80-91 % of its hot-tile rate; the rest is streaming the form, not the activation's preparation and not the chunk, which is within 1 % from 64 to 512), and what grows with the prompt is **attention's O(n²) share — 19.5 → 65.1 % on Qwen and 13.5 → 54.5 % on the 1B at one thread** (scores 35 GMAC/s, mix 18-23, the S4.9s/S4.9t rates). End to end the mode is 1.31-1.75× ik on the 512-token cells, 1.28× on the 1B at 4 096/1, and below 1.0 only at 4 096: Qwen 0.94× at one thread — 20 % faster score and mix kernels would make it 1.04× — Qwen 0.78× at ten and Llama 0.94× at ten, both on a loaded host. ik's aarch64 wide path expands the file's k-quant codes to eight-bit in registers and streams 0.5625/0.8125 bytes per weight; its long-prompt win is its CPU flash attention. **S5.4n (§5n) gives the mode's attention order aarch64 bodies** — three NEON kernels bit-identical to the twins, four rows over one pass of K and V, and the cache read as F16 in registers so the order streams the bytes the exact path streams — and turns the tier on for `neon`, `neon-dotprod` and `neon-i8mm` (never `scalar`): the kernel bench is 1.06-1.18× the exact attention at head width 64 and 1.70-1.76× at 128, a 4 096-token fast pass gains 5.3 % at one thread and 4.2 % at ten, attention's bucket falls 5.8-11.4 %, and the mode's mean KL moves +0.26 % and +0.10 % of itself. The pool's join-gap spin stretch is now taken only below the stall gate (§7 of the S5.6 note). No engine file changed. **S5.4o (§5o) corrects the int8 reading of the 4 096-token gap**: the fork's `-rtr` cells keep f16 K/V and score them with an f32 × f16 kernel, our own `KV=i8` cache costs 7-15 % of the prompt and buys nothing, and the 512-token cells' loss was the pass's own shape — a tail-following dynamic grain, the form's activation fill on the pool and the KV write inside the preparation join take the two 512-token twelve-thread cells from 0.82 to **0.925/0.957** against `-rtr`, with the exact engine +1.6 %, decode and the ten-user cell level and no golden moved. | 3.0 |
| S5.6 | The pool on a contended host: a controlled disturbance (N busy threads pinned to the engine's cores), the account of where the time goes, and two output-neutral mechanisms. A join whose wait dominates its wall now parks every waiter and lets blocks claim ranges from the pool, so a worker the host has descheduled no longer holds the join open; the quiet path keeps the old partition. Measured at ten threads with one disturber: prefill 4 096 181 → 443 tok/s, decode 9.9 → 106, the embedding cell 2.7 → 17.4 texts/s; with four, 235 → 322 and 64 → 92. Design: [`s5.6-pool-contended.md`](design/s5.6-pool-contended.md) | 0.5 |
## Stage 6: tool calling

OpenAI's tool-calling shapes on `/v1/chat/completions`, for the models trained to call tools. The
prompt is the one llama.cpp builds from the model's template, byte for byte. Design:
[`docs/design/s6-tool-calling.md`](design/s6-tool-calling.md).

| ID | Item | pw |
|---|---|---|
| S6.1 | Design | 0.2 |
| S6.2 | The tool module: the `hermes` format (Qwen 2.5) and the `qwen-xml` format (Qwen 3.5 / Bonsai 2), renderers and parsers, fixtures from llama.cpp — done for both in the module; and the `qwen3` format (Qwen 3: the same calls, thinking opened by the model, four published wordings of the template with their two differing rules) (S6.2c) | 1.0 |
| S6.3 | The endpoint: `tools`, `tool_choice`, `tool_calls` in requests and responses, streaming — done for the `hermes` format (Qwen 2.5): 15 of 16 replies identical to llama.cpp's on the same file; and for the `qwen-xml` format (Qwen 3.5, Bonsai 2), thinking on or off: every call identical to llama.cpp's on a Qwen 3.5 file (S6.3b). Chat without tools on these files is rendered by the same renderer in `serve`, and `peregrine run` takes the same prompt from the `qwen35` chat template (S6.3c). Qwen 3 is served too: on a 1.7B file the right tool is called on 11 of 12 requests with thinking off (llama.cpp 11) and 12 of 12 with it on (llama.cpp 11) | 1.0 |
| S6.4 | The `llama3` format — done for Llama 3.2 (its template's exact text): the prompt byte for byte as llama.cpp renders it on 30 fixture requests (and the 4 it refuses refused), one call per reply, `tool_choice` required and named; on the 1B file 15 of 16 replies identical to llama.cpp's, and two calls in one reply give the first call where llama.cpp answers 500. Llama 3.1 / 3.3 wordings (built-in tools) are not recognised yet | 0.5 |
| S6.5 | The `harmony` format (gpt-oss) | 0.5 |
| S6.6a | Constrained decoding: a JSON-schema matcher and a token mask, `response_format` JSON mode and JSON schema — done; the public sequence/any-of/repeat combinators are the base for S6.6b | 1.5 |
| S6.6b | Forcing calls: `tool_choice: "required"` and named choices, built on the S6.6a constraint combinators | 0.5 |
| S6.7 | The `generic` format for templates without a tool section | 0.5 |

## Stage 7: macOS and Windows

Peregrine on the two other desktop systems, to the bar Linux is held to: CI on every PR, a release
archive, an installer, `upgrade`, the server's lifetime commands, goldens. The design is
[`docs/design/s7-platforms.md`](design/s7-platforms.md).

| ID | Item | pw |
|---|---|---|
| S7.1 | macOS on Apple Silicon: release job with a dry run, installer, `upgrade`, performance-core default, synthetic goldens, quickstart — done | 1.0 |
| S7.2 | Windows x86-64 builds and passes the suite in CI — done: `test (windows-x86_64)` on `windows-2025` runs the release-mode suite (every test but the few that need `SIGTERM` or a freshly recorded Windows golden) and a smoke check of the binary, and `ci-ok` requires it | 1.5 |
| S7.3 | Windows lifetime commands, `upgrade`, `install.ps1`, release job — done: `serve --background`, `status`, `stop` and `upgrade` work through a per-user stop file and `OpenProcess`/`GetExitCodeProcess` (the stop falls back to ending the process after the drain timeout), `upgrade` renames the running `.exe` aside and removes it at the next start, `scripts/install.ps1` installs from the zip with a verified hash, `release.yml` builds `peregrine-vX.Y.Z-windows-x86_64.zip` with a static C runtime, and CI runs the installer against the built archive | 1.5 |
| S7.4 | Windows goldens, docs for both systems, a first measurement — done: the synthetic goldens and session fixtures for Windows' scalar, AVX2 and AVX-512 tiers are recorded on `windows-2025` (the AVX-512 set when a native recording drew an AVX-512 runner) and every PR compares the pinned AVX2 set and the macOS set, failing on a missing one instead of skipping; `install.ps1` keeps the user `Path`'s `%VARIABLES%` and its `ExpandString` kind; the first measurements are GitHub-runner numbers (same-CPU pairs are within 0.80-0.95 of Linux), and a native measurement on real Windows hardware is still open | 1.0 |
| S7.5 | A release that ships all four archives — done: v0.3.0 | 0.3 |

## After v0.3.0: what is left

Development stopped at v0.3.0 so the release could carry what was finished; v0.4.0 carried the next
wave of measured work. These are the items that were open then, with what was measured now; each is
a step of its own, none blocks using the release.

**Shipped in v0.4.0**

| Item | Where it stands |
|---|---|
| X01/X03 – AVX-512 `--fast-prompt` | Q5_0 joins Q4_K and Q6_K; the fast value mix reads F16 directly and the denominator is pipelined; new `llama-Q5_0-fast.golden`, no existing golden moved (#280) |
| X04/X05 – fast fills and fusion | parallel zero-allocation `q8_pad` and `size_for_q8_only`/`fill_group_q8_only`, dynamic `par::row_sched` across all nine architectures, fused quant-to-q8 fills and a single-barrier `resid_norm_rows_q8_prefill` (#282, #279) |
| T01–T03 – MoE and residual norms | quant dedup, `MAX_GROUP_JOBS = 32`, `matmul_decode_multi` at two barriers per decode layer (+12–25 % prefill, +15–23 % decode on AVX2), residual-norm fusion on every family (#279) |
| T04/T06/T07 – TTFT and speculation | immediate post-prefill prefix checkpointing, forced-token fast-forward (−66.7 % JSON decode steps), DSpark `f16` drafter KV (−50 % RAM, +2.6 % throughput) (#279) |
| N01–N06 – ADR 0009 / macOS M4 Accelerate | opt-in NPU offload (`peregrine-npu`, `--npu` / `PEREGRINE_NPU`), Apple M4 Accelerate backend (`--features npu-accelerate`) for Llama, Qwen 2, Qwen 3, Gemma 3 and BERT: 1.51–1.58× CPU 8t / 6.2–6.9× CPU 1t; off by default, zero deps in default builds (#281) |
| DFly2 foundation | `Needs::{target_kv, sparse_indices}`, `DraftContext`, `propose_with_ctx`, deterministic `attn::attend_indexed`, opt-in 3D expert repacking (`FORMAT_VERSION` 2 → 3) (#279) |
| v0.4.1 – beat `ik_llama.cpp -rtr` | unpadded short super-block tail in `q8k_gemm`, direct `f32 → KqActs` quantization, 16-lane AVX-512 `swiglu_zmm`, spill-free `FAST_ROWS = 8` fast attention, long-prompt chunk 512: **1.004–1.056×** `-rtr` on Llama 3.2 1B and Qwen3 1.7B (512 & 4096), **0.998×** parity on Qwen 2.5 0.5B 4096, **0.963×** on Qwen 2.5 0.5B 512; zero `.golden` files changed (#284) |

**Speed (the default engine and `--fast-prompt`)**

| Item | Where it stands |
|---|---|
| S5.4q: `--fast-prompt` attention at long prompts | **closed on Llama 3.2 1B and Qwen3 1.7B in v0.4.1 (`3a31acd6`)**: spill-free `FAST_ROWS = 8` fast attention + 512-row long chunks put Llama 3.2 1B at **1.056×** `-rtr` (391.2 vs 370.4 tok/s), Qwen3 1.7B at **1.039×** (256.4 vs 246.8), and Qwen 2.5 0.5B at **0.998×** parity (700.8 vs 702.3) |
| `--fast-prompt` at 512 tokens | v0.4.1 (`3a31acd6`): Llama 3.2 1B (**1.004×**, 547.4 vs 545.1) and Qwen3 1.7B (**1.004×**, 372.1 vs 370.5) now beat `-rtr`; only Qwen 2.5 0.5B remains behind at **0.963×** (1,062.7 vs 1,103.7 tok/s) |
| `--fast-prompt` on ARM, Qwen 2.5 0.5B, one thread | 0.55 (512 tokens) and 0.63 (4 096) of ik_llama.cpp: the matmul at 512, int8 attention at 4 096 (S5.4n); every other ARM cell is at or above 1.0 |
| `--fast-prompt` leaves "Experimental" | needs the owner's accuracy bound (0.0040 proposed), the KL check on thinking prompts, and tool calling measured with the mode on |
| S5.4p: the padded Q5_0 activation layout per model | `kq8::PADDED_Q5_FORM` is process-wide: once one model builds a Q5_0 form with a short last super-block, every model's activations build the padded layout. It never changes a number (a matrix without a form never reads those codes); it costs other models in the same server a little prompt time |
| Embeddings on bluefin (AVX2) | 30 of 36 standings cells at or above 1.0; behind: jina-embeddings-v2 Q8_0's five cells and its F16 128-token batch of 32 (0.993) |
| The float row block (S4.9w) off bluefin | the 2 MiB activation bound is measured on bluefin only; the ARM host (2 MiB L2) and Zen 5 (1 MiB L2) are not |
| Windows | decode 0.80 of Linux on the same CPU (the pool's wait path); a native measurement on real Windows hardware; the AVX-512 fast goldens are not recorded (no AVX-512 runner was drawn) |
| S2.6 step 2: AVX-VNNI-256 kernels | #77, on hold |
| S3.6 | faster PTQ1_0 for the 27B |

**Features**

| Item | Where it stands |
|---|---|
| S6.4 rest: Llama 3.1 / 3.3 tool calling | their templates (built-in tools, `<|eom_id|>`) are not recognised; Llama 3.2's is. With `tool_choice: "none"` a `<|python_tag|>` the model writes reaches the content as text |
| S6.5: the `harmony` tool format (gpt-oss) | not started |
| S6.7: the `generic` tool format | not started; it relies on constrained decoding (S6.6) |
| S4.13: Qwen3-Reranker on `/v1/rerank` | not started |
| S4.11 / S4.12: System One parts 2 and 3 | not started |
| bge-small's GELU | a shorter `erf` would be faster but changes bits; needs a decision |

**Release and infrastructure (the owner's)**

- Code signing: an Authenticode certificate for Windows, an Apple Developer ID and notarisation for
  macOS. Both archives ship unsigned until then (`docs/dev/releasing.md`).
- The `peregrine.rantai.dev/install.ps1` redirect rule in the `rantai.dev` zone.
- A container image publish.
- A cloud x86 machine with 16 GB or more, for the large models' goldens.

## Open decisions

1. ARM in Stage 2, or x86 only for now.
2. MoE (S2.5) in Stage 2, or later.
3. LittleBit: keep behind a feature flag, or remove.
4. H3: which quiet high-end machine produces the published numbers.
