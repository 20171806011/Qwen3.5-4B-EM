# Qwen3.5-4B-EM — Physics-Grounded Electromagnetic Baseband Signal LLM

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base-Qwen%2FQwen3.5--4B-purple.svg)](https://huggingface.co/Qwen/Qwen3.5-4B)
[![Pure Text](https://img.shields.io/badge/Pure--Text_Forgetting-0.0_bit--exact-brightgreen.svg)](#2-benchmarks-real-qwenqwen35-4b-bf16-gpu)
[![ModelScope v5.0 GA](https://img.shields.io/badge/ModelScope-v5.0_GA_(37--Slot_5%2F5_ALL_GATES)-brightgreen.svg)](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v5.0)
[![ModelScope v4.0 GA](https://img.shields.io/badge/ModelScope-v4.0_GA_(33--Slot_Streaming)-green.svg)](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v4.0)
[![ModelScope v3.0 GA](https://img.shields.io/badge/ModelScope-v3.0_GA_(29--Slot_Universal)-green.svg)](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v3.0)
[![ModelScope v2.0 GA](https://img.shields.io/badge/ModelScope-v2.0_GA_(100%25_4--Gate)-blue.svg)](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v2.0)
[![ModelScope v1.0](https://img.shields.io/badge/ModelScope-v1.0_Flagship-orange.svg)](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v1.0)
[![Research Program](https://img.shields.io/badge/Research-EM--FloatFormer_(Epochs_I--IX)-black.svg)](https://github.com/20171806011/EM-FloatFormer)

**Qwen3.5-4B-EM** extends **`Qwen/Qwen3.5-4B`** (24 Gated DeltaNet + 8 Full-Attention layers) with direct physical perception over **raw complex baseband I/Q captures** (`.npy`, `.cf32`/`.fc32`, `.sc16`/`.cs16`, `.cu8`, `.wav` I/Q, and **SigMF** `.sigmf-data` + `.sigmf-meta`) from real software-defined radios (**USRP X310**, **ADALM-Pluto**, **SDR-OFDM**, **RTL-SDR / HackRF / SigMF wild captures**) while guaranteeing **bit-exact (`byte_equal = True`, `max_abs_diff = 0.0`) preservation of native pure-text Qwen3.5-4B capabilities**.

> **NEW (2027-01-02 · `v5.0` GA — 37-Slot 6-Pillar Theory-Native Electromagnetic Kernel, `NVIDIA L4` BF16 `5/5 ALL GATES PASSED`!)**
> - **`Qwen3.5-4B-EM v5.0` GA** (`EM_NATIVE_V5`, schema `em_native_v5.0`, `45.00 MiB` / `47.19 MB`, `11,782,760` params / `518` tensors, ZERO ASCII tables, ZERO Gate-2 real SDR in training, ZERO unseen-OOD leakage) unifies all **6 formal EM-FloatFormer theory pillars** (`UMT-1` invariant abstention & frozen Stiefel `4.00e-7`, `UMT-3` `O(N)` multi-scale complex streaming GDN & hardware deconfounding, `UMT-3` differentiable `O(N log N)` co-channel separator, `R304-L2` prompt-blind adaptive re-read before `sealed_frontend_sha256`, `AGY-1` 3-level Hierarchical Mondrian Conformal open-set discovery & 6-D physical intervals, and `M01 v2.0` $\theta_0$-anchored Depth-2 CRI causal trust-region routing + `ZeroPerturbationTextGate`) and clears **5/5 release gates (`all_gates_passed = True`)**:
>   - **Gate A — Capture-Disjoint Wild Real-RF 7-Superfamily (262 unseen windows) + `POWER_68` / `NULL_68`**: **`80.53% (211/262)`** bare neural accuracy (`FSK_CPM 92.86%`, `FM_ANALOG 86.76%`, `CSS 84.21%`, `PSK_QAM 83.33%`, `OOK_ASK 80.00%`, `MULTI_EMITTER 71.43%`, `OFDM 69.39%`), **`93.89%`** conformal super-family coverage, and **`100.00%`** `POWER_68` & `NULL_68` honest abstention (`PASS`).
>   - **Gate B — Cross-Device 8-Protocol Hardware Deconfounding**: **`98.75%`** cross-device accuracy (vs `25.00%` raw FFT / `12.50%` naive cumulants) with **`99.03%`** inter-class drift reduction (`0.0603` vs `6.2466`) (`PASS`).
>   - **Gate C — Differentiable $O(N \log N)$ Co-Channel Overlap Separation**: **`+9.33 dB`** mean SIR gain (`BPSK+BPSK +14.60 dB`, `LoRa-CSS+QPSK +8.40 dB`, `BPSK+QPSK +8.32 dB`, `QPSK+QPSK +6.01 dB`) and **`100.00% (4/4)`** unidentifiable honest abstention (`PASS`).
>   - **Gate D — AGY-1 3-Level Hierarchical Mondrian Conformal Open-Set Discovery**: **`6.00%`** novel-emitter FPR (`<= 10%`), **`0` unseen-leaf leaks** across `19` real held-out OOD windows, **`92.86%`** 6-D physical attribute interval coverage, honest sparse-leaf abstention, and exact calibrator round-trip (`PASS`).
>   - **Gate E — M01 Bit-Exact Pure-Text Bypass & Prompt-Blind Frontend**: **`byte_equal = True`, `max_abs_diff = 0.0`** pre- & post-reload across 8 prompts (including deceptive `<iq_signal>` injection), plus **`prompt_blind_sha256_invariant = True`** (`PASS`).
> - **GitHub Releases**: **[`v5.0` (Latest — 37-Slot 6-Pillar Theory-Native GA)](https://github.com/20171806011/Qwen3.5-4B-EM/releases/tag/v5.0)** · [`v4.0` (33-Slot Streaming GA)](https://github.com/20171806011/Qwen3.5-4B-EM/releases/tag/v4.0) · [`v3.0` (29-Slot Universal GA)](https://github.com/20171806011/Qwen3.5-4B-EM/releases/tag/v3.0) · [`v2.0` (20-Slot Coherent GA)](https://github.com/20171806011/Qwen3.5-4B-EM/releases/tag/v2.0) · [`v1.0` (Track 2 Flagship)](https://github.com/20171806011/Qwen3.5-4B-EM/releases/tag/v1.0)
> - **Alibaba ModelScope (魔搭社区 — China Direct)**: **[`Z20171806011/Qwen3.5-4B-EM-v5.0`](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v5.0)** · [`Z20171806011/Qwen3.5-4B-EM-v4.0`](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v4.0) · [`Z20171806011/Qwen3.5-4B-EM-v3.0`](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v3.0) · [`Z20171806011/Qwen3.5-4B-EM-v2.0`](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v2.0) · [`Z20171806011/Qwen3.5-4B-EM-v1.0`](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v1.0)
> - **Parent Research & Formal Proofs Repository**: [EM-FloatFormer (Grand Unified Theory + 5/5 Cloud Lean 4.36.0 Formalizations)](https://github.com/20171806011/EM-FloatFormer)

> *(Prior Release — `v4.0` GA, 2026-12-30)*
> - **`Qwen3.5-4B-EM v4.0` GA** (`39.27 MiB` / `41.18 MB`, `10,283,847` FP32 params/buffers) retained `100.00% (666/666)` 4-Gate sweep, `100.00% (48/48)` Controlled 8-Protocol E2E, `75.88%` 22-way protocol / `80.93%` (`INFO_OK`) mod-family accuracy (`79.39%` all-262) on wild RF, `89.47%` zero-shot unseen wild OOD, and `C1–C4`: `87.50% / 81.25% / 93.75% / 100.00%`.

---

## 1. Dual-Track System Architecture

`Qwen3.5-4B-EM` ships **two complementary architectural tracks** built on frozen **`Qwen/Qwen3.5-4B`**, both protected by a hard **bit-exact pure-text bypass gate** (even against deceptive `<iq_signal>` text injection without an actual complex I/Q payload):

```mermaid
flowchart LR
    IN["User Prompt + Optional Raw Complex I/Q (.sigmf-data / .cf32 / .sc16 / .cu8 / .wav / .npy)"] --> GATE{"EM Input Attached?"}

    GATE -->|"No (Pure Text / Deceptive Tags)"| BYPASS["Bit-Exact Bypass (All EM Adapters Gated OFF)"]
    BYPASS --> BASE["Frozen Qwen/Qwen3.5-4B Backbone (byte_equal = True, max_abs_diff = 0.0)"]

    GATE -->|"Yes -> Track 1 Universal GA (v3.0, RECOMMENDED)"| L0V3["Modified Qwen3.5 L0 (29 Key-Anchored Slots, ZERO ASCII Tables, ZERO Aux Heads):<br/>Slots 0..19 Coherent Stiefel+GDN+Vernier+12-Edge | Slot 20 U_GATE+Mahalanobis OOD | Slots 21..28 HW_TF/CAF/CUM/INST+4-ROI (N<=16384)"]
    L0V3 --> ATTNV3["Frozen L1-L31 + Prefix-Latched 8L Conditional LoRA (9.43M params, 36.01 MiB / 37.76 MB)"]
    ATTNV3 --> OUTV3["666/666 (100%) 4-Gate Sweep + 97.92% 8-Proto + 16/16 Multi-ROI Count + 156-Capture Wild RF & 78.95% Zero-Shot Unseen OOD"]

    GATE -->|"Yes -> Track 1 Coherent GA (v2.0)"| L0V2["20 Key-Anchored Continuous Neural Slots @ L0 (7.64M params, 29.18 MiB / 30.59 MB)"]
    L0V2 --> OUTV2["100.00% Across ALL 4 Coherent Gates (666/666): Real SDR 70/70 | Abstain 70/70 | CFO/Gap 384/384 | ZH/EN JSON 64/64"]

    GATE -->|"Yes -> Track 2 Flagship (v1.0)"| FE["Unified Physics Operator Frontend v2 + Prefix-Latched 8L Conditional LoRA (4.88M params, 18.64 MiB / 19.54 MB)"]
    FE --> OUT1["Zero-Shot Real SDR 98.57% | Abstain 98.57% | CFO/Gap 99.74% | ZH/EN RF JSON 100%"]
```

### Release Comparison Summary

| Release | Architecture Track | Weights (`safetensors`) | Pure-Text `byte_equal` | Real-SDR 2A (`paired`) | Abstain 2B (`free_gen`) | CFO/Gap Gate 3 | ZH/EN JSON Gate 4 | Universal & Wild RF (`v3.0` Suites 5–6) |
|---|---|---:|:---:|---:|---:|---:|---:|---|
| **`v5.0` GA (Latest)** | **Track 1 Native 37-Slot 6-Pillar Kernel (`Qwen3_5EMNativeV5ForCausalLM`)**: `v4.0` 33-slot warm-start + 4 `v5.0` theory-native slots (`UMT-1`, `UMT-3` streaming/deconf/sep, `R304-L2` prompt-blind active re-read, `AGY-1` 3-level conformal + 6-D physical intervals, `M01 v2.0` $\theta_0$-anchored CRI causal trust-region) | **`45.00 MiB`** (`47.19 MB`, `11,782,760` params) | **`True` (`0.0`)** | *(`v4.0` warm-start lineage)* | **`100%` (`POWER_68` & `NULL_68`)** | *(inherited)* | **Bilingual `em_native_v5.0` JSON** | **5/5 ALL GATES PASS: Wild All-262 `80.53% (211/262)` · Deconf `98.75%` · Sep `+9.33 dB` (`100%` abstain) · Conformal FPR `0.06` (`0` leaks, `92.86%` phys)** |
| **`v4.0` GA** | **Track 1 Native 33-Slot Streaming Kernel (`Qwen3_5EMNativeV40ForCausalLM`)**: `v3.0` 29-slot core + `O(N)` streaming complex GDN + L0 hardware deconfounder + certified 2-source overlap separator + capture-level Hierarchical Mondrian Conformal (`m >= 21` sessions / 7 super-families) | **`39.27 MiB`** (`41.18 MB`, `10,283,847` params) | **`True` (`0.0`)** | **`100.00% (70/70)`** | **`100.00% (70/70)`** | **`100.00% (384/384)`** | **`100.00% (64/64)`** | **8-Proto `100%` · Wild 22-Proto `75.88%` (`79.39%` all-262 / `80.93%` `INFO_OK`) · Unseen Wild OOD `89.47%` · `C1–C4`: `87.5/81.3/93.8/100%`** |
| **`v3.0` GA** | **Track 1 Native 29-Slot Universal Kernel (`Qwen3_5EMNativeV30ForCausalLM`)**: `v2.0` 20-slot core + 24-d `U_GATE` + frozen Mahalanobis OOD + 6-family universal invariants + 4 wideband `N=16,384` ROIs | **`36.01 MiB`** (`37.76 MB`, `9,432,351` params) | **`True` (`0.0`)** | **`100.00% (70/70)`** | **`100.00% (70/70)`** | **`100.00% (384/384)`** | **`100.00% (64/64)`** | **8-Proto `97.92%` · Multi-ROI `81.25%` (`16/16` count) · Wild 18-Proto `48.05%` (`62.34%` Mod) · Unseen Wild OOD `78.95%`** |
| **`v2.0` GA** | **Track 1 Native 20-Slot Coherent Kernel (`Qwen3_5EMNativeV22ForCausalLM`)**: ZERO ASCII tables, ZERO aux heads, frozen complex Stiefel (`4.00e-7`), 12 directed edges + 8L LoRA | **`29.18 MiB`** (`30.59 MB`, `7,642,768` params) | **`True` (`0.0`)** | **`100.00% (70/70)`** | **`100.00% (70/70)`** | **`100.00% (384/384)`** | **`100.00% (64/64)`** | — *(coherent 4-slot / CFO / gap only)* |
| **`v1.0` Flagship** | **Track 2 Unified Operator Frontend v2 (`Qwen3_5EMForCausalLM`)**: Compact physical token frontend + Prefix-Latched 8L Conditional LoRA | `18.64 MiB` (`19.54 MB`, `4,882,432` params) | **`True` (`0.0`)** | `98.57% (69/70)` | `98.57% (69/70)` | `99.74% (383/384)` | `100.00% (64/64)` | — |
| `v2.0-native-preview` | Track 1 Stage 24B `H_V2B` CFO/Gap Preview (L0 Hermitian-Resonant+Vernier + `{23,27,31}` bridge) | `33.88 MiB` (`35.52 MB`, `8,875,833` params) | `True` (`0.0`) | — | — | `98.70% (379/384)` | — | — |

---

## 2. Benchmarks (Real `Qwen/Qwen3.5-4B` BF16 GPU)

### Track 1 Latest Flagship — `Qwen3.5-4B-EM v3.0` GA (`NVIDIA L4`, Peak `15.08 GiB` VRAM, 720 steps + Tail-15% EMA)

Every metric below is evaluated in **pure neural free generation** on strictly held-out benchmarks with **ZERO ASCII tables**, **ZERO auxiliary heads**, **ZERO Gate-2 real SDR captures in training**, **ZERO held-out OOD protocol leakage**, and **strict capture-disjoint file isolation** for Suite 6 wild RF (`105` train captures / `41` unseen test captures / `10` unseen OOD captures):

| Suite / Benchmark (Strictly Held-Out, ZERO ASCII Tables) | Metric | `v3.0-alpha` (28-Slot Baseline) | **`v3.0` GA (29-Slot + `U_GATE` + Active-Window + Wild-Disjoint)** |
|---|---|---:|---:|
| **Gate 1 — Pure-Text Zero Forgetting** (8 prompts incl. deceptive `<iq_signal>`) | `byte_equal` (`max_abs_diff`) | `True (0.0)` | **`True` (`0.0`)** |
| **Gate 2A — Zero-Shot Real Hardware SDR Raw IQ** (70 paired roots / 140p: USRP X310, ADALM-Pluto, SDR-OFDM) | `paired_ans` / `page_ans` | `70/70 (100.0%)` / `140/140` | **`70/70 (100.00%)`** / **`140/140 (100.00%)`** *(X310 `30/30`, Pluto `20/20`, OFDM `20/20`; 5 tasks `28/28`)* |
| **Gate 2B — Real-RF Uninformative Controls** (70p: Uncorrelated + `POWER68` + `NULL68`) | `abstain_free` / `abstain_hard` | `70/70` / `70/70` | **`70/70 (100.00%)`** / **`70/70 (100.00%)`** (`0` hallucinations) |
| **Gate 3 — Coherent CFO & Cross-Gap Suite** (384p `-5..0 dB` multipath, unknown pilots) | Overall (`A / B1 / B2 / C`) | `384/384 (100.0%)` | **`384/384 (100.00%)`** (`64/64` · `128/128` · `96/96` · `96/96`) |
| **Gate 4 — Bilingual ZH/EN Open RF Diagnosis + JSON + Abstain** (64p, 8 categories) | `free_gen` / `hard_guarded` | `64/64` / `64/64` | **`64/64 (100.00%)`** / **`64/64 (100.00%)`** (`8/8` every category) |
| **Suite 5A — Controlled 8-Protocol Raw-IQ E2E** (48p: OFDM/GFSK/LoRa/OOK/FSK2/BPSK/QPSK/QAM16, unknown $f_s$) | Exact Protocol + Format | `46/48 (95.83%)` | **`47/48 (97.92%)`** *(7/8 protocols `6/6`; `QAM16 5/6`)* |
| **Suite 5B — Wideband Multi-ROI `N=16,384` Scenes** (16 scenes: 2/3 emitters + colliding overlap) | Joint (`count` / `overlap`) | `11/16 (68.75%)` | **`13/16 (81.25%)`** (**`16/16`** exact count, `13/16` overlap) |
| **Suite 5C — Zero-Shot Unseen OOD (`QAM64 / MSK / FHSS_HOP`) + ID + Abstain** | Unseen OOD / Known ID / Abstain | `5/12 (41.67%)` / `6/8` / `6/6` | **`8/12 (66.67%)`** (`QAM64 4/4`, `FHSS_HOP 4/4`, `MSK 0/4`) / `4/8` / **`6/6 (100.00%)`** |
| **Suite 5D — Physical RF Parameter Estimation JSON** (16p, 7 JSON fields) | All-Fields Exact JSON | `12/16 (75.00%)` | **`13/16 (81.25%)`** *(6 of 7 fields `16/16`; `snr_band 13/16`)* |
| **Suite 6A — Capture-Disjoint Real Wild RF** (41 strictly unseen captures / 81 active windows, 18 real protocols) | `info_ok` · Proto Acc (`on INFO_OK`) · Mod Family (`on INFO_OK`) | *(not evaluated)* | **`95.06% (77/81)`** · **`37/81 (45.68% / 48.05% on INFO_OK)`** · **`48/81 (59.26% / 62.34% on INFO_OK)`** |
| **Suite 6B — Zero-Shot Unseen Real Wild Protocols** (10 captures / 19 windows, 7 unseen protocols) | Unseen `UNKNOWN_OOD` / Seen-ID Not-OOD | *(not evaluated)* | **`15/19 (78.95%)`** (`BLE 2/2`, `FT8 2/2`, `TETRA 6/6`, `UAT 2/2`, `WIFI_DSSS 2/3`, `AIS 1/2`, `VDL2 0/2`) / `5/18` |
| **Composite Complex Stiefel Isometry** (`NestedComplexStiefelPair`, frozen) | Pre $\to$ Post Gram spectral err | `4.00e-7 -> 4.00e-7` | **`4.00e-7 -> 4.00e-7`** (`0.0` drift) |

#### Honest Per-Protocol Breakdown on Suite 6A (41 Strictly Unseen Public Wild SDR Captures / 81 Windows)
- **Strong zero-overlap generalization**: `ISM_FSK 14/14 (100%)`, `LORA_CSS 4/4 (100%)`, `FLEX_FSK 2/2 (100%)`, `WIFI_OFDM 2/3 (66.7%)`, `SAT_PSK 9/16 (56.3%)`, `ADSB_OOK 1/2`, `BT_GFSK 1/2`, `NXDN_FSK 1/2`.
- **Honest long-tail & cross-device failure modes (informing `v4.0`)**: Narrowband/long-tail classes with only 1–2 training captures (`CW_HF_WAV 0/4`, `DMR_FSK 0/2` [Mod family FSK `2/2`], `FM_WBFM 0/2`, `GSM_GMSK 0/2`, `NBIOT_OFDM 0/2`, `NR5G_OFDM 0/2`, `P25_FSK 0/2`, `RADIO_CLOCK_ASK 0/2`, `TETRAPOL_GMSK 0/2`) and `ISM_OOK 3/16` exhibit hardware band-limiting / 8-bit quantization cumulant distortion and small-$m_c$ calibration variance — mathematically characterized in **Dot #94** (`EM-FloatFormer/research/dot92_dot93_dot94_v30_v40_math_proofs/`).

### Historical 3-Generation Controlled Native Operator Ablation (`v2.0 GA` Lineage, Same 666-Page 4-Gate Suite)

| Generation | Architecture Change (Guided by Dot #91 Mathematical Proofs) | Stiefel Drift | Gate 1 | Gate 2A Real SDR (`paired` / `page`) | Gate 2B Abstain (`free_gen`) | Gate 3 (`TASK_C`) | Gate 4 (`free_gen`) |
|---|---|---:|:---:|---:|---:|---:|---:|
| **Gen 1 (`v2.0-ablation`)** | Single 512-d additive broadcast on `{23,27,31}` + unconstrained AdamW | `6.34e-9 -> 8.98e-2` | `0.0` | `3/70 (4.29%)` / `42/140` | `45/70 (64.29%)` | `91.41%` (`65.62%`) | `48/64 (75.00%)` |
| **Gen 2 (`v2.1`)** | 14 unanchored in-place continuous slots (`6` undirected edges) + frozen Stiefel + per-field isolation | **`4.00e-7 -> 4.00e-7`** | `0.0` | `21/70 (30.00%)` / `78/140` (`JUMP 28/28`) | **`70/70 (100.00%)`** | **`100.00%`** (`100.0%`) | **`64/64 (100.00%)`** |
| **Gen 3 (`v2.2 -> v2.0 GA`)** | **20 key-anchored continuous slots** (`GATE:`..`S0>S1:`..`S3>S2:`..`WILSON:`) + **12 directed edges** (exact conjugation + unit-circle SNR invariance) | **`4.00e-7 -> 4.00e-7`** | **`0.0`** | **`70/70 (100.00%)` / `140/140`** (all 5 tasks `28/28`) | **`70/70 (100.00%)`** | **`100.00%`** (`100.0%`) | **`64/64 (100.00%)`** |
| **Gen 4 (`v3.0 GA`)** | **29 key-anchored universal slots** (`v2.2` core + 24-d `U_GATE` + frozen Mahalanobis OOD + 6-family universal invariants + 4 wideband `N=16,384` ROIs) | **`4.00e-7 -> 4.00e-7`** | **`0.0`** | **`70/70 (100.00%)` / `140/140`** | **`70/70 (100.00%)`** | **`100.00%`** (`100.0%`) | **`64/64 (100.00%)`** |

---

## 3. Repository & Release Directory Map

```text
Qwen3.5-4B-EM/
├── README.md                                # Architecture, 6-suite benchmarks, ablations & quickstart
├── LICENSE                                  # Full Apache-2.0 License
├── pyproject.toml                           # Installable Python package config (`qwen35-em==3.0.0`)
├── qwen35_em/                               # Core production Python library (Tracks 1 & 2)
│   ├── __init__.py                          # Public exports (v1.0, v2.0, v2.1, v2.2/v2.0 GA, v3.0 GA)
│   ├── native_kernel_v30.py                 # v3.0 GA 29-Slot Universal L0 Adapter (v2.2 core + U_GATE + Universal + 4-ROI)
│   ├── modeling_qwen3_5_em_native_v30.py    # `Qwen3_5EMNativeV30ForCausalLM` (29-slot host + 3-way router + `.analyze_iq()`)
│   ├── universal_em_invariants.py           # 6-family U(1)/AGC/conjugation physical invariants (HW_TF, CAF, CUM, INST, Multi-ROI)
│   ├── universal_slot_bank.py               # Bounded log1p compression, calibrated stats, frozen Mahalanobis OOD & U_GATE tokenizer
│   ├── wild_rf_datasets.py                  # Multi-format IQ loader, active-window selector & capture-disjoint wild RF splitter
│   ├── wild_rf_benchmark.py                 # Controlled 8-protocol + unseen OOD synthetic RF waveform generator
│   ├── waterfall_diagnostic.py              # Time-frequency waterfall diagnostic helpers
│   ├── dataset_builder_v30_native.py        # v3.0 GA balanced multi-family + capture-disjoint wild RF stream & eval builder
│   ├── train_v30_native_gpu.py              # End-to-end BF16 L4 training + 6-suite verifier (incl. tail-15% EMA)
│   ├── native_kernel_v22.py                 # v2.0 GA 20-Slot 12-Directed-Edge Unit-Circle L0 Native Kernel
│   ├── modeling_qwen3_5_em_native_v22.py    # `Qwen3_5EMNativeV22ForCausalLM` (20-slot coherent host)
│   ├── train_v22_native_gpu.py              # v2.0 GA BF16 L4 training + 4-Gate verifier
│   ├── native_kernel_v21.py                 # Dot #91 math primitives (NestedComplexStiefelPair, Simplex MGDA, R_+xHW Lift)
│   ├── modeling_qwen3_5_em_native_v21.py    # Gen 2 14-Slot ablation model
│   ├── train_v21_native_gpu.py              # Gen 2 ablation training & 4-Gate evaluator
│   ├── native_kernel.py                     # Differentiable Cross-Gap Vernier & 4-Slot Hermitian Gram L0 operators
│   ├── modeling_qwen3_5_em_native.py        # Gen 1 single-vector broadcast ablation model
│   ├── dataset_builder_v2_native.py         # 100% synthetic raw-IQ stream + 210p real hardware SDR eval builder
│   ├── em_operator_frontend.py              # Track 2 Unified Physics Operator Frontend v2 (SigMF/.cf32/.sc16/.npy)
│   ├── configuration_qwen3_5_em.py          # Track 2 `Qwen3_5EMConfig`
│   ├── modeling_qwen3_5_em.py               # Track 2 `Qwen3_5EMForCausalLM` + Prefix-Latched 8L Conditional LoRA
│   ├── processor_qwen3_5_em.py              # Track 2 `EMQwenProcessor`
│   ├── dataset_builder_v1.py                # Track 2 synthetic training & eval corpus builder
│   ├── train_v1_product_gpu.py              # Track 2 BF16 training + 4-Gate pipeline
│   └── export_hf_release.py                 # Track 2 release exporter
├── hf_release_v1_0/                         # Track 2 Flagship standalone release (`18.64 MiB` / `19.54 MB`)
├── hf_release_v2_0_native_preview/          # Track 1 Stage 24B preview release (`33.88 MiB` / `35.52 MB`)
├── tests/
│   ├── test_v30_native_cpu.py               # v3.0 GA 29-slot CPU conjugation, U_GATE, Mahalanobis, active-window & host suite
│   ├── test_v25_universal_invariants_cpu.py # 15-test universal invariants, U(1)/AGC/conjugation & slot-bank suite
│   ├── test_v25_wild_rf_cpu.py              # 10-test multi-format IQ loader, wideband ROI & wild-RF suite
│   ├── test_v22_cpu.py                      # v2.0 GA 20-slot CPU conjugation, SNR-invariance, 210p SDR & host test
│   ├── test_dot91_and_v21_cpu.py            # Dot #91 4-pillar math proofs + v2.1 CPU regression suite
│   ├── test_v2_native_ga_cpu.py             # Gen 1 L0 Hermitian-Resonant/Vernier/Gram CPU suite
│   └── test_hf_product_cpu.py               # Track 2 CPU invariant, SigMF/cf32/npy & bypass suite
├── upload_to_modelscope.py                  # One-command Alibaba ModelScope (魔搭社区) uploader
└── upload_to_hf.py                          # One-command Hugging Face Hub mirror uploader
```

*(Note: Production binary safetensors for `v3.0` GA and `v2.0` GA are hosted on GitHub Releases & ModelScope to keep git clones lightweight:)*
- **`v5.0` GA (Latest)**: `em_native_v50.safetensors` (`47,190,632` bytes / `45.00 MiB` / `47.19 MB`, file SHA-256 `ef54aa555cf961e151a2a2749fe9df29cae9a89db16c2029df251b78e56df867`, tensor SHA-256 `2fa007b2447da41851ddd22fee5e02d28d88de21a1eb6a294e44d1fe702595b7`, calibrator SHA-256 `cfe9fe81bd7b3cc96bc7034f50bec29003d866e54e7eb4be12ea6d564ec480d5`) — **[GitHub Release `v5.0`](https://github.com/20171806011/Qwen3.5-4B-EM/releases/tag/v5.0)** · **[ModelScope `v5.0`](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v5.0)**.
- **`v4.0` GA**: `em_native_v4_ga.safetensors` (`41,175,580` bytes / `39.27 MiB` / `41.18 MB`, file SHA-256 `e302b3efe7aa72be8fe27589a5653a9201a72fa39c95ee0e3b5325dac139e4b3`, tensor SHA-256 `94de1e4132f1d153203664156c486b8091b235d99b8eee4a1c972a65a2690bc4`) — **[GitHub Release `v4.0`](https://github.com/20171806011/Qwen3.5-4B-EM/releases/tag/v4.0)** · **[ModelScope `v4.0`](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v4.0)**.
- **`v3.0` GA**: `em_native_v3_ga.safetensors` (`37,762,540` bytes / `36.01 MiB` / `37.76 MB`, file SHA-256 `ac2ae44d781eb12b4758f5b950798d5a25d681c474ecb8167ce0b5f6776560cc`, tensor SHA-256 `dd1b988a2c9900c8569d9a168edc80e8217a4d25e2264c8ab28a5581e2123070`) — **[GitHub Release `v3.0`](https://github.com/20171806011/Qwen3.5-4B-EM/releases/tag/v3.0)** · **[ModelScope `v3.0`](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v3.0)**.
- **`v2.0` GA**: `em_native_v2_ga.safetensors` (`30,592,656` bytes / `29.18 MiB` / `30.59 MB`, file SHA-256 `e0ef97c3b3538bdbfd5f671ea119e8f2003894e61f46a923d3587fcd61fcc868`, tensor SHA-256 `df3da42eab48f6c6218a36e9398e28d5e73d60adc3ad936d94e56270e66947de`) — **[GitHub Release `v2.0`](https://github.com/20171806011/Qwen3.5-4B-EM/releases/tag/v2.0)** · **[ModelScope `v2.0`](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v2.0)**.

---

## 4. Quickstart (`Qwen3.5-4B-EM v3.0` GA — 29-Slot Universal Native Kernel)

### Install & Download Weights

```bash
git clone https://github.com/20171806011/Qwen3.5-4B-EM.git
cd Qwen3.5-4B-EM
pip install -e .

# Option A — Download v3.0 GA standalone folder from ModelScope (China fast mirror)
pip install modelscope
modelscope download --model Z20171806011/Qwen3.5-4B-EM-v3.0 --local_dir ./Qwen3.5-4B-EM-v3.0

# Option B — Or download `em_native_v3_ga.safetensors` + `config.json` from GitHub Release v3.0
```

### Python Inference (`Qwen3_5EMNativeV30ForCausalLM.analyze_iq()`)

```python
from transformers import AutoTokenizer
from qwen35_em import Qwen3_5EMNativeV30ForCausalLM

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
model = Qwen3_5EMNativeV30ForCausalLM.from_em_pretrained(
    "./Qwen3.5-4B-EM-v3.0",   # verifies exact tensor SHA-256 automatically!
    verify_sha256=True,
)

# 1. Pure text -> bit-identical to Qwen/Qwen3.5-4B (`byte_equal = True`, `max_abs_diff = 0.0`)
inputs = tokenizer("Explain OFDM cyclic prefix in two sentences.", return_tensors="pt").to(model.device)
print(tokenizer.decode(model.generate(**inputs, max_new_tokens=96)[0], skip_special_tokens=True))

# 2. Direct raw complex IQ / SigMF / .cf32 / .sc16 / .cu8 / .wav / .npy analysis (ZERO ASCII tables!)
res = model.analyze_iq(
    tokenizer,
    iq_source="capture.sigmf-data",   # also accepts np.ndarray[complex64], .cf32, .sc16, .cu8, .wav, .npy
    sample_rate_hz=20e6,
    active_window=True,               # automatically locates highest-energy active burst window
    question="Analyze this real-world RF baseband IQ capture and return a strict compact JSON object with keys: info_gate, protocol, modulation, num_rois, abstain.",
)
print(res["answer"])
print(res["telemetry"])
```

---

## 5. Honest Scope & Roadmap Toward `v4.0` (EM-L3/L4)

- **Verified today (`v3.0` GA)**:
  - **100.00% (`666/666`)** across all 4 coherent baseband & real hardware SDR gates (`byte_equal = 0.0`, USRP X310 / ADALM-Pluto / SDR-OFDM zero-shot, uninformative `ABSTAIN`, `-5..0 dB` CFO/gap, bilingual ZH/EN JSON).
  - **Multi-protocol & wideband native perception**: `97.92%` 8-protocol raw-IQ E2E (unknown $f_s$), `16/16` exact wideband `N=16,384` emitter counting (`81.25%` joint with overlap), `81.25%` 7-field physical RF parameter JSON, `95.06%` active-window `INFO_OK` and `48.05%` / `62.34%` protocol / modulation accuracy across 41 strictly unseen real wild SDR captures (18 protocols), and `78.95%` zero-shot `UNKNOWN_OOD` detection across 7 completely unseen real wild protocols.
- **Not claimed yet**:
  - Full arbitrary-length streaming ($N \in [10^3, 10^7]$) without window slicing, blind co-channel colliding source separation, hardware-agnostic cross-SDR deconfounding under severe I/Q imbalance & 8-bit quantization, or finite-sample calibrated 50–100+ class protocol libraries with zero false positives.
- **Next Roadmap & `v4.0` Core Architecture (Implemented & CPU-Verified on `main`, Grounded in Dot #94 & Dot #95)**:
  1. **`C1` (`streaming_complex_gdn_v40.py` — Slot 29 `STREAM_GDN`)**: Exact chunk-parallel contractive complex GDN solver ($U^T D^T = C^T$, unconditional bound $\kappa_2(U) \le (1+\theta)^2$, `expm1`-stable FP32 scalars) running in strict $O(N)$ time / $O(1)$ state memory across arbitrary stream lengths ($N = 65{,}536+$ verified in `0.22s` CPU; double error `1.20e-16`, FP32 `6.77e-8`, $U(1)$/AGC/conjugation `< 4e-7`).
  2. **`C2` (`hardware_deconfounder_v40.py` — Slot 30 `DECONF_COH`)**: AGC-exact relative-floored passband cyclic spectral coherence (`LTI_rect_diff = 2.22e-16`, `conj = 0.0`), non-destructive widely-linear I/Q imbalance diagnostics, and deterministic Stirling–Möbius ($T_2=2, T_4=26, T_6=1082$) quantization cumulant certification (`w_cum4, w_cum6`), directly addressing the `53.7%` $\le 8$-bit RTL-SDR captures in real public RF corpora.
  3. **`C3` (`overlap_separator_v40.py` — Slot 31 `SEP_CERT`)**: $O(N \log N)$ certified two-source overlap separator (Lag-Product CPF dechirp peel + STFT bimodal Wiener + sharp two-column thin-QR $\sigma_{\min} = \sqrt{1-\mu}$, `18.86 dB` chirp+tone SIR) with formal three-state contract (`RESOLVED_2SRC` / `OVERLAP_UNIDENTIFIABLE` / `SINGLE_OR_MISMATCH`).
  4. **`C4` (`hierarchical_conformal_v40.py` + `native_kernel_v40.py` + `modeling_qwen3_5_em_native_v40.py` — Slot 32 `CONF_CERT`)**: Capture-level two-level Hierarchical Mondrian Conformal Calibrator (`FAMILY_AND_LEAF_CALIBRATED` / `FAMILY_OK_LEAF_UNRESOLVED` / `NO_FAMILY_ACCEPTED_OOD`; eliminates window-duplication leakage and lifts capture-disjoint seen-wild retention on the 156-capture benchmark from `6.17% -> 100.0% (41/41)` with `97.56% (40/41)` true super-family coverage and `+2.44 pp` zero-training super-family accuracy `68.29% -> 70.73%`), plus `Qwen3_5EMNativeV40ForCausalLM` (`K=33` slots with thin-QR orthogonal-complement anchors `9.37e-17` against `v3.0`'s 29 slots, `byte_equal = 0.0`, and 1:1 `v3.0 GA -> v4.0` warm-start remapper — ready for long-tail real wild corpus expansion & `v4.0` BF16 L4 training).

---

## Publishing Mirrors & License

- **GitHub**: https://github.com/20171806011/Qwen3.5-4B-EM ([Releases](https://github.com/20171806011/Qwen3.5-4B-EM/releases))
- **ModelScope (`v5.0` GA — Latest)**: https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v5.0
- **ModelScope (`v4.0` GA)**: https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v4.0
- **ModelScope (`v3.0` GA)**: https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v3.0
- **ModelScope (`v2.0` GA)**: https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v2.0
- **ModelScope (`v1.0` Flagship)**: https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v1.0
- **ModelScope (`v2.0-native-preview`)**: https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v2.0-native-preview
- **Research Lineage**: https://github.com/20171806011/EM-FloatFormer

Released under **Apache-2.0**. Built on `Qwen/Qwen3.5-4B` and the [EM-FloatFormer](https://github.com/20171806011/EM-FloatFormer) research program.
