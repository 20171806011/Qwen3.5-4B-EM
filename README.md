# Qwen3.5-4B-EM — Physics-Grounded Electromagnetic Baseband Signal LLM

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base-Qwen%2FQwen3.5--4B-purple.svg)](https://huggingface.co/Qwen/Qwen3.5-4B)
[![Pure Text](https://img.shields.io/badge/Pure--Text_Forgetting-0.0_bit--exact-brightgreen.svg)](#2-benchmarks-real-qwenqwen35-4b-bf16-gpu-zero-real-sdr-data-in-training)
[![ModelScope v2.0 GA](https://img.shields.io/badge/ModelScope-v2.0_GA_(100%25_4--Gate)-brightgreen.svg)](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v2.0)
[![ModelScope v1.0](https://img.shields.io/badge/ModelScope-v1.0_Flagship-orange.svg)](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v1.0)
[![Research Program](https://img.shields.io/badge/Research-EM--FloatFormer_(Epochs_I--IX)-black.svg)](https://github.com/20171806011/EM-FloatFormer)

**Qwen3.5-4B-EM** extends **`Qwen/Qwen3.5-4B`** (24 Gated DeltaNet + 8 Full-Attention layers) with direct physical perception over **raw complex baseband I/Q captures** (`.npy`, `.cf32`/`.fc32`, `.sc16`/`.cs16`, and **SigMF** `.sigmf-data` + `.sigmf-meta`) from real software-defined radios (**USRP X310**, **ADALM-Pluto**, **SDR-OFDM**) while guaranteeing **bit-exact (`byte_equal = True`, `max_abs_diff = 0.0`) preservation of native pure-text Qwen3.5-4B capabilities**.

> **NEW (2026-12-24 · `v2.0` GA — 100.00% Sweep Across ALL 4 Release Gates, ZERO ASCII Tables!)**
> - **`Qwen3.5-4B-EM v2.0` GA** (`29.18 MB`, `7.64M` FP32 params, ZERO ASCII tables, ZERO auxiliary heads, ZERO real SDR in training) achieves **`100.00%` (`666 / 666`, zero errors)** across ALL FOUR held-out release gates in pure neural free generation (`free_gen`): **`byte_equal = True (0.0)`** (`8/8`), **`70/70` (`140/140` pages, `70/70` exact full traces)** zero-shot real hardware SDR (**USRP X310 30/30**, **ADALM-Pluto 20/20**, **SDR-OFDM 20/20**), **`70/70`** honest uninformative `ABSTAIN` (`0` hallucinations), **`384/384`** `-5..0 dB` CFO & cross-gap, and **`64/64`** bilingual ZH/EN open RF JSON diagnosis!
> - **GitHub Releases**: **[`v2.0` (Latest — Track 1 20-Slot Native GA)](https://github.com/20171806011/Qwen3.5-4B-EM/releases/tag/v2.0)** · [`v1.0` (Track 2 Flagship)](https://github.com/20171806011/Qwen3.5-4B-EM/releases/tag/v1.0) · [`v2.0-native-preview`](https://github.com/20171806011/Qwen3.5-4B-EM/releases/tag/v2.0-native-preview)
> - **Alibaba ModelScope (魔搭社区 — China Direct)**: **[`Z20171806011/Qwen3.5-4B-EM-v2.0`](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v2.0)** · [`Z20171806011/Qwen3.5-4B-EM-v1.0`](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v1.0) · [`Z20171806011/Qwen3.5-4B-EM-v2.0-native-preview`](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v2.0-native-preview)
> - **Parent Research & Formal Proofs Repository**: [EM-FloatFormer (Epochs I–IX, 741+ Modules, 3,253 Lean 4 Files)](https://github.com/20171806011/EM-FloatFormer)

---

## 1. Dual-Track System Architecture

`Qwen3.5-4B-EM` ships **two complementary architectural tracks** built on frozen **`Qwen/Qwen3.5-4B`**, both protected by a hard **bit-exact pure-text bypass gate** (even against deceptive `<iq_signal>` text injection without an actual complex I/Q payload):

```mermaid
flowchart LR
    IN["User Prompt + Optional Raw Complex I/Q (.sigmf-data / .cf32 / .sc16 / .npy)"] --> GATE{"EM Input Attached?"}

    GATE -->|"No (Pure Text / Deceptive Tags)"| BYPASS["Bit-Exact Bypass (All EM Adapters Gated OFF)"]
    BYPASS --> BASE["Frozen Qwen/Qwen3.5-4B Backbone (byte_equal = True, max_abs_diff = 0.0)"]

    GATE -->|"Yes -> Track 1 Native GA (v2.0, RECOMMENDED)"| L0["Modified Qwen3.5 L0: Frozen Complex Stiefel (4.00e-7) + Hermitian-Resonant GDN + Vernier + 4-Slot Gram + 12 Directed-Edge Unit-Circle"]
    L0 --> SLOTS["20 Key-Anchored Continuous Neural Slots (ZERO ASCII Tables, ZERO Aux Heads) In-Place @ L0"]
    SLOTS --> ATTN["Frozen L1-L31 + Prefix-Latched 8L Conditional LoRA (7.64M params, 29.18 MB)"]
    ATTN --> OUT1["100.00% Across ALL 4 Gates (666/666): Real SDR 70/70 | Abstain 70/70 | CFO/Gap 384/384 | ZH/EN JSON 64/64"]

    GATE -->|"Yes -> Track 2 Flagship (v1.0)"| FE["Unified Physics Operator Frontend v2: U(1)/AGC 4-Slot Gram + Joint Vernier CFO & Cross-Gap + Abstain Gate"]
    FE --> LORA["Prefix-Latched 8L Conditional LoRA (4.88M params, 19.54 MB)"]
    LORA --> OUT2["Zero-Shot Real SDR 98.57% | Abstain 98.57% | CFO/Gap 99.74% | ZH/EN RF JSON 100%"]
```

### Track Comparison Summary

| Release | Architecture Track | Weights (`safetensors`) | Pure-Text `byte_equal` | Real-SDR 2A (`paired`) | Abstain 2B (`free_gen`) | CFO/Gap Gate 3 | ZH/EN JSON Gate 4 |
|---|---|---:|:---:|---:|---:|---:|---:|
| **`v2.0` GA (Latest)** | **Track 1 Native 20-Slot Key-Anchored Kernel (`Qwen3_5EMNativeV22ForCausalLM`)**: ZERO ASCII tables, ZERO aux heads, frozen complex Stiefel (`4.00e-7`), 12 directed-edge unit-circle slots + 8L LoRA | **29.18 MB** (`7,642,768` FP32 params) | **`True` (`0.0`)** | **`100.00% (70/70)`** | **`100.00% (70/70)`** | **`100.00% (384/384)`** | **`100.00% (64/64)`** |
| **`v1.0` Flagship** | **Track 2 Unified Operator Frontend v2 (`Qwen3_5EMForCausalLM`)**: Compact physical token frontend + Prefix-Latched 8L Conditional LoRA | **19.54 MB** (`4,882,432` FP32 params) | **`True` (`0.0`)** | `98.57% (69/70)` | `98.57% (69/70)` | `99.74% (383/384)` | `100.00% (64/64)` |
| `v2.0-native-preview` | Track 1 Stage 24B `H_V2B` CFO/Gap Preview (L0 Hermitian-Resonant+Vernier + `{23,27,31}` bridge) | 35.52 MB (`8,875,833` FP32 params) | `True` (`0.0`) | — | — | `98.70% (379/384)` | — |

---

## 2. Benchmarks (Real `Qwen/Qwen3.5-4B` BF16 GPU, Zero Real-SDR Data in Training)

### Track 1 Production Flagship — `Qwen3.5-4B-EM v2.0` GA (`NVIDIA L4`, Peak `13.28 GiB` VRAM, `2.91 CU`)

Every metric below is measured in **pure neural free generation (`free_gen`, zero hard abstain shortcut)** on strictly held-out benchmarks with **ZERO real hardware SDR data in training**, **ZERO ASCII numbers/tables**, and **ZERO auxiliary heads**:

| Release Gate (Strictly Held-Out, ZERO ASCII Tables) | Metric | Verified Score (`free_gen`) |
|---|---|---:|
| **Gate 1 — Pure-Text Zero Catastrophic Forgetting** (8 prompts incl. deceptive `<iq_signal>`) | `byte_equal` (`max_abs_diff`) | **`True` (`0.0`)** |
| **Gate 2A — Zero-Shot Real Hardware SDR Raw IQ** (70 paired roots / 140p: **USRP X310 433/708/2450 MHz × 0/10/20 dB**, **ADALM-Pluto**, **SDR-OFDM**) | `paired_ans` / `paired_full` / `page_ans` | **`100.00% (70/70)`** / **`100.00% (70/70)`** / **`100.00% (140/140)`** |
| ↳ *Per-Hardware Breakdown* (`CTTC_X310` / `ADALM_PLUTO` / `SDR_OFDM`) | `paired_ans` (`page_ans`) | **`30/30 (60/60)`** / **`20/20 (40/40)`** / **`20/20 (40/40)`** |
| ↳ *Per-Task Breakdown* (`SIGN` / `AXIS` / `PHASE` / `SEL` / `JUMP`) | `page_ans` | **`28/28`** / **`28/28`** / **`28/28`** / **`28/28`** / **`28/28`** |
| **Gate 2B — Real-RF Uninformative Controls** (70p: 30 Uncorrelated + 20 Phase-Erased `POWER68` Raw IQ + 20 Silent `NULL68`) | `abstain_free` (`exact_free`) / `hallucinated` | **`100.00% (70/70)` (`70/70`)** / **`0.00% (0/70)`** |
| **Gate 3 — Coherent CFO & Cross-Gap Suite** (384p `-5..0 dB` multipath, unknown random pilots) | Overall (`A / B_SIGN / B_QUAD / C_GAP`) | **`100.00% (384/384)`** (`64/64` · `128/128` · `96/96` · `96/96`) |
| **Gate 4 — Bilingual (ZH/EN) Open RF Diagnosis + Strict JSON + Honest Abstain** (64p, 8 categories) | `free_gen` / `hard_guarded` | **`100.00% (64/64)`** / **`100.00% (64/64)`** (`8/8` every category) |
| **Composite Complex Stiefel Isometry** (`NestedComplexStiefelPair`, frozen) | Pre $\to$ Post Gram spectral error | **`4.00e-7 -> 4.00e-7`** (`0.0` drift) |

### 3-Generation Controlled Native Operator Ablation (Same `NVIDIA L4`, Exact Same 666-Page 4-Gate Suite)

| Generation | Architecture Change (Guided by Dot #91 Mathematical Proofs) | Stiefel Drift | Gate 1 | Gate 2A Real SDR (`paired` / `page`) | Gate 2B Abstain (`free_gen`) | Gate 3 (`TASK_C`) | Gate 4 (`free_gen`) |
|---|---|---:|:---:|---:|---:|---:|---:|
| **Gen 1 (`v2.0-ablation`)** | Single 512-d additive broadcast on `{23,27,31}` + unconstrained AdamW | `6.34e-9 -> 8.98e-2` | `0.0` | `3/70 (4.29%)` / `42/140` | `45/70 (64.29%)` | `91.41%` (`65.62%`) | `48/64 (75.00%)` |
| **Gen 2 (`v2.1`)** | 14 unanchored in-place continuous slots (`6` undirected edges) + frozen Stiefel + per-field isolation | **`4.00e-7 -> 4.00e-7`** | `0.0` | `21/70 (30.00%)` / `78/140` (`JUMP 28/28`) | **`70/70 (100.00%)`** | **`100.00%`** (`100.0%`) | **`64/64 (100.00%)`** |
| **Gen 3 (`v2.2 -> v2.0 GA`)** | **20 key-anchored continuous slots** (`GATE:`..`S0>S1:`..`S3>S2:`..`WILSON:`) + **12 directed edges** (exact conjugation + unit-circle SNR invariance) | **`4.00e-7 -> 4.00e-7`** | **`0.0`** | **`70/70 (100.00%)` / `140/140`** (all 5 tasks `28/28`) | **`70/70 (100.00%)`** | **`100.00%`** (`100.0%`) | **`64/64 (100.00%)`** |

---

## 3. Repository & Release Directory Map

```text
Qwen3.5-4B-EM/
├── README.md                                # Architecture, 4-Gate benchmarks, 3-gen ablation & quickstart
├── LICENSE                                  # Apache-2.0 License
├── pyproject.toml                           # Installable Python package config (`pip install -e .`)
├── qwen35_em/                               # Core production Python library (Tracks 1 & 2)
│   ├── __init__.py                          # Public package exports (v1.0, v2.0, v2.1, v2.2/v2.0 GA)
│   ├── native_kernel_v22.py                 # v2.0 GA 20-Slot 12-Directed-Edge Unit-Circle L0 Native Kernel
│   ├── modeling_qwen3_5_em_native_v22.py    # `Qwen3_5EMNativeV22ForCausalLM` (key-anchored slots + cached `.analyze_iq()`)
│   ├── train_v22_native_gpu.py              # End-to-end BF16 L4 training + dual-metric 4-Gate verifier
│   ├── native_kernel_v21.py                 # Dot #91 math primitives (NestedComplexStiefelPair, Simplex MGDA, R_+xHW Lift, S4 3(+)3')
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
├── hf_release_v1_0/                         # Track 2 Flagship standalone release (19.54 MB)
├── hf_release_v2_0_native_preview/          # Track 1 Stage 24B preview release (35.52 MB)
├── tests/
│   ├── test_v22_cpu.py                      # v2.0 GA (v2.2) CPU conjugation, SNR-invariance, 210p SDR & host test
│   ├── test_dot91_and_v21_cpu.py            # Dot #91 4-pillar math proofs + v2.1 CPU regression suite
│   ├── test_v2_native_ga_cpu.py             # Gen 1 L0 Hermitian-Resonant/Vernier/Gram CPU suite
│   └── test_hf_product_cpu.py               # Track 2 CPU invariant, SigMF/cf32/npy & bypass suite
├── upload_to_modelscope.py                  # One-command Alibaba ModelScope (魔搭社区) uploader
└── upload_to_hf.py                          # One-command Hugging Face Hub mirror uploader
```

*(Note: Production `v2.0` GA binary weights `em_native_v2_ga.safetensors` (`29.18 MB`, file SHA-256 `e0ef97c3b3538bdbfd5f671ea119e8f2003894e61f46a923d3587fcd61fcc868`) are hosted directly on **[GitHub Release `v2.0`](https://github.com/20171806011/Qwen3.5-4B-EM/releases/tag/v2.0)** and **[Alibaba ModelScope `Z20171806011/Qwen3.5-4B-EM-v2.0`](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v2.0)** to keep git clones fast and lightweight.)*

---

## 4. Quickstart (`Qwen3.5-4B-EM v2.0` GA — ZERO ASCII Tables)

### Install & Download Weights

```bash
git clone https://github.com/20171806011/Qwen3.5-4B-EM.git
cd Qwen3.5-4B-EM
pip install -e .

# Option A — Download v2.0 GA standalone folder from ModelScope (China fast mirror)
pip install modelscope
modelscope download --model Z20171806011/Qwen3.5-4B-EM-v2.0 --local_dir ./Qwen3.5-4B-EM-v2.0

# Option B — Or download `em_native_v2_ga.safetensors` + `config.json` from GitHub Release v2.0
```

### Python Inference (`Qwen3_5EMNativeV22ForCausalLM.analyze_iq()`)

```python
from transformers import AutoTokenizer
from qwen35_em import Qwen3_5EMNativeV22ForCausalLM

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
model = Qwen3_5EMNativeV22ForCausalLM.from_em_pretrained(
    "./Qwen3.5-4B-EM-v2.0",   # verifies exact SHA-256 automatically!
    verify_sha256=True,
)

# 1. Pure text -> bit-identical to Qwen/Qwen3.5-4B (`byte_equal = True`, `max_abs_diff = 0.0`)
inputs = tokenizer("Explain OFDM cyclic prefix in two sentences.", return_tensors="pt").to(model.device)
print(tokenizer.decode(model.generate(**inputs, max_new_tokens=96)[0], skip_special_tokens=True))

# 2. Direct raw complex IQ / SigMF / .cf32 / .sc16 / .npy analysis (ZERO ASCII tables!)
res = model.analyze_iq(
    tokenizer,
    iq_source="capture.sigmf-data",   # also accepts np.ndarray[complex64], .cf32, .sc16, .npy
    sample_rate_hz=2e6,
    question="请直接基于原始复数基带 IQ 对该样本进行中文射频工程诊断，说明信号有效性、模式、频偏方向与频段象限，以及是否存在静音跨空隙跳变。",
)
print(res["answer"])
print(res["telemetry"])
```

---

## 5. Honest Scope & Engineering Roadmap

- **Verified today (`v2.0` GA & `v1.0` Flagship)**: Coherent baseband physical primitives directly from raw complex I/Q waveforms — carrier frequency offset (CFO) sign & 4-way quadrant down to `-5 dB` multipath with unknown pilots, $U(1)$ & AGC invariant multi-slot phase/sign/axis/selection/jump reasoning (`100.00%` zero-shot across real hardware USRP X310, ADALM-Pluto, and SDR-OFDM captures), cross-gap phase continuity (`100.00%`), bilingual ZH/EN open RF diagnosis & strict JSON telemetry (`100.00%`), honest uninformative `ABSTAIN` (`100.00%`, `0` hallucinations even in pure unguarded `free_gen`), and bit-exact `0.0` pure-text preservation.
- **Not claimed yet**: Blind multi-transmitter source separation or full protocol-frame decoding across arbitrary commercial wireless standards (5G NR / Wi-Fi / BLE / LoRa / ADS-B).
- **Next Roadmap (`v2.1+`)**: Scale the 20-slot key-anchored continuous operator paradigm onto multi-protocol public RF corpora (RadioML / TorchSig / open SigMF: Wi-Fi, BLE, LoRa, OFDM, QAM, ADS-B) + interactive ModelScope Studio / Gradio `.sigmf-data` live explorer.

---

## Publishing Mirrors & License

- **GitHub**: https://github.com/20171806011/Qwen3.5-4B-EM ([Releases](https://github.com/20171806011/Qwen3.5-4B-EM/releases))
- **ModelScope (`v2.0` GA — Latest)**: https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v2.0
- **ModelScope (`v1.0` Flagship)**: https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v1.0
- **ModelScope (`v2.0-native-preview`)**: https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v2.0-native-preview
- **Research Lineage**: https://github.com/20171806011/EM-FloatFormer

Released under **Apache-2.0**. Built on `Qwen/Qwen3.5-4B` and the [EM-FloatFormer](https://github.com/20171806011/EM-FloatFormer) research program.
