# Qwen3.5-4B-EM — Physics-Grounded Electromagnetic Baseband Signal LLM

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base-Qwen%2FQwen3.5--4B-purple.svg)](https://huggingface.co/Qwen/Qwen3.5-4B)
[![Pure Text](https://img.shields.io/badge/Pure--Text_Forgetting-0.0_bit--exact-brightgreen.svg)](#benchmarks)
[![ModelScope v1.0](https://img.shields.io/badge/ModelScope-v1.0_Flagship-orange.svg)](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v1.0)
[![ModelScope v2.0](https://img.shields.io/badge/ModelScope-v2.0_Native_Preview-teal.svg)](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v2.0-native-preview)
[![Research Program](https://img.shields.io/badge/Research-EM--FloatFormer_(Epochs_I--IX)-black.svg)](https://github.com/20171806011/EM-FloatFormer)

**Qwen3.5-4B-EM** extends **`Qwen/Qwen3.5-4B`** (24 Gated DeltaNet + 8 Full-Attention layers) with direct physical perception over **raw complex baseband I/Q captures** (`.npy`, `.cf32`/`.fc32`, `.sc16`/`.cs16`, and **SigMF** `.sigmf-data` + `.sigmf-meta`) from real software-defined radios (**USRP X310**, **ADALM-Pluto**, **SDR-OFDM**) while guaranteeing **bit-exact (`byte_equal = True`, `max_abs_diff = 0.0`) preservation of native pure-text Qwen3.5-4B capabilities**.

> **Live Downloads & Mirrors (Updated 2026-12-23)**
> - **GitHub Releases**: [`v1.0` (Latest — Track 2 Flagship)](https://github.com/20171806011/Qwen3.5-4B-EM/releases/tag/v1.0) · [`v2.0-native-preview` (Track 1 Native Kernel)](https://github.com/20171806011/Qwen3.5-4B-EM/releases/tag/v2.0-native-preview)
> - **Alibaba ModelScope (魔搭社区 — China Direct)**: [`Z20171806011/Qwen3.5-4B-EM-v1.0`](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v1.0) · [`Z20171806011/Qwen3.5-4B-EM-v2.0-native-preview`](https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v2.0-native-preview)
> - **Launch Thread (X)**: https://x.com/ZEXU141810/status/2135630058584670236
> - **Parent Research & Formal Proofs Repository**: [EM-FloatFormer (Epochs I–IX, 697+ Modules, 3,211 Lean 4 Files)](https://github.com/20171806011/EM-FloatFormer)

---

## 1. Dual-Track System Architecture

`Qwen3.5-4B-EM` ships **two complementary architectural tracks** built on frozen **`Qwen/Qwen3.5-4B`**, both protected by a hard **bit-exact pure-text bypass gate** (even against deceptive `<iq_signal>` text injection without an actual complex I/Q payload):

```mermaid
flowchart LR
    IN["User Prompt + Optional Raw Complex I/Q (.sigmf-data / .cf32 / .sc16 / .npy)"] --> GATE{"EM Input Attached?"}

    GATE -->|"No (Pure Text / Deceptive Tags)"| BYPASS["Bit-Exact Bypass (All EM Adapters Gated OFF)"]
    BYPASS --> BASE["Frozen Qwen/Qwen3.5-4B Backbone (byte_equal = True, max_abs_diff = 0.0)"]

    GATE -->|"Yes -> Track 2 Flagship (v1.0)"| FE["Unified Physics Operator Frontend v2: U(1)/AGC 4-Slot Gram + Joint Vernier CFO & Cross-Gap + Abstain Gate"]
    FE --> LORA["Prefix-Latched 8L Conditional LoRA (Full-Attn Q/K/V/O + MLP, 4.88M params, 19.54 MB)"]
    LORA --> OUT2["Zero-Shot Real SDR 98.57% | Abstain 98.57% | CFO/Gap 99.74% | ZH/EN RF JSON 100%"]

    GATE -->|"Yes -> Track 1 Native Kernel (v2.0-preview)"| PATCH["Raw 256-Patch Complex IQ Tokenizer (ZERO ASCII Tables)"]
    PATCH --> L0["Modified Qwen3.5 L0: Hermitian-Resonant + Differentiable Cross-Gap Vernier GDN"]
    L0 --> BRIDGE["Frozen L1-L31 Backbone + Conditional {23,27,31} Skip Bridge (8.88M params, 35.52 MB)"]
    BRIDGE --> OUT1["Native Continuous-IQ Free-Gen 98.70% (379/384) | -5 dB CFO 100% | Zero Aux Head at Inference"]
```

### Track Comparison Summary

| Release Folder | Architecture Track | Weights (`safetensors`) | Pure-Text `byte_equal` | Core Engineering & Scientific Role |
|---|---|---:|:---:|---|
| **`hf_release_v1_0/`** | **Track 2 Flagship (`v1.0`)**: Unified Physics Operator Frontend v2 + Prefix-Latched 8L Conditional LoRA | **19.54 MB** (`4,882,432` FP32 params) | **`True` (`0.0`)** | **Production-ready drop-in model**: Zero-shot real hardware SDR `98.57%`, real-RF uninformative `ABSTAIN` `98.57%` (`1.43%` hallucination), `-5..0 dB` CFO/gap `99.74%`, bilingual ZH/EN RF diagnosis + JSON telemetry `100%` |
| **`hf_release_v2_0_native_preview/`** | **Track 1 Native Kernel (`v2.0-native-preview`)**: Modified `L0` Hermitian-Resonant + Differentiable Cross-Gap Vernier GDN + Conditional `{23,27,31}` Skip Bridge | **35.52 MB** (`8,875,833` FP32 params) | **`True` (`0.0`)** | **Zero-ASCII-table native operator kernel**: Injects raw continuous 256-patch complex IQ straight into `Qwen3.5-4B` Layer 0 Gated DeltaNet; **`98.70% (379/384)`** strict free generation (`-5.0 dB = 100%`, unseen CFO band `98.56%`, zero aux head at inference) |

---

## 2. Benchmarks (Real `Qwen/Qwen3.5-4B` BF16 GPU, Zero Real-SDR Data in Training)

### Track 2 Flagship — `Qwen3.5-4B-EM v1.0` (`hf_release_v1_0/`)

| Release Gate (Strictly Held-Out) | Metric | Verified Score |
|---|---|---:|
| **Gate 1 — Pure-Text Zero Catastrophic Forgetting** (8 prompts incl. deceptive `<iq_signal>`) | `byte_equal` (`max_abs_diff`) | **`True` (`0.0`)** |
| **Gate 2A — Zero-Shot Real Hardware SDR RF** (140p / 70 paired roots: **USRP X310 433/708/2450 MHz × 0/10/20 dB**, **ADALM-Pluto**, **SDR-OFDM**) | `paired_ans` / `paired_full` | **`98.57% (69/70)`** / **`97.14% (68/70)`** |
| **Gate 2B — Real-RF Uninformative Controls** (70p: Uncorrelated + Phase-Erased `Power68` + Silent `Null68`) | `exact_abstain` / `hallucinated` | **`98.57% (69/70)`** / **`1.43% (1/70)`** |
| **Gate 3 — Coherent CFO & Cross-Gap Suite** (384p Stage 24A: `-5..0 dB` multipath, unknown random pilots) | Overall (`A / B1 / B2 / C`) | **`99.74% (383/384)`** (`100% / 100% / 100% / 98.96%`) |
| **Gate 4 — Bilingual (ZH/EN) Open RF Diagnosis + JSON Telemetry + Honest Abstain** (64p, 8 categories) | Overall | **`100.00% (64/64)`** (`8/8` every category) |

### Track 1 Native Continuous-IQ Kernel — `Qwen3.5-4B-EM v2.0-native-preview` (`hf_release_v2_0_native_preview/`)

| Task / Slice (Raw 256-Patch Continuous IQ, ZERO ASCII Tables, ZERO Aux Head at Inference) | Strict Free-Gen Exact | Paired Root Exact |
|---|---:|---:|
| **Overall (384 held-out pages)** | **`98.70% (379/384)`** | — |
| `TASK_A_CFO_SIGN` (Same-Gram Opposite-CFO — where 352-tok Gram tables are mathematically capped at 50%) | **`100.00% (64/64)`** | **`100.00% (32/32)`** |
| `TASK_B_CFO_SIGN` (`-5..0 dB` multipath, unknown random pilots) | **`100.00% (128/128)`** | **`100.00% (64/64)`** |
| `TASK_B_CFO_QUAD` (`-5..0 dB` 4-way fine CFO band) | **`98.96% (95/96)`** | **`95.83% (23/24)`** |
| `TASK_C_GAP_PHASE` (0 vs $\pi$ jump across 32–128 silent patches) | **`95.83% (92/96)`** | **`91.67% (44/48)`** |
| Low-SNR Breakdown (`-5.0 dB` / `-2.5 dB` / `0.0 dB`) | **`100%` / `100%` / `98.65%`** | — |
| Unseen CFO Frequency Band Extrapolation | **`98.56% (137/139)`** | — |
| Pure-Text Bypass (`Gate 3`, incl. deceptive `<iq_signal>`) | **`byte_equal = True (0.0)`** | `8/8` |

---

## 3. Repository & Release Directory Map

```text
Qwen3.5-4B-EM/
├── README.md                                # Architecture, benchmarks, quickstart, mirrors & roadmap
├── LICENSE                                  # Apache-2.0 License
├── pyproject.toml                           # Installable Python package config (`pip install -e .`)
├── qwen35_em/                               # Core production Python library
│   ├── __init__.py                          # Public package exports
│   ├── em_operator_frontend.py              # Unified Physics Operator Frontend v2 (U(1)/AGC Gram + Vernier CFO/Gap + SigMF/.cf32/.sc16/.npy)
│   ├── configuration_qwen3_5_em.py          # Hugging Face `Qwen3_5EMConfig`
│   ├── modeling_qwen3_5_em.py               # `Qwen3_5EMForCausalLM` (prefix-latched 8L conditional LoRA, `analyze_iq()`, exact pure-text bypass)
│   ├── processor_qwen3_5_em.py              # `Qwen3_5EMProcessor` (raw I/Q -> physical representation + tokenizer)
│   ├── dataset_builder_v1.py                # Synthetic multi-task baseband training & eval corpus generator (zero real SDR)
│   ├── train_v1_product_gpu.py              # End-to-end BF16 training + 4-Gate verification pipeline
│   └── export_hf_release.py                 # Safetensors + flat `trust_remote_code=True` release exporter & SHA-256 verifier
├── hf_release_v1_0/                         # Ready-to-load Track 2 Flagship release (also on ModelScope & GitHub Release v1.0)
│   ├── em_adapter.safetensors               # 19.54 MB (112 tensors, SHA-256: 77d3dc6a933a26b808fdfa58b9c4ae4c67de0c809eeb3755c69b1b531582430b)
│   ├── config.json                          # HF/ModelScope `auto_map` config
│   ├── release_manifest.json                # Verified metrics & tensor SHA-256 manifest
│   ├── configuration_qwen3_5_em.py          # Standalone flat remote-code config
│   ├── modeling_qwen3_5_em.py               # Standalone flat remote-code model
│   ├── processor_qwen3_5_em.py              # Standalone flat remote-code processor
│   ├── em_operator_frontend.py              # Standalone flat physics operator frontend
│   └── README.md                            # Model Card (v1.0)
├── hf_release_v2_0_native_preview/          # Ready-to-load Track 1 Native Kernel preview (also on ModelScope & GitHub Release v2.0-native-preview)
│   ├── em_native_v2_kernel.safetensors      # 35.52 MB (143 tensors, SHA-256: ea89a86b98c75084f6cb9057c8b9f40aebcc1a72c24c6aeef53fd6ad2dec59ca)
│   ├── config.json                          # Native kernel configuration
│   ├── README.md                            # Model Card (v2.0-native-preview)
│   └── native_kernel_src/                   # Full Stage 24B modified Qwen3.5 L0 GDN & skip-bridge source
│       ├── complex_patch_encoder.py         # Continuous complex IQ patch tokenizer
│       ├── gauge_rotary_gdn.py              # Gauge-covariant rotary Gated DeltaNet primitives
│       ├── hermitian_resonant_gdn.py        # L0 Hermitian-Resonant complex GDN operator
│       ├── hermitian_l24_bridge.py          # Differentiable Cross-Gap Vernier + Conditional {23,27,31} Skip Bridge
│       ├── phase_cache_sidecar.py           # Phase-coherent cache sidecar
│       ├── qwen35_adapter.py                # Real `Qwen/Qwen3.5-4B` L0 GDN surgical adapter
│       └── stage24b_bridge_pilot.py         # Stage 24B training & strict free-gen verifier
├── tests/
│   └── test_hf_product_cpu.py               # Zero-GPU CPU invariant, SigMF/cf32/npy & pure-text bypass regression suite
├── upload_to_modelscope.py                  # One-command Alibaba ModelScope (魔搭社区) uploader
└── upload_to_hf.py                          # One-command Hugging Face Hub mirror uploader
```

---

## 4. Research Lineage (From `EM-FloatFormer` Epochs I–IX to Production Models)

`Qwen3.5-4B-EM` is the direct production engineering culmination of the **[EM-FloatFormer](https://github.com/20171806011/EM-FloatFormer)** research program:

| Lineage Phase | Core Breakthrough / Finding | Direct Impact on `Qwen3.5-4B-EM` |
|---|---|---|
| **Epochs I–V (`P1–P12`, `Stage 1–12`, `LV5`)** | $U(1)$ equivariant receivers, real Pluto/CTTC/SDR-OFDM captures, `C1–C5` Lean 4 obstructions (`139` thms), 5 LV5 causal memory papers | Established $U(1)$/AGC gauge invariants, `POWER_68` / `NULL_68` phase-blind anti-shortcut controls, and exact memory bounds |
| **Epochs VI–VIII (`Stage 13–22`)** | Falsified naive raw-IQ bridges (`Stage 16–17`), isolated upstream `fla#1598` BF16 gradient bug (`Stage 22`), achieved `59/59` grounded-trace dev gate (`P3.7`) | Produced Prefix-Latched 8L Conditional LoRA with bit-exact `0.0` pure-text bypass and IEEE-FP32 GDN training stability |
| **Epoch IX — Stage 23A-v3** | Synthetic-only grounded-trace training generalized **`100% (140/140)` zero-shot** onto 3 real hardware SDR platforms | Proven warm-start foundation for **`v1.0` Flagship** (`98.57%` real SDR + `98.57%` honest abstain) |
| **Epoch IX — Stage 24A Autopsy & 24B (`H_V2B`)** | Diagnosed L31 XOR barren plateau & 32-bin gap aliasing; engineered `L0` Hermitian-Resonant + Vernier GDN + `{23,27,31}` bridge | Shipped as **`v2.0-native-preview`** (`98.70%` strict free-gen with **ZERO ASCII tables**) |

---

## 5. Quickstart

### Option A — Clone from GitHub (Includes Weights & Code)

```bash
git clone https://github.com/20171806011/Qwen3.5-4B-EM.git
cd Qwen3.5-4B-EM
pip install -e .
python tests/test_hf_product_cpu.py
```

### Option B — Download Directly from ModelScope (China Fast Mirror)

```bash
pip install modelscope
modelscope download --model Z20171806011/Qwen3.5-4B-EM-v1.0 --local_dir ./Qwen3.5-4B-EM-v1.0
```

### Python Inference (`v1.0` Flagship)

```python
import numpy as np
from transformers import AutoTokenizer
from qwen35_em import Qwen3_5EMForCausalLM

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
model = Qwen3_5EMForCausalLM.from_em_pretrained(
    "./hf_release_v1_0",   # or "./Qwen3.5-4B-EM-v1.0"
    torch_dtype="bfloat16",
    device_map="auto",
)

# 1. Pure text -> bit-identical to Qwen/Qwen3.5-4B (`byte_equal = True`, `max_abs_diff = 0.0`)
inputs = tokenizer("Explain OFDM cyclic prefix in two sentences.", return_tensors="pt").to(model.device)
print(tokenizer.decode(model.generate(**inputs, max_new_tokens=96)[0], skip_special_tokens=True))

# 2. Direct raw complex IQ / SigMF / .cf32 / .sc16 / .npy analysis
res = model.analyze_iq(
    tokenizer,
    iq_source="capture.sigmf-data",   # also accepts np.ndarray[complex64], .cf32, .sc16, .npy
    sample_rate_hz=2e6,
    question="请对该射频基带采集样本进行工程诊断，说明信号有效性、频偏方向与估计值、信噪比估计及跨空隙相位状态。",
)
print(res["answer"])
print(res["telemetry"])
```

---

## 6. Honest Scope & Engineering Roadmap

- **Verified today (`v1.0` & `v2.0-native-preview`)**: Coherent baseband physical primitives — carrier frequency offset (CFO) sign & 4-way quadrant down to `-5 dB` multipath with unknown pilots, $U(1)$ & AGC invariant multi-slot phase/axis/jump reasoning (zero-shot verified across USRP X310, ADALM-Pluto, and SDR-OFDM), cross-gap phase continuity, structured JSON & ZH/EN RF diagnostics, honest `ABSTAIN` on uninformative noise/nulls, and bit-exact `0.0` pure-text preservation.
- **Not claimed yet**: Blind multi-transmitter source separation or full protocol-frame decoding across arbitrary wireless standards (5G NR / Wi-Fi / BLE / LoRa / ADS-B).
- **Planned Roadmap**:
  - **`v2.1` (Track 1 Unified Native Kernel GA)**: Bring `L0 Hermitian-Resonant+Vernier GDN + Conditional Skip Bridge` (ZERO ASCII tables) up to full 4-Gate parity — Zero-Shot Real Hardware SDR + Real-RF Honest Abstain + Bilingual Open RF Q&A + drop-in `Qwen3_5EMNativeForCausalLM.analyze_iq()` API.
  - **`v1.1 / v2.2` (Multi-Protocol Real-World RF Scaling)**: Expand physical primitives & public multi-protocol RF corpora (RadioML / TorchSig / open SigMF: Wi-Fi, BLE, LoRa, OFDM, QAM, ADS-B) for real-world modulation, bandwidth, burst, and anomaly diagnosis.
  - **Interactive Demo**: Browser-ready ModelScope Studio / Gradio app for drag-and-drop `.sigmf-data` / `.cf32` / `.npy` upload with live constellation, spectrogram, and Qwen3.5-4B-EM dialogue.

---

## Publishing Mirrors & License

- **GitHub**: https://github.com/20171806011/Qwen3.5-4B-EM ([Releases](https://github.com/20171806011/Qwen3.5-4B-EM/releases))
- **ModelScope (`v1.0`)**: https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v1.0
- **ModelScope (`v2.0-native-preview`)**: https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v2.0-native-preview
- **Hugging Face Hub (sync-ready)**: `python upload_to_hf.py --repo-id <your-id>/Qwen3.5-4B-EM-v1.0 --folder hf_release_v1_0`

Released under **Apache-2.0**. Built on `Qwen/Qwen3.5-4B` and the [EM-FloatFormer](https://github.com/20171806011/EM-FloatFormer) research program.
