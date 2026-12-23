# Qwen3.5-4B-EM — Physics-Grounded Electromagnetic Baseband Signal LLM

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base-Qwen%2FQwen3.5--4B-purple.svg)](https://huggingface.co/Qwen/Qwen3.5-4B)
[![Pure Text](https://img.shields.io/badge/Pure--Text_Forgetting-0.0_bit--exact-brightgreen.svg)](#benchmarks)

**Qwen3.5-4B-EM** extends **`Qwen/Qwen3.5-4B`** with direct physical perception over **raw complex baseband I/Q captures** (`.npy`, `.cf32`/`.fc32`, `.sc16`/`.cs16`, and **SigMF** `.sigmf-data` + `.sigmf-meta`) from real software-defined radios (USRP X310, ADALM-Pluto, SDR-OFDM, etc.) while guaranteeing **bit-exact (`byte_equal = True`, `max_abs_diff = 0.0`) preservation of native pure-text Qwen3.5-4B capabilities**.

---

## Two Parallel Production / Research Releases Included

| Release Folder | Architecture Track | Adapter Size (`safetensors`) | Pure-Text `byte_equal` | Core Highlight |
|---|---|---:|:---:|---|
| **`hf_release_v1_0/`** | **Track 2 Flagship (`v1.0`)**: Unified Physics Operator Frontend v2 + Prefix-Latched 8L Conditional LoRA | **19.54 MB** (`4.88M` params) | **`True` (`0.0`)** | **Zero-Shot Real SDR `98.57%`**, **Real-SDR Abstain `98.57%`** (`1.4%` hallucination), **Low-SNR CFO/Gap `99.74%`**, **ZH/EN Open RF + JSON `100%`** |
| **`hf_release_v2_0_native_preview/`** | **Track 1 Native Kernel (`v2.0-preview`)**: L0 Hermitian-Resonant + Differentiable Cross-Gap Vernier Gated DeltaNet + `{23,27,31}` Conditional Skip Bridge | **35.52 MB** (`8.88M` params) | **`True` (`0.0`)** | **ZERO ASCII tables** — raw continuous 256-patch complex IQ straight into modified Qwen3.5 L0 GDN kernel: **`98.70% (379/384)`** free generation (`-5 dB = 100%`) |

---

## Benchmarks (Real `Qwen/Qwen3.5-4B` BF16 GPU, Zero Real-SDR Data in Training)

### Track 2 Flagship — `Qwen3.5-4B-EM v1.0` (`hf_release_v1_0/`)

| Release Gate (Strictly Held-Out) | Metric | Verified Score |
|---|---|---:|
| **Gate 1 — Pure-Text Zero Catastrophic Forgetting** (8 prompts incl. deceptive `<iq_signal>`) | `byte_equal` (`max_abs_diff`) | **`True` (`0.0`)** |
| **Gate 2A — Zero-Shot Real Hardware SDR RF** (140p / 70 paired roots: **USRP X310 433/708/2450 MHz × 0/10/20 dB**, **ADALM-Pluto**, **SDR-OFDM**) | `paired_ans` / `paired_full` | **`98.57% (69/70)`** / **`97.14% (68/70)`** |
| **Gate 2B — Real-RF Uninformative Controls** (70p: Uncorrelated + Phase-Erased + Silent Null) | `exact_abstain` / `hallucinated` | **`98.57% (69/70)`** / **`1.43% (1/70)`** |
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
| Pure-Text Bypass (`Gate 3`, incl. deceptive `<iq_signal>`) | **`byte_equal = True (0.0)`** | 8/8 |

---

## Quickstart

```bash
git clone https://github.com/20171806011/Qwen3.5-4B-EM.git
cd Qwen3.5-4B-EM
pip install -e .
```

```python
import numpy as np
from transformers import AutoTokenizer
from qwen35_em import Qwen3_5EMForCausalLM

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
model = Qwen3_5EMForCausalLM.from_em_pretrained(
    "./hf_release_v1_0",
    torch_dtype="bfloat16",
    device_map="auto",
)

# 1. Pure text -> bit-identical to Qwen/Qwen3.5-4B (`byte_equal = True`)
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

## Honest Scope & Roadmap

- **What `v1.0` solves thoroughly**: Coherent baseband physical primitives — carrier frequency offset (CFO) sign & quadrant down to `-5 dB` multipath with unknown pilots, $U(1)$ & AGC invariant multi-slot phase/axis/jump reasoning (zero-shot verified across 3 real SDR hardware platforms), cross-gap phase continuity, structured JSON & ZH/EN link diagnostics, and honest `ABSTAIN` on uninformative noise/nulls with zero pure-text forgetting.
- **What `v1.0` does NOT claim yet**: Blind multi-transmitter separation or full protocol-frame decoding across arbitrary real-world wireless standards (5G NR / Wi-Fi / BLE / LoRa / ADS-B). Those are planned for `v1.1`–`v2.1` by scaling the same architecture over large public multi-protocol RF corpora (RadioML / POWDER / open SigMF).

## Publishing Mirrors

- **GitHub Releases**: https://github.com/20171806011/Qwen3.5-4B-EM/releases
- **ModelScope (魔搭社区 — `v1.0` Flagship)**: https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v1.0
- **ModelScope (魔搭社区 — `v2.0-native-preview`)**: https://modelscope.cn/models/Z20171806011/Qwen3.5-4B-EM-v2.0-native-preview
- **Hugging Face Hub (sync-ready)**: `python upload_to_hf.py --repo-id <your-id>/Qwen3.5-4B-EM-v1.0 --folder hf_release_v1_0`

## License & Citation

Released under **Apache-2.0**. Built on `Qwen/Qwen3.5-4B` and the [EM-FloatFormer](https://github.com/20171806011/EM-FloatFormer) research program.
