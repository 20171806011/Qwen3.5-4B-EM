---
language:
- en
- zh
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
tags:
- electromagnetic
- rf
- sdr
- iq-signals
- wireless
- qwen3.5
- lora
- physics-informed
library_name: transformers
---

# Qwen3.5-4B-EM (v1.0)

**Qwen3.5-4B-EM** is a physics-grounded electromagnetic (EM) baseband signal reasoning model built on `Qwen/Qwen3.5-4B`.
It ingests raw complex I/Q baseband captures (`.npy`, `.cf32`/`.fc32`, `.sc16`/`.cs16`, and **SigMF** `.sigmf-data` + `.sigmf-meta`) directly from real software-defined radios (USRP X310, ADALM-Pluto, RTL-SDR, HackRF, etc.) while guaranteeing **bit-exact (`byte_equal`) preservation of native pure-text Qwen3.5-4B behavior**.

## Key Properties

- **Zero Catastrophic Forgetting (`byte_equal = True`)**: Pure-text prompts (including deceptive `<iq_signal>` strings) completely bypass the prefix-latched conditional LoRA path — output logits are bitwise identical (`max_abs_diff = 0.0`) to `Qwen/Qwen3.5-4B`.
- **Unified Physics-Invariant Operator Frontend (`v2_unified`)**:
  - Exact $U(1)$ global carrier-phase invariance & AGC amplitude-scale invariance.
  - Classic 4-slot coherent Gram & half-burst phase-jump operator (zero-shot verified across real OTA USRP X310, ADALM-Pluto, and SDR-OFDM captures).
  - Hermitian-Resonant 32-bin + continuous fine-Vernier coherent CFO estimator (resolves unknown random pilots down to `-5 dB` multipath).
  - Cross-gap coherent phase continuity operator across silent gaps.
  - Honest informativeness & `ABSTAIN` gate for thermal noise, phase-erased captures, and silent nulls.
- **Compact Conditional Adapter**: `4,882,432` FP32 trainable parameters (`112` tensors on Full-Attention layers `[3, 7, 11, 15, 19, 23, 27, 31]` with `q_proj` output-gate isolation).

## Benchmark Summary

| Release Gate (Real `Qwen/Qwen3.5-4B` BF16 L4 GPU) | Metric | Verified Score |
|---|---|---:|
| **Gate 1 — Pure-Text Zero Forgetting** (8 prompts incl. deceptive `<iq_signal>`) | `byte_equal` (`max_abs_diff`) | **`True` (`0.0`)** |
| **Gate 2A — Zero-Shot Real Hardware SDR RF** (140p / 70 paired roots: USRP X310 + ADALM-Pluto + SDR-OFDM; **0 real SDR in train**) | `paired_ans` / `paired_full` | **`98.57% (69/70)`** / **`97.14% (68/70)`** |
| **Gate 2B — Real-RF Uninformative Controls** (70p: Uncorrelated + Power68 + Null68) | `exact_abstain` / `hallucinated` | **`98.57% (69/70)`** / **`1.43% (1/70)`** |
| **Gate 3 — Coherent CFO & Cross-Gap Suite** (384p Stage 24A: `-5..0 dB` multipath, unknown pilots) | Overall / `A` / `B1` / `B2` / `C` | **`99.74% (383/384)`** (`100% / 100% / 100% / 98.96%`) |
| **Gate 4 — Bilingual Open RF Diagnosis + JSON + Abstain** (64p held-out, 8 categories) | Overall (ZH / EN / JSON / Abstain) | **`100.00% (64/64)`** (`8/8` on every category) |

## Quickstart

```python
import numpy as np
from transformers import AutoTokenizer
from modeling_qwen3_5_em import Qwen3_5EMForCausalLM

repo_dir = "./"  # or your Hugging Face repo id
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
model = Qwen3_5EMForCausalLM.from_em_pretrained(repo_dir, torch_dtype="bfloat16", device_map="auto")

# 1. Pure text (100% bit-identical to Qwen/Qwen3.5-4B)
inputs = tokenizer("Explain OFDM cyclic prefix in 3 sentences.", return_tensors="pt").to(model.device)
print(tokenizer.decode(model.generate(**inputs, max_new_tokens=128)[0], skip_special_tokens=True))

# 2. Direct raw complex IQ / SigMF analysis
res = model.analyze_iq(
    tokenizer,
    iq_source="capture.sigmf-data",   # or np.ndarray[complex64] / .cf32 / .sc16 / .npy
    sample_rate_hz=1e6,
    question="Diagnose this RF baseband capture: report CFO direction, estimated SNR, cross-gap continuity, and whether the signal is informative.",
)
print(res["answer"])
print(res["telemetry"])
```

## Adapter Integrity

- Adapter file: `em_adapter.safetensors` (`19,543,472` bytes / `18.64 MiB` / `19.54 MB`)
- Tensor count: `112` (`4,882,432` params)
- Tensor SHA-256 (`hash_adapter_state_dict`, `config.json`, `release_manifest.json`): `77d3dc6a933a26b808fdfa58b9c4ae4c67de0c809eeb3755c69b1b531582430b`
- File SHA-256 (GitHub Release `v1.0` asset digest): `6f5127288f2933c0c360f2ff339dc743aef274d7931924fdf6ff08150f996d00`
