---
language:
- en
- zh
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
tags:
- electromagnetic
- rf
- iq-signals
- gated-deltanet
- native-operator
- qwen3.5
- physics-informed
library_name: transformers
---

# Qwen3.5-4B-EM v2.0-native-preview (Track 1: Native Continuous-IQ Kernel)

**Track 1 Preview Release** demonstrating direct end-to-end ingestion of **raw continuous 256-patch complex baseband IQ** into `Qwen/Qwen3.5-4B` with **ZERO ASCII tables** and **strict bit-exact pure-text preservation (`byte_equal = True`)**.

## Architecture (`8,875,833` trainable FP32 parameters)

1. **`ComplexIQPatchEncoder`** (`81,920` params): Exact $U(1)$-equivariant isometric complex linear patch projection (`8,192` complex samples → `256` continuous tokens in $\mathbb{R}^{2560}$).
2. **`Stage24BL0HermitianAdapter`** (Layer 0 Gated DeltaNet):
   - `ConditionalSequenceRMSNorm` (exact $U(1)$ & AGC equivariance on `m_span==1`, native `Qwen3_5RMSNorm` on pure text).
   - 32-head learnable $U(1)$-invariant Nyquist resonant frequency bank inside Hugging Face's native `torch_chunk_gated_delta_rule`.
   - 1-step-delayed causal Hermitian bilinear contraction + differentiable intra-burst fine-Vernier cross-gap phase operator.
3. **`EMResonantLateLayerBridgeHook`** (Layers `{23, 27, 31}`): Zero-frozen-layer conditional skip bridge delivering L0's pooled $U(1)$-invariant physical state directly to late trainable Full-Attention layers (`em_active=False` -> 100% zero-arithmetic bypass).
4. **Prefix-Latched 8L QKVO+MLP Conditional LoRA** (`4,882,432` params on Full-Attention layers `{3, 7, 11, 15, 19, 23, 27, 31}`).

## Verified Results on Real `Qwen/Qwen3.5-4B` (BF16 L4 GPU, 384p Held-Out Free Generation, ZERO Auxiliary Head at Inference)

| Task / Slice (Raw Continuous IQ, Zero ASCII Tables) | Strict Exact (`CFO/BAND/GAP=...\|ANS=...`) | Paired Root Exact |
|---|---:|---:|
| **Overall (384 pages)** | **`98.70% (379/384)`** | — |
| `TASK_A_CFO_SIGN` (Same-Gram Opposite-CFO; 352-tok table ceiling = 50%) | **`100.00% (64/64)`** | **`100.00% (32/32)`** |
| `TASK_B_CFO_SIGN` (`-5..0 dB` multipath, unknown random pilots) | **`100.00% (128/128)`** | **`100.00% (64/64)`** |
| `TASK_B_CFO_QUAD` (`-5..0 dB` 4-way fine CFO band) | **`98.96% (95/96)`** | **`95.83% (23/24)`** |
| `TASK_C_GAP_PHASE` (0 vs $\pi$ jump across 32–128 silent patches) | **`95.83% (92/96)`** | **`91.67% (44/48)`** |
| Low-SNR Breakdown (`-5.0 dB` / `-2.5 dB` / `0.0 dB`) | **`100% (76/76)` / `100% (74/74)` / `98.65% (73/74)`** | — |
| Unseen CFO Frequency Bands (Zero-Shot OOD Extrapolation) | **`98.56% (137/139)`** | — |
| Pure-Text Bypass (`Gate 3`, 8 prompts incl. deceptive `<iq_signal>`) | **`byte_equal = True` (`max_abs_diff = 0.0`)** | 8/8 |

## Integrity

- Weights file: `em_native_v2_kernel.safetensors` (`35,522,052` bytes / `33.88 MiB` / `35.52 MB`, `143` tensors, `8,875,833` params)
- Tensor SHA-256 (`config.json`): `ea89a86b98c75084f6cb9057c8b9f40aebcc1a72c24c6aeef53fd6ad2dec59ca`
- File SHA-256 (GitHub Release `v2.0-native-preview` asset digest): `a1093d278e15aa831f9ce362a183bce0da2f96403c431cbeaf2aea864fd62f6b`
