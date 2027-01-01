"""Qwen3.5-4B-EM v5.0 GA (`EM_NATIVE_V5`) — Self-Contained Physics-Grounded EM Kernel Package.

PEP 562 Lazy-Import Architecture:
  - `import qwen35_em_v50` loads zero heavyweight dependencies (`torch`, `transformers`)
    and works standalone immediately after M1 before M2/M3 modules are staged.
  - Accessing NumPy-only operators (`MultiScaleComplexStreamingGDN`, `DeconfoundedL0Frontend`,
    `CochannelSubspaceSeparator`, `AdaptiveRereadController`, `ZeroPerturbationTextGate`)
    keeps `"torch" not in sys.modules`.
"""
from __future__ import annotations

import importlib
from typing import Any

__version__ = "5.0.0"
__schema_version__ = "em_native_v5.0"

_M1_SYMBOLS: tuple[str, ...] = (
    "ARCH_TAG",
    "AdaptiveRereadController",
    "CochannelSeparationResult",
    "CochannelSeparatorConfig",
    "CochannelSubspaceSeparator",
    "DIRECTED_EDGES_12",
    "DeconfoundedL0Frontend",
    "DeconfoundedL0Result",
    "HardAbstainGuard",
    "HardwareImpairmentSpec",
    "KNOWN_PROTOCOLS",
    "L0_FEATURE_NAMES",
    "MultiScaleComplexStreamingGDN",
    "NestedComplexStiefelPair",
    "OPERATOR_NAME",
    "ROI_SLOT_NAMES",
    "RereadConfig",
    "RereadDecision",
    "STIRLING_T2",
    "STIRLING_T4",
    "STIRLING_T6",
    "SeparationStatus",
    "StreamingGDNConfig",
    "StreamingGDNState",
    "TorchDifferentiableFreshSeparator",
    "TorchMultiScaleComplexStreamingGDN",
    "TorchZeroPerturbationTextGate",
    "UNIVERSAL_GLOBAL_SLOT_NAMES",
    "V22_KEY_ANCHORED_IQ_TEMPLATE",
    "V22_NUM_SLOTS",
    "V22_SLOT_NAMES",
    "V22_SLOT_SENTINELS",
    "V30_EXTRA_SENTINELS",
    "V30_KEY_ANCHORED_IQ_TEMPLATE",
    "V30_NUM_SLOTS",
    "V30_SLOT_NAMES",
    "V30_SLOT_SENTINELS",
    "V40_EXTRA_SENTINELS",
    "V40_EXTRA_SLOT_NAMES",
    "V40_KEY_ANCHORED_IQ_TEMPLATE",
    "V40_NUM_SLOTS",
    "V40_SLOT_NAMES",
    "V40_SLOT_SENTINELS",
    "V50_EXTRA_SENTINELS",
    "V50_EXTRA_SLOT_NAMES",
    "V50_KEY_ANCHORED_IQ_TEMPLATE",
    "V50_NUM_SLOTS",
    "V50_SLOT_NAMES",
    "V50_SLOT_SENTINELS",
    "ValidGate",
    "ValidGateDecision",
    "ZeroPerturbationTextGate",
    "_TypedSlotHead",
    "apply_hardware_impairments",
    "apply_odd_parity_sign",
    "build_torch_cochannel_separator",
    "build_torch_streaming_gdn",
    "certify_quantization_cumulant_bounds",
    "complex_stiefel_step_",
    "complex_stiefel_tangent",
    "compute_separation_sir_db",
    "compute_spectral_iou",
    "differentiable_fresh_conjugate_forward",
    "differentiable_power_iteration_2x2",
    "differentiable_power_iteration_3x3",
    "estimate_effective_quantization_proxy",
    "extract_naive_cumulants_baseline",
    "extract_raw_fft_baseline",
    "odd_mask_from_names",
    "synthesize_rf_protocol",
    "verify_bit_exact_identity",
)

_M2_CRI_SYMBOLS: tuple[str, ...] = (
    "CRILocalizationAudit",
    "CRIRouterConfig",
    "M01CRICausalRouter",
    "compute_subset_curvature_cap",
    "evaluate_cri_and_curvature_cap",
)

_M2_MODEL_SYMBOLS: tuple[str, ...] = (
    "BackgroundNoveltyGate",
    "CANONICAL_SUPERFAMILIES",
    "FORBIDDEN_LEAK_KEYS",
    "HierarchicalMondrianCalibrator",
    "NovelProtocolDiscoveryEngine",
    "PROTOCOL_TO_MOD_FAMILY",
    "PhysicalProfileConformalCalibrator",
    "PrefixLatchedConditionalLoRALinear",
    "ProtocolTaxonomy",
    "Qwen3_5EMNativeV5Config",
    "Qwen3_5EMNativeV5ForCausalLM",
    "TinyMockQwen35Host",
    "TypedV50SlotTokenizer",
    "UnifiedL0V50SlotAdapter",
    "build_default_100class_em_taxonomy",
    "build_wild_rf_taxonomy",
    "decode_sigmf_metadata_allowlisted",
    "extract_em_adapter_state_dict",
    "hash_adapter_state_dict",
    "inject_em_conditional_lora",
    "load_em_adapter_state_dict",
    "load_iq_input",
    "min_resolvable_sample_size",
    "validate_open_spectrum_json",
)

_M3_DATASET_SYMBOLS: tuple[str, ...] = (
    "UNSEEN_OOD_PROTOCOLS",
    "WILD_UNSEEN_OOD_PROTOCOLS",
    "build_v50_eval_suites",
    "build_v50_native_dataset",
    "load_wild_split_bundle_npz",
)

_SYMBOL_TO_MODULE: dict[str, str] = {
    **{name: ".native_kernel_v50" for name in _M1_SYMBOLS},
    **{name: ".m01_cri_causal_router" for name in _M2_CRI_SYMBOLS},
    **{name: ".modeling_qwen3_5_em_native_v50" for name in _M2_MODEL_SYMBOLS},
    **{name: ".dataset_builder_v50_native" for name in _M3_DATASET_SYMBOLS},
}

_SUBMODULES: frozenset[str] = frozenset(
    {
        "native_kernel_v50",
        "m01_cri_causal_router",
        "modeling_qwen3_5_em_native_v50",
        "dataset_builder_v50_native",
    }
)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", package=__name__)
        globals()[name] = mod
        return mod
    rel_mod = _SYMBOL_TO_MODULE.get(name)
    if rel_mod is not None:
        mod = importlib.import_module(rel_mod, package=__name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__) | set(_SUBMODULES))


__all__ = sorted(
    [
        "__schema_version__",
        "__version__",
        *_M1_SYMBOLS,
        *_M2_CRI_SYMBOLS,
        *_M2_MODEL_SYMBOLS,
        *_M3_DATASET_SYMBOLS,
    ]
)
