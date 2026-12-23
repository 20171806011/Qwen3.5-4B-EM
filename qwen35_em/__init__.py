"""Qwen3.5-4B-EM: Production Electromagnetic-Aware Language Model Package."""
from .configuration_qwen3_5_em import Qwen3_5EMConfig
from .em_operator_frontend import (
    CoherentCFOAndGapTelemetry,
    EMSignalOperatorFrontend,
    QuantizedSlotGramState,
    extract_classic_slot_gram_state,
    extract_coherent_cfo_and_gap_telemetry,
    load_iq_capture,
    render_classic_s20_table,
)
from .modeling_qwen3_5_em import (
    EMModalityGateState,
    PrefixLatchedConditionalLoRALinear,
    Qwen3_5EMForCausalLM,
    build_prefix_latched_mask,
    em_modality_context,
    extract_em_adapter_state_dict,
    hash_adapter_state_dict,
    inject_em_conditional_lora,
    load_em_adapter_state_dict,
)
from .processor_qwen3_5_em import EMQwenProcessor

__all__ = [
    "CoherentCFOAndGapTelemetry",
    "EMModalityGateState",
    "EMQwenProcessor",
    "EMSignalOperatorFrontend",
    "PrefixLatchedConditionalLoRALinear",
    "QuantizedSlotGramState",
    "Qwen3_5EMConfig",
    "Qwen3_5EMForCausalLM",
    "build_prefix_latched_mask",
    "em_modality_context",
    "extract_classic_slot_gram_state",
    "extract_coherent_cfo_and_gap_telemetry",
    "extract_em_adapter_state_dict",
    "hash_adapter_state_dict",
    "inject_em_conditional_lora",
    "load_em_adapter_state_dict",
    "load_iq_capture",
    "render_classic_s20_table",
]
