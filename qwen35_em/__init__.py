"""Qwen3.5-4B-EM: Physics-Grounded Electromagnetic Baseband Signal LLM (Tracks 1 & 2)."""
from .configuration_qwen3_5_em import Qwen3_5EMConfig
from .em_operator_frontend import (
    EMSignalOperatorFrontend,
    extract_classic_slot_gram_state,
    load_iq_capture,
)
from .modeling_qwen3_5_em import (
    Qwen3_5EMForCausalLM,
    em_modality_context,
    extract_em_adapter_state_dict,
    load_em_adapter_state_dict,
)
from .modeling_qwen3_5_em_native import (
    DEFAULT_NATIVE_SYSTEM_PROMPT,
    Qwen3_5EMNativeConfig,
    Qwen3_5EMNativeForCausalLM,
)
from .modeling_qwen3_5_em_native_v21 import (
    DEFAULT_V21_SYSTEM_PROMPT,
    Qwen3_5EMNativeV21Config,
    Qwen3_5EMNativeV21ForCausalLM,
)
from .modeling_qwen3_5_em_native_v22 import (
    DEFAULT_V22_SYSTEM_PROMPT,
    Qwen3_5EMNativeV22Config,
    Qwen3_5EMNativeV22ForCausalLM,
    V22_KEY_ANCHORED_IQ_TEMPLATE,
)
from .native_kernel import (
    ComplexIQPatchEncoder,
    Differentiable4SlotHermitianGramOp,
    DifferentiableCrossGapVernierOp,
    EMResonantLateLayerBridgeHook,
    UnifiedL0HermitianGDNAdapter,
    native_em_session_context,
)
from .native_kernel_v21 import (
    GeneralizedHWComplexLiftOp,
    NestedComplexStiefelPair,
    TypedEquivariantSlotTokenizer,
    UnifiedL0V21SlotAdapter,
    V21_NUM_SLOTS,
    V21_SLOT_NAMES,
    complex_stiefel_step_,
    s4_antisymmetric_decompose,
    solve_simplex_mgda,
    v21_em_session_context,
)
from .native_kernel_v22 import (
    DIRECTED_EDGES_12,
    TypedEquivariant20SlotTokenizer,
    UnifiedL0V22SlotAdapter,
    V22_NUM_SLOTS,
    V22_SLOT_NAMES,
    expand_6_undirected_to_12_directed_edge_feats,
    v22_em_session_context,
)
from .processor_qwen3_5_em import EMQwenProcessor

__all__ = [
    "ComplexIQPatchEncoder",
    "DEFAULT_NATIVE_SYSTEM_PROMPT",
    "DEFAULT_V21_SYSTEM_PROMPT",
    "DEFAULT_V22_SYSTEM_PROMPT",
    "DIRECTED_EDGES_12",
    "Differentiable4SlotHermitianGramOp",
    "DifferentiableCrossGapVernierOp",
    "EMResonantLateLayerBridgeHook",
    "EMSignalOperatorFrontend",
    "GeneralizedHWComplexLiftOp",
    "NestedComplexStiefelPair",
    "Qwen3_5EMConfig",
    "Qwen3_5EMForCausalLM",
    "Qwen3_5EMNativeConfig",
    "Qwen3_5EMNativeForCausalLM",
    "Qwen3_5EMNativeV21Config",
    "Qwen3_5EMNativeV21ForCausalLM",
    "Qwen3_5EMNativeV22Config",
    "Qwen3_5EMNativeV22ForCausalLM",
    "EMQwenProcessor",
    "TypedEquivariant20SlotTokenizer",
    "TypedEquivariantSlotTokenizer",
    "UnifiedL0HermitianGDNAdapter",
    "UnifiedL0V21SlotAdapter",
    "UnifiedL0V22SlotAdapter",
    "V21_NUM_SLOTS",
    "V21_SLOT_NAMES",
    "V22_KEY_ANCHORED_IQ_TEMPLATE",
    "V22_NUM_SLOTS",
    "V22_SLOT_NAMES",
    "complex_stiefel_step_",
    "em_modality_context",
    "expand_6_undirected_to_12_directed_edge_feats",
    "extract_classic_slot_gram_state",
    "extract_em_adapter_state_dict",
    "load_em_adapter_state_dict",
    "load_iq_capture",
    "native_em_session_context",
    "s4_antisymmetric_decompose",
    "solve_simplex_mgda",
    "v21_em_session_context",
    "v22_em_session_context",
]
