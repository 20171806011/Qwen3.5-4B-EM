"""Qwen3.5-4B-EM v5.0 GA (`EM_NATIVE_V5`) — Unified Modeling, AGY-1 Conformal & SigMF Contract.

Self-contained implementation covering Pillars 0, 3, and 5:
  1. `AGY-1` 3-Level Hierarchical Mondrian Conformal Open-Set Discovery:
     - `ProtocolTaxonomy`, `build_default_100class_em_taxonomy`, `build_wild_rf_taxonomy`
     - `min_resolvable_sample_size`, `BackgroundNoveltyGate`, `HierarchicalMondrianCalibrator`
     - `PhysicalProfileConformalCalibrator`, `PhysicalProfileBox`, `NovelProtocolDiscoveryEngine`
     - Deterministic `v4.0 -> v5.0` calibrator uplift (`from_v40_state_dict`) retaining
       `scorer_mode="v40_mahalanobis_116d"` and lifting 2-level `family -> leaf` to 3-level
  2. Zero-Leak SigMF / IQ Loader & Open-Spectrum JSON Contract:
     - `FORBIDDEN_LEAK_KEYS`, `decode_sigmf_metadata_allowlisted`, `load_iq_input`,
       `validate_open_spectrum_json`
  3. Prefix-Latched Conditional LoRA & `v4.0 -> v5.0` Exact 326-Key Hot-Start Hierarchy:
     - `PrefixLatchedConditionalLoRALinear`, `inject_em_conditional_lora`,
       `extract_em_adapter_state_dict`, `load_em_adapter_state_dict`, `hash_adapter_state_dict`
     - `TypedV50SlotTokenizer` & `UnifiedL0V50SlotAdapter` preserving all 213 `l0_adapter.*` keys
       from `em_native_v40.safetensors` plus zero-init `v5.0` residual bridges
  4. `Qwen3_5EMNativeV5Config` & `Qwen3_5EMNativeV5ForCausalLM`:
     - Bit-exact pure-text bypass (`byte_equal == True`, `max_abs_diff == 0.0`)
     - Prompt-blind `AdaptiveRereadController` strictly before `sealed_frontend_sha256`
     - `UMT-1` `POWER_68` & `NULL_68` forced `ABSTAIN_NO_INFO`
     - Unified bilingual (`zh`/`en`/`bilingual`) `em_native_v5.0` `analyze_iq()`
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
import hashlib
import inspect
import json
import math
from pathlib import Path
import threading
from typing import Any, Iterator, Literal, Mapping, Sequence

import numpy as np
from scipy.special import ndtri
from scipy.stats import chi2
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, PretrainedConfig, PreTrainedModel

try:
    from safetensors.torch import load_file as safetensors_load_file
    from safetensors.torch import save_file as safetensors_save_file

    _HAS_SAFETENSORS = True
except Exception:
    _HAS_SAFETENSORS = False

from .m01_cri_causal_router import (
    CRILocalizationAudit,
    CRIRouterConfig,
    M01CRICausalRouter,
)
from .v40_universal_em_invariants import (
    UniversalEMInvariantExtractor as _V40ExactUniversalExtractor,
    build_v30_u_gate_feats as _v40_exact_build_u_gate_feats,
)
from .v40_streaming_complex_gdn import (
    MultiScaleStreamingComplexGDN as _V40ExactStreamGDN,
    STREAM_V4_FEATURE_NAMES as _V40_STREAM_FEATURE_NAMES,
    STREAM_V4_ODD_MASK as _V40_STREAM_ODD_MASK,
)
from .v40_hardware_deconfounder import (
    DECONF_V4_ODD_MASK as _V40_DECONF_ODD_MASK,
    HardwareDeconfoundedSpectralCoherenceOp as _V40ExactDeconfOp,
)
from .v40_overlap_separator import (
    OverlapTwoSourceSeparatorV40 as _V40ExactOverlapSep,
)
from .native_kernel_v50 import (
    ARCH_TAG,
    AdaptiveRereadController,
    CochannelSeparationResult,
    CochannelSeparatorConfig,
    CochannelSubspaceSeparator,
    DIRECTED_EDGES_12,
    DeconfoundedL0Frontend,
    DeconfoundedL0Result,
    HardAbstainGuard,
    HardwareImpairmentSpec,
    KNOWN_PROTOCOLS,
    L0_FEATURE_NAMES,
    MultiScaleComplexStreamingGDN,
    NestedComplexStiefelPair,
    RereadConfig,
    RereadDecision,
    StreamingGDNConfig,
    TorchDifferentiableFreshSeparator,
    TorchMultiScaleComplexStreamingGDN,
    TorchZeroPerturbationTextGate,
    V22_KEY_ANCHORED_IQ_TEMPLATE,
    V22_NUM_SLOTS,
    V22_SLOT_NAMES,
    V22_SLOT_SENTINELS,
    V30_NUM_SLOTS,
    V30_SLOT_NAMES,
    V30_SLOT_SENTINELS,
    V40_EXTRA_SLOT_NAMES,
    V40_KEY_ANCHORED_IQ_TEMPLATE,
    V40_NUM_SLOTS,
    V40_SLOT_NAMES,
    V40_SLOT_SENTINELS,
    V50_EXTRA_SLOT_NAMES,
    V50_KEY_ANCHORED_IQ_TEMPLATE,
    V50_NUM_SLOTS,
    V50_SLOT_NAMES,
    V50_SLOT_SENTINELS,
    ValidGateDecision,
    ZeroPerturbationTextGate,
    _TypedSlotHead,
    apply_hardware_impairments,
    build_torch_cochannel_separator,
    build_torch_streaming_gdn,
    certify_quantization_cumulant_bounds,
    synthesize_rf_protocol,
    verify_bit_exact_identity,
)


SCHEMA_VERSION: str = "em_native_v5.0"
ADC_FULLSCALE_INT16: float = 32767.0
ADC_EMFF_SCALE_INT16: float = 2048.0

DEFAULT_V50_SYSTEM_PROMPT: str = (
    "You are Qwen3.5-4B-EM v5.0 GA (EM_NATIVE_V5), a physics-grounded electromagnetic baseband "
    "reasoning model. Inside <iq_signal>...</iq_signal>, each constant address key corresponds to an "
    "isolated continuous physical neural slot computed directly from raw baseband I/Q waveforms. "
    "Never guess when the capture is silent, pure noise, phase-erased, or lacks physical coherence; "
    "abstain honestly when evidence is insufficient or leaf calibration is underpowered."
)

LanguageMode = Literal["bilingual", "zh", "en"]
ControlModeV5 = Literal["full", "power_only", "null"]
DecisionState = Literal[
    "KNOWN_PROTOCOL",
    "UNKNOWN_NOVEL_EMITTER",
    "ABSTAIN_NO_INFO",
    "MULTI_EMITTER_COCHANNEL",
]


# ===========================================================================
# 1. AGY-1 3-Level Hierarchical Mondrian Conformal Open-Set Discovery
# ===========================================================================

CANONICAL_SUPERFAMILIES: tuple[str, ...] = (
    "FSK_CPM",
    "OOK_ASK",
    "PSK_QAM",
    "OFDM",
    "CSS",
    "FM_ANALOG",
    "MULTI_EMITTER",
)

PROTOCOL_TO_SUPERFAMILY: dict[str, str] = {
    # Canonical 8 protocols
    "BPSK": "PSK_QAM",
    "QPSK": "PSK_QAM",
    "8PSK": "PSK_QAM",
    "16QAM": "PSK_QAM",
    "OFDM": "OFDM",
    "LoRa-CSS": "CSS",
    "GFSK": "FSK_CPM",
    "FM": "FM_ANALOG",
    # Wild RF & v4.0 protocols
    "BT_GFSK": "FSK_CPM",
    "ISM_FSK": "FSK_CPM",
    "DMR_FSK": "FSK_CPM",
    "BLE_GFSK": "FSK_CPM",
    "AIS_GMSK": "FSK_CPM",
    "FT8_FSK": "FSK_CPM",
    "UAT_FSK": "FSK_CPM",
    "ISM_OOK": "OOK_ASK",
    "ADSB_OOK": "OOK_ASK",
    "KEYFOB_OOK": "OOK_ASK",
    "TPMS_OOK": "OOK_ASK",
    "SAT_PSK": "PSK_QAM",
    "TETRA_DQPSK": "PSK_QAM",
    "VHF_VDL2_D8PSK": "PSK_QAM",
    "WIFI_OFDM": "OFDM",
    "LTE_OFDM": "OFDM",
    "NR5G_OFDM": "OFDM",
    "DVB_OFDM": "OFDM",
    "NBIOT_OFDM": "OFDM",
    "LORA_CSS": "CSS",
    "IEEE802154_CSS": "CSS",
    "FM_WBFM": "FM_ANALOG",
    "NBFM_VHF": "FM_ANALOG",
    "AM_AIRBAND": "FM_ANALOG",
    "CW_HF_WAV": "MULTI_EMITTER",
    "COCHANNEL_MIX": "MULTI_EMITTER",
}

PROTOCOL_TO_MOD_FAMILY: dict[str, str] = {
    "BPSK": "SC_BPSK_QPSK",
    "QPSK": "SC_BPSK_QPSK",
    "8PSK": "SC_HIGH_PSK_QAM",
    "16QAM": "SC_HIGH_PSK_QAM",
    "SAT_PSK": "SC_BPSK_QPSK",
    "TETRA_DQPSK": "SC_BPSK_QPSK",
    "VHF_VDL2_D8PSK": "SC_HIGH_PSK_QAM",
    "OFDM": "OFDM_CP",
    "WIFI_OFDM": "OFDM_CP",
    "LTE_OFDM": "OFDM_CP",
    "NR5G_OFDM": "OFDM_CP",
    "DVB_OFDM": "OFDM_BROADCAST",
    "NBIOT_OFDM": "OFDM_NBIOT",
    "LoRa-CSS": "CSS_LORA",
    "LORA_CSS": "CSS_LORA",
    "IEEE802154_CSS": "CSS_WPAN",
    "GFSK": "CPM_GFSK",
    "BT_GFSK": "CPM_GFSK",
    "BLE_GFSK": "CPM_GFSK",
    "AIS_GMSK": "CPM_GFSK",
    "ISM_FSK": "CPM_2FSK",
    "DMR_FSK": "CPM_4FSK",
    "FT8_FSK": "CPM_2FSK",
    "UAT_FSK": "CPM_2FSK",
    "ISM_OOK": "OOK_ISM",
    "ADSB_OOK": "OOK_PPM",
    "KEYFOB_OOK": "OOK_ISM",
    "TPMS_OOK": "OOK_ISM",
    "FM": "FM_VOICE",
    "FM_WBFM": "FM_VOICE",
    "NBFM_VHF": "FM_VOICE",
    "AM_AIRBAND": "AM_AVIATION",
    "CW_HF_WAV": "MULTI_CW_COCHANNEL",
    "COCHANNEL_MIX": "MULTI_CW_COCHANNEL",
}

_MOD_TO_SUPER_HINTS: dict[str, str] = {
    "SC_BPSK_QPSK": "PSK_QAM",
    "SC_HIGH_PSK_QAM": "PSK_QAM",
    "OFDM_CP": "OFDM",
    "OFDM_BROADCAST": "OFDM",
    "OFDM_NBIOT": "OFDM",
    "CSS_LORA": "CSS",
    "CSS_WPAN": "CSS",
    "CPM_GFSK": "FSK_CPM",
    "CPM_2FSK": "FSK_CPM",
    "CPM_4FSK": "FSK_CPM",
    "OOK_ISM": "OOK_ASK",
    "OOK_PPM": "OOK_ASK",
    "FM_VOICE": "FM_ANALOG",
    "AM_AVIATION": "FM_ANALOG",
    "MULTI_CW_COCHANNEL": "MULTI_EMITTER",
}


@dataclass(frozen=True)
class PhysicalAttributeSpec:
    """Specification of one continuous physical-profile coordinate."""

    name: str
    unit: str
    lower_bound: float
    upper_bound: float
    description: str


DEFAULT_PHYSICAL_ATTRIBUTES: tuple[PhysicalAttributeSpec, ...] = (
    PhysicalAttributeSpec(
        name="log10_occupied_bandwidth_hz",
        unit="log10(Hz)",
        lower_bound=1.0,
        upper_bound=9.5,
        description="Log10 99%-power occupied bandwidth in Hz",
    ),
    PhysicalAttributeSpec(
        name="log10_cyclic_symbol_rate_hz",
        unit="log10(sym/s)",
        lower_bound=0.0,
        upper_bound=9.0,
        description="Log10 cyclic symbol / chip / chirp repetition rate in Hz",
    ),
    PhysicalAttributeSpec(
        name="modulation_order_proxy",
        unit="bits_per_sym_proxy",
        lower_bound=0.0,
        upper_bound=12.0,
        description="Effective log2(M) modulation-order proxy from higher-order cumulants",
    ),
    PhysicalAttributeSpec(
        name="spectral_flatness",
        unit="dimensionless_[0,1]",
        lower_bound=0.0,
        upper_bound=1.0,
        description="Wiener entropy (geometric-to-arithmetic PSD mean ratio)",
    ),
    PhysicalAttributeSpec(
        name="burst_duty_cycle",
        unit="fraction_(0,1]",
        lower_bound=1e-4,
        upper_bound=1.0,
        description="Active-frame time-domain burst occupancy fraction",
    ),
    PhysicalAttributeSpec(
        name="snr_db",
        unit="dB",
        lower_bound=-30.0,
        upper_bound=60.0,
        description="In-band signal-to-noise ratio in dB",
    ),
)


@dataclass(frozen=True)
class ProtocolTaxonomy:
    """Deterministic 3-level hierarchy: Super-Family (L1) -> Modulation (L2) -> Leaf (L3)."""

    super_families: tuple[str, ...]
    modulation_families: tuple[str, ...]
    leaf_protocols: tuple[str, ...]
    mod_to_super: Mapping[str, str]
    leaf_to_mod: Mapping[str, str]
    super_to_mods: Mapping[str, tuple[str, ...]] = field(init=False)
    mod_to_leaves: Mapping[str, tuple[str, ...]] = field(init=False)
    leaf_to_super: Mapping[str, str] = field(init=False)
    super_index: Mapping[str, int] = field(init=False)
    mod_index: Mapping[str, int] = field(init=False)
    leaf_index: Mapping[str, int] = field(init=False)

    def __post_init__(self) -> None:
        if len(set(self.super_families)) != len(self.super_families):
            raise ValueError("Duplicate entries in super_families.")
        if len(set(self.modulation_families)) != len(self.modulation_families):
            raise ValueError("Duplicate entries in modulation_families.")
        if len(set(self.leaf_protocols)) != len(self.leaf_protocols):
            raise ValueError("Duplicate entries in leaf_protocols.")

        super_set = set(self.super_families)
        mod_set = set(self.modulation_families)
        leaf_set = set(self.leaf_protocols)

        if set(self.mod_to_super.keys()) != mod_set:
            raise ValueError("mod_to_super keys must match modulation_families exactly.")
        if not set(self.mod_to_super.values()).issubset(super_set):
            raise ValueError("mod_to_super contains unknown super-family parent.")
        if set(self.leaf_to_mod.keys()) != leaf_set:
            raise ValueError("leaf_to_mod keys must match leaf_protocols exactly.")
        if not set(self.leaf_to_mod.values()).issubset(mod_set):
            raise ValueError("leaf_to_mod contains unknown modulation-family parent.")

        s2m: dict[str, list[str]] = {f: [] for f in self.super_families}
        for m in self.modulation_families:
            s2m[self.mod_to_super[m]].append(m)

        m2l: dict[str, list[str]] = {m: [] for m in self.modulation_families}
        l2s: dict[str, str] = {}
        for c in self.leaf_protocols:
            m = self.leaf_to_mod[c]
            m2l[m].append(c)
            l2s[c] = self.mod_to_super[m]

        for f, children in s2m.items():
            if not children:
                raise ValueError(f"Super-family '{f}' has no modulation children.")
        for m, children in m2l.items():
            if not children:
                raise ValueError(f"Modulation family '{m}' has no leaf protocols.")

        object.__setattr__(self, "super_to_mods", {f: tuple(v) for f, v in s2m.items()})
        object.__setattr__(self, "mod_to_leaves", {m: tuple(v) for m, v in m2l.items()})
        object.__setattr__(self, "leaf_to_super", l2s)
        object.__setattr__(self, "super_index", {f: i for i, f in enumerate(self.super_families)})
        object.__setattr__(self, "mod_index", {m: i for i, m in enumerate(self.modulation_families)})
        object.__setattr__(self, "leaf_index", {c: i for i, c in enumerate(self.leaf_protocols)})

    def to_dict(self) -> dict[str, Any]:
        return {
            "super_families": list(self.super_families),
            "modulation_families": list(self.modulation_families),
            "leaf_protocols": list(self.leaf_protocols),
            "mod_to_super": dict(self.mod_to_super),
            "leaf_to_mod": dict(self.leaf_to_mod),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProtocolTaxonomy":
        return cls(
            super_families=tuple(str(x) for x in data["super_families"]),
            modulation_families=tuple(str(x) for x in data["modulation_families"]),
            leaf_protocols=tuple(str(x) for x in data["leaf_protocols"]),
            mod_to_super={str(k): str(v) for k, v in data["mod_to_super"].items()},
            leaf_to_mod={str(k): str(v) for k, v in data["leaf_to_mod"].items()},
        )


def build_default_100class_em_taxonomy() -> ProtocolTaxonomy:
    """Build 100-class open-spectrum RF protocol hierarchy (8 L1 -> 24 L2 -> 100 L3)."""
    hierarchy_spec: tuple[tuple[str, tuple[tuple[str, tuple[str, ...]], ...]], ...] = (
        (
            "OFDM_MULTI_CARRIER",
            (
                (
                    "OFDM_WLAN_CP",
                    (
                        "WIFI_80211A_20M",
                        "WIFI_80211N_HT20",
                        "WIFI_80211N_HT40",
                        "WIFI_80211AC_VHT80",
                        "WIFI_80211AX_HE20",
                        "WIFI_80211P_DSRC_10M",
                    ),
                ),
                (
                    "OFDM_CELLULAR_DL",
                    (
                        "LTE_FDD_5M",
                        "LTE_FDD_10M",
                        "LTE_FDD_20M",
                        "NR_5G_SCS15_20M",
                        "NR_5G_SCS30_40M",
                        "NB_IOT_INBAND",
                    ),
                ),
                (
                    "OFDM_BROADCAST_UAV",
                    (
                        "DVB_T_8K",
                        "DVB_T2_16K",
                        "DAB_MODE1",
                        "DRM_MODE_A",
                        "UAV_OCUSYNC_10M",
                        "UAV_OCUSYNC_20M",
                    ),
                ),
            ),
        ),
        (
            "SINGLE_CARRIER_PSK_QAM",
            (
                (
                    "SC_BPSK_QPSK_SAT",
                    (
                        "DVB_S_QPSK",
                        "DVB_S2_QPSK",
                        "IRIDIUM_DQPSK",
                        "INMARSAT_BGAN_QPSK",
                        "NOAA_HRPT_BPSK",
                        "CCSDS_BPSK_TM",
                    ),
                ),
                (
                    "SC_HIGH_ORDER_QAM",
                    (
                        "DVB_S2_8PSK",
                        "DVB_S2_16APSK",
                        "DVB_S2X_32APSK",
                        "DOCSIS_64QAM",
                        "DOCSIS_256QAM",
                        "MICROWAVE_BACKHAUL_128QAM",
                    ),
                ),
                (
                    "SC_PI4_DQPSK_LAND",
                    (
                        "TETRA_PI4_DQPSK",
                        "P25_PHASE2_HDQPSK",
                        "APCO_CQPSK",
                        "AIS_PI4_LINK_VARIANT",
                    ),
                ),
            ),
        ),
        (
            "CONTINUOUS_PHASE_FSK_GFSK",
            (
                (
                    "CPM_BLE_WPAN_GFSK",
                    (
                        "BLE_1M_GFSK",
                        "BLE_2M_GFSK",
                        "BLE_CODED_S8",
                        "BT_CLASSIC_BR_GFSK",
                        "DECT_GFSK",
                    ),
                ),
                (
                    "CPM_GMSK_MARITIME_CELL",
                    (
                        "GSM_GMSK_200K",
                        "AIS_VHF_GMSK",
                        "VDES_GMSK",
                        "MOBITEX_GMSK",
                    ),
                ),
                (
                    "CPM_4FSK_DMR_PMR",
                    (
                        "DMR_TIER2_4FSK",
                        "NXDN_6K25_4FSK",
                        "P25_PHASE1_C4FM",
                        "DSTAR_GMSK_4K8",
                        "POCSAG_2FSK_1200",
                    ),
                ),
            ),
        ),
        (
            "CHIRP_SPREAD_SPECTRUM",
            (
                (
                    "CSS_LORA_SUBGHZ",
                    (
                        "LORA_SF7_125K",
                        "LORA_SF9_125K",
                        "LORA_SF12_125K",
                        "LORA_SF7_250K",
                        "LORA_SF10_500K",
                    ),
                ),
                (
                    "CSS_LORA_2G4_BLE",
                    (
                        "LORA_2G4_SF7_406K",
                        "LORA_2G4_SF10_812K",
                        "IEEE802154A_CSS",
                    ),
                ),
                (
                    "CSS_LONG_RANGE_PROP",
                    (
                        "LORA_FHSS_LR",
                        "CHIRP_TELEMETRY_NB",
                        "ELRS_LORA_900",
                    ),
                ),
            ),
        ),
        (
            "DIRECT_SEQUENCE_SPREAD_SPECTRUM",
            (
                (
                    "DSSS_OQPSK_IOT",
                    (
                        "ZIGBEE_802154_2G4",
                        "THREAD_802154_OQPSK",
                        "WIRELESSHART_OQPSK",
                        "ISA100_11A_OQPSK",
                    ),
                ),
                (
                    "DSSS_GNSS_BPSK_BOC",
                    (
                        "GPS_L1CA_BPSK1",
                        "GALILEO_E1_CBOC",
                        "BEIDOU_B1I_BPSK2",
                        "GLONASS_L1OF_FDMA_DSSS",
                    ),
                ),
                (
                    "DSSS_LEGACY_CDMA",
                    (
                        "WIFI_80211B_CCK11",
                        "WCDMA_UMTS_5M",
                        "CDMA2000_1X",
                        "GLOBALSTAR_CDMA",
                    ),
                ),
            ),
        ),
        (
            "PULSE_POSITION_OOK_ASK",
            (
                (
                    "PPM_AVIONICS_1090",
                    (
                        "ADSB_1090ES_PPM",
                        "MODE_S_SHORT_PPM",
                        "UAT_978_CPFSK_PULSE",
                        "ACARS_VHF_AM_MSK",
                    ),
                ),
                (
                    "OOK_ISM_REMOTE",
                    (
                        "KEYFOB_433_OOK_PWM",
                        "TPMS_315_OOK_MANCHESTER",
                        "WEATHER_433_OOK_PPM",
                        "RFID_UHF_GEN2_ASK",
                    ),
                ),
                (
                    "UWB_IMPULSE_RADIO",
                    (
                        "UWB_802154Z_HRP",
                        "UWB_802154A_BPM_BPSK",
                    ),
                ),
            ),
        ),
        (
            "RADAR_FMCW_PULSE",
            (
                (
                    "RADAR_AUTOMOTIVE_FMCW",
                    (
                        "AUTO_RADAR_77G_FAST_CHIRP",
                        "AUTO_RADAR_24G_ISM_FMCW",
                        "ALTIMETER_4G3_FMCW",
                    ),
                ),
                (
                    "RADAR_PULSED_DOPPLER",
                    (
                        "ATC_ASR_PULSED_S",
                        "WEATHER_NEXRAD_PULSED",
                        "MARINE_X_BAND_MAGNETRON",
                    ),
                ),
                (
                    "RADAR_PHASE_CODED",
                    (
                        "BARKER13_PHASE_RADAR",
                        "FRANK_POLYPHASE_RADAR",
                        "COSTAS_HOPPED_RADAR",
                    ),
                ),
            ),
        ),
        (
            "ANALOG_FM_AM_SSB",
            (
                (
                    "ANALOG_FM_VOICE_BC",
                    (
                        "WBFM_BROADCAST_200K",
                        "NBFM_VHF_12K5",
                        "NOAA_APT_FM_137M",
                        "FRS_GMRS_NBFM",
                    ),
                ),
                (
                    "ANALOG_AM_AVIATION",
                    (
                        "AM_AIRBAND_VHF_8K33",
                        "AM_BROADCAST_MW",
                        "VOR_NAV_AM_FM",
                    ),
                ),
                (
                    "ANALOG_SSB_CW_HF",
                    (
                        "HF_USB_VOICE_3K",
                        "HF_LSB_AMATEUR_3K",
                        "HF_CW_MORSE_OOK",
                    ),
                ),
            ),
        ),
    )

    super_families: list[str] = []
    mod_families: list[str] = []
    leaves: list[str] = []
    mod_to_super: dict[str, str] = {}
    leaf_to_mod: dict[str, str] = {}

    for sf, mod_list in hierarchy_spec:
        super_families.append(sf)
        for mf, leaf_list in mod_list:
            mod_families.append(mf)
            mod_to_super[mf] = sf
            for lf in leaf_list:
                leaves.append(lf)
                leaf_to_mod[lf] = mf

    return ProtocolTaxonomy(
        super_families=tuple(super_families),
        modulation_families=tuple(mod_families),
        leaf_protocols=tuple(leaves),
        mod_to_super=mod_to_super,
        leaf_to_mod=leaf_to_mod,
    )


def build_wild_rf_taxonomy(
    records_or_defaults: Sequence[Mapping[str, Any]] | Mapping[str, str] | None = None,
) -> ProtocolTaxonomy:
    """Build 3-level real-RF taxonomy mapping 7 super-families -> modulation -> leaf protocols.

    Compatible with `v4.0` `conformal_calibrator_v40.json` and `wild_disjoint_bundle_v40.npz`.
    """
    if records_or_defaults is None:
        default_spec: tuple[tuple[str, tuple[tuple[str, tuple[str, ...]], ...]], ...] = (
            (
                "FSK_CPM",
                (
                    ("CPM_GFSK", ("BT_GFSK", "GFSK", "GSM_GMSK")),
                    ("CPM_2FSK", ("ISM_FSK", "POCSAG_FSK")),
                    ("CPM_4FSK", ("DMR_FSK",)),
                ),
            ),
            (
                "OOK_ASK",
                (
                    ("OOK_ISM", ("ISM_OOK", "KEYFOB_OOK", "TPMS_OOK")),
                    ("OOK_PPM", ("ADSB_OOK",)),
                ),
            ),
            (
                "PSK_QAM",
                (
                    ("SC_BPSK_QPSK", ("SAT_PSK", "BPSK", "QPSK")),
                    ("SC_HIGH_PSK_QAM", ("8PSK", "16QAM")),
                ),
            ),
            (
                "OFDM",
                (
                    ("OFDM_CP", ("WIFI_OFDM", "OFDM", "LTE_OFDM", "NR5G_OFDM")),
                    ("OFDM_NBIOT", ("NBIOT_OFDM",)),
                ),
            ),
            (
                "CSS",
                (
                    ("CSS_LORA", ("LORA_CSS", "LoRa-CSS")),
                    ("CSS_WPAN", ("IEEE802154_CSS",)),
                ),
            ),
            (
                "FM_ANALOG",
                (
                    ("FM_VOICE", ("FM_WBFM", "FM", "NBFM_VHF")),
                    ("AM_AVIATION", ("AM_AIRBAND",)),
                ),
            ),
            (
                "MULTI_EMITTER",
                (
                    ("MULTI_CW_COCHANNEL", ("CW_HF_WAV", "COCHANNEL_MIX")),
                ),
            ),
        )
        super_fams: list[str] = []
        mod_fams: list[str] = []
        leaves: list[str] = []
        m2s: dict[str, str] = {}
        l2m: dict[str, str] = {}
        for sf, mlist in default_spec:
            super_fams.append(sf)
            for mf, llist in mlist:
                mod_fams.append(mf)
                m2s[mf] = sf
                for lf in llist:
                    leaves.append(lf)
                    l2m[lf] = mf
        return ProtocolTaxonomy(
            super_families=tuple(super_fams),
            modulation_families=tuple(mod_fams),
            leaf_protocols=tuple(leaves),
            mod_to_super=m2s,
            leaf_to_mod=l2m,
        )

    # Dynamic construction from leaf_to_family Mapping or record list
    leaf_to_super_in: dict[str, str] = {}
    leaf_to_mod_in: dict[str, str] = {}
    if isinstance(records_or_defaults, Mapping):
        for lf, sf in records_or_defaults.items():
            lf_s = str(lf)
            sf_s = str(sf)
            leaf_to_super_in[lf_s] = sf_s
            leaf_to_mod_in[lf_s] = PROTOCOL_TO_MOD_FAMILY.get(lf_s, f"MOD_{sf_s}_{lf_s}")
    else:
        for rec in records_or_defaults:
            lf_s = str(rec.get("protocol") or rec.get("leaf") or rec.get("label") or "").strip()
            if not lf_s:
                continue
            sf_s = str(rec.get("super_family") or rec.get("family") or PROTOCOL_TO_SUPERFAMILY.get(lf_s, "MULTI_EMITTER")).strip()
            mf_s = str(rec.get("modulation_family") or PROTOCOL_TO_MOD_FAMILY.get(lf_s, f"MOD_{sf_s}_{lf_s}")).strip()
            leaf_to_super_in[lf_s] = sf_s
            leaf_to_mod_in[lf_s] = mf_s

    if not leaf_to_super_in:
        return build_wild_rf_taxonomy(None)

    super_list: list[str] = list(CANONICAL_SUPERFAMILIES)
    for sf in leaf_to_super_in.values():
        if sf not in super_list:
            super_list.append(sf)

    # Ensure every canonical super-family has at least one child if present in super_list
    used_supers = set(leaf_to_super_in.values())
    final_supers = tuple(sf for sf in super_list if sf in used_supers)
    mod_list: list[str] = []
    m2s = {}
    for lf in leaf_to_super_in:
        mf = leaf_to_mod_in[lf]
        sf = leaf_to_super_in[lf]
        if mf not in m2s:
            mod_list.append(mf)
            m2s[mf] = sf
        elif m2s[mf] != sf:
            mf = f"{mf}_{sf}"
            leaf_to_mod_in[lf] = mf
            if mf not in m2s:
                mod_list.append(mf)
                m2s[mf] = sf

    return ProtocolTaxonomy(
        super_families=final_supers,
        modulation_families=tuple(mod_list),
        leaf_protocols=tuple(leaf_to_super_in.keys()),
        mod_to_super=m2s,
        leaf_to_mod=leaf_to_mod_in,
    )


def _alpha_to_exact_fraction(alpha: float | Fraction) -> Fraction:
    if isinstance(alpha, Fraction):
        frac = alpha
    else:
        if not (isinstance(alpha, (int, float)) and math.isfinite(alpha)):
            raise ValueError(f"alpha must be finite real, got {alpha!r}")
        frac = Fraction(str(float(alpha)))
    if not (Fraction(0, 1) < frac < Fraction(1, 1)):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")
    return frac


def min_resolvable_sample_size(alpha: float | Fraction) -> int:
    """Exact deterministic Mondrian resolvability threshold m_min(alpha) = ceil(1/alpha) - 1."""
    frac = _alpha_to_exact_fraction(alpha)
    inv = Fraction(1, 1) / frac
    ceil_inv = (inv.numerator + inv.denominator - 1) // inv.denominator
    return int(ceil_inv - 1)


def exact_rational_mondrian_diagnostics(m_c: int, alpha: float | Fraction) -> dict[str, Any]:
    """Exact zero-rounding-error rational identities for Theorem 1A."""
    if not isinstance(m_c, int) or isinstance(m_c, bool) or m_c < 0:
        raise ValueError(f"m_c must be a non-negative int, got {m_c!r}")
    a = _alpha_to_exact_fraction(alpha)
    n_tot = m_c + 1
    min_p = Fraction(1, n_tot)
    m_req = min_resolvable_sample_size(a)
    is_resolvable = m_c >= m_req
    prod = n_tot * a
    floor_prod = prod.numerator // prod.denominator
    exact_miscov = Fraction(floor_prod, n_tot)
    exact_cov = Fraction(1, 1) - exact_miscov
    prod_cov = n_tot * (Fraction(1, 1) - a)
    ceil_prod_cov = (prod_cov.numerator + prod_cov.denominator - 1) // prod_cov.denominator
    max_rand_rej = min(Fraction(1, 1), Fraction(n_tot, 1) * a)
    min_rand_false_incl = Fraction(1, 1) - max_rand_rej
    min_sib_weight = max(Fraction(0, 1), Fraction(1, 1) - Fraction(n_tot, 1) * a)
    return {
        "m_c": m_c,
        "alpha": a,
        "m_min_resolvable": m_req,
        "min_possible_p_value": min_p,
        "is_resolvable": is_resolvable,
        "quantile_order_rank": ceil_prod_cov,
        "quantile_is_infinite": bool(ceil_prod_cov > m_c),
        "exact_deterministic_coverage": exact_cov,
        "exact_deterministic_miscoverage": exact_miscov,
        "max_randomized_rejection_prob": max_rand_rej,
        "min_randomized_false_inclusion_prob": min_rand_false_incl,
        "min_shrinkage_sibling_weight_fraction": min_sib_weight,
    }


def _validate_weights(
    n_cal: int,
    cal_weights: np.ndarray | Sequence[float] | None,
    test_weight: float,
) -> tuple[np.ndarray, float, bool]:
    tw = float(test_weight)
    if not (math.isfinite(tw) and tw > 0.0):
        raise ValueError(f"test_weight must be positive finite, got {test_weight!r}")
    if cal_weights is None:
        w = np.ones(n_cal, dtype=np.float64)
        return w, tw, bool(1.0 <= tw + 1e-15)
    w = np.asarray(cal_weights, dtype=np.float64).reshape(-1)
    if w.shape[0] != n_cal:
        raise ValueError(f"cal_weights length {w.shape[0]} != n_cal {n_cal}")
    if n_cal > 0 and (not np.all(np.isfinite(w)) or np.any(w <= 0.0)):
        raise ValueError("All calibration weights must be strictly positive and finite.")
    barber_monotone = bool(n_cal == 0 or np.max(w) <= tw + 1e-15)
    return w, tw, barber_monotone


def weighted_conformal_pvalue(
    cal_scores: np.ndarray | Sequence[float],
    test_score: float,
    *,
    cal_weights: np.ndarray | Sequence[float] | None = None,
    test_weight: float = 1.0,
) -> float:
    scores = np.asarray(cal_scores, dtype=np.float64).reshape(-1)
    n_cal = int(scores.shape[0])
    w, tw, _ = _validate_weights(n_cal, cal_weights, test_weight)
    total_w = float(np.sum(w)) + tw
    if n_cal == 0:
        return 1.0
    ge_mass = float(np.sum(w[scores >= float(test_score)]))
    return float((tw + ge_mass) / total_w)


def weighted_conformal_quantile(
    cal_scores: np.ndarray | Sequence[float],
    alpha: float | Fraction,
    *,
    cal_weights: np.ndarray | Sequence[float] | None = None,
    test_weight: float = 1.0,
) -> float:
    a_frac = _alpha_to_exact_fraction(alpha)
    a = float(a_frac)
    scores = np.asarray(cal_scores, dtype=np.float64).reshape(-1)
    n_cal = int(scores.shape[0])

    if cal_weights is None and abs(float(test_weight) - 1.0) <= 1e-15:
        if n_cal < min_resolvable_sample_size(a_frac):
            return float("inf")
        n_tot = n_cal + 1
        prod = n_tot * (Fraction(1, 1) - a_frac)
        rank = (prod.numerator + prod.denominator - 1) // prod.denominator
        if rank > n_cal:
            return float("inf")
        ordered = np.sort(scores)
        return float(ordered[rank - 1])

    w, tw, _ = _validate_weights(n_cal, cal_weights, test_weight)
    total_w = float(np.sum(w)) + tw
    if n_cal == 0 or (tw / total_w) > a + 1e-15:
        return float("inf")

    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    w_sorted = w[order]
    cum_w = np.cumsum(w_sorted)
    target = (1.0 - a) * total_w
    tol = 1e-12 * total_w
    hits = np.flatnonzero(cum_w >= target - tol)
    if hits.size == 0:
        return float("inf")
    return float(s_sorted[int(hits[0])])


def effective_weight_resolvability(
    cal_weights: np.ndarray | Sequence[float] | None,
    n_cal: int,
    alpha: float | Fraction,
    test_weight: float = 1.0,
) -> tuple[bool, float]:
    a_frac = _alpha_to_exact_fraction(alpha)
    if cal_weights is None and abs(float(test_weight) - 1.0) <= 1e-15:
        m_min = min_resolvable_sample_size(a_frac)
        return bool(n_cal >= m_min), float(1.0 / (n_cal + 1))
    w, tw, _ = _validate_weights(n_cal, cal_weights, test_weight)
    min_p = float(tw / (float(np.sum(w)) + tw))
    return bool(min_p <= float(a_frac) + 1e-15), min_p


def make_exponential_decay_weights(n_cal: int, decay_rho: float) -> np.ndarray:
    if not (0.0 < decay_rho <= 1.0):
        raise ValueError(f"decay_rho must lie in (0, 1], got {decay_rho}")
    if n_cal == 0:
        return np.empty(0, dtype=np.float64)
    if abs(decay_rho - 1.0) <= 1e-15:
        return np.ones(n_cal, dtype=np.float64)
    exponents = np.arange(n_cal, 0, -1, dtype=np.float64)
    return np.power(float(decay_rho), exponents)


@dataclass
class BackgroundNoveltyGate:
    """Explicit Background-Null Conformal Gate controlling P_{Q_0}(unseen accepted) <= alpha_nov."""

    alpha_nov: float
    cal_knownness_scores: np.ndarray
    cal_weights: np.ndarray | None = None
    test_weight: float = 1.0
    is_resolvable: bool = field(init=False)
    min_possible_p_value: float = field(init=False)
    acceptance_threshold: float = field(init=False)
    barber_monotone_weights: bool = field(init=False)

    def __post_init__(self) -> None:
        self.cal_knownness_scores = np.asarray(self.cal_knownness_scores, dtype=np.float64).reshape(-1)
        n_bg = int(self.cal_knownness_scores.shape[0])
        w, tw, is_mono = _validate_weights(n_bg, self.cal_weights, self.test_weight)
        self.barber_monotone_weights = is_mono
        resolvable, min_p = effective_weight_resolvability(
            self.cal_weights, n_bg, self.alpha_nov, tw
        )
        self.is_resolvable = resolvable
        self.min_possible_p_value = min_p
        self.acceptance_threshold = weighted_conformal_quantile(
            self.cal_knownness_scores,
            self.alpha_nov,
            cal_weights=self.cal_weights,
            test_weight=tw,
        )
        if n_bg > 0:
            order = np.argsort(self.cal_knownness_scores, kind="mergesort")
            self._s_sorted = self.cal_knownness_scores[order]
            self._suffix_w = np.cumsum(w[order][::-1])[::-1]
            self._total_w = float(self._suffix_w[0]) + tw
        else:
            self._s_sorted = np.empty(0, dtype=np.float64)
            self._suffix_w = np.empty(0, dtype=np.float64)
            self._total_w = tw

    def evaluate(self, knownness_score: float, *, test_weight: float | None = None) -> dict[str, Any]:
        if test_weight is None or abs(float(test_weight) - self.test_weight) <= 1e-15:
            if self._s_sorted.size == 0:
                p_bg = 1.0
            else:
                idx = int(np.searchsorted(self._s_sorted, float(knownness_score), side="left"))
                ge_mass = 0.0 if idx >= self._s_sorted.size else float(self._suffix_w[idx])
                p_bg = float((self.test_weight + ge_mass) / self._total_w)
        else:
            p_bg = weighted_conformal_pvalue(
                self.cal_knownness_scores,
                float(knownness_score),
                cal_weights=self.cal_weights,
                test_weight=float(test_weight),
            )
        passed_as_known = bool(p_bg <= self.alpha_nov + 1e-15)
        return {
            "passed_as_known": passed_as_known,
            "novelty_p_value": p_bg,
            "alpha_nov": self.alpha_nov,
            "threshold_knownness": (
                None if not math.isfinite(self.acceptance_threshold) else float(self.acceptance_threshold)
            ),
            "is_resolvable": self.is_resolvable,
        }

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "alpha_nov": float(self.alpha_nov),
            "cal_knownness_scores": self.cal_knownness_scores.tolist(),
            "cal_weights": None if self.cal_weights is None else np.asarray(self.cal_weights, dtype=np.float64).tolist(),
            "test_weight": float(self.test_weight),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "BackgroundNoveltyGate":
        cw = state.get("cal_weights")
        return cls(
            alpha_nov=float(state["alpha_nov"]),
            cal_knownness_scores=np.asarray(state["cal_knownness_scores"], dtype=np.float64),
            cal_weights=None if cw is None else np.asarray(cw, dtype=np.float64),
            test_weight=float(state.get("test_weight", 1.0)),
        )


@dataclass(frozen=True)
class PhysicalProfileBox:
    """Certified simultaneous confidence hyperrectangle for theta_phys in R^d."""

    attribute_names: tuple[str, ...]
    point_estimate: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    alpha_phys: float
    region_mode: Literal["max_residual", "bonferroni_coord"]
    is_finite_certified: bool

    def contains(self, theta_true: np.ndarray | Sequence[float]) -> bool:
        t = np.asarray(theta_true, dtype=np.float64).reshape(-1)
        if t.shape != self.lower.shape:
            raise ValueError(f"Expected shape {self.lower.shape}, got {t.shape}")
        return bool(np.all((t >= self.lower - 1e-12) & (t <= self.upper + 1e-12)))

    def widths(self) -> np.ndarray:
        return self.upper - self.lower

    def log10_volume(self) -> float:
        w = self.widths()
        if not np.all(np.isfinite(w)):
            return float("inf")
        return float(np.sum(np.log10(np.maximum(w, 1e-30))))

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha_phys": float(self.alpha_phys),
            "region_mode": str(self.region_mode),
            "is_finite_certified": bool(self.is_finite_certified),
            "intervals": {
                name: {
                    "estimate": float(self.point_estimate[i]),
                    "lower": float(self.lower[i]),
                    "upper": float(self.upper[i]),
                    "half_width": float(0.5 * (self.upper[i] - self.lower[i])),
                }
                for i, name in enumerate(self.attribute_names)
            },
        }


class PhysicalProfileConformalCalibrator:
    """Theorem 2A calibrator for simultaneous 6-D physical-profile confidence hyperrectangles."""

    def __init__(
        self,
        *,
        alpha_phys: float = 0.05,
        attributes: Sequence[PhysicalAttributeSpec] = DEFAULT_PHYSICAL_ATTRIBUTES,
        region_mode: Literal["max_residual", "bonferroni_coord"] = "max_residual",
        coord_scales: np.ndarray | Sequence[float] | None = None,
    ) -> None:
        _alpha_to_exact_fraction(alpha_phys)
        if region_mode not in ("max_residual", "bonferroni_coord"):
            raise ValueError(f"Unsupported region_mode: {region_mode}")
        self.alpha_phys = float(alpha_phys)
        self.attributes = tuple(attributes)
        self.dim = len(self.attributes)
        self.region_mode: Literal["max_residual", "bonferroni_coord"] = region_mode
        if coord_scales is None:
            self.coord_scales = np.ones(self.dim, dtype=np.float64)
        else:
            sc = np.asarray(coord_scales, dtype=np.float64).reshape(-1)
            if sc.shape != (self.dim,) or np.any(sc <= 0.0) or not np.all(np.isfinite(sc)):
                raise ValueError("coord_scales must be positive finite length-d vector.")
            self.coord_scales = sc

        self._lower_domain = np.array([a.lower_bound for a in self.attributes], dtype=np.float64)
        self._upper_domain = np.array([a.upper_bound for a in self.attributes], dtype=np.float64)
        self._q_max: float = float("inf")
        self._q_coords: np.ndarray = np.full(self.dim, float("inf"), dtype=np.float64)
        self._cal_max_residuals: np.ndarray = np.empty(0, dtype=np.float64)
        self._cal_coord_residuals: np.ndarray = np.empty((0, self.dim), dtype=np.float64)
        self._cal_weights: np.ndarray | None = None
        self._is_fitted: bool = False

    def fit(
        self,
        theta_pred: np.ndarray,
        theta_true: np.ndarray,
        *,
        local_sigma: np.ndarray | None = None,
        cal_weights: np.ndarray | Sequence[float] | None = None,
        test_weight: float = 1.0,
    ) -> "PhysicalProfileConformalCalibrator":
        pred = np.asarray(theta_pred, dtype=np.float64)
        true = np.asarray(theta_true, dtype=np.float64)
        if pred.ndim != 2 or pred.shape != true.shape or pred.shape[1] != self.dim:
            raise ValueError(f"Expected (n, {self.dim}) arrays, got {pred.shape} and {true.shape}")
        n = pred.shape[0]
        if local_sigma is None:
            denom = np.broadcast_to(self.coord_scales, (n, self.dim))
        else:
            ls = np.asarray(local_sigma, dtype=np.float64)
            if ls.shape != pred.shape or np.any(ls <= 0.0) or not np.all(np.isfinite(ls)):
                raise ValueError("local_sigma must match theta_pred shape and be strictly positive.")
            denom = ls * self.coord_scales[None, :]

        u = np.abs(true - pred) / denom
        m_scores = np.max(u, axis=1)
        self._cal_coord_residuals = u
        self._cal_max_residuals = m_scores
        self._cal_weights = None if cal_weights is None else np.asarray(cal_weights, dtype=np.float64).reshape(-1)

        self._q_max = weighted_conformal_quantile(
            m_scores, self.alpha_phys, cal_weights=self._cal_weights, test_weight=test_weight
        )
        alpha_coord = _alpha_to_exact_fraction(self.alpha_phys) / Fraction(self.dim, 1)
        self._q_coords = np.array(
            [
                weighted_conformal_quantile(
                    u[:, k], alpha_coord, cal_weights=self._cal_weights, test_weight=test_weight
                )
                for k in range(self.dim)
            ],
            dtype=np.float64,
        )
        self._is_fitted = True
        return self

    @property
    def calibration_max_residuals(self) -> np.ndarray:
        return self._cal_max_residuals.copy()

    def predict_box(
        self,
        theta_pred: np.ndarray | Sequence[float],
        *,
        local_sigma: np.ndarray | Sequence[float] | None = None,
    ) -> PhysicalProfileBox:
        if not self._is_fitted:
            raise RuntimeError("PhysicalProfileConformalCalibrator is not fitted.")
        p = np.asarray(theta_pred, dtype=np.float64).reshape(-1)
        if p.shape != (self.dim,):
            raise ValueError(f"Expected theta_pred of shape ({self.dim},), got {p.shape}")
        if local_sigma is None:
            scale = self.coord_scales
        else:
            ls = np.asarray(local_sigma, dtype=np.float64).reshape(-1)
            if ls.shape != (self.dim,) or np.any(ls <= 0.0):
                raise ValueError("local_sigma must be positive length-d vector.")
            scale = ls * self.coord_scales

        radii = (self._q_max if self.region_mode == "max_residual" else self._q_coords) * scale
        finite_cert = bool(np.all(np.isfinite(radii)))
        lo = np.where(np.isfinite(radii), p - radii, self._lower_domain)
        hi = np.where(np.isfinite(radii), p + radii, self._upper_domain)
        lo = np.clip(lo, self._lower_domain, self._upper_domain)
        hi = np.clip(hi, self._lower_domain, self._upper_domain)
        lo_final = np.minimum(lo, hi)
        hi_final = np.maximum(lo, hi)
        return PhysicalProfileBox(
            attribute_names=tuple(a.name for a in self.attributes),
            point_estimate=p,
            lower=lo_final,
            upper=hi_final,
            alpha_phys=self.alpha_phys,
            region_mode=self.region_mode,
            is_finite_certified=finite_cert,
        )

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "alpha_phys": float(self.alpha_phys),
            "region_mode": str(self.region_mode),
            "coord_scales": self.coord_scales.tolist(),
            "attributes": [asdict(a) for a in self.attributes],
            "q_max": None if not math.isfinite(self._q_max) else float(self._q_max),
            "q_coords": [None if not math.isfinite(float(x)) else float(x) for x in self._q_coords],
            "cal_max_residuals": self._cal_max_residuals.tolist(),
            "cal_coord_residuals": self._cal_coord_residuals.tolist(),
            "cal_weights": None if self._cal_weights is None else self._cal_weights.tolist(),
            "is_fitted": bool(self._is_fitted),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "PhysicalProfileConformalCalibrator":
        attrs = tuple(PhysicalAttributeSpec(**a) for a in state.get("attributes", [])) or DEFAULT_PHYSICAL_ATTRIBUTES
        obj = cls(
            alpha_phys=float(state["alpha_phys"]),
            attributes=attrs,
            region_mode=str(state.get("region_mode", "max_residual")),  # type: ignore[arg-type]
            coord_scales=state.get("coord_scales"),
        )
        qm = state.get("q_max")
        obj._q_max = float("inf") if qm is None else float(qm)
        qc = state.get("q_coords", [])
        if qc:
            obj._q_coords = np.array([float("inf") if v is None else float(v) for v in qc], dtype=np.float64)
        obj._cal_max_residuals = np.asarray(state.get("cal_max_residuals", []), dtype=np.float64)
        obj._cal_coord_residuals = np.asarray(
            state.get("cal_coord_residuals", np.empty((0, obj.dim))), dtype=np.float64
        )
        cw = state.get("cal_weights")
        obj._cal_weights = None if cw is None else np.asarray(cw, dtype=np.float64)
        obj._is_fitted = bool(state.get("is_fitted", False))
        return obj


@dataclass(frozen=True)
class HierarchicalConformalConfig:
    """Configuration for the 3-Level Hierarchical Mondrian Conformal Gate."""

    alpha_super: float = 0.01
    alpha_mod: float = 0.015
    alpha_leaf: float = 0.025
    alpha_novelty: float = 0.05
    alpha_phys: float = 0.05
    gating_mode: Literal["bonferroni_topdown", "by_simes_path", "prds_simes_path"] = "bonferroni_topdown"
    leaf_tail_policy: Literal["strict_abstain", "bounded_shrinkage"] = "strict_abstain"
    weight_decay: float = 1.0
    class_balanced_parent_weights: bool = False
    phys_region_mode: Literal["max_residual", "bonferroni_coord"] = "max_residual"
    require_unique_parent_groups: bool = True

    def __post_init__(self) -> None:
        for _, val in (
            ("alpha_super", self.alpha_super),
            ("alpha_mod", self.alpha_mod),
            ("alpha_leaf", self.alpha_leaf),
            ("alpha_novelty", self.alpha_novelty),
            ("alpha_phys", self.alpha_phys),
        ):
            _alpha_to_exact_fraction(val)
        if not (0.0 < self.alpha_super + self.alpha_mod + self.alpha_leaf < 1.0):
            raise ValueError("Total tree error budget alpha_super + alpha_mod + alpha_leaf must be in (0, 1).")
        if not (0.0 < self.weight_decay <= 1.0):
            raise ValueError(f"weight_decay must lie in (0, 1], got {self.weight_decay}")
        if self.gating_mode not in ("bonferroni_topdown", "by_simes_path", "prds_simes_path"):
            raise ValueError(f"Unknown gating_mode: {self.gating_mode}")
        if self.leaf_tail_policy not in ("strict_abstain", "bounded_shrinkage"):
            raise ValueError(f"Unknown leaf_tail_policy: {self.leaf_tail_policy}")

    @property
    def alpha_tree_total(self) -> float:
        return float(
            _alpha_to_exact_fraction(self.alpha_super)
            + _alpha_to_exact_fraction(self.alpha_mod)
            + _alpha_to_exact_fraction(self.alpha_leaf)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha_super": float(self.alpha_super),
            "alpha_mod": float(self.alpha_mod),
            "alpha_leaf": float(self.alpha_leaf),
            "alpha_novelty": float(self.alpha_novelty),
            "alpha_phys": float(self.alpha_phys),
            "gating_mode": str(self.gating_mode),
            "leaf_tail_policy": str(self.leaf_tail_policy),
            "weight_decay": float(self.weight_decay),
            "class_balanced_parent_weights": bool(self.class_balanced_parent_weights),
            "phys_region_mode": str(self.phys_region_mode),
            "require_unique_parent_groups": bool(self.require_unique_parent_groups),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HierarchicalConformalConfig":
        return cls(
            alpha_super=float(data.get("alpha_super", 0.01)),
            alpha_mod=float(data.get("alpha_mod", 0.015)),
            alpha_leaf=float(data.get("alpha_leaf", 0.025)),
            alpha_novelty=float(data.get("alpha_novelty", 0.05)),
            alpha_phys=float(data.get("alpha_phys", 0.05)),
            gating_mode=str(data.get("gating_mode", "bonferroni_topdown")),  # type: ignore[arg-type]
            leaf_tail_policy=str(data.get("leaf_tail_policy", "strict_abstain")),  # type: ignore[arg-type]
            weight_decay=float(data.get("weight_decay", 1.0)),
            class_balanced_parent_weights=bool(data.get("class_balanced_parent_weights", False)),
            phys_region_mode=str(data.get("phys_region_mode", "max_residual")),  # type: ignore[arg-type]
            require_unique_parent_groups=bool(data.get("require_unique_parent_groups", True)),
        )


@dataclass(frozen=True)
class HierarchicalPredictionResult:
    """Structured open-spectrum conformal decision with multi-level certificates."""

    decision: Literal[
        "KNOWN_LEAF_CERTIFIED",
        "KNOWN_ANCESTOR_ABSTAIN_LEAF",
        "UNKNOWN_NOVEL_EMITTER",
    ]
    novelty_gate_passed: bool | None
    novelty_p_value: float | None
    super_family_set: tuple[str, ...]
    modulation_family_set: tuple[str, ...]
    certified_leaf_set: tuple[str, ...]
    abstained_tail_leaves: tuple[str, ...]
    frontier_prediction_set: tuple[tuple[str, str], ...]
    shrinkage_advisory_leaves: tuple[dict[str, Any], ...]
    physical_profile_box: PhysicalProfileBox | None
    audit_metadata: dict[str, Any]

    def covers_leaf(self, true_leaf: str, taxonomy: ProtocolTaxonomy) -> bool:
        true_mod = taxonomy.leaf_to_mod[true_leaf]
        true_super = taxonomy.leaf_to_super[true_leaf]
        for level, node in self.frontier_prediction_set:
            if level == "leaf" and node == true_leaf:
                return True
            if level == "modulation" and node == true_mod:
                return True
            if level == "super_family" and node == true_super:
                return True
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "novelty_gate_passed": self.novelty_gate_passed,
            "novelty_p_value": self.novelty_p_value,
            "super_family_set": list(self.super_family_set),
            "modulation_family_set": list(self.modulation_family_set),
            "certified_leaf_set": list(self.certified_leaf_set),
            "abstained_tail_leaves": list(self.abstained_tail_leaves),
            "frontier_prediction_set": [
                {"level": lvl, "node": nd} for lvl, nd in self.frontier_prediction_set
            ],
            "shrinkage_advisory_leaves": list(self.shrinkage_advisory_leaves),
            "physical_profile_box": (
                None if self.physical_profile_box is None else self.physical_profile_box.to_dict()
            ),
            "audit_metadata": self.audit_metadata,
        }


@dataclass
class HierarchicalConformalDecision:
    """v4.0-compatible conformal decision payload alongside 3-level hierarchy fields."""

    accepted_families: list[str]
    best_family: str
    best_family_pvalue: float
    family_pvalues: dict[str, float]
    family_cal_counts: dict[str, int]
    status: str  # "FAMILY_AND_LEAF_CALIBRATED" | "FAMILY_OK_LEAF_UNRESOLVED" | "NO_FAMILY_ACCEPTED_OOD"
    accepted_leaves: list[str]
    best_leaf: str
    best_leaf_pvalue: float | None
    best_leaf_cal_count: int
    top_leaf_shortlist: list[tuple[str, float]]
    alpha_family: float
    alpha_leaf: float
    decision: str = "KNOWN_LEAF_CERTIFIED"
    modulation_family_set: list[str] = field(default_factory=list)
    abstained_tail_leaves: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _simes_combine(p_values: Sequence[float], *, arbitrary_dependence: bool) -> float:
    m = len(p_values)
    if m == 0:
        return 1.0
    p_sorted = sorted(float(p) for p in p_values)
    raw = min((m / float(k + 1)) * p_sorted[k] for k in range(m))
    if arbitrary_dependence:
        harmonic_m = sum(1.0 / float(k) for k in range(1, m + 1))
        return float(min(1.0, harmonic_m * raw))
    return float(min(1.0, raw))


class HierarchicalMondrianCalibrator:
    """3-Level Hierarchical Mondrian Conformal Prediction & Novelty-Gating Engine.

    Supports both:
      - ``agy1_score_matrix``: native 3-level AGY-1 score-matrix conformal calibration;
      - ``v40_mahalanobis_116d``: upgraded 2-level 116-D v4.0 calibrator preserving exact
        shrinkage Mahalanobis nonconformity scoring alongside 3-level hierarchy.
    """

    def __init__(
        self,
        taxonomy: ProtocolTaxonomy | None = None,
        config: HierarchicalConformalConfig | None = None,
        physical_attributes: Sequence[PhysicalAttributeSpec] = DEFAULT_PHYSICAL_ATTRIBUTES,
        phys_coord_scales: np.ndarray | Sequence[float] | None = None,
        *,
        scorer_mode: Literal["agy1_score_matrix", "v40_mahalanobis_116d"] = "agy1_score_matrix",
    ) -> None:
        self.taxonomy = taxonomy if taxonomy is not None else build_wild_rf_taxonomy()
        self.config = config or HierarchicalConformalConfig()
        self.physical_attributes = tuple(physical_attributes)
        self.phys_coord_scales = phys_coord_scales
        self.scorer_mode: Literal["agy1_score_matrix", "v40_mahalanobis_116d"] = scorer_mode

        self._super_scores: dict[str, np.ndarray] = {}
        self._super_weights: dict[str, np.ndarray | None] = {}
        self._super_cache: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self._super_resolvable: dict[str, bool] = {}

        self._mod_scores: dict[str, np.ndarray] = {}
        self._mod_weights: dict[str, np.ndarray | None] = {}
        self._mod_cache: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self._mod_resolvable: dict[str, bool] = {}

        self._leaf_scores: dict[str, np.ndarray] = {}
        self._leaf_weights: dict[str, np.ndarray | None] = {}
        self._leaf_cache: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self._leaf_counts: dict[str, int] = {}
        self._leaf_resolvable: dict[str, bool] = {}
        self._leaf_min_sibling_weight: dict[str, float] = {}

        self.novelty_gate: BackgroundNoveltyGate | None = None
        self.phys_calibrator: PhysicalProfileConformalCalibrator | None = None
        self._is_fitted: bool = False

        # Optional v4.0 116-D Mahalanobis scorer parameters (preserved on v4.0 -> v5.0 uplift)
        self._v40_params: dict[str, Any] | None = None
        # Optional feature-vector prototype scorer for direct L0/GDN vector evaluation
        self._feat_scorer: dict[str, Any] | None = None

    @staticmethod
    def _build_sorted_suffix_cache(
        scores: np.ndarray,
        weights: np.ndarray | None,
        test_weight: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        n = int(scores.shape[0])
        if n == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), float(test_weight)
        w = np.ones(n, dtype=np.float64) if weights is None else weights
        order = np.argsort(scores, kind="mergesort")
        s_sorted = scores[order]
        w_sorted = w[order]
        suffix_w = np.cumsum(w_sorted[::-1])[::-1]
        total_w = float(suffix_w[0]) + float(test_weight)
        return s_sorted, suffix_w, total_w

    @staticmethod
    def _fast_cached_pvalue(
        cache: tuple[np.ndarray, np.ndarray, float],
        test_score: float,
        test_weight: float = 1.0,
    ) -> float:
        s_sorted, suffix_w, total_w = cache
        n = int(s_sorted.shape[0])
        if n == 0:
            return 1.0
        idx = int(np.searchsorted(s_sorted, float(test_score), side="left"))
        ge_mass = 0.0 if idx >= n else float(suffix_w[idx])
        return float((test_weight + ge_mass) / total_w)

    def _build_node_weights(
        self,
        node_indices: np.ndarray,
        leaf_labels: Sequence[str],
        sample_weights: np.ndarray | None,
        *,
        apply_class_balance: bool,
    ) -> np.ndarray | None:
        m = int(node_indices.shape[0])
        if m == 0:
            return None
        need_weights = (
            self.config.weight_decay < 1.0
            or sample_weights is not None
            or apply_class_balance
        )
        if not need_weights:
            return None

        w = make_exponential_decay_weights(m, self.config.weight_decay)
        if sample_weights is not None:
            w = w * sample_weights[node_indices]
        if apply_class_balance:
            counts: dict[str, int] = {}
            for idx in node_indices:
                lbl = leaf_labels[int(idx)]
                counts[lbl] = counts.get(lbl, 0) + 1
            min_count = min(counts.values())
            bal = np.array(
                [float(min_count) / float(counts[leaf_labels[int(idx)]]) for idx in node_indices],
                dtype=np.float64,
            )
            w = w * bal
        max_w = float(np.max(w))
        if max_w > 1.0:
            w = w / max_w
        return w

    def fit(
        self,
        *,
        leaf_labels: Sequence[str],
        super_nonconf_scores: np.ndarray,
        mod_nonconf_scores: np.ndarray,
        leaf_nonconf_scores: np.ndarray,
        parent_group_ids: Sequence[str] | None = None,
        sample_weights: np.ndarray | Sequence[float] | None = None,
        bg_knownness_scores: np.ndarray | Sequence[float] | None = None,
        bg_weights: np.ndarray | Sequence[float] | None = None,
        phys_pred: np.ndarray | None = None,
        phys_true: np.ndarray | None = None,
        phys_local_sigma: np.ndarray | None = None,
    ) -> "HierarchicalMondrianCalibrator":
        n = len(leaf_labels)
        if n == 0:
            raise ValueError("Calibration set cannot be empty.")

        if parent_group_ids is not None:
            if len(parent_group_ids) != n:
                raise ValueError("parent_group_ids length must match leaf_labels.")
            if self.config.require_unique_parent_groups and len(set(parent_group_ids)) != n:
                raise ValueError(
                    "Duplicate parent_group_ids detected in calibration set. "
                    "Calibration captures must be independent at parent-group level."
                )

        s_mat = np.asarray(super_nonconf_scores, dtype=np.float64)
        m_mat = np.asarray(mod_nonconf_scores, dtype=np.float64)
        l_mat = np.asarray(leaf_nonconf_scores, dtype=np.float64)
        if s_mat.shape != (n, len(self.taxonomy.super_families)):
            raise ValueError(f"super_nonconf_scores shape mismatch: {s_mat.shape}")
        if m_mat.shape != (n, len(self.taxonomy.modulation_families)):
            raise ValueError(f"mod_nonconf_scores shape mismatch: {m_mat.shape}")
        if l_mat.shape != (n, len(self.taxonomy.leaf_protocols)):
            raise ValueError(f"leaf_nonconf_scores shape mismatch: {l_mat.shape}")

        sw = None
        if sample_weights is not None:
            sw = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
            if sw.shape != (n,) or np.any(sw <= 0.0) or not np.all(np.isfinite(sw)):
                raise ValueError("sample_weights must be strictly positive finite length-n vector.")

        super_buckets: dict[str, list[int]] = {f: [] for f in self.taxonomy.super_families}
        mod_buckets: dict[str, list[int]] = {m: [] for m in self.taxonomy.modulation_families}
        leaf_buckets: dict[str, list[int]] = {c: [] for c in self.taxonomy.leaf_protocols}
        for i, lbl in enumerate(leaf_labels):
            if lbl not in self.taxonomy.leaf_index:
                raise ValueError(f"Unknown leaf protocol label: {lbl!r}")
            mod_lbl = self.taxonomy.leaf_to_mod[lbl]
            sup_lbl = self.taxonomy.leaf_to_super[lbl]
            leaf_buckets[lbl].append(i)
            mod_buckets[mod_lbl].append(i)
            super_buckets[sup_lbl].append(i)

        for f in self.taxonomy.super_families:
            idx = np.array(super_buckets[f], dtype=np.int64)
            col = self.taxonomy.super_index[f]
            scores = s_mat[idx, col] if idx.size > 0 else np.empty(0, dtype=np.float64)
            w = self._build_node_weights(
                idx,
                leaf_labels,
                sw,
                apply_class_balance=self.config.class_balanced_parent_weights,
            )
            res, _ = effective_weight_resolvability(w, int(idx.size), self.config.alpha_super, 1.0)
            self._super_scores[f] = scores
            self._super_weights[f] = w
            self._super_cache[f] = self._build_sorted_suffix_cache(scores, w, 1.0)
            self._super_resolvable[f] = res

        for m in self.taxonomy.modulation_families:
            idx = np.array(mod_buckets[m], dtype=np.int64)
            col = self.taxonomy.mod_index[m]
            scores = m_mat[idx, col] if idx.size > 0 else np.empty(0, dtype=np.float64)
            w = self._build_node_weights(
                idx,
                leaf_labels,
                sw,
                apply_class_balance=self.config.class_balanced_parent_weights,
            )
            res, _ = effective_weight_resolvability(w, int(idx.size), self.config.alpha_mod, 1.0)
            self._mod_scores[m] = scores
            self._mod_weights[m] = w
            self._mod_cache[m] = self._build_sorted_suffix_cache(scores, w, 1.0)
            self._mod_resolvable[m] = res

        a_leaf_frac = _alpha_to_exact_fraction(self.config.alpha_leaf)
        for c in self.taxonomy.leaf_protocols:
            idx = np.array(leaf_buckets[c], dtype=np.int64)
            col = self.taxonomy.leaf_index[c]
            m_c = int(idx.size)
            scores = l_mat[idx, col] if m_c > 0 else np.empty(0, dtype=np.float64)
            w = self._build_node_weights(idx, leaf_labels, sw, apply_class_balance=False)
            res, _ = effective_weight_resolvability(w, m_c, a_leaf_frac, 1.0)
            self._leaf_scores[c] = scores
            self._leaf_weights[c] = w
            self._leaf_cache[c] = self._build_sorted_suffix_cache(scores, w, 1.0)
            self._leaf_counts[c] = m_c
            self._leaf_resolvable[c] = res
            self._leaf_min_sibling_weight[c] = float(
                max(Fraction(0, 1), Fraction(1, 1) - Fraction(m_c + 1, 1) * a_leaf_frac)
            )

        if bg_knownness_scores is not None:
            bg_arr = np.asarray(bg_knownness_scores, dtype=np.float64).reshape(-1)
            bg_w = None
            if bg_weights is not None:
                bg_w = np.asarray(bg_weights, dtype=np.float64).reshape(-1)
            elif self.config.weight_decay < 1.0:
                bg_w = make_exponential_decay_weights(int(bg_arr.shape[0]), self.config.weight_decay)
            self.novelty_gate = BackgroundNoveltyGate(
                alpha_nov=self.config.alpha_novelty,
                cal_knownness_scores=bg_arr,
                cal_weights=bg_w,
                test_weight=1.0,
            )
        else:
            self.novelty_gate = None

        if phys_pred is not None and phys_true is not None:
            all_idx = np.arange(n, dtype=np.int64)
            phys_w = self._build_node_weights(
                all_idx,
                leaf_labels,
                sw,
                apply_class_balance=self.config.class_balanced_parent_weights,
            )
            self.phys_calibrator = PhysicalProfileConformalCalibrator(
                alpha_phys=self.config.alpha_phys,
                attributes=self.physical_attributes,
                region_mode=self.config.phys_region_mode,
                coord_scales=self.phys_coord_scales,
            ).fit(
                phys_pred,
                phys_true,
                local_sigma=phys_local_sigma,
                cal_weights=phys_w,
                test_weight=1.0,
            )
        else:
            self.phys_calibrator = None

        self._is_fitted = True
        return self

    def fit_from_feature_vectors(
        self,
        features: np.ndarray,
        leaf_labels: Sequence[str],
        *,
        parent_group_ids: Sequence[str] | None = None,
        bg_features: np.ndarray | None = None,
        phys_pred: np.ndarray | None = None,
        phys_true: np.ndarray | None = None,
    ) -> "HierarchicalMondrianCalibrator":
        """Fit a diagonal-standardized Mahalanobis prototype scorer directly from feature vectors."""
        x = np.asarray(features, dtype=np.float64)
        n, d = x.shape
        if n != len(leaf_labels):
            raise ValueError("features row count must match leaf_labels")
        if parent_group_ids is not None:
            if len(parent_group_ids) != n:
                raise ValueError("parent_group_ids length must match leaf_labels")
            if self.config.require_unique_parent_groups and len(set(parent_group_ids)) != n:
                raise ValueError("Duplicate parent_group_ids detected in calibration set.")

        mu_g = np.mean(x, axis=0)
        sd_g = np.maximum(np.std(x, axis=0), 1e-4)
        z = np.clip((x - mu_g) / sd_g, -25.0, 25.0)

        def _fit_proto_bank(node_names: Sequence[str], label_fn: Any) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
            buckets: dict[str, list[int]] = {nm: [] for nm in node_names}
            for i, lf in enumerate(leaf_labels):
                buckets[label_fn(lf)].append(i)
            mus: dict[str, np.ndarray] = {}
            vars_: dict[str, np.ndarray] = {}
            for nm in node_names:
                idxs = buckets[nm]
                if idxs:
                    zn = z[idxs]
                    mus[nm] = np.mean(zn, axis=0)
                    vars_[nm] = np.maximum(np.var(zn, axis=0), 0.15)
                else:
                    mus[nm] = np.zeros((d,), dtype=np.float64)
                    vars_[nm] = np.ones((d,), dtype=np.float64)
            return mus, vars_

        s_mu, s_var = _fit_proto_bank(self.taxonomy.super_families, lambda lf: self.taxonomy.leaf_to_super[lf])
        m_mu, m_var = _fit_proto_bank(self.taxonomy.modulation_families, lambda lf: self.taxonomy.leaf_to_mod[lf])
        l_mu, l_var = _fit_proto_bank(self.taxonomy.leaf_protocols, lambda lf: lf)

        def _score_bank(z_in: np.ndarray, names: Sequence[str], mus: Mapping[str, np.ndarray], vars_: Mapping[str, np.ndarray]) -> np.ndarray:
            mat = np.empty((z_in.shape[0], len(names)), dtype=np.float64)
            for col, nm in enumerate(names):
                diff = z_in - mus[nm][None, :]
                mat[:, col] = np.mean((diff * diff) / vars_[nm][None, :], axis=1)
            return mat

        s_scores = _score_bank(z, self.taxonomy.super_families, s_mu, s_var)
        m_scores = _score_bank(z, self.taxonomy.modulation_families, m_mu, m_var)
        l_scores = _score_bank(z, self.taxonomy.leaf_protocols, l_mu, l_var)

        bg_known = None
        if bg_features is not None and len(bg_features) > 0:
            zb = np.clip((np.asarray(bg_features, dtype=np.float64) - mu_g) / sd_g, -25.0, 25.0)
            sb = _score_bank(zb, self.taxonomy.super_families, s_mu, s_var)
            bg_known = -np.min(sb, axis=1)

        self._feat_scorer = {
            "dim": int(d),
            "mu_global": mu_g,
            "sd_global": sd_g,
            "super_mu": s_mu,
            "super_var": s_var,
            "mod_mu": m_mu,
            "mod_var": m_var,
            "leaf_mu": l_mu,
            "leaf_var": l_var,
        }
        return self.fit(
            leaf_labels=leaf_labels,
            super_nonconf_scores=s_scores,
            mod_nonconf_scores=m_scores,
            leaf_nonconf_scores=l_scores,
            parent_group_ids=parent_group_ids,
            bg_knownness_scores=bg_known,
            phys_pred=phys_pred,
            phys_true=phys_true,
        )

    def summary(self) -> dict[str, Any]:
        if not self._is_fitted:
            raise RuntimeError("Calibrator is not fitted.")
        return {
            "scorer_mode": self.scorer_mode,
            "n_super_families": len(self.taxonomy.super_families),
            "n_super_resolvable": sum(self._super_resolvable.values()),
            "n_mod_families": len(self.taxonomy.modulation_families),
            "n_mod_resolvable": sum(self._mod_resolvable.values()),
            "n_leaves": len(self.taxonomy.leaf_protocols),
            "n_leaves_resolvable": sum(self._leaf_resolvable.values()),
            "n_leaves_unresolvable_tail": sum(not v for v in self._leaf_resolvable.values()),
            "min_leaf_count_required_at_alpha_leaf": min_resolvable_sample_size(self.config.alpha_leaf),
            "alpha_tree_total": self.config.alpha_tree_total,
            "novelty_gate_enabled": self.novelty_gate is not None,
            "novelty_gate_resolvable": (
                None if self.novelty_gate is None else self.novelty_gate.is_resolvable
            ),
            "physical_box_enabled": self.phys_calibrator is not None,
        }

    def _bounded_shrinkage_leaf_pvalue(self, leaf: str, leaf_score: float) -> tuple[float, float]:
        m_c = self._leaf_counts[leaf]
        a_leaf = self.config.alpha_leaf
        w_sib_needed = max(0.0, (1.0 / a_leaf) - float(m_c + 1))
        mod = self.taxonomy.leaf_to_mod[leaf]
        sib_leaves = [c for c in self.taxonomy.mod_to_leaves[mod] if c != leaf]
        sib_scores_list = [self._leaf_scores[s] for s in sib_leaves if self._leaf_scores[s].size > 0]
        if w_sib_needed <= 1e-15 or not sib_scores_list:
            p_self = weighted_conformal_pvalue(
                self._leaf_scores[leaf], leaf_score, cal_weights=self._leaf_weights[leaf]
            )
            return p_self, 0.0

        sib_scores = np.concatenate(sib_scores_list)
        n_sib = int(sib_scores.shape[0])
        per_sib_w = min(1.0, w_sib_needed / float(n_sib))
        own_scores = self._leaf_scores[leaf]
        own_w = (
            np.ones(own_scores.shape[0], dtype=np.float64)
            if self._leaf_weights[leaf] is None
            else self._leaf_weights[leaf]
        )
        sib_w = np.full(n_sib, per_sib_w, dtype=np.float64)
        all_scores = np.concatenate([own_scores, sib_scores])
        all_w = np.concatenate([own_w, sib_w])
        total_w = float(np.sum(all_w)) + 1.0
        sib_frac = float(np.sum(sib_w) / total_w)
        p_val = weighted_conformal_pvalue(all_scores, leaf_score, cal_weights=all_w, test_weight=1.0)
        return p_val, sib_frac

    def _compute_scores_from_116d(self, x_116: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        assert self._v40_params is not None
        p = self._v40_params
        arr = np.asarray(x_116, dtype=np.float64)
        x_cap = arr if arr.ndim == 1 else np.median(arr, axis=0)
        mu_g = p["mu_global"]
        sd_g = p["sd_global"]
        z = np.clip((x_cap - mu_g) / sd_g, -25.0, 25.0)
        inv_g = p["inv_cov_global"]

        def _mahal(mu_v: np.ndarray, inv_c: np.ndarray) -> float:
            d = z - mu_v
            return float(max(0.0, d @ inv_c @ d)) / float(z.size)

        s_vec = np.empty(len(self.taxonomy.super_families), dtype=np.float64)
        for i, sf in enumerate(self.taxonomy.super_families):
            mu_f = p["family_centroids"].get(sf, np.zeros_like(z))
            inv_f = p["family_inv_covs"].get(sf, inv_g)
            s_vec[i] = _mahal(mu_f, inv_f)

        l_vec = np.empty(len(self.taxonomy.leaf_protocols), dtype=np.float64)
        for i, lf in enumerate(self.taxonomy.leaf_protocols):
            sf = self.taxonomy.leaf_to_super[lf]
            inv_f = p["family_inv_covs"].get(sf, inv_g)
            mu_l = p["leaf_centroids"].get(lf, np.zeros_like(z))
            l_vec[i] = _mahal(mu_l, inv_f)

        m_vec = np.empty(len(self.taxonomy.modulation_families), dtype=np.float64)
        for i, mf in enumerate(self.taxonomy.modulation_families):
            child_indices = [self.taxonomy.leaf_index[lf] for lf in self.taxonomy.mod_to_leaves[mf]]
            m_vec[i] = float(np.min(l_vec[child_indices])) if child_indices else float(np.min(s_vec))

        knownness = float(-np.min(s_vec))
        return s_vec, m_vec, l_vec, knownness

    def _compute_scores_from_feat_vec(self, x_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        assert self._feat_scorer is not None
        fs = self._feat_scorer
        z = np.clip((np.asarray(x_vec, dtype=np.float64).reshape(-1) - fs["mu_global"]) / fs["sd_global"], -25.0, 25.0)

        def _vec(names: Sequence[str], mus: Mapping[str, np.ndarray], vars_: Mapping[str, np.ndarray]) -> np.ndarray:
            out = np.empty(len(names), dtype=np.float64)
            for col, nm in enumerate(names):
                diff = z - mus[nm]
                out[col] = float(np.mean((diff * diff) / vars_[nm]))
            return out

        s_vec = _vec(self.taxonomy.super_families, fs["super_mu"], fs["super_var"])
        m_vec = _vec(self.taxonomy.modulation_families, fs["mod_mu"], fs["mod_var"])
        l_vec = _vec(self.taxonomy.leaf_protocols, fs["leaf_mu"], fs["leaf_var"])
        return s_vec, m_vec, l_vec, float(-np.min(s_vec))

    def predict_one(
        self,
        *,
        super_nonconf: np.ndarray | Sequence[float],
        mod_nonconf: np.ndarray | Sequence[float],
        leaf_nonconf: np.ndarray | Sequence[float],
        knownness_score: float | None = None,
        phys_pred: np.ndarray | Sequence[float] | None = None,
        phys_local_sigma: np.ndarray | Sequence[float] | None = None,
        apply_novelty_gate: bool = True,
    ) -> HierarchicalPredictionResult:
        if not self._is_fitted:
            raise RuntimeError("Calibrator must be fitted before prediction.")

        s_vec = np.asarray(super_nonconf, dtype=np.float64).reshape(-1)
        m_vec = np.asarray(mod_nonconf, dtype=np.float64).reshape(-1)
        l_vec = np.asarray(leaf_nonconf, dtype=np.float64).reshape(-1)

        phys_box: PhysicalProfileBox | None = None
        if self.phys_calibrator is not None and phys_pred is not None:
            phys_box = self.phys_calibrator.predict_box(phys_pred, local_sigma=phys_local_sigma)

        nov_passed: bool | None = None
        nov_p: float | None = None
        if apply_novelty_gate and self.novelty_gate is not None:
            if knownness_score is None:
                knownness_score = float(-np.min(s_vec))
            gate_out = self.novelty_gate.evaluate(float(knownness_score))
            nov_passed = bool(gate_out["passed_as_known"])
            nov_p = float(gate_out["novelty_p_value"])
            if not nov_passed:
                return HierarchicalPredictionResult(
                    decision="UNKNOWN_NOVEL_EMITTER",
                    novelty_gate_passed=False,
                    novelty_p_value=nov_p,
                    super_family_set=(),
                    modulation_family_set=(),
                    certified_leaf_set=(),
                    abstained_tail_leaves=(),
                    frontier_prediction_set=(),
                    shrinkage_advisory_leaves=(),
                    physical_profile_box=phys_box,
                    audit_metadata={
                        "rejected_by": "background_null_novelty_gate",
                        "gating_mode": self.config.gating_mode,
                        "alpha_novelty": self.config.alpha_novelty,
                        "alpha_tree_total": self.config.alpha_tree_total,
                    },
                )

        p_super: dict[str, float] = {}
        for f in self.taxonomy.super_families:
            col = self.taxonomy.super_index[f]
            p_super[f] = self._fast_cached_pvalue(self._super_cache[f], float(s_vec[col]))

        p_mod: dict[str, float] = {}
        for m in self.taxonomy.modulation_families:
            col = self.taxonomy.mod_index[m]
            p_mod[m] = self._fast_cached_pvalue(self._mod_cache[m], float(m_vec[col]))

        p_leaf: dict[str, float] = {}
        for c in self.taxonomy.leaf_protocols:
            col = self.taxonomy.leaf_index[c]
            p_leaf[c] = self._fast_cached_pvalue(self._leaf_cache[c], float(l_vec[col]))

        alpha_tot = self.config.alpha_tree_total

        if self.config.gating_mode == "bonferroni_topdown":
            accepted_super = [
                f
                for f in self.taxonomy.super_families
                if (not self._super_resolvable[f]) or (p_super[f] > self.config.alpha_super)
            ]
        else:
            arb = self.config.gating_mode == "by_simes_path"
            accepted_super = [
                f
                for f in self.taxonomy.super_families
                if (not self._super_resolvable[f])
                or (_simes_combine([p_super[f], 1.0, 1.0], arbitrary_dependence=arb) > alpha_tot)
            ]
        accepted_super_set = set(accepted_super)

        accepted_mod: list[str] = []
        unres_mod_covered_by_super: set[str] = set()
        for m in self.taxonomy.modulation_families:
            f = self.taxonomy.mod_to_super[m]
            if f not in accepted_super_set:
                continue
            if not self.taxonomy.mod_to_leaves.get(m):
                if not self._mod_resolvable[m]:
                    unres_mod_covered_by_super.add(f)
                continue
            if self.config.gating_mode == "bonferroni_topdown":
                if (not self._mod_resolvable[m]) or (p_mod[m] > self.config.alpha_mod):
                    accepted_mod.append(m)
            else:
                arb = self.config.gating_mode == "by_simes_path"
                if (not self._mod_resolvable[m]) or (
                    _simes_combine([p_super[f], p_mod[m], 1.0], arbitrary_dependence=arb) > alpha_tot
                ):
                    accepted_mod.append(m)
        accepted_mod_set = set(accepted_mod)

        certified_leaves: list[str] = []
        abstained_tail_leaves: list[str] = []
        mods_covering_abstained_leaves: set[str] = set()
        shrinkage_advisory: list[dict[str, Any]] = []

        for c in self.taxonomy.leaf_protocols:
            m = self.taxonomy.leaf_to_mod[c]
            f = self.taxonomy.leaf_to_super[c]
            if m not in accepted_mod_set:
                continue
            if not self._leaf_resolvable[c]:
                abstained_tail_leaves.append(c)
                mods_covering_abstained_leaves.add(m)
                if self.config.leaf_tail_policy == "bounded_shrinkage":
                    col = self.taxonomy.leaf_index[c]
                    p_sh, sib_frac = self._bounded_shrinkage_leaf_pvalue(c, float(l_vec[col]))
                    if p_sh > self.config.alpha_leaf:
                        shrinkage_advisory.append(
                            {
                                "leaf": c,
                                "p_shrinkage": p_sh,
                                "sibling_weight_fraction": sib_frac,
                                "warning": "UNCERTIFIED_UNDER_CROSS_LEAF_SHIFT",
                            }
                        )
                continue
            if self.config.gating_mode == "bonferroni_topdown":
                if p_leaf[c] > self.config.alpha_leaf:
                    certified_leaves.append(c)
            else:
                arb = self.config.gating_mode == "by_simes_path"
                p_path = _simes_combine([p_super[f], p_mod[m], p_leaf[c]], arbitrary_dependence=arb)
                if p_path > alpha_tot:
                    certified_leaves.append(c)

        frontier: list[tuple[str, str]] = []
        for c in certified_leaves:
            frontier.append(("leaf", c))
        for m in accepted_mod:
            if m in mods_covering_abstained_leaves:
                frontier.append(("modulation", m))
        for f in accepted_super:
            if f in unres_mod_covered_by_super:
                frontier.append(("super_family", f))

        if not frontier:
            decision: Literal[
                "KNOWN_LEAF_CERTIFIED",
                "KNOWN_ANCESTOR_ABSTAIN_LEAF",
                "UNKNOWN_NOVEL_EMITTER",
            ] = "UNKNOWN_NOVEL_EMITTER"
        elif certified_leaves:
            decision = "KNOWN_LEAF_CERTIFIED"
        else:
            decision = "KNOWN_ANCESTOR_ABSTAIN_LEAF"

        return HierarchicalPredictionResult(
            decision=decision,
            novelty_gate_passed=nov_passed,
            novelty_p_value=nov_p,
            super_family_set=tuple(accepted_super),
            modulation_family_set=tuple(accepted_mod),
            certified_leaf_set=tuple(certified_leaves),
            abstained_tail_leaves=tuple(abstained_tail_leaves),
            frontier_prediction_set=tuple(frontier),
            shrinkage_advisory_leaves=tuple(shrinkage_advisory),
            physical_profile_box=phys_box,
            audit_metadata={
                "gating_mode": self.config.gating_mode,
                "leaf_tail_policy": self.config.leaf_tail_policy,
                "alpha_super": self.config.alpha_super,
                "alpha_mod": self.config.alpha_mod,
                "alpha_leaf": self.config.alpha_leaf,
                "alpha_tree_total": alpha_tot,
                "n_frontier_nodes": len(frontier),
                "has_leaf_abstention": bool(abstained_tail_leaves),
                "p_super": p_super,
                "p_mod": p_mod,
                "p_leaf": p_leaf,
                "s_super": {f: float(s_vec[self.taxonomy.super_index[f]]) for f in self.taxonomy.super_families},
                "s_mod": {m: float(m_vec[self.taxonomy.mod_index[m]]) for m in self.taxonomy.modulation_families},
                "s_leaf": {c: float(l_vec[self.taxonomy.leaf_index[c]]) for c in self.taxonomy.leaf_protocols},
            },
        )

    def predict_from_116d(
        self,
        x_116: np.ndarray,
        *,
        phys_pred: np.ndarray | None = None,
        apply_novelty_gate: bool = True,
    ) -> HierarchicalPredictionResult:
        if self._v40_params is None:
            raise RuntimeError("Calibrator does not have v40_mahalanobis_116d scorer parameters attached.")
        s_vec, m_vec, l_vec, known = self._compute_scores_from_116d(x_116)
        return self.predict_one(
            super_nonconf=s_vec,
            mod_nonconf=m_vec,
            leaf_nonconf=l_vec,
            knownness_score=known,
            phys_pred=phys_pred,
            apply_novelty_gate=apply_novelty_gate,
        )

    def predict_capture(
        self,
        x_capture_windows: np.ndarray,
        *,
        top_k: int = 3,
    ) -> HierarchicalConformalDecision:
        """Backward-compatible capture-level decision interface (for v4.0 116-D or native)."""
        if self._v40_params is not None:
            s_vec, m_vec, l_vec, known = self._compute_scores_from_116d(x_capture_windows)
        elif self._feat_scorer is not None:
            arr = np.asarray(x_capture_windows, dtype=np.float64)
            x_cap = arr if arr.ndim == 1 else np.median(arr, axis=0)
            s_vec, m_vec, l_vec, known = self._compute_scores_from_feat_vec(x_cap)
        else:
            raise RuntimeError("Calibrator requires v40_mahalanobis_116d or fit_from_feature_vectors for predict_capture.")

        res = self.predict_one(
            super_nonconf=s_vec,
            mod_nonconf=m_vec,
            leaf_nonconf=l_vec,
            knownness_score=known,
            apply_novelty_gate=self.novelty_gate is not None,
        )
        p_super = res.audit_metadata.get("p_super", {})
        p_leaf = res.audit_metadata.get("p_leaf", {})

        fam_counts = {f: int(self._super_scores[f].size) for f in self.taxonomy.super_families}
        acc_fams = list(res.super_family_set)
        if acc_fams:
            best_fam = min(acc_fams, key=lambda f: float(s_vec[self.taxonomy.super_index[f]]))
        else:
            best_fam = min(self.taxonomy.super_families, key=lambda f: float(s_vec[self.taxonomy.super_index[f]]))
        best_fam_p = float(p_super.get(best_fam, 0.0))

        leaf_scored = sorted(
            [(lf, round(float(l_vec[self.taxonomy.leaf_index[lf]]), 5)) for lf in self.taxonomy.leaf_protocols],
            key=lambda kv: kv[1],
        )
        shortlist = leaf_scored[:top_k]

        if res.decision == "UNKNOWN_NOVEL_EMITTER":
            status = "NO_FAMILY_ACCEPTED_OOD"
            best_leaf = "UNKNOWN_OOD"
            best_leaf_p = None
            best_leaf_m = 0
        else:
            best_fam_leaves = [
                (lf, sc) for lf, sc in leaf_scored if self.taxonomy.leaf_to_super.get(lf) == best_fam
            ]
            best_leaf = best_fam_leaves[0][0] if best_fam_leaves else (leaf_scored[0][0] if leaf_scored else "UNKNOWN")
            best_leaf_m = int(self._leaf_counts.get(best_leaf, 0))
            best_leaf_p = float(p_leaf.get(best_leaf, 0.0)) if best_leaf in p_leaf else None
            if res.decision == "KNOWN_LEAF_CERTIFIED" and len(res.certified_leaf_set) == 1:
                status = "FAMILY_AND_LEAF_CALIBRATED"
            elif res.decision == "KNOWN_ANCESTOR_ABSTAIN_LEAF":
                status = "FAMILY_OK_LEAF_UNRESOLVED"
            else:
                status = "FAMILY_AND_LEAF_CALIBRATED" if res.certified_leaf_set else "FAMILY_OK_LEAF_UNRESOLVED"

        return HierarchicalConformalDecision(
            accepted_families=acc_fams,
            best_family=best_fam if res.decision != "UNKNOWN_NOVEL_EMITTER" else "UNKNOWN_FAMILY_OOD",
            best_family_pvalue=round(best_fam_p, 5),
            family_pvalues={k: round(float(v), 5) for k, v in p_super.items()},
            family_cal_counts=fam_counts,
            status=status,
            accepted_leaves=list(res.certified_leaf_set),
            best_leaf=best_leaf,
            best_leaf_pvalue=round(best_leaf_p, 5) if best_leaf_p is not None else None,
            best_leaf_cal_count=best_leaf_m,
            top_leaf_shortlist=shortlist,
            alpha_family=float(self.config.alpha_super),
            alpha_leaf=float(self.config.alpha_leaf),
            decision=res.decision,
            modulation_family_set=list(res.modulation_family_set),
            abstained_tail_leaves=list(res.abstained_tail_leaves),
        )

    def evaluate_from_features(
        self,
        l0_features: np.ndarray,
        *,
        gdn_summary: np.ndarray | None = None,
        features_116d: np.ndarray | None = None,
        phys_pred: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Evaluate 3-level conformal gate from available feature vector (116-D, L0-23D+GDN, or explicit score fallback)."""
        x = np.asarray(l0_features, dtype=np.float64).reshape(-1)
        res: HierarchicalPredictionResult | None = None

        if features_116d is not None and self._v40_params is not None:
            x116 = np.asarray(features_116d, dtype=np.float64).reshape(-1)
            exp_dim = int(self._v40_params["mu_global"].size)
            if x116.size != exp_dim:
                raise ValueError(f"Expected {exp_dim}-D features_116d for v40_mahalanobis_116d, got {x116.size}")
            res = self.predict_from_116d(x116, phys_pred=phys_pred)
        elif self._v40_params is not None and x.size == int(self._v40_params["mu_global"].size):
            res = self.predict_from_116d(x, phys_pred=phys_pred)
        elif self._feat_scorer is not None:
            f_dim = int(self._feat_scorer["dim"])
            if x.size == f_dim:
                s_v, m_v, l_v, kn = self._compute_scores_from_feat_vec(x)
                res = self.predict_one(
                    super_nonconf=s_v,
                    mod_nonconf=m_v,
                    leaf_nonconf=l_v,
                    knownness_score=kn,
                    phys_pred=phys_pred,
                )
            elif gdn_summary is not None:
                xg = np.concatenate([x, np.asarray(gdn_summary, dtype=np.float64).reshape(-1)])
                if xg.size == f_dim:
                    s_v, m_v, l_v, kn = self._compute_scores_from_feat_vec(xg)
                    res = self.predict_one(
                        super_nonconf=s_v,
                        mod_nonconf=m_v,
                        leaf_nonconf=l_v,
                        knownness_score=kn,
                        phys_pred=phys_pred,
                    )

        if res is None:
            if self.scorer_mode == "v40_mahalanobis_116d" and self._feat_scorer is None:
                exp_dim = int(self._v40_params["mu_global"].size) if self._v40_params is not None else 116
                raise ValueError(
                    f"v40_mahalanobis_116d calibrator requires {exp_dim}-D features "
                    f"(got l0_features dim={x.size}, features_116d={None if features_116d is None else np.asarray(features_116d).size})."
                )
            # Generic nonconformity score matrix probe aligned with calibrated pool medians (for score-only fit)
            s_vec = np.array(
                [
                    float(np.median(self._super_scores[f])) if self._super_scores[f].size > 0 else 1.0
                    for f in self.taxonomy.super_families
                ],
                dtype=np.float64,
            )
            m_vec = np.array(
                [
                    float(np.median(self._mod_scores[m])) if self._mod_scores[m].size > 0 else 1.0
                    for m in self.taxonomy.modulation_families
                ],
                dtype=np.float64,
            )
            l_vec = np.array(
                [
                    float(np.median(self._leaf_scores[c])) if self._leaf_scores[c].size > 0 else 1.0
                    for c in self.taxonomy.leaf_protocols
                ],
                dtype=np.float64,
            )
            res = self.predict_one(
                super_nonconf=s_vec,
                mod_nonconf=m_vec,
                leaf_nonconf=l_vec,
                knownness_score=None,
                phys_pred=phys_pred,
            )
        return res.to_dict()

    @classmethod
    def from_v40_state_dict(
        cls,
        v40_state: Mapping[str, Any],
        *,
        protocol_to_mod_family: Mapping[str, str] | None = None,
    ) -> "HierarchicalMondrianCalibrator":
        """Deterministically lift a 2-level 116-D `conformal_calibrator_v40.json` into 3-level AGY-1."""
        leaf_to_family = {str(k): str(v) for k, v in v40_state["leaf_to_family"].items()}
        fam_scores = {str(k): np.asarray(v, dtype=np.float64) for k, v in v40_state["family_cal_scores"].items()}
        leaf_scores = {str(k): np.asarray(v, dtype=np.float64) for k, v in v40_state["leaf_cal_scores"].items()}

        mod_lookup = dict(PROTOCOL_TO_MOD_FAMILY)
        if protocol_to_mod_family:
            mod_lookup.update({str(k): str(v) for k, v in protocol_to_mod_family.items()})

        super_list: list[str] = []
        for sf in fam_scores:
            if sf not in super_list:
                super_list.append(sf)
        for sf in leaf_to_family.values():
            if sf not in super_list:
                super_list.append(sf)

        mod_list: list[str] = []
        mod_to_super: dict[str, str] = {}
        leaf_to_mod: dict[str, str] = {}
        leaf_list: list[str] = list(leaf_to_family.keys())

        for lf in leaf_list:
            sf = leaf_to_family[lf]
            mf = mod_lookup.get(lf, f"MOD_{sf}_{lf}")
            if mf in mod_to_super and mod_to_super[mf] != sf:
                mf = f"MOD_{sf}_{lf}"
            if mf not in mod_to_super:
                mod_list.append(mf)
                mod_to_super[mf] = sf
            leaf_to_mod[lf] = mf

        # Ensure every super-family in fam_scores without leaves still has a placeholder mod+leaf if needed
        for sf in super_list:
            if sf not in set(mod_to_super.values()):
                mf = f"MOD_{sf}_DEFAULT"
                lf = f"{sf}_DEFAULT"
                mod_list.append(mf)
                mod_to_super[mf] = sf
                leaf_list.append(lf)
                leaf_to_mod[lf] = mf
                leaf_scores.setdefault(lf, np.empty(0, dtype=np.float64))

        tax = ProtocolTaxonomy(
            super_families=tuple(super_list),
            modulation_families=tuple(mod_list),
            leaf_protocols=tuple(leaf_list),
            mod_to_super=mod_to_super,
            leaf_to_mod=leaf_to_mod,
        )

        alpha_fam = float(v40_state["alpha_family"])
        alpha_lf = float(v40_state["alpha_leaf"])
        # Ensure alpha_super + alpha_mod + alpha_leaf < 1 while honoring alpha_family/alpha_leaf
        alpha_mod = min(alpha_fam, max(1e-4, 0.5 * (1.0 - alpha_fam - alpha_lf)))
        cfg = HierarchicalConformalConfig(
            alpha_super=alpha_fam,
            alpha_mod=alpha_mod,
            alpha_leaf=alpha_lf,
            alpha_novelty=float(v40_state.get("alpha_novelty", 0.05)),
            alpha_phys=float(v40_state.get("alpha_phys", 0.05)),
            gating_mode="bonferroni_topdown",
            leaf_tail_policy="strict_abstain",
            require_unique_parent_groups=True,
        )
        obj = cls(taxonomy=tax, config=cfg, scorer_mode="v40_mahalanobis_116d")

        # Populate L1 (exact bit-for-bit preservation of family_cal_scores)
        for sf in tax.super_families:
            sc = fam_scores.get(sf, np.empty(0, dtype=np.float64))
            res, _ = effective_weight_resolvability(None, int(sc.size), cfg.alpha_super, 1.0)
            obj._super_scores[sf] = sc.copy()
            obj._super_weights[sf] = None
            obj._super_cache[sf] = obj._build_sorted_suffix_cache(sc, None, 1.0)
            obj._super_resolvable[sf] = res

        # Populate L2 by pooling child leaf scores under each modulation family
        for mf in tax.modulation_families:
            child_arrays = [
                leaf_scores[lf] for lf in tax.mod_to_leaves[mf] if lf in leaf_scores and leaf_scores[lf].size > 0
            ]
            sc_m = np.concatenate(child_arrays) if child_arrays else np.empty(0, dtype=np.float64)
            if sc_m.size < min_resolvable_sample_size(cfg.alpha_mod):
                parent_sf = tax.mod_to_super[mf]
                if obj._super_scores.get(parent_sf, np.empty(0)).size >= min_resolvable_sample_size(cfg.alpha_mod):
                    sc_m = obj._super_scores[parent_sf].copy()
            res, _ = effective_weight_resolvability(None, int(sc_m.size), cfg.alpha_mod, 1.0)
            obj._mod_scores[mf] = sc_m
            obj._mod_weights[mf] = None
            obj._mod_cache[mf] = obj._build_sorted_suffix_cache(sc_m, None, 1.0)
            obj._mod_resolvable[mf] = res

        # Populate L3 (exact bit-for-bit preservation of leaf_cal_scores)
        a_leaf_frac = _alpha_to_exact_fraction(cfg.alpha_leaf)
        for lf in tax.leaf_protocols:
            sc_l = leaf_scores.get(lf, np.empty(0, dtype=np.float64))
            m_c = int(sc_l.size)
            res, _ = effective_weight_resolvability(None, m_c, a_leaf_frac, 1.0)
            obj._leaf_scores[lf] = sc_l.copy()
            obj._leaf_weights[lf] = None
            obj._leaf_cache[lf] = obj._build_sorted_suffix_cache(sc_l, None, 1.0)
            obj._leaf_counts[lf] = m_c
            obj._leaf_resolvable[lf] = res
            obj._leaf_min_sibling_weight[lf] = float(
                max(Fraction(0, 1), Fraction(1, 1) - Fraction(m_c + 1, 1) * a_leaf_frac)
            )

        obj._v40_params = {
            "alpha_family": alpha_fam,
            "alpha_leaf": alpha_lf,
            "shrinkage_gamma": float(v40_state["shrinkage_gamma"]),
            "mu_global": np.asarray(v40_state["mu_global"], dtype=np.float64),
            "sd_global": np.asarray(v40_state["sd_global"], dtype=np.float64),
            "inv_cov_global": np.asarray(v40_state["inv_cov_global"], dtype=np.float64),
            "family_centroids": {str(k): np.asarray(v, dtype=np.float64) for k, v in v40_state["family_centroids"].items()},
            "family_inv_covs": {str(k): np.asarray(v, dtype=np.float64) for k, v in v40_state["family_inv_covs"].items()},
            "leaf_centroids": {str(k): np.asarray(v, dtype=np.float64) for k, v in v40_state["leaf_centroids"].items()},
            "leaf_to_family": leaf_to_family,
        }
        obj._is_fitted = True
        return obj

    def to_state_dict(self) -> dict[str, Any]:
        if not self._is_fitted:
            raise RuntimeError("Cannot serialize an unfitted HierarchicalMondrianCalibrator.")

        def _ser_node(scores: dict[str, np.ndarray], weights: dict[str, np.ndarray | None]) -> dict[str, Any]:
            return {
                k: {
                    "scores": scores[k].tolist(),
                    "weights": None if weights.get(k) is None else weights[k].tolist(),  # type: ignore[union-attr]
                }
                for k in sorted(scores.keys())
            }

        v40_ser: dict[str, Any] | None = None
        if self._v40_params is not None:
            vp = self._v40_params
            v40_ser = {
                "alpha_family": float(vp["alpha_family"]),
                "alpha_leaf": float(vp["alpha_leaf"]),
                "shrinkage_gamma": float(vp["shrinkage_gamma"]),
                "mu_global": vp["mu_global"].tolist(),
                "sd_global": vp["sd_global"].tolist(),
                "inv_cov_global": vp["inv_cov_global"].tolist(),
                "family_centroids": {k: v.tolist() for k, v in vp["family_centroids"].items()},
                "family_inv_covs": {k: v.tolist() for k, v in vp["family_inv_covs"].items()},
                "leaf_centroids": {k: v.tolist() for k, v in vp["leaf_centroids"].items()},
                "leaf_to_family": dict(vp["leaf_to_family"]),
            }

        feat_ser: dict[str, Any] | None = None
        if self._feat_scorer is not None:
            fs = self._feat_scorer
            feat_ser = {
                "dim": int(fs["dim"]),
                "mu_global": fs["mu_global"].tolist(),
                "sd_global": fs["sd_global"].tolist(),
                "super_mu": {k: v.tolist() for k, v in fs["super_mu"].items()},
                "super_var": {k: v.tolist() for k, v in fs["super_var"].items()},
                "mod_mu": {k: v.tolist() for k, v in fs["mod_mu"].items()},
                "mod_var": {k: v.tolist() for k, v in fs["mod_var"].items()},
                "leaf_mu": {k: v.tolist() for k, v in fs["leaf_mu"].items()},
                "leaf_var": {k: v.tolist() for k, v in fs["leaf_var"].items()},
            }

        return {
            "schema_version": SCHEMA_VERSION,
            "scorer_mode": self.scorer_mode,
            "config": self.config.to_dict(),
            "taxonomy": self.taxonomy.to_dict(),
            "mondrian_calibrator": {
                "super_pools": _ser_node(self._super_scores, self._super_weights),
                "mod_pools": _ser_node(self._mod_scores, self._mod_weights),
                "leaf_pools": _ser_node(self._leaf_scores, self._leaf_weights),
                "v40_scorer_params": v40_ser,
                "feature_scorer_params": feat_ser,
            },
            "background_novelty_gate": None if self.novelty_gate is None else self.novelty_gate.to_state_dict(),
            "physical_profile_calibrator": (
                None if self.phys_calibrator is None else self.phys_calibrator.to_state_dict()
            ),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "HierarchicalMondrianCalibrator":
        """Restore either a `v5.0` state dict or legacy `v4.0` `conformal_calibrator_v40.json`."""
        if "alpha_family" in state and "schema_version" not in state:
            return cls.from_v40_state_dict(state)

        tax = ProtocolTaxonomy.from_dict(state["taxonomy"])
        cfg = HierarchicalConformalConfig.from_dict(state.get("config", {}))
        scorer_mode = str(state.get("scorer_mode", "agy1_score_matrix"))
        obj = cls(taxonomy=tax, config=cfg, scorer_mode=scorer_mode)  # type: ignore[arg-type]

        mc = state["mondrian_calibrator"]
        for f in tax.super_families:
            ent = mc["super_pools"].get(f, {"scores": [], "weights": None})
            sc = np.asarray(ent["scores"], dtype=np.float64)
            w = None if ent["weights"] is None else np.asarray(ent["weights"], dtype=np.float64)
            res, _ = effective_weight_resolvability(w, int(sc.size), cfg.alpha_super, 1.0)
            obj._super_scores[f] = sc
            obj._super_weights[f] = w
            obj._super_cache[f] = obj._build_sorted_suffix_cache(sc, w, 1.0)
            obj._super_resolvable[f] = res

        for m in tax.modulation_families:
            ent = mc["mod_pools"].get(m, {"scores": [], "weights": None})
            sc = np.asarray(ent["scores"], dtype=np.float64)
            w = None if ent["weights"] is None else np.asarray(ent["weights"], dtype=np.float64)
            res, _ = effective_weight_resolvability(w, int(sc.size), cfg.alpha_mod, 1.0)
            obj._mod_scores[m] = sc
            obj._mod_weights[m] = w
            obj._mod_cache[m] = obj._build_sorted_suffix_cache(sc, w, 1.0)
            obj._mod_resolvable[m] = res

        a_leaf_frac = _alpha_to_exact_fraction(cfg.alpha_leaf)
        for c in tax.leaf_protocols:
            ent = mc["leaf_pools"].get(c, {"scores": [], "weights": None})
            sc = np.asarray(ent["scores"], dtype=np.float64)
            w = None if ent["weights"] is None else np.asarray(ent["weights"], dtype=np.float64)
            m_c = int(sc.size)
            res, _ = effective_weight_resolvability(w, m_c, a_leaf_frac, 1.0)
            obj._leaf_scores[c] = sc
            obj._leaf_weights[c] = w
            obj._leaf_cache[c] = obj._build_sorted_suffix_cache(sc, w, 1.0)
            obj._leaf_counts[c] = m_c
            obj._leaf_resolvable[c] = res
            obj._leaf_min_sibling_weight[c] = float(
                max(Fraction(0, 1), Fraction(1, 1) - Fraction(m_c + 1, 1) * a_leaf_frac)
            )

        vp = mc.get("v40_scorer_params")
        if vp is not None:
            obj._v40_params = {
                "alpha_family": float(vp["alpha_family"]),
                "alpha_leaf": float(vp["alpha_leaf"]),
                "shrinkage_gamma": float(vp["shrinkage_gamma"]),
                "mu_global": np.asarray(vp["mu_global"], dtype=np.float64),
                "sd_global": np.asarray(vp["sd_global"], dtype=np.float64),
                "inv_cov_global": np.asarray(vp["inv_cov_global"], dtype=np.float64),
                "family_centroids": {str(k): np.asarray(v, dtype=np.float64) for k, v in vp["family_centroids"].items()},
                "family_inv_covs": {str(k): np.asarray(v, dtype=np.float64) for k, v in vp["family_inv_covs"].items()},
                "leaf_centroids": {str(k): np.asarray(v, dtype=np.float64) for k, v in vp["leaf_centroids"].items()},
                "leaf_to_family": {str(k): str(v) for k, v in vp["leaf_to_family"].items()},
            }

        fp = mc.get("feature_scorer_params")
        if fp is not None:
            obj._feat_scorer = {
                "dim": int(fp["dim"]),
                "mu_global": np.asarray(fp["mu_global"], dtype=np.float64),
                "sd_global": np.asarray(fp["sd_global"], dtype=np.float64),
                "super_mu": {str(k): np.asarray(v, dtype=np.float64) for k, v in fp["super_mu"].items()},
                "super_var": {str(k): np.asarray(v, dtype=np.float64) for k, v in fp["super_var"].items()},
                "mod_mu": {str(k): np.asarray(v, dtype=np.float64) for k, v in fp["mod_mu"].items()},
                "mod_var": {str(k): np.asarray(v, dtype=np.float64) for k, v in fp["mod_var"].items()},
                "leaf_mu": {str(k): np.asarray(v, dtype=np.float64) for k, v in fp["leaf_mu"].items()},
                "leaf_var": {str(k): np.asarray(v, dtype=np.float64) for k, v in fp["leaf_var"].items()},
            }

        bg_st = state.get("background_novelty_gate")
        if bg_st is not None:
            obj.novelty_gate = BackgroundNoveltyGate.from_state_dict(bg_st)
        phys_st = state.get("physical_profile_calibrator")
        if phys_st is not None:
            obj.phys_calibrator = PhysicalProfileConformalCalibrator.from_state_dict(phys_st)
        obj._is_fitted = True
        return obj

    def attach_v50_gates(
        self,
        *,
        bg_knownness_scores: np.ndarray | Sequence[float] | None = None,
        phys_pred: np.ndarray | None = None,
        phys_true: np.ndarray | None = None,
        phys_local_sigma: np.ndarray | None = None,
    ) -> "HierarchicalMondrianCalibrator":
        """Attach or refresh BackgroundNoveltyGate and 6-D PhysicalProfileConformalCalibrator (preserves 116-D pools)."""
        if bg_knownness_scores is not None:
            bg_arr = np.asarray(bg_knownness_scores, dtype=np.float64).reshape(-1)
            if bg_arr.size > 0:
                self.novelty_gate = BackgroundNoveltyGate(
                    alpha_nov=self.config.alpha_novelty,
                    cal_knownness_scores=bg_arr,
                    cal_weights=None,
                    test_weight=1.0,
                )
        if phys_pred is not None and phys_true is not None:
            pp = np.asarray(phys_pred, dtype=np.float64)
            pt = np.asarray(phys_true, dtype=np.float64)
            if pp.ndim == 2 and pp.shape[0] > 0 and pp.shape == pt.shape:
                self.phys_calibrator = PhysicalProfileConformalCalibrator(
                    alpha_phys=self.config.alpha_phys,
                    attributes=self.physical_attributes,
                    region_mode=self.config.phys_region_mode,
                    coord_scales=self.phys_coord_scales,
                ).fit(pp, pt, local_sigma=phys_local_sigma, test_weight=1.0)
        return self


@dataclass(frozen=True)
class DiscoveryBoundReport:
    n_unk: int
    dim: int
    sigma: float
    r_min: int
    delta_split: float
    delta_merge: float
    drift_eps: float
    u_split: float
    v_merge: float
    tau_threshold: float
    achievable_sep_subgaussian: float
    achievable_sep_gaussian_birge: float
    achievable_sep_gaussian_tight: float
    minimax_sep_existence_lower: float
    minimax_sep_existence_kl_branch: float
    minimax_sep_existence_chisq_branch: float
    minimax_sep_exact_recovery_lower: float
    minimax_r_min_for_given_sep: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_discovery_bounds(
    *,
    n_unk: int,
    dim: int,
    sigma: float,
    delta_split: float = 0.025,
    delta_merge: float = 0.025,
    r_min: int = 2,
    k_new: int | None = None,
    drift_eps: float = 0.0,
    target_separation: float | None = None,
) -> DiscoveryBoundReport:
    if n_unk < 2 or dim < 1 or sigma <= 0.0 or r_min < 2:
        raise ValueError("Require n_unk >= 2, dim >= 1, sigma > 0, r_min >= 2.")
    if not (0.0 < delta_split < 1.0 and 0.0 < delta_merge < 1.0):
        raise ValueError("delta_split and delta_merge must lie in (0, 1).")
    if drift_eps < 0.0:
        raise ValueError("drift_eps must be non-negative.")

    k_eff = 1 if k_new is None else max(1, int(k_new))
    n_star = max(1, n_unk - k_eff)
    m_inter_upper = (
        int((k_eff - 1) * (n_unk * n_unk) // (2 * k_eff))
        if (k_new is not None and k_eff >= 2)
        else (n_unk * (n_unk - 1)) // 2
    )
    m_inter_upper = max(1, m_inter_upper)

    u_split = math.log(float(n_star) / float(delta_split))
    v_merge = math.log(float(m_inter_upper) / float(delta_merge))

    a_term = 2.0 * math.sqrt(float(dim) * u_split) + 2.0 * u_split
    tau_core = math.sqrt(2.0 * (sigma**2) * (float(dim) + a_term))
    tau_threshold = tau_core + 2.0 * drift_eps
    ach_sg = tau_threshold + 2.0 * sigma * math.sqrt(v_merge) + 2.0 * drift_eps
    lam_birge = a_term + 4.0 * v_merge + 2.0 * math.sqrt(
        v_merge * (float(dim) + 2.0 * a_term + 4.0 * v_merge)
    )
    ach_gauss = math.sqrt(2.0 * (sigma**2) * lam_birge) + 4.0 * drift_eps

    delta_tot = min(0.999999, delta_split + delta_merge)
    kl_num = max(0.0, math.log(1.0 / (2.0 * delta_tot)))
    mm_kl = 2.0 * sigma * math.sqrt(kl_num / float(r_min))
    c_delta = 1.0 - 1.0 / ((1.0 + 4.0 * ((1.0 - delta_tot) ** 2)) ** 2)
    mm_chisq = sigma * (((8.0 * float(dim) / float(r_min)) * c_delta) ** 0.25)
    mm_exist = max(mm_kl, mm_chisq)

    p_per_pt = (1.0 - delta_tot) ** (1.0 / float(n_unk))
    mm_exact = max(0.0, 2.0 * sigma * float(ndtri(p_per_pt)))

    r_min_req: int | None = None
    if target_separation is not None and target_separation > 0.0:
        r_kl = (4.0 * (sigma**2) * kl_num) / (target_separation**2)
        r_chisq = (8.0 * float(dim) * (sigma**4) * c_delta) / (target_separation**4)
        r_min_req = max(2, int(math.ceil(max(r_kl, r_chisq))))

    return DiscoveryBoundReport(
        n_unk=n_unk,
        dim=dim,
        sigma=sigma,
        r_min=r_min,
        delta_split=delta_split,
        delta_merge=delta_merge,
        drift_eps=drift_eps,
        u_split=u_split,
        v_merge=v_merge,
        tau_threshold=tau_threshold,
        achievable_sep_subgaussian=ach_sg,
        achievable_sep_gaussian_birge=ach_gauss,
        achievable_sep_gaussian_tight=min(ach_sg, ach_gauss),
        minimax_sep_existence_lower=mm_exist,
        minimax_sep_existence_kl_branch=mm_kl,
        minimax_sep_existence_chisq_branch=mm_chisq,
        minimax_sep_exact_recovery_lower=mm_exact,
        minimax_r_min_for_given_sep=r_min_req,
    )


@dataclass(frozen=True)
class DiscoveredProtocolCluster:
    cluster_id: int
    member_indices: tuple[int, ...]
    size: int
    centroid: np.ndarray
    within_rms_radius: float
    homogeneity_chi2_stat: float
    homogeneity_p_value: float
    homogeneity_flag: Literal["HOMOGENEOUS_OK", "SUSPECT_OVERMERGE_HIGH_DISPERSION"]
    min_centroid_distance_to_other: float | None


@dataclass(frozen=True)
class NovelDiscoveryResult:
    clusters: tuple[DiscoveredProtocolCluster, ...]
    pending_singleton_indices: tuple[int, ...]
    bounds: DiscoveryBoundReport
    pairwise_centroid_audits: tuple[dict[str, Any], ...]

    @property
    def n_discovered_clusters(self) -> int:
        return len(self.clusters)


class _UnionFind:
    __slots__ = ("parent", "rank")

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


class NovelProtocolDiscoveryEngine:
    """Memory-light two-stage unsupervised novel-protocol threshold-graph discovery engine (Theorem 2B)."""

    def __init__(
        self,
        *,
        sigma: float,
        delta_split: float = 0.025,
        delta_merge: float = 0.025,
        r_min: int = 2,
        drift_eps: float = 0.0,
        homogeneity_alpha: float = 0.01,
        chunk_size: int = 256,
    ) -> None:
        if sigma <= 0.0 or r_min < 2:
            raise ValueError("sigma must be positive and r_min >= 2.")
        self.sigma = float(sigma)
        self.delta_split = float(delta_split)
        self.delta_merge = float(delta_merge)
        self.r_min = int(r_min)
        self.drift_eps = float(drift_eps)
        self.homogeneity_alpha = float(homogeneity_alpha)
        self.chunk_size = int(chunk_size)

    def discover(self, features: np.ndarray) -> NovelDiscoveryResult:
        z = np.asarray(features, dtype=np.float64)
        if z.ndim != 2 or z.shape[0] < 2 or z.shape[1] < 1:
            raise ValueError(f"Expected 2D array with N_unk >= 2, got {z.shape}")
        n_unk, dim = int(z.shape[0]), int(z.shape[1])
        bounds = compute_discovery_bounds(
            n_unk=n_unk,
            dim=dim,
            sigma=self.sigma,
            delta_split=self.delta_split,
            delta_merge=self.delta_merge,
            r_min=self.r_min,
            drift_eps=self.drift_eps,
        )
        tau_sq = bounds.tau_threshold**2
        uf = _UnionFind(n_unk)
        sq_norms = np.sum(z * z, axis=1)
        bs = max(1, self.chunk_size)
        for i0 in range(0, n_unk, bs):
            i1 = min(n_unk, i0 + bs)
            zi = z[i0:i1]
            zj = z[i0:n_unk]
            d2 = sq_norms[i0:i1, None] + sq_norms[None, i0:n_unk] - 2.0 * (zi @ zj.T)
            np.maximum(d2, 0.0, out=d2)
            rows, cols = np.where(d2 <= tau_sq)
            for r_off, c_off in zip(rows.tolist(), cols.tolist()):
                g_i = i0 + r_off
                g_j = i0 + c_off
                if g_j > g_i:
                    uf.union(g_i, g_j)

        comps: dict[int, list[int]] = {}
        for i in range(n_unk):
            comps.setdefault(uf.find(i), []).append(i)

        raw_clusters: list[list[int]] = []
        pending_singletons: list[int] = []
        for members in comps.values():
            if len(members) >= self.r_min:
                raw_clusters.append(sorted(members))
            else:
                pending_singletons.extend(members)
        raw_clusters.sort(key=lambda m: (-len(m), m[0]))
        pending_singletons.sort()

        centroids = [np.mean(z[m], axis=0) for m in raw_clusters]
        k_found = len(raw_clusters)
        pair_audits: list[dict[str, Any]] = []
        min_dists: list[float | None] = [None] * k_found
        n_pairs = max(1, k_found * (k_found - 1) // 2)
        for a in range(k_found):
            for b in range(a + 1, k_found):
                dist = float(np.linalg.norm(centroids[a] - centroids[b]))
                ra, rb = len(raw_clusters[a]), len(raw_clusters[b])
                t_stat = float((ra * rb) / float(ra + rb) * (dist**2) / (self.sigma**2))
                p_sep = float(chi2.sf(t_stat, df=dim))
                pair_audits.append(
                    {
                        "cluster_a": a,
                        "cluster_b": b,
                        "centroid_distance": dist,
                        "hotelling_chi2_stat": t_stat,
                        "p_value": p_sep,
                        "bonferroni_distinct": bool(p_sep <= self.delta_split / float(n_pairs)),
                    }
                )
                if min_dists[a] is None or dist < min_dists[a]:
                    min_dists[a] = dist
                if min_dists[b] is None or dist < min_dists[b]:
                    min_dists[b] = dist

        clusters_out: list[DiscoveredProtocolCluster] = []
        for cid, members in enumerate(raw_clusters):
            pts = z[members]
            c_mu = centroids[cid]
            diffs = pts - c_mu[None, :]
            ssw = float(np.sum(diffs * diffs))
            rms = math.sqrt(ssw / float(len(members)))
            df_hom = (len(members) - 1) * dim
            chi2_stat = ssw / (self.sigma**2)
            p_hom = float(chi2.sf(chi2_stat, df=df_hom))
            hom_flag: Literal["HOMOGENEOUS_OK", "SUSPECT_OVERMERGE_HIGH_DISPERSION"] = (
                "HOMOGENEOUS_OK"
                if p_hom >= (self.homogeneity_alpha / max(1, k_found))
                else "SUSPECT_OVERMERGE_HIGH_DISPERSION"
            )
            clusters_out.append(
                DiscoveredProtocolCluster(
                    cluster_id=cid,
                    member_indices=tuple(members),
                    size=len(members),
                    centroid=c_mu,
                    within_rms_radius=rms,
                    homogeneity_chi2_stat=chi2_stat,
                    homogeneity_p_value=p_hom,
                    homogeneity_flag=hom_flag,
                    min_centroid_distance_to_other=min_dists[cid],
                )
            )
        return NovelDiscoveryResult(
            clusters=tuple(clusters_out),
            pending_singleton_indices=tuple(pending_singletons),
            bounds=bounds,
            pairwise_centroid_audits=tuple(pair_audits),
        )


# ===========================================================================
# 2. Zero-Leak SigMF / IQ Loader & Open-Spectrum JSON Contract
# ===========================================================================

FORBIDDEN_LEAK_KEYS: frozenset[str] = frozenset(
    {
        "filename",
        "file_name",
        "filepath",
        "path",
        "url",
        "label",
        "labels",
        "class",
        "class_name",
        "protocol",
        "modulation",
        "device_id",
        "transmitter_id",
        "receiver_id",
        "snr_label",
        "comment",
        "comments",
        "description",
        "annotation",
        "annotations",
        "core:author",
        "core:description",
        "core:datetime",
        "core:hw",
        "core:label",
        "payload",
        "decoded_bits",
        "seed",
        "oracle",
        "truth",
        "ground_truth",
        "timestamp",
        "timestamp_utc",
        "dataset",
        "split",
        "parent_group_id",
        "notes",
    }
)

_SIGMF_DATATYPE_MAP: dict[str, tuple[np.dtype, bool, float | None, str, float]] = {
    # (numpy dtype, is_complex_direct, adc_fullscale, iq_convention, zero_offset)
    "cf32_le": (np.dtype("<c8"), True, None, "complex64", 0.0),
    "cf32_be": (np.dtype(">c8"), True, None, "complex64", 0.0),
    "cf64_le": (np.dtype("<c16"), True, None, "complex64", 0.0),
    "cf64_be": (np.dtype(">c16"), True, None, "complex64", 0.0),
    "ci16_le": (np.dtype("<i2"), False, ADC_FULLSCALE_INT16, "int16", 0.0),
    "ci16_be": (np.dtype(">i2"), False, ADC_FULLSCALE_INT16, "int16", 0.0),
    "ci8": (np.dtype("i1"), False, 127.0, "int8", 0.0),
    "ci8_le": (np.dtype("i1"), False, 127.0, "int8", 0.0),
    "cu8": (np.dtype("u1"), False, 127.5, "uint8", 127.5),
}


@dataclass(frozen=True)
class AllowlistedCaptureMetadata:
    """Strictly allowlisted physical capture coordinates (zero label/annotation leakage)."""

    sample_rate_hz: float | None = None
    center_freq_hz: float | None = None
    num_channels: int = 1
    num_samples: int = 0
    iq_convention: str = "complex64"
    adc_fullscale: float | None = None
    sigmf_datatype: str | None = None
    stripped_forbidden_key_count: int = 0
    input_sha256: str = ""
    inferred_delta_step: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_rate_hz": None if self.sample_rate_hz is None else float(self.sample_rate_hz),
            "center_freq_hz": None if self.center_freq_hz is None else float(self.center_freq_hz),
            "num_channels": int(self.num_channels),
            "num_samples": int(self.num_samples),
            "iq_convention": str(self.iq_convention),
            "adc_fullscale": None if self.adc_fullscale is None else float(self.adc_fullscale),
            "sigmf_datatype": self.sigmf_datatype,
            "stripped_forbidden_key_count": int(self.stripped_forbidden_key_count),
            "input_sha256": str(self.input_sha256),
            "inferred_delta_step": None if self.inferred_delta_step is None else float(self.inferred_delta_step),
        }


def decode_sigmf_metadata_allowlisted(
    meta_source: str | Path | Mapping[str, Any],
) -> dict[str, Any]:
    """Decode SigMF metadata (file path or dict) while strictly stripping all forbidden/leak fields."""
    if isinstance(meta_source, Mapping):
        raw: Mapping[str, Any] = meta_source
    else:
        raw = json.loads(Path(meta_source).read_text(encoding="utf-8"))

    stripped = 0
    if "annotations" in raw:
        ann = raw.get("annotations", [])
        stripped += max(1, len(ann) if isinstance(ann, Sequence) else 1)

    glob = raw.get("global", {}) if isinstance(raw.get("global"), Mapping) else {}
    caps = raw.get("captures", []) if isinstance(raw.get("captures"), Sequence) else []
    first_cap = caps[0] if (caps and isinstance(caps[0], Mapping)) else {}

    for d in (raw, glob, first_cap):
        for k in d.keys():
            kl = str(k).lower()
            if kl in FORBIDDEN_LEAK_KEYS and kl != "annotations":
                stripped += 1

    return {
        "datatype": str(glob.get("core:datatype", "cf32_le")).lower(),
        "sample_rate_hz": float(glob["core:sample_rate"]) if "core:sample_rate" in glob else None,
        "center_freq_hz": float(first_cap["core:frequency"]) if "core:frequency" in first_cap else None,
        "num_channels": int(glob.get("core:num_channels", 1)),
        "expected_sha512": str(glob.get("core:sha512", "")) or None,
        "stripped_forbidden_key_count": int(stripped),
    }


def load_iq_input(
    iq_input: np.ndarray | torch.Tensor | str | Path | Mapping[str, Any],
    *,
    sample_rate_hz: float | None = None,
    center_freq_hz: float | None = None,
    int16_scale: float | None = None,
    max_samples: int | None = None,
    verify_sigmf_sha512: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load complex baseband IQ from SigMF pair, raw binary file, array, tensor, or dict.

    Enforces fail-closed `core:sha512` integrity verification and strips all `FORBIDDEN_LEAK_KEYS`.
    """
    stripped_count = 0
    sigmf_dt: str | None = None
    iq_conv = "complex64"
    adc_fs: float | None = None
    inferred_delta: float | None = None
    fs_out = sample_rate_hz
    fc_out = center_freq_hz
    n_ch = 1

    if isinstance(iq_input, Mapping):
        for k in iq_input.keys():
            if str(k).lower() in FORBIDDEN_LEAK_KEYS:
                stripped_count += 1
        if "iq" not in iq_input:
            raise ValueError("Mapping iq_input must contain key 'iq'")
        if fs_out is None and iq_input.get("sample_rate_hz") is not None:
            fs_out = float(iq_input["sample_rate_hz"])
        if fc_out is None and iq_input.get("center_freq_hz") is not None:
            fc_out = float(iq_input["center_freq_hz"])
        iq_input = iq_input["iq"]

    if isinstance(iq_input, (str, Path)):
        p = Path(iq_input)
        meta_path: Path | None = None
        data_path: Path | None = None

        if p.name.endswith(".sigmf-meta"):
            meta_path = p
            data_path = p.with_name(p.name[: -len(".sigmf-meta")] + ".sigmf-data")
        elif p.name.endswith(".sigmf-data"):
            data_path = p
            cand_meta = p.with_name(p.name[: -len(".sigmf-data")] + ".sigmf-meta")
            if cand_meta.exists():
                meta_path = cand_meta
        else:
            cand_m = Path(str(p) + ".sigmf-meta")
            cand_d = Path(str(p) + ".sigmf-data")
            if cand_m.exists() and cand_d.exists():
                meta_path, data_path = cand_m, cand_d
            elif p.exists():
                data_path = p
            else:
                raise FileNotFoundError(f"IQ or SigMF path not found: {p}")

        if meta_path is not None and meta_path.exists():
            meta_info = decode_sigmf_metadata_allowlisted(meta_path)
            stripped_count += int(meta_info["stripped_forbidden_key_count"])
            sigmf_dt = str(meta_info["datatype"])
            if fs_out is None:
                fs_out = meta_info["sample_rate_hz"]
            if fc_out is None:
                fc_out = meta_info["center_freq_hz"]
            n_ch = int(meta_info["num_channels"])
            exp_sha512 = meta_info["expected_sha512"]
        else:
            exp_sha512 = None

        if data_path is None or not data_path.exists():
            raise FileNotFoundError(f"SigMF/raw IQ data file not found: {data_path}")

        raw_bytes = data_path.read_bytes()
        if verify_sigmf_sha512 and exp_sha512:
            actual_sha512 = hashlib.sha512(raw_bytes).hexdigest()
            if actual_sha512.lower() != exp_sha512.lower():
                raise ValueError(
                    f"SigMF core:sha512 integrity mismatch: expected {exp_sha512[:16]}..., "
                    f"got {actual_sha512[:16]}..."
                )

        dt_key = sigmf_dt
        if dt_key is None:
            suf = data_path.suffix.lower()
            if suf in (".ci16", ".cs16", ".sc16", ".int16"):
                dt_key = "ci16_le"
            elif suf in (".ci8", ".cs8"):
                dt_key = "ci8"
            elif suf in (".cu8", ".u8"):
                dt_key = "cu8"
            else:
                dt_key = "cf32_le"

        if dt_key not in _SIGMF_DATATYPE_MAP:
            raise ValueError(f"Unsupported SigMF/raw datatype {dt_key!r}")
        np_dt, is_cplx, default_fs, iq_conv, zero_off = _SIGMF_DATATYPE_MAP[dt_key]
        adc_fs = default_fs

        if is_cplx:
            iq_arr = np.frombuffer(raw_bytes, dtype=np_dt).astype(np.complex64, copy=False)
        else:
            interleaved = np.frombuffer(raw_bytes, dtype=np_dt)
            n_pairs = interleaved.size // 2
            scale = float(int16_scale) if int16_scale is not None else float(default_fs or 1.0)
            i_part = (interleaved[0 : 2 * n_pairs : 2].astype(np.float32) - np.float32(zero_off)) / np.float32(scale)
            q_part = (interleaved[1 : 2 * n_pairs : 2].astype(np.float32) - np.float32(zero_off)) / np.float32(scale)
            iq_arr = (i_part + 1j * q_part).astype(np.complex64)
            inferred_delta = 1.0 / scale
    else:
        if isinstance(iq_input, torch.Tensor):
            raw_arr = iq_input.detach().resolve_conj().cpu().numpy()
        else:
            raw_arr = np.asarray(iq_input)

        if np.iscomplexobj(raw_arr):
            iq_arr = raw_arr.astype(np.complex64, copy=False).reshape(-1)
            iq_conv = "complex64"
        elif raw_arr.ndim >= 2 and raw_arr.shape[-1] == 2:
            flat = raw_arr.reshape(-1, 2)
            if flat.dtype == np.int16:
                scale = float(int16_scale) if int16_scale is not None else ADC_EMFF_SCALE_INT16
                adc_fs = ADC_FULLSCALE_INT16 / scale
                iq_conv = "int16"
                inferred_delta = 1.0 / scale
                iq_arr = (
                    flat[:, 0].astype(np.float32) / np.float32(scale)
                    + 1j * (flat[:, 1].astype(np.float32) / np.float32(scale))
                ).astype(np.complex64)
            else:
                iq_conv = "float32_norm"
                iq_arr = (flat[:, 0].astype(np.float32) + 1j * flat[:, 1].astype(np.float32)).astype(np.complex64)
        elif raw_arr.ndim == 1 and raw_arr.dtype == np.int16:
            n_pairs = raw_arr.size // 2
            scale = float(int16_scale) if int16_scale is not None else ADC_FULLSCALE_INT16
            adc_fs = 1.0
            iq_conv = "int16"
            inferred_delta = 1.0 / scale
            iq_arr = (
                raw_arr[0 : 2 * n_pairs : 2].astype(np.float32) / np.float32(scale)
                + 1j * (raw_arr[1 : 2 * n_pairs : 2].astype(np.float32) / np.float32(scale))
            ).astype(np.complex64)
        elif raw_arr.ndim == 1 and np.issubdtype(raw_arr.dtype, np.floating):
            iq_conv = "real_float"
            iq_arr = raw_arr.astype(np.float32).astype(np.complex64)
        else:
            raise ValueError(f"Unsupported IQ array shape={raw_arr.shape}, dtype={raw_arr.dtype}")

    if max_samples is not None and iq_arr.size > int(max_samples):
        iq_arr = iq_arr[: int(max_samples)]
    iq_arr = np.ascontiguousarray(iq_arr, dtype=np.complex64)
    if not (np.all(np.isfinite(iq_arr.real)) and np.all(np.isfinite(iq_arr.imag))):
        raise ValueError("Loaded IQ samples contain NaN or Inf")

    in_sha = hashlib.sha256(iq_arr.tobytes()).hexdigest()
    meta = AllowlistedCaptureMetadata(
        sample_rate_hz=fs_out,
        center_freq_hz=fc_out,
        num_channels=n_ch,
        num_samples=int(iq_arr.size),
        iq_convention=iq_conv,
        adc_fullscale=adc_fs,
        sigmf_datatype=sigmf_dt,
        stripped_forbidden_key_count=stripped_count,
        input_sha256=in_sha,
        inferred_delta_step=inferred_delta,
    ).to_dict()
    return iq_arr, meta


def validate_open_spectrum_json(report: Mapping[str, Any]) -> dict[str, Any]:
    """Strict runtime schema & zero-leak validator for the v5.0 open-spectrum JSON contract."""
    required_top = {
        "schema_version",
        "compat_lineage",
        "language",
        "decision_state",
        "calibration",
        "protocol_hierarchy",
        "physical_attribute_profile",
        "cochannel_analysis",
        "capture_metadata",
        "diagnostics_bilingual",
        "host_lm_trace",
    }
    missing = sorted(required_top - set(report.keys()))
    if missing:
        raise ValueError(f"Open-spectrum JSON missing required keys: {missing}")
    if report["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"Expected schema_version={SCHEMA_VERSION!r}, got {report['schema_version']!r}")

    dec = report["decision_state"]
    if dec not in ("KNOWN_PROTOCOL", "UNKNOWN_NOVEL_EMITTER", "ABSTAIN_NO_INFO", "MULTI_EMITTER_COCHANNEL"):
        raise ValueError(f"Invalid decision_state={dec!r}")

    if dec in ("ABSTAIN_NO_INFO", "UNKNOWN_NOVEL_EMITTER") and report["protocol_hierarchy"] is not None:
        raise ValueError(f"Honesty violation: {dec} MUST have protocol_hierarchy=None")
    if dec == "KNOWN_PROTOCOL":
        ph = report["protocol_hierarchy"]
        if not isinstance(ph, Mapping) or not {"super_family", "modulation_family", "protocol"}.issubset(ph.keys()):
            raise ValueError("KNOWN_PROTOCOL must include 3-level protocol_hierarchy keys")

    cm = report["capture_metadata"]
    leaked = sorted(set(str(k).lower() for k in cm.keys()) & FORBIDDEN_LEAK_KEYS)
    if leaked:
        raise ValueError(f"Zero-leak violation in capture_metadata: {leaked}")

    prof = report["physical_attribute_profile"]
    for iv_key in ("occupied_bandwidth_norm_interval", "estimated_snr_db_interval", "envelope_crest_factor_db_interval"):
        iv = prof.get(iv_key)
        if not isinstance(iv, (list, tuple)) or len(iv) != 2 or float(iv[0]) > float(iv[1]):
            raise ValueError(f"Invalid interval {iv_key}: {iv}")

    diag_bi = report["diagnostics_bilingual"]
    if not (isinstance(diag_bi.get("zh"), str) and len(diag_bi["zh"]) > 0):
        raise ValueError("Missing non-empty Chinese diagnostic summary")
    if not (isinstance(diag_bi.get("en"), str) and len(diag_bi["en"]) > 0):
        raise ValueError("Missing non-empty English diagnostic summary")

    json.dumps(report, ensure_ascii=False)
    return {"valid": True, "schema_version": SCHEMA_VERSION, "decision_state": dec}


# ===========================================================================
# 3. Modality Gate & Prefix-Latched Conditional LoRA (Bit-Exact Pure Text)
# ===========================================================================

@dataclass(frozen=True)
class EMModalityGateState:
    mode: Literal["frozen", "token_only", "prefix_latched", "ungated"]
    gate_mask: torch.Tensor | None = None
    clean_bypass: bool = True

    def resolve_bool_mask(self, x: torch.Tensor) -> torch.Tensor | None:
        if self.mode == "ungated":
            return None
        if self.gate_mask is None:
            raise RuntimeError("Active EMModalityGateState requires gate_mask when clean_bypass=False")
        m = self.gate_mask.to(device=x.device, dtype=torch.bool)
        if x.ndim == 3:
            bsz, seqlen, _ = x.shape
            if m.ndim == 1:
                return m.view(bsz, 1, 1)
            if m.ndim == 2 and (m.shape[1] == seqlen or m.shape[1] == 1):
                return m.unsqueeze(-1)
            if seqlen == 1:
                return m.any(dim=1).view(bsz, 1, 1)
            raise ValueError(f"Incompatible gate_mask {tuple(m.shape)} for x {tuple(x.shape)}")
        if x.ndim == 2:
            flat = m.reshape(-1)
            if flat.shape[0] == x.shape[0]:
                return flat.unsqueeze(-1)
            if x.shape[0] == m.shape[0]:
                return m.any(dim=1).unsqueeze(-1)
        raise ValueError(f"Incompatible gate_mask {tuple(m.shape)} for x {tuple(x.shape)}")


_UNSET: Any = object()
_EM_GATE_VAR: contextvars.ContextVar[Any] = ContextVar("qwen35_em_v50_gate_state", default=_UNSET)
_EM_GATE_LOCK = threading.RLock()
_EM_GATE_STACK: list[EMModalityGateState | None] = []


def get_em_gate_state() -> EMModalityGateState | None:
    val = _EM_GATE_VAR.get()
    if val is not _UNSET:
        return val
    with _EM_GATE_LOCK:
        if _EM_GATE_STACK:
            return _EM_GATE_STACK[-1]
    return None


@contextmanager
def em_modality_context(state: EMModalityGateState | None) -> Iterator[None]:
    tok = _EM_GATE_VAR.set(state)
    with _EM_GATE_LOCK:
        _EM_GATE_STACK.append(state)
        idx = len(_EM_GATE_STACK) - 1
    try:
        yield
    finally:
        with _EM_GATE_LOCK:
            if idx < len(_EM_GATE_STACK) and _EM_GATE_STACK[idx] is state:
                _EM_GATE_STACK.pop(idx)
            elif _EM_GATE_STACK:
                _EM_GATE_STACK.pop()
        _EM_GATE_VAR.reset(tok)


def build_prefix_latched_mask(signal_span_mask: torch.Tensor) -> EMModalityGateState:
    m = signal_span_mask.to(dtype=torch.bool)
    if not bool(m.any().item()):
        return EMModalityGateState(mode="prefix_latched", gate_mask=None, clean_bypass=True)
    latched = m.to(dtype=torch.int32).cumsum(dim=1) > 0
    return EMModalityGateState(mode="prefix_latched", gate_mask=latched, clean_bypass=False)


def build_interleaved_q_only_mask(out_features: int, head_dim: int) -> torch.Tensor:
    stride = 2 * int(head_dim)
    if stride <= 0 or int(out_features) % stride != 0:
        raise ValueError(f"out_features={out_features} not divisible by 2*head_dim={stride}")
    num_heads = int(out_features) // stride
    mask = torch.zeros((num_heads, 2, int(head_dim)), dtype=torch.float32)
    mask[:, 0, :] = 1.0
    return mask.reshape(-1).contiguous()


class PrefixLatchedConditionalLoRALinear(nn.Module):
    """Exact bit-identical pure-text bypass + prefix-latched FP32 LoRA on EM inputs."""

    def __init__(
        self,
        base_layer: nn.Linear,
        *,
        rank: int,
        alpha: float,
        layer_idx: int,
        proj_name: str,
        output_channel_mask: torch.Tensor | None = None,
        seed: int = 22100,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)
        self.layer_idx = int(layer_idx)
        self.proj_name = str(proj_name)

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        a_init = torch.empty((self.rank, self.in_features), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5.0), generator=gen)
        b_init = torch.zeros((self.out_features, self.rank), dtype=torch.float32)
        dev = base_layer.weight.device
        self.lora_A = nn.Parameter(a_init.to(device=dev))
        self.lora_B = nn.Parameter(b_init.to(device=dev))

        if output_channel_mask is not None:
            self.register_buffer(
                "output_channel_mask",
                output_channel_mask.to(device=dev, dtype=torch.float32).contiguous(),
                persistent=False,
            )
        else:
            self.output_channel_mask = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = get_em_gate_state()
        if gate is None or gate.clean_bypass or gate.mode == "frozen":
            return self.base_layer(x)

        base_out = self.base_layer(x)
        xf = x.to(dtype=torch.float32)
        delta_f = F.linear(F.linear(xf, self.lora_A), self.lora_B) * self.scaling
        if self.output_channel_mask is not None:
            delta_f = delta_f * self.output_channel_mask.to(device=delta_f.device, dtype=torch.float32)

        bool_mask = gate.resolve_bool_mask(x)
        if bool_mask is not None:
            delta_f = torch.where(bool_mask, delta_f, torch.zeros_like(delta_f))
        return base_out + delta_f.to(dtype=base_out.dtype)


def _locate_text_layers(model: nn.Module) -> tuple[str, nn.ModuleList]:
    for prefix, layers in (
        ("model.language_model.layers", getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None)),
        ("language_model.layers", getattr(getattr(model, "language_model", None), "layers", None)),
        ("model.layers", getattr(getattr(model, "model", None), "layers", None)),
        ("layers", getattr(model, "layers", None)),
    ):
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            return prefix, layers
    raise ValueError("Could not locate Qwen3.5 decoder layers on base_model")


def inject_em_conditional_lora(
    base_model: nn.Module,
    *,
    target_layers: Sequence[int] = (3, 7, 11, 15, 19, 23, 27, 31),
    attn_rank: int = 16,
    attn_alpha: float = 16.0,
    mlp_rank: int = 8,
    mlp_alpha: float = 8.0,
    init_seed: int = 22100,
) -> dict[str, Any]:
    """Inject Prefix-Latched Conditional LoRA onto target Full-Attention layers."""
    prefix, layers = _locate_text_layers(base_model)
    n_layers = len(layers)
    cfg = getattr(base_model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    head_dim = int(getattr(text_cfg, "head_dim", 256))
    attn_gate_enabled = bool(getattr(text_cfg, "attn_output_gate", True))

    valid_targets = [int(l) for l in target_layers if 0 <= int(l) < n_layers and hasattr(layers[int(l)], "self_attn")]
    if not valid_targets:
        attn_layers = [idx for idx in range(n_layers) if hasattr(layers[idx], "self_attn")]
        if attn_layers:
            valid_targets = [attn_layers[-1]]

    added_params = 0
    wrapped_names: list[str] = []
    ord_idx = 0

    for l_idx in valid_targets:
        layer = layers[l_idx]
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if not hasattr(layer.self_attn, proj_name):
                continue
            lin = getattr(layer.self_attn, proj_name)
            if isinstance(lin, PrefixLatchedConditionalLoRALinear):
                continue
            q_mask = None
            if proj_name == "q_proj" and attn_gate_enabled and (lin.out_features % (2 * head_dim) == 0):
                q_mask = build_interleaved_q_only_mask(lin.out_features, head_dim)
            w = PrefixLatchedConditionalLoRALinear(
                lin,
                rank=attn_rank,
                alpha=attn_alpha,
                layer_idx=l_idx,
                proj_name=proj_name,
                output_channel_mask=q_mask,
                seed=init_seed + ord_idx,
            )
            setattr(layer.self_attn, proj_name, w)
            added_params += sum(int(p.numel()) for p in w.parameters() if p.requires_grad)
            wrapped_names.append(f"{prefix}.{l_idx}.self_attn.{proj_name}")
            ord_idx += 1

        if mlp_rank > 0 and hasattr(layer, "mlp"):
            for proj_name in ("gate_proj", "up_proj", "down_proj"):
                if not hasattr(layer.mlp, proj_name):
                    continue
                lin = getattr(layer.mlp, proj_name)
                if isinstance(lin, PrefixLatchedConditionalLoRALinear):
                    continue
                w = PrefixLatchedConditionalLoRALinear(
                    lin,
                    rank=mlp_rank,
                    alpha=mlp_alpha,
                    layer_idx=l_idx,
                    proj_name=proj_name,
                    output_channel_mask=None,
                    seed=init_seed + 1000 + ord_idx,
                )
                setattr(layer.mlp, proj_name, w)
                added_params += sum(int(p.numel()) for p in w.parameters() if p.requires_grad)
                wrapped_names.append(f"{prefix}.{l_idx}.mlp.{proj_name}")
                ord_idx += 1

    return {
        "layer_prefix": prefix,
        "target_layers": valid_targets,
        "num_wrapped_modules": len(wrapped_names),
        "added_trainable_params": added_params,
        "wrapped_names": wrapped_names,
    }


def extract_em_adapter_state_dict(base_model: nn.Module) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for name, mod in base_model.named_modules():
        if isinstance(mod, PrefixLatchedConditionalLoRALinear):
            out[f"{name}.lora_A"] = mod.lora_A.detach().cpu().contiguous()
            out[f"{name}.lora_B"] = mod.lora_B.detach().cpu().contiguous()
    return out


def load_em_adapter_state_dict(
    base_model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Load adapter weights cleanly regardless of top-level prefix (`model.language_model.` vs `model.`)."""
    target_map: dict[str, nn.Parameter] = {}
    suffix_map: dict[str, nn.Parameter] = {}
    for name, mod in base_model.named_modules():
        if isinstance(mod, PrefixLatchedConditionalLoRALinear):
            for suf in ("lora_A", "lora_B"):
                full = f"{name}.{suf}"
                param = getattr(mod, suf)
                target_map[full] = param
                if "layers." in full:
                    suffix_map[full[full.index("layers.") :]] = param

    loaded = 0
    skipped_keys: list[str] = []
    skipped_layers: set[int] = set()
    with torch.no_grad():
        for k, tensor in state_dict.items():
            param = target_map.get(k)
            if param is None and "layers." in k:
                param = suffix_map.get(k[k.index("layers.") :])
            if param is None:
                skipped_keys.append(k)
                if "layers." in k:
                    rest = k[k.index("layers.") + len("layers.") :]
                    tok_l = rest.split(".", 1)[0]
                    if tok_l.isdigit():
                        skipped_layers.add(int(tok_l))
                continue
            if tuple(param.shape) != tuple(tensor.shape):
                if strict:
                    raise ValueError(
                        f"Adapter shape mismatch for {k}: model={tuple(param.shape)} vs ckpt={tuple(tensor.shape)}"
                    )
                skipped_keys.append(k)
                continue
            param.copy_(tensor.to(device=param.device, dtype=param.dtype))
            loaded += 1

    if strict and loaded != len(target_map):
        raise RuntimeError(
            f"Adapter load incomplete: loaded {loaded}/{len(target_map)} tensors (unmatched={skipped_keys[:4]})"
        )
    return {
        "loaded_tensors": loaded,
        "total_target_tensors": len(target_map),
        "skipped_keys": skipped_keys,
        "skipped_layers": sorted(skipped_layers),
    }


def hash_adapter_state_dict(sd: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().to(torch.float32).contiguous()
        h.update(k.encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


# ===========================================================================
# 4. v4.0/v5.0 Slot Tokenizer, L0 Physics Operators & UnifiedL0V50SlotAdapter
# ===========================================================================

@dataclass
class NativeEMV50Session:
    em_active: bool = False
    raw_iq: torch.Tensor | None = None
    precomputed_slot_tokens: torch.Tensor | None = None
    slot_span_mask: torch.Tensor | None = None
    latched_mask: torch.Tensor | None = None
    slot_mode: Literal["auto", "v40_compat", "v50_full"] = "auto"
    training_mode: bool = False


_V50_SESSION_VAR: ContextVar[NativeEMV50Session | None] = ContextVar("qwen35_em_v50_session", default=None)


def get_v50_session() -> NativeEMV50Session | None:
    return _V50_SESSION_VAR.get()


@contextmanager
def v50_em_session_context(session: NativeEMV50Session | None) -> Iterator[None]:
    tok = _V50_SESSION_VAR.set(session)
    try:
        yield
    finally:
        _V50_SESSION_VAR.reset(tok)


def _rotate_half_split(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    c_dim = x.shape[-1] // 2
    xr = x[..., :c_dim]
    xi = x[..., c_dim:]
    c = torch.cos(theta)
    s = torch.sin(theta)
    return torch.cat((xr * c - xi * s, xr * s + xi * c), dim=-1)


def _resolve_hf_gdn_chunk_fn(native_gdn: nn.Module) -> dict[str, Any]:
    mod = inspect.getmodule(type(native_gdn))
    chunk_fn = getattr(mod, "torch_chunk_gated_delta_rule", None)
    if chunk_fn is None:
        chunk_fn = getattr(native_gdn, "chunk_gated_delta_rule", None)
    if chunk_fn is None:
        def _fallback_chunk_fn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kw: Any) -> tuple[torch.Tensor, None]:
            return v, None
        return {"chunk_fn": _fallback_chunk_fn, "chunk_accepts_qk_norm": False}
    sig = inspect.signature(chunk_fn)
    accepts_qk = "use_qk_l2norm_in_kernel" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    return {"chunk_fn": chunk_fn, "chunk_accepts_qk_norm": accepts_qk}


class _GeneralizedHWComplexLiftOp(nn.Module):
    """Exact `R_+ x Heisenberg-Weyl` complex lift preserving `hw_lift_op.windows_{re,im}`."""

    def __init__(self, win_len: int = 32, n_windows: int = 2, n_freqs: int = 32) -> None:
        super().__init__()
        self.win_len = int(win_len)
        self.n_windows = int(n_windows)
        self.n_freqs = int(n_freqs)
        t = torch.linspace(-1.0, 1.0, win_len, dtype=torch.float64)
        w0 = 0.5 * (1.0 + torch.cos(math.pi * t))
        w1 = t * torch.exp(-2.5 * t.pow(2))
        ws = [w0 / w0.norm(), w1 / w1.norm()]
        for k in range(2, self.n_windows):
            wk = torch.cos((k + 1) * math.pi * t * 0.5) * w0
            ws.append(wk / wk.norm())
        W = torch.stack(ws[:n_windows], dim=0).to(torch.complex64)
        self.register_buffer("windows_re", W.real.clone())
        self.register_buffer("windows_im", W.imag.clone())

    def lift_dtft(
        self,
        x: torch.Tensor,
        freqs: torch.Tensor,
        *,
        stride: int = 1,
        normalize_rms: bool = False,
    ) -> torch.Tensor:
        dtype = x.dtype
        rdtype = torch.float64 if dtype == torch.complex128 else torch.float32
        W = torch.complex(self.windows_re.to(device=x.device, dtype=rdtype), self.windows_im.to(device=x.device, dtype=rdtype))
        L = self.win_len
        if x.shape[1] < L:
            x = F.pad(x, (0, L - x.shape[1]))
        if normalize_rms:
            rms = torch.sqrt((x.real.pow(2) + x.imag.pow(2)).mean(dim=-1, keepdim=True).clamp_min(0.0))
            x = torch.where(rms > 1e-12, x / rms.clamp_min(1e-12), torch.zeros_like(x))
        patches = x.unfold(dimension=1, size=L, step=max(1, int(stride)))
        ell = torch.arange(L, dtype=rdtype, device=x.device)
        ang = (-2.0 * math.pi) * (freqs.to(device=x.device, dtype=rdtype).unsqueeze(1) * ell.unsqueeze(0))
        E = torch.complex(torch.cos(ang), torch.sin(ang))
        K = E.unsqueeze(1) * torch.conj(W).unsqueeze(0)
        return torch.einsum("btl,fhl->btfh", patches, K)


# Rate-invariant 56-D subspace index specification matching v3.0/v4.0 `Known8MahalanobisReference`
_KNOWN8_HW_NAMES = (
    "chirp_slope_norm", "chirp_linearity", "chirp_up_down_asym", "tf_ridge_coherence",
    "hop_rate_norm", "hop_freq_std", "hop_dwell_cv", "tf_entropy_norm",
    "fsk_bimodality", "fsk_tone_sep_norm", "spectral_peak_ratio", "spectral_flatness",
    "pulse_duty", "pulse_crest_ratio", "burst_cadence_peak", "gamma_dt_mag",
)
_KNOWN8_CAF_NAMES = (
    "cp_peak_mag", "cp_lag_norm", "cp_peak_prominence", "cp_coh_re", "cp_coh_im",
    "cp_harmonic_ratio", "caf_conj_peak_mag", "caf_conj_alpha_norm",
    "caf_nonconj_peak_mag", "caf_nonconj_alpha_norm", "caf_alpha_prominence",
    "caf_harmonic_comb_ratio", "x2_msk_tone_prom",
)
_KNOWN8_CUM_NAMES = (
    "log_c20_mag", "log_c40_mag", "log_c41_mag", "c42_signed_log", "c63_circ_signed_log",
    "c63_derot_mag", "rel_c40_c20_cos", "rel_c40_c20_sin", "rel_c41_c20_cos", "rel_c41_c20_sin",
    "log_c40_deb_mag", "c42_deb_signed_log", "c63_deb_mag", "sps_valid", "sym_rate_norm",
    "log_c40_1sps_mag", "c42_1sps_signed_log", "c63_1sps_signed_log",
    "m84_1sps_log", "i_kurt_1sps_log", "amp_ring_spread_1sps",
)
_KNOWN8_INST_NAMES = (
    "papr_db_scaled", "crest_factor", "env_cv", "env_kurtosis_log", "env_skewness",
    "env_iqr_ratio", "cm_deviation", "inst_freq_std", "inst_freq_abs_mean",
    "inst_freq_kurtosis_log", "inst_freq_bimodality", "active_duty_frac",
    "inst_df_kurtosis_log", "inst_freq_edge_dwell_ratio",
)
_KNOWN8_ALL_NAMES = (
    tuple(f"hw_{n}" for n in _KNOWN8_HW_NAMES)
    + tuple(f"caf_{n}" for n in _KNOWN8_CAF_NAMES)
    + tuple(f"cum_{n}" for n in _KNOWN8_CUM_NAMES)
    + tuple(f"inst_{n}" for n in _KNOWN8_INST_NAMES)
)
_KNOWN8_ODD_ALL = (
    tuple(n in ("chirp_slope_norm", "chirp_up_down_asym") for n in _KNOWN8_HW_NAMES)
    + tuple(n == "cp_coh_im" for n in _KNOWN8_CAF_NAMES)
    + tuple(n in ("rel_c40_c20_sin", "rel_c41_c20_sin") for n in _KNOWN8_CUM_NAMES)
    + (False,) * len(_KNOWN8_INST_NAMES)
)
_KNOWN8_RATE_COV = {
    "hw_chirp_slope_norm", "hw_hop_rate_norm", "hw_fsk_tone_sep_norm", "hw_gamma_dt_mag",
    "caf_cp_lag_norm", "caf_caf_conj_alpha_norm", "caf_caf_nonconj_alpha_norm", "cum_sym_rate_norm",
}
_KNOWN8_RI_IDX = tuple(i for i, nm in enumerate(_KNOWN8_ALL_NAMES) if nm not in _KNOWN8_RATE_COV)
_KNOWN8_RI_NAMES = tuple(_KNOWN8_ALL_NAMES[i] for i in _KNOWN8_RI_IDX)
_KNOWN8_RI_ODD = tuple(_KNOWN8_ODD_ALL[i] for i in _KNOWN8_RI_IDX)
_KNOWN8_RI_SPS_IDX = _KNOWN8_RI_NAMES.index("cum_sps_valid")
_KNOWN8_SUBSPACES = (
    ("all", tuple(range(len(_KNOWN8_RI_IDX)))),
    ("hw", tuple(i for i, n in enumerate(_KNOWN8_RI_NAMES) if n.startswith("hw_"))),
    ("caf", tuple(i for i, n in enumerate(_KNOWN8_RI_NAMES) if n.startswith("caf_"))),
    ("cum", tuple(i for i, n in enumerate(_KNOWN8_RI_NAMES) if n.startswith("cum_"))),
    ("inst", tuple(i for i, n in enumerate(_KNOWN8_RI_NAMES) if n.startswith("inst_"))),
    ("cum_1sps", tuple(i for i, n in enumerate(_KNOWN8_RI_NAMES) if n.startswith("cum_") and "1sps" in n)),
)


class _Known8MahalanobisRef(nn.Module):
    """Preserves exact 19 `ood_manifold_ref.*` buffers matching `em_native_v40.safetensors` & runs real scoring."""

    def __init__(self) -> None:
        super().__init__()
        n_c = 8
        d_ri = len(_KNOWN8_RI_IDX)  # 56
        self.register_buffer("ri_idx", torch.tensor(_KNOWN8_RI_IDX, dtype=torch.long), persistent=False)
        self.register_buffer("ri_odd", torch.tensor(_KNOWN8_RI_ODD, dtype=torch.bool), persistent=False)
        self.register_buffer("std_mu", torch.zeros((d_ri,), dtype=torch.float32))
        self.register_buffer("std_sig", torch.ones((d_ri,), dtype=torch.float32))
        self.register_buffer("sub_sps", torch.tensor([[8.0, 16.0]] * n_c, dtype=torch.float32))
        self.register_buffer("class_scales", torch.ones((n_c,), dtype=torch.float32))
        self.register_buffer("id_q95", torch.tensor(7.8, dtype=torch.float32))
        self.register_buffer("id_q50", torch.tensor(3.4, dtype=torch.float32))
        self.register_buffer("id_iqr", torch.tensor(1.2, dtype=torch.float32))
        for fname, cols in _KNOWN8_SUBSPACES:
            d_sub = len(cols)
            self.register_buffer(f"cols_{fname}", torch.tensor(cols, dtype=torch.long), persistent=False)
            self.register_buffer(f"mu_{fname}", torch.zeros((n_c, 2, d_sub), dtype=torch.float32))
            eye = torch.eye(d_sub, dtype=torch.float32).view(1, 1, d_sub, d_sub).expand(n_c, 2, d_sub, d_sub).clone()
            self.register_buffer(f"inv_{fname}", eye)

    @torch.no_grad()
    def score(
        self,
        *,
        hw_tf_feats: torch.Tensor,
        caf_feats: torch.Tensor,
        cum_feats: torch.Tensor,
        inst_feats: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        dev = self.std_mu.device
        with torch.autocast(device_type=dev.type, enabled=False):
            g_all = torch.cat(
                (
                    hw_tf_feats.to(device=dev, dtype=torch.float32),
                    caf_feats.to(device=dev, dtype=torch.float32),
                    cum_feats.to(device=dev, dtype=torch.float32),
                    inst_feats.to(device=dev, dtype=torch.float32),
                ),
                dim=-1,
            )
            ri = g_all[:, self.ri_idx]
            ri = torch.where(self.ri_odd.unsqueeze(0), ri.abs(), ri)
            sps_q = ri[:, _KNOWN8_RI_SPS_IDX] > 0.5
            z = (ri - self.std_mu.unsqueeze(0)) / self.std_sig.unsqueeze(0).clamp_min(1e-6)
            d_ri = float(len(_KNOWN8_RI_IDX))

            diff_a = z[:, None, None, :] - self.mu_all[None, :, :, :]
            q_all = torch.einsum("bcsd,csde,bcse->bcs", diff_a, self.inv_all, diff_a).clamp_min(0.0) / d_ri
            q_max = q_all
            for fname, cols in _KNOWN8_SUBSPACES:
                if fname == "all":
                    continue
                col_t = getattr(self, f"cols_{fname}")
                mu_f = getattr(self, f"mu_{fname}")
                inv_f = getattr(self, f"inv_{fname}")
                zf = z[:, col_t]
                diff_f = zf[:, None, None, :] - mu_f[None, :, :, :]
                q_f = torch.einsum("bcsd,csde,bcse->bcs", diff_f, inv_f, diff_f).clamp_min(0.0) / float(len(cols))
                if fname == "cum_1sps":
                    active_1sps = sps_q[:, None, None] | (self.sub_sps[None, :, :] > 0.5)
                    q_f = torch.where(active_1sps, q_f, torch.zeros_like(q_f))
                q_max = torch.maximum(q_max, q_f)

            pick_1 = q_all[:, :, 1] < q_all[:, :, 0]
            dists_all = torch.where(pick_1, q_all[:, :, 1], q_all[:, :, 0])
            dists_maxf = torch.where(pick_1, q_max[:, :, 1], q_max[:, :, 0])
            dists_norm = dists_maxf / self.class_scales.unsqueeze(0).clamp_min(1e-6)
            bsz = int(z.shape[0])
            nearest_idx = torch.argmin(dists_all, dim=-1)
            b_idx = torch.arange(bsz, device=dev)
            ood_maxfam = dists_norm[b_idx, nearest_idx]
            sorted_d, _ = torch.sort(dists_norm, dim=-1)
            ood_min = sorted_d[:, 0]
            ood_margin = (sorted_d[:, 1] - sorted_d[:, 0]).clamp_min(0.0)
            ood_excess = torch.tanh((ood_maxfam - self.id_q95) / self.id_iqr.clamp_min(0.5))
            return {
                "dists_norm": dists_norm,
                "nearest_idx": nearest_idx,
                "ood_min": ood_min,
                "ood_maxfam": ood_maxfam,
                "ood_margin": ood_margin,
                "ood_excess": ood_excess,
            }


class _CrossGapVernierOp(nn.Module):
    """Lightweight differentiable cross-gap & fine-Vernier CFO operator on Stiefel patches."""

    def __init__(self, n_coarse_bins: int = 256) -> None:
        super().__init__()
        self.n_coarse_bins = int(n_coarse_bins)

    def forward(
        self,
        cr: torch.Tensor,
        ci: torch.Tensor,
        span_mask: torch.Tensor,
        is_null: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz, seq_len, _ = cr.shape
        device = cr.device
        m_f = span_mask.to(device=device, dtype=torch.float32)
        c_cplx = torch.complex(cr, ci)
        t_local = (torch.cumsum(m_f, dim=1) - 1.0).clamp_min(0.0)
        patch_pwr = (cr.pow(2) + ci.pow(2)).mean(dim=-1) * m_f
        n_span = m_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        mid_t = 0.5 * n_span
        max_p = patch_pwr.amax(dim=1, keepdim=True).clamp_min(1e-12)
        active = ((patch_pwr >= 0.20 * max_p) & span_mask).to(torch.float32)
        in_center = ((t_local >= 0.25 * n_span) & (t_local < 0.75 * n_span) & span_mask).to(torch.float32)
        center_quiet = (in_center * (1.0 - active)).sum(dim=1) / in_center.sum(dim=1).clamp_min(1.0)

        m_early = m_f * (t_local < mid_t).to(torch.float32)
        m_late = m_f * (t_local >= mid_t).to(torch.float32)
        has_gap = (center_quiet >= 0.45).unsqueeze(-1).to(torch.float32)
        w_early = has_gap * (active * (t_local < mid_t).to(torch.float32)) + (1.0 - has_gap) * m_early
        w_late = has_gap * (active * (t_local >= mid_t).to(torch.float32)) + (1.0 - has_gap) * m_late
        w_early = torch.where(w_early.sum(dim=1, keepdim=True) > 0.5, w_early, m_early)
        w_late = torch.where(w_late.sum(dim=1, keepdim=True) > 0.5, w_late, m_late)

        k_bins = self.n_coarse_bins
        nu_grid = torch.linspace(-0.5, 0.5 - 1.0 / k_bins, k_bins, device=device, dtype=torch.float32)
        ang = (-2.0 * math.pi) * (nu_grid.view(1, k_bins, 1) * t_local.unsqueeze(1))
        w_cplx = torch.complex(torch.cos(ang), torch.sin(ang))

        c_early = c_cplx * w_early.unsqueeze(-1)
        c_late = c_cplx * w_late.unsqueeze(-1)
        e_tot = (
            (c_early.real.pow(2) + c_early.imag.pow(2)).sum(dim=(1, 2))
            + (c_late.real.pow(2) + c_late.imag.pow(2)).sum(dim=(1, 2))
        ).clamp_min(1e-12)

        proj1 = torch.bmm(w_cplx, c_early)
        proj2 = torch.bmm(w_cplx, c_late)
        sc_joint = (
            (proj1.real.pow(2) + proj1.imag.pow(2)).sum(dim=-1)
            + (proj2.real.pow(2) + proj2.imag.pow(2)).sum(dim=-1)
        ) / e_tot.unsqueeze(-1)

        best_k = torch.argmax(sc_joint, dim=-1)
        b_idx = torch.arange(bsz, device=device)
        nu_hat = nu_grid[best_k]

        ang_hat = (-2.0 * math.pi) * (nu_hat.unsqueeze(1) * t_local)
        w_hat = torch.complex(torch.cos(ang_hat), torch.sin(ang_hat)).unsqueeze(-1)
        b1_vec = (c_early * w_hat).sum(dim=1)
        b2_vec = (c_late * w_hat).sum(dim=1)
        n1 = torch.sqrt((b1_vec.real.pow(2) + b1_vec.imag.pow(2)).sum(dim=-1).clamp_min(1e-12))
        n2 = torch.sqrt((b2_vec.real.pow(2) + b2_vec.imag.pow(2)).sum(dim=-1).clamp_min(1e-12))
        inner = (torch.conj(b1_vec) * b2_vec).sum(dim=-1)
        gap_re = inner.real / (n1 * n2)
        gap_im = inner.imag / (n1 * n2)

        y0 = sc_joint[b_idx, best_k]
        peak_snr = y0 / sc_joint.median(dim=-1).values.clamp_min(1e-6)
        non_null = 1.0 - is_null.to(torch.float32)
        return {
            "nu_hat": nu_hat * non_null,
            "gap_re": gap_re * non_null,
            "gap_im": gap_im * non_null,
            "center_quiet": center_quiet * non_null,
            "peak_snr": peak_snr * non_null,
        }


_PAIR_INDICES_4: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_TRIANGLE_INDICES_4: tuple[tuple[int, int, int], ...] = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
_PAIR_TO_UND_IDX_4: dict[tuple[int, int], int] = {p: idx for idx, p in enumerate(_PAIR_INDICES_4)}
_DIRECTED_EDGES_12_LOCAL: tuple[tuple[str, int, int], ...] = (
    ("S0>S1", 0, 1), ("S0>S2", 0, 2), ("S0>S3", 0, 3),
    ("S1>S0", 1, 0), ("S1>S2", 1, 2), ("S1>S3", 1, 3),
    ("S2>S0", 2, 0), ("S2>S1", 2, 1), ("S2>S3", 2, 3),
    ("S3>S0", 3, 0), ("S3>S1", 3, 1), ("S3>S2", 3, 2),
)


def _expand_6_undirected_to_12_directed_edge_feats(edge6: torch.Tensor) -> torch.Tensor:
    """Expand `[B, 6, 12]` ascending pair features -> `[B, 12, 20]` directed-edge unit-circle features."""
    out_edges: list[torch.Tensor] = []
    for _name, u, v in _DIRECTED_EDGES_12_LOCAL:
        if u < v:
            e = edge6[:, _PAIR_TO_UND_IDX_4[(u, v)], :]
        else:
            e = edge6[:, _PAIR_TO_UND_IDX_4[(v, u)], :].clone()
            e[:, 1] = -e[:, 1]
            e[:, 4] = -e[:, 4]
            e[:, 7] = -e[:, 7]
            e[:, 9] = -e[:, 9]
        gf_re = e[:, 6:7]
        gf_im = e[:, 7:8]
        mf = e[:, 8:9]
        v_gate = torch.sigmoid(30.0 * (mf - 0.23))
        inv_m = 1.0 / (mf + 1e-6)
        cos_phi = v_gate * (gf_re * inv_m)
        sin_phi = v_gate * (gf_im * inv_m)
        q_pos_re = v_gate * torch.tanh(6.0 * (cos_phi - sin_phi.abs()))
        q_neg_re = v_gate * torch.tanh(6.0 * (-cos_phi - sin_phi.abs()))
        q_pos_im = v_gate * torch.tanh(6.0 * (sin_phi - cos_phi.abs()))
        q_neg_im = v_gate * torch.tanh(6.0 * (-sin_phi - cos_phi.abs()))
        u_sign = v_gate * torch.tanh(8.0 * sin_phi)
        u_axis = v_gate * torch.tanh(8.0 * (sin_phi.abs() - cos_phi.abs()))
        out_edges.append(
            torch.cat((e, cos_phi, sin_phi, q_pos_re, q_neg_re, q_pos_im, q_neg_im, u_sign, u_axis), dim=-1)
        )
    return torch.stack(out_edges, dim=1)


class _Slot4HermitianGramOp(nn.Module):
    """Exact U(1)- & AGC-invariant 4-slot burst detector, 12 directed Hermitian Gram edges,
    per-slot `JUMP` witness, and 4 triangle Wilson holonomies (matching `v2.2`/`v4.0` L0).
    """

    def __init__(self, patches_per_block: int = 4, blocks_per_burst: int = 4, max_slots: int = 4) -> None:
        super().__init__()
        self.patches_per_block = int(patches_per_block)
        self.blocks_per_burst = int(blocks_per_burst)
        self.patches_per_burst = self.patches_per_block * self.blocks_per_burst  # 16 patches = 512 samples
        self.half_burst_patches = self.patches_per_burst // 2  # 8 patches
        self.max_slots = int(max_slots)

    def _detect_4_slot_starts(self, block_pwr_1d: torch.Tensor, is_null_item: bool) -> list[int]:
        if is_null_item:
            return []
        n_blk = int(block_pwr_1d.shape[0])
        if n_blk < self.blocks_per_burst:
            return []
        max_p = float(block_pwr_1d.max().item())
        med_p = float(block_pwr_1d.median().item())
        if max_p <= 1e-12 or max_p < 2.2 * max(med_p, 1e-12):
            return []
        thresh = max(0.10 * max_p, 4.0 * med_p)
        active = (block_pwr_1d >= thresh).tolist()

        runs: list[tuple[int, int]] = []
        i = 0
        while i < n_blk:
            if active[i]:
                j = i
                while j < n_blk and active[j]:
                    j += 1
                runs.append((i, j - i))
                i = j
            else:
                i += 1

        starts: list[int] = []
        for s_blk, length in runs:
            if length == self.blocks_per_burst:
                starts.append(s_blk)
            elif length > self.blocks_per_burst:
                best_s = s_blk
                best_e = -1.0
                for cand in range(s_blk, s_blk + length - self.blocks_per_burst + 1):
                    e = float(block_pwr_1d[cand : cand + self.blocks_per_burst].sum().item())
                    if e > best_e:
                        best_e = e
                        best_s = cand
                starts.append(best_s)
        if len(starts) > self.max_slots:
            scored = sorted(
                starts,
                key=lambda s: float(block_pwr_1d[s : s + self.blocks_per_burst].sum().item()),
                reverse=True,
            )
            starts = sorted(scored[: self.max_slots])
        return starts

    def forward(
        self,
        cr: torch.Tensor,
        ci: torch.Tensor,
        span_mask: torch.Tensor,
        is_null: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz, _, c_v = cr.shape
        device = cr.device
        c_cplx = torch.complex(cr, ci)

        edge12_list: list[torch.Tensor] = []
        slot_feats_list: list[torch.Tensor] = []
        wilson_list: list[torch.Tensor] = []
        n_det_list: list[torch.Tensor] = []
        has_4_list: list[torch.Tensor] = []
        max_coh_list: list[torch.Tensor] = []
        coh_flag_list: list[torch.Tensor] = []

        for b in range(bsz):
            idx_span = torch.nonzero(span_mask[b], as_tuple=False).squeeze(-1)
            n_sp = int(idx_span.numel())
            null_b = bool(is_null[b].item()) or (n_sp < self.patches_per_burst)
            if null_b:
                edge12_list.append(torch.zeros((12, 20), dtype=torch.float32, device=device))
                slot_feats_list.append(torch.zeros((4, 3), dtype=torch.float32, device=device))
                wilson_list.append(torch.zeros((12,), dtype=torch.float32, device=device))
                z0 = torch.zeros((), dtype=torch.float32, device=device)
                n_det_list.append(z0)
                has_4_list.append(z0)
                max_coh_list.append(z0)
                coh_flag_list.append(z0)
                continue

            c_sp = c_cplx[b, idx_span]
            p_pwr = (c_sp.real.pow(2) + c_sp.imag.pow(2)).mean(dim=-1)
            n_blk = n_sp // self.patches_per_block
            b_pwr = p_pwr[: n_blk * self.patches_per_block].reshape(n_blk, self.patches_per_block).mean(dim=-1)
            starts = self._detect_4_slot_starts(b_pwr.detach(), is_null_item=False)
            n_det = len(starts)

            slot_h0: list[torch.Tensor] = []
            slot_h1: list[torch.Tensor] = []
            slot_valid = [0.0] * 4
            slot_rpwr = [0.0] * 4
            mean_bp = float(b_pwr.mean().item()) + 1e-12
            for s_idx in range(4):
                if s_idx < n_det:
                    p0 = starts[s_idx] * self.patches_per_block
                    seg = c_sp[p0 : p0 + self.patches_per_burst]
                    slot_h0.append(seg[: self.half_burst_patches].reshape(-1))
                    slot_h1.append(seg[self.half_burst_patches :].reshape(-1))
                    slot_valid[s_idx] = 1.0
                    slot_rpwr[s_idx] = float(b_pwr[starts[s_idx] : starts[s_idx] + self.blocks_per_burst].mean().item()) / mean_bp
                else:
                    zv = torch.zeros((self.half_burst_patches * c_v,), dtype=c_sp.dtype, device=device)
                    slot_h0.append(zv)
                    slot_h1.append(zv)

            def _norm_inner(u: torch.Tensor, v: torch.Tensor, ok_flag: bool) -> torch.Tensor:
                if not ok_flag:
                    return torch.zeros((), dtype=c_sp.dtype, device=device)
                nu = torch.sqrt((u.real.pow(2) + u.imag.pow(2)).sum().clamp_min(1e-12))
                nv = torch.sqrt((v.real.pow(2) + v.imag.pow(2)).sum().clamp_min(1e-12))
                return (torch.conj(u) * v).sum() / (nu * nv)

            g0_map: dict[tuple[int, int], torch.Tensor] = {}
            edge6_rows: list[torch.Tensor] = []
            jdot_feats: list[torch.Tensor] = []
            pair_mags: list[torch.Tensor] = []

            for (i, j) in _PAIR_INDICES_4:
                ok = (slot_valid[i] > 0.5) and (slot_valid[j] > 0.5)
                g0 = _norm_inner(slot_h0[i], slot_h0[j], ok)
                g1 = _norm_inner(slot_h1[i], slot_h1[j], ok)
                gf = 0.5 * (g0 + g1)
                g0_map[(i, j)] = g0

                m0 = torch.sqrt(g0.real.pow(2) + g0.imag.pow(2) + 1e-12) * (1.0 if ok else 0.0)
                m1 = torch.sqrt(g1.real.pow(2) + g1.imag.pow(2) + 1e-12) * (1.0 if ok else 0.0)
                mf = torch.sqrt(gf.real.pow(2) + gf.imag.pow(2) + 1e-12) * (1.0 if ok else 0.0)

                j_denom = (m0 * m1).clamp_min(1e-6)
                j_dot = (((g0.real * g1.real + g0.imag * g1.imag) / j_denom) * (1.0 if ok else 0.0)).clamp(-1.0, 1.0)
                jdot_feats.append(j_dot)
                if ok:
                    pair_mags.append(torch.maximum(m0, m1))

                edge6_rows.append(
                    torch.stack((
                        g0.real, g0.imag, m0,
                        g1.real, g1.imag, m1,
                        gf.real, gf.imag, mf,
                        torch.tanh(10.0 * gf.imag),
                        torch.tanh(10.0 * (gf.imag.abs() - gf.real.abs())),
                        j_dot,
                    ))
                )

            edge6_b = torch.stack(edge6_rows, dim=0).unsqueeze(0)  # [1, 6, 12]
            edge12_list.append(_expand_6_undirected_to_12_directed_edge_feats(edge6_b).squeeze(0))

            s_rows: list[torch.Tensor] = []
            for k in range(4):
                inc = [jdot_feats[idx_p] for idx_p, (i, j) in enumerate(_PAIR_INDICES_4) if i == k or j == k]
                j_k = (sum(inc) / 3.0) if (n_det == 4) else torch.zeros((), dtype=torch.float32, device=device)
                s_rows.append(
                    torch.stack((
                        torch.tensor(slot_valid[k], dtype=torch.float32, device=device),
                        torch.tensor(math.log1p(max(0.0, slot_rpwr[k])), dtype=torch.float32, device=device),
                        j_k,
                    ))
                )
            slot_feats_list.append(torch.stack(s_rows, dim=0))

            has_4_b = torch.tensor(1.0 if n_det == 4 else 0.0, dtype=torch.float32, device=device)
            w_vals: list[torch.Tensor] = []
            for (i, j, k) in _TRIANGLE_INDICES_4:
                w = g0_map[(i, j)] * g0_map[(j, k)] * torch.conj(g0_map[(i, k)])
                w_vals.extend([w.real, w.imag, has_4_b])
            wilson_list.append(torch.stack(w_vals))

            max_coh = torch.stack(pair_mags).amax() if pair_mags else torch.zeros((), dtype=torch.float32, device=device)
            coh_flag = torch.sigmoid(25.0 * (max_coh - 0.24)) * (1.0 if n_det == 4 else 0.0)
            n_det_list.append(torch.tensor(float(n_det) / 4.0, dtype=torch.float32, device=device))
            has_4_list.append(has_4_b)
            max_coh_list.append(max_coh)
            coh_flag_list.append(coh_flag)

        return {
            "edge12": torch.stack(edge12_list, dim=0),
            "slot_feats": torch.stack(slot_feats_list, dim=0),
            "wilson_feats": torch.stack(wilson_list, dim=0),
            "n_det_norm": torch.stack(n_det_list, dim=0),
            "has_4_1d": torch.stack(has_4_list, dim=0),
            "max_coh": torch.stack(max_coh_list, dim=0),
            "coh_flag": torch.stack(coh_flag_list, dim=0),
        }


# ---------------------------------------------------------------------------
# Self-Contained v3.0 / v4.0 Physical Feature Engine (116-D + 33-Slot Align)
# ---------------------------------------------------------------------------

def _v40_rms_unit_norm(x: torch.Tensor, *, zero_mean: bool = False, out_dtype: torch.dtype = torch.complex128) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xc = x.to(out_dtype)
    raw_rms = torch.sqrt((xc.real * xc.real + xc.imag * xc.imag).mean(dim=-1).clamp_min(0.0))
    is_null = raw_rms <= 1e-9
    y = (xc - xc.mean(dim=-1, keepdim=True)) if zero_mean else xc
    y_rms = torch.sqrt((y.real * y.real + y.imag * y.imag).mean(dim=-1).clamp_min(0.0)) if zero_mean else raw_rms
    eff_null = is_null | (y_rms <= 1e-9)
    inv = torch.where(eff_null, torch.zeros_like(y_rms), 1.0 / y_rms.clamp_min(1e-9))
    return y * inv.unsqueeze(-1), raw_rms, eff_null


def _v40_stft_power(u64: torch.Tensor, *, win_len: int, hop_len: int, window: str = "hann") -> tuple[torch.Tensor, torch.Tensor]:
    n_samp = int(u64.shape[1])
    uc = u64 if n_samp >= win_len else F.pad(u64, (0, win_len - n_samp))
    frames = uc.unfold(dimension=1, size=win_len, step=max(1, hop_len))
    t = torch.arange(win_len, dtype=torch.float64, device=u64.device)
    if window == "kaiser":
        win = torch.kaiser_window(win_len, periodic=True, beta=9.0, dtype=torch.float64, device=u64.device)
    else:
        win = 0.5 * (1.0 - torch.cos(2.0 * math.pi * t / float(win_len)))
    win = win / win.norm().clamp_min(1e-12)
    spec = torch.fft.fftshift(torch.fft.fft(frames * win.view(1, 1, win_len), dim=-1), dim=-1)
    pwr = spec.real * spec.real + spec.imag * spec.imag
    return spec, pwr


def _v40_skew_kurt(vals: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    if mask is None:
        if vals.shape[-1] < 4:
            z0 = torch.zeros(vals.shape[:-1], dtype=torch.float32, device=vals.device)
            return z0, z0
        mu = vals.mean(dim=-1, keepdim=True)
        diff = vals - mu
        std = torch.sqrt((diff * diff).mean(dim=-1, keepdim=True) + 1e-8)
        z = diff / std
        z2 = z * z
        return (z2 * z).mean(dim=-1).to(torch.float32), ((z2 * z2).mean(dim=-1) - 3.0).to(torch.float32)
    mf = mask.to(torch.float32)
    msum = mf.sum(dim=-1)
    cnt = msum.unsqueeze(-1).clamp_min(1.0)
    mu = (vals * mf).sum(dim=-1, keepdim=True) / cnt
    diff = (vals - mu) * mf
    std = torch.sqrt((diff * diff).sum(dim=-1, keepdim=True) / cnt + 1e-8)
    z = (diff / std) * mf
    z2 = z * z
    cs = cnt.squeeze(-1)
    ok = msum >= 4.0
    sk = torch.where(ok, (z2 * z).sum(dim=-1) / cs, torch.zeros_like(cs))
    ku = torch.where(ok, (z2 * z2).sum(dim=-1) / cs - 3.0, torch.zeros_like(cs))
    return sk.to(torch.float32), ku.to(torch.float32)


def _v40_extract_hw_tf_16(u64: torch.Tensor, is_null: torch.Tensor, hw_lift_op: _GeneralizedHWComplexLiftOp) -> torch.Tensor:
    dev = u64.device
    bsz, n_samp = u64.shape
    u32 = u64.to(torch.complex64)
    s_win = max(16, min(64, 1 << max(4, int(math.floor(math.log2(max(16, n_samp)))))))
    s_hop = max(4, s_win // 2)
    l_win = max(32, min(256, 1 << max(5, int(math.floor(math.log2(max(32, n_samp)))))))
    l_hop = max(8, l_win // 4)

    _, p_short64 = _v40_stft_power(u64, win_len=s_win, hop_len=s_hop)
    _, p_long64 = _v40_stft_power(u64, win_len=l_win, hop_len=l_hop)
    ps_np = p_short64.to(torch.float32).detach().cpu().numpy()
    pl_np = p_long64.detach().cpu().numpy()
    ts, fs = int(ps_np.shape[1]), int(ps_np.shape[2])
    fe_np = ps_np.sum(axis=-1)
    act_np = fe_np > (0.15 * np.maximum(fe_np.mean(axis=-1, keepdims=True), 1e-18))

    sh_np = np.fft.fftfreq(fs, d=1.0).astype(np.float32)
    nz_np = np.abs(sh_np) > (0.5 / float(fs))
    pos_np = ((sh_np > (0.5 / float(fs))) & (sh_np < 0.25)).astype(np.float32)
    neg_np = ((sh_np < -(0.5 / float(fs))) & (sh_np > -0.25)).astype(np.float32)

    if ts >= 2:
        p_norm = ps_np / np.maximum(np.sqrt((ps_np * ps_np).sum(axis=-1, keepdims=True)), 1e-12)
        fp_all = np.fft.rfft(p_norm, axis=-1)
        best_slope = np.zeros((bsz,), dtype=np.float32)
        best_lin = np.zeros((bsz,), dtype=np.float32)
        best_asym = np.zeros((bsz,), dtype=np.float32)
        best_coh = np.zeros((bsz,), dtype=np.float32)
        for dt_k in ([1, 4] if ts >= 6 else [1]):
            pm = (act_np[:, :-dt_k] & act_np[:, dt_k:]).astype(np.float32)
            cs_k = np.fft.irfft(fp_all[:, dt_k:, :] * np.conj(fp_all[:, :-dt_k, :]), n=fs, axis=-1)
            corr_mean = (cs_k * pm[:, :, None]).sum(axis=1) / np.maximum(pm.sum(axis=1, keepdims=True), 1.0)
            corr_nz = np.where(nz_np[None, :], corr_mean, 0.0)
            pk_idx = np.argmax(corr_nz, axis=-1)
            pk_val = corr_nz[np.arange(bsz), pk_idx]
            e_pos = (corr_mean * pos_np).sum(axis=-1)
            e_neg = (corr_mean * neg_np).sum(axis=-1)
            asym_k = (e_pos - e_neg) / (e_pos + e_neg + 1e-8)
            c0 = corr_mean[:, 0]
            slope_raw = sh_np[pk_idx] * (2.0 / float(max(1, dt_k * s_hop))) * 16.0
            asym_gate = np.clip(np.maximum(np.abs(asym_k) - 0.03, 0.0) / 0.12, 0.0, 1.0)
            sig_m = 1.0 / (1.0 + np.exp(-np.clip(10.0 * (pk_val - c0 * 0.92), -60.0, 60.0)))
            slope_k = np.clip(slope_raw * sig_m * asym_gate, -1.0, 1.0)
            bg_c = np.maximum(corr_nz.mean(axis=-1), 1e-8)
            sig_l = 1.0 / (1.0 + np.exp(-np.clip(6.0 * (pk_val / (c0 + 1e-8) - 0.85), -60.0, 60.0)))
            lin_k = np.clip(sig_l * np.clip((pk_val - bg_c) / (pk_val + 1e-8), 0.0, 1.0) * asym_gate, 0.0, 1.0)
            if dt_k == 1:
                best_coh = np.clip(corr_mean.max(axis=-1), 0.0, 1.0)
                best_slope, best_lin, best_asym = slope_k, lin_k, asym_k
            else:
                tk = lin_k > best_lin
                best_lin = np.where(tk, lin_k, best_lin)
                best_slope = np.where(tk, slope_k, best_slope)
                best_asym = np.where(np.abs(asym_k) > np.abs(best_asym), asym_k, best_asym)
    else:
        best_slope = np.zeros((bsz,), dtype=np.float32)
        best_lin = np.zeros((bsz,), dtype=np.float32)
        best_asym = np.zeros((bsz,), dtype=np.float32)
        best_coh = np.zeros((bsz,), dtype=np.float32)

    f_sh = np.fft.fftshift(sh_np)
    cs_mat = np.stack((np.cos(2.0 * math.pi * f_sh), np.sin(2.0 * math.pi * f_sh)), axis=-1)
    p_sm = 0.5 * ps_np + 0.25 * (np.roll(ps_np, 1, axis=-1) + np.roll(ps_np, -1, axis=-1))
    w_f = (p_sm * p_sm) ** 2
    cs_f = (w_f / np.maximum(w_f.sum(axis=-1, keepdims=True), 1e-24)) @ cs_mat
    cx, sx = cs_f[..., 0], cs_f[..., 1]
    r_conc = np.clip(np.sqrt(np.maximum(cx * cx + sx * sx + 1e-18, 0.0)), 0.0, 1.0)
    r_freq = np.arctan2(sx, cx) / (2.0 * math.pi)
    uni_w = act_np.astype(np.float32) * np.clip(np.maximum(r_conc - 0.70, 0.0) / 0.20, 0.0, 1.0)
    unimodal = act_np & (r_conc > 0.80)
    if ts >= 3:
        df = r_freq[:, 1:] - r_freq[:, :-1]
        df -= np.round(df)
        both_act = unimodal[:, 1:] & unimodal[:, :-1]
        both_w = uni_w[:, 1:] * uni_w[:, :-1]
        hop_thr = max(2.0 / float(fs), 0.04)
        hop_soft = both_w * (1.0 / (1.0 + np.exp(-np.clip(40.0 * (np.abs(df) - hop_thr), -60.0, 60.0))))
        hop_rate = np.clip(hop_soft.sum(axis=-1) / float(max(1, ts - 1)), 0.0, 1.0).astype(np.float32)
        act_cnt = uni_w.sum(axis=-1)
        act_c = np.maximum(act_cnt, 1.0)
        c_bar = (cx * uni_w).sum(axis=-1) / act_c
        s_bar = (sx * uni_w).sum(axis=-1) / act_c
        r_len = np.clip(np.sqrt(np.maximum(c_bar * c_bar + s_bar * s_bar + 1e-14, 0.0)), 0.0, 1.0)
        raw_std = np.clip(np.sqrt(np.maximum(-2.0 * np.log(np.maximum(r_len, 1e-8)), 0.0)) / math.pi, 0.0, 1.0)
        hop_std = (raw_std * np.clip(np.maximum(act_cnt - 2.0, 0.0) / 2.0, 0.0, 1.0)).astype(np.float32)
        is_hop = (np.abs(df) > hop_thr) & both_act
        hop_dwell = np.zeros((bsz,), dtype=np.float32)
        for b in range(bsz):
            ih = np.flatnonzero(is_hop[b])
            if ih.size >= 2:
                dw = np.diff(ih).astype(np.float32)
                hop_dwell[b] = min(3.0, float(dw.std() / max(1.0, float(dw.mean())))) / 3.0
    else:
        hop_rate = np.zeros((bsz,), dtype=np.float32)
        hop_std = np.zeros((bsz,), dtype=np.float32)
        hop_dwell = np.zeros((bsz,), dtype=np.float32)

    p_flat = ps_np.reshape(bsz, -1)
    p_prob = p_flat / np.maximum(p_flat.sum(axis=-1, keepdims=True), 1e-18)
    tf_ent = np.clip(-(p_prob * np.log(p_prob + 1e-18)).sum(axis=-1) / math.log(float(max(2, p_flat.shape[-1]))), 0.0, 1.0).astype(np.float32)

    psd = pl_np.mean(axis=1)
    fl = int(psd.shape[-1])
    psd_norm = psd / np.maximum(psd.sum(axis=-1, keepdims=True), 1e-18)
    geo_m = np.exp(np.log(np.maximum(psd, 1e-18)).mean(axis=-1))
    ari_m = np.maximum(psd.mean(axis=-1), 1e-18)
    spec_flat = np.clip(geo_m / ari_m, 0.0, 1.0).astype(np.float32)
    spec_pk_ratio = (np.clip(psd.max(axis=-1) / ari_m, 0.0, float(fl)) / float(fl)).astype(np.float32)

    psd_q = np.round(psd_norm * 1e8) * 1e-8
    p1_idx = np.argmax(psd_q, axis=-1)
    p1_val = psd_q[np.arange(bsz), p1_idx]
    d_idx = np.abs(np.arange(fl)[None, :] - p1_idx[:, None])
    psd_far = np.where(np.minimum(d_idx, fl - d_idx) >= max(3, fl // 32), psd_q, 0.0)
    p2_idx = np.argmax(psd_far, axis=-1)
    p2_val = psd_far[np.arange(bsz), p2_idx]
    fsk_bim = np.zeros((bsz,), dtype=np.float32)
    fsk_sep = np.zeros((bsz,), dtype=np.float32)
    for b in range(bsz):
        i1, i2 = int(p1_idx[b]), int(p2_idx[b])
        dcw, dccw = (i2 - i1) % fl, (i1 - i2) % fl
        si, sb = (i1, dcw) if dcw <= dccw else (i2, dccw)
        if sb >= 2 and float(p1_val[b]) > 0.0:
            ei = si + sb + 1
            rb = psd_norm[b]
            val = float(rb[si:ei].min()) if ei <= fl else min(float(rb[si:].min()), float(rb[: ei - fl].min()))
            p2v, p1v = float(p2_val[b]), float(p1_val[b])
            fsk_bim[b] = min(1.0, p2v / max(1e-12, p1v)) * max(0.0, 1.0 - val / max(1e-12, p2v))
            fsk_sep[b] = float(sb) / float(fl // 2)

    fe_mean = np.maximum(fe_np.mean(axis=-1), 1e-18)
    pulse_duty = (fe_np > (0.25 * fe_mean[:, None])).mean(axis=-1).astype(np.float32)
    pulse_crest = (np.log1p(np.clip(fe_np.max(axis=-1) / fe_mean, 0.0, 100.0)) / math.log(101.0)).astype(np.float32)
    burst_cad = np.zeros((bsz,), dtype=np.float32)
    if ts >= 4:
        fe_fft = np.fft.rfft(fe_np - fe_mean[:, None], axis=-1)
        fe_pwr = fe_fft.real ** 2 + fe_fft.imag ** 2
        if fe_pwr.shape[-1] > 1:
            fe_nz = fe_pwr[:, 1:]
            burst_cad = np.clip(fe_nz.max(axis=-1) / (fe_nz.sum(axis=-1) + 0.01 * (fe_mean ** 2) * (ts ** 2)), 0.0, 1.0).astype(np.float32)

    hw_stride = max(1, (max(hw_lift_op.win_len + 1, n_samp) - hw_lift_op.win_len) // 48)
    x_hw = u32 if n_samp >= hw_lift_op.win_len + hw_stride else F.pad(u32, (0, hw_lift_op.win_len + hw_stride - n_samp))
    freqs_hw = torch.linspace(-0.45, 0.45, hw_lift_op.n_freqs, dtype=torch.float32, device=dev)
    phase_hw = (-2.0 * math.pi) * freqs_hw
    trans_hw = torch.complex(torch.cos(phase_hw), torch.sin(phase_hw)).view(1, 1, -1, 1)
    Z = hw_lift_op.lift_dtft(x_hw, freqs_hw, stride=hw_stride, normalize_rms=False)
    gc = torch.conj(Z[:, :-1]) * (Z[:, 1:] * trans_hw)
    gdiag = torch.sqrt((gc.real ** 2 + gc.imag ** 2).clamp_min(0.0)).mean(dim=(1, 2, 3))
    gamma_dt = (torch.log1p(gdiag * float(hw_lift_op.n_freqs)).clamp(0.0, 5.0) / 5.0).detach().cpu().numpy()

    arr_out = np.stack([
        best_slope, best_lin, best_asym, best_coh,
        hop_rate, hop_std, hop_dwell, tf_ent,
        fsk_bim, fsk_sep, spec_pk_ratio, spec_flat,
        pulse_duty, pulse_crest, burst_cad, gamma_dt,
    ], axis=-1).astype(np.float32)
    feats = torch.from_numpy(arr_out).to(dev)
    feats = torch.where(is_null.unsqueeze(-1), torch.zeros_like(feats), feats)
    return torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def _v40_extract_caf_13(u64: torch.Tensor, is_null: torch.Tensor) -> torch.Tensor:
    dev = u64.device
    if u64.shape[1] < 32:
        u64 = F.pad(u64, (0, 32 - u64.shape[1]))
    bsz, n_samp = u64.shape
    n_fft_ac = 1 << (2 * n_samp - 1).bit_length()
    U = torch.fft.fft(u64, n=n_fft_ac, dim=-1)
    r_full = torch.fft.ifft(U * torch.conj(U), dim=-1)[:, :n_samp]
    r0 = r_full[:, 0:1].real.clamp_min(1e-18)
    tau_hi = max(4, min(2048, n_samp // 4))
    tau_lo = min(16, max(2, tau_hi // 2))
    if tau_hi <= tau_lo:
        tau_lo = max(1, tau_hi - 2)
    r_slice = r_full[:, tau_lo : tau_hi + 1] / r0
    mag_slice = torch.sqrt((r_slice.real ** 2 + r_slice.imag ** 2).clamp_min(0.0))
    cp_pk_mag, rel_idx = mag_slice.max(dim=-1)
    tau_pk = (tau_lo + rel_idx).to(torch.float32)
    cp_lag_norm = (torch.log2(tau_pk.clamp_min(1.0)) / 11.0).clamp(0.0, 1.5)
    med_floor = torch.median(mag_slice, dim=-1).values.clamp_min(0.02)
    cp_pk_prom = (cp_pk_mag / med_floor).clamp(0.0, 25.0).to(torch.float32)
    r_pk = r_slice.gather(1, rel_idx.unsqueeze(1)).squeeze(1)
    cp_re = r_pk.real.clamp(-1.0, 1.0).to(torch.float32)
    cp_im = r_pk.imag.clamp(-1.0, 1.0).to(torch.float32)
    cp_hr = torch.zeros((bsz,), dtype=torch.float32, device=dev)
    for b in range(bsz):
        tp = int(tau_pk[b].item())
        pm = float(cp_pk_mag[b].item())
        if pm > 1e-6:
            inv_r0 = 1.0 / float(r0[b, 0].item())
            bh = 0.0
            if 2 * tp <= n_samp // 2:
                bh = max(bh, abs(complex(r_full[b, 2 * tp].item())) * inv_r0)
            if tp // 2 >= tau_lo:
                bh = max(bh, abs(complex(r_full[b, tp // 2].item())) * inv_r0)
            if bh > 0.0:
                cp_hr[b] = min(1.5, bh / pm)

    lags = [tau for tau in (0, 1, 2, 4, 8) if tau < max(1, n_samp // 2)] or [0]
    n_lags = len(lags)
    n_fft_caf = 1 << (n_samp - 1).bit_length()
    half_caf = n_fft_caf // 2
    idx_lo = 3 if half_caf > 4 else 1
    alpha_vals = np.fft.fftfreq(n_fft_caf, d=1.0)[idx_lo:half_caf].astype(np.float32)

    u64_np = u64.detach().cpu().numpy()
    u32_np = u64_np.astype(np.complex64, copy=False)
    u32c_np = np.conj(u32_np)
    caf_np = np.zeros((bsz, 2 * n_lags + 1, n_fft_caf), dtype=np.complex64)
    for li, tau in enumerate(lags):
        ua, ub, ubc = (u32_np, u32_np, u32c_np) if tau == 0 else (u32_np[:, tau:], u32_np[:, :-tau], u32c_np[:, :-tau])
        invm = np.float32(1.0 / float(max(1, ua.shape[1])))
        dc = ua * ub
        dc -= dc.mean(axis=-1, keepdims=True)
        caf_np[:, li, : ua.shape[1]] = dc * invm
        dnc = ua * ubc
        dnc -= dnc.mean(axis=-1, keepdims=True)
        caf_np[:, n_lags + li, : ua.shape[1]] = dnc * invm

    r1_np = (u64_np[:, 1:] * np.conj(u64_np[:, :-1])).sum(axis=-1)
    r1_sig = (np.abs(r1_np) / float(max(1, n_samp - 1))) > max(0.08, 4.0 / math.sqrt(float(max(1, n_samp))))
    dx2 = (u32_np * u32_np)
    if np.any(r1_sig):
        nu_c = np.where(r1_sig, np.arctan2(r1_np.imag, r1_np.real) / (2.0 * math.pi), 0.0)
        n_grid = np.arange(n_samp, dtype=np.float64)[None, :]
        dx2 = dx2 * np.exp(-1j * 4.0 * math.pi * ((nu_c[:, None] * n_grid) % 1.0)).astype(np.complex64)
    caf_np[:, 2 * n_lags, :n_samp] = dx2 * np.float32(1.0 / float(max(1, n_samp)))

    spec_all = np.fft.fft(caf_np, axis=-1)
    pwr_all = spec_all.real ** 2 + spec_all.imag ** 2
    pc = pwr_all[:, :n_lags, :]
    pnc = pwr_all[:, n_lags : 2 * n_lags, :]
    px2 = pwr_all[:, 2 * n_lags, :]

    pc_pos = pc[:, :, idx_lo:half_caf].max(axis=1)
    pnc_pos = pnc[:, :, idx_lo:half_caf].max(axis=1)
    if half_caf > idx_lo:
        pc_neg = pc[:, :, half_caf + 1 : n_fft_caf - idx_lo + 1][:, :, ::-1].max(axis=1)
        km = min(pc_pos.shape[-1], pc_neg.shape[-1])
        pc_pos = np.maximum(pc_pos[:, :km], pc_neg[:, :km])
        pnc_neg = pnc[:, :, half_caf + 1 : n_fft_caf - idx_lo + 1][:, :, ::-1].max(axis=1)
        km2 = min(pnc_pos.shape[-1], pnc_neg.shape[-1])
        pnc_pos = np.maximum(pnc_pos[:, :km2], pnc_neg[:, :km2])
        alpha_vals = alpha_vals[:km]

    prof_c = np.sqrt(np.maximum(pc_pos.astype(np.float64), 0.0))
    prof_nc = np.sqrt(np.maximum(pnc_pos.astype(np.float64), 0.0))
    ci = np.argmax(prof_c, axis=-1)
    nci = np.argmax(prof_nc, axis=-1)
    c_pk = prof_c[np.arange(bsz), ci]
    nc_pk = prof_nc[np.arange(bsz), nci]
    c_al = np.clip(alpha_vals[ci] / 0.5, 0.0, 1.0)
    nc_al = np.clip(alpha_vals[nci] / 0.5, 0.0, 1.0)
    prom_c = c_pk / np.maximum(np.median(prof_c, axis=-1), 0.02)
    prom_nc = nc_pk / np.maximum(np.median(prof_nc, axis=-1), 0.02)
    al_prom = np.clip(np.maximum(prom_c, prom_nc), 0.0, 25.0).astype(np.float32)

    kx_lo = max(3, int(round(0.01 * float(n_fft_caf))))
    kx_hi = min(half_caf - 1, int(round(0.45 * float(n_fft_caf))))
    if kx_hi > kx_lo:
        px_p = px2[:, kx_lo:kx_hi]
        px_n = px2[:, n_fft_caf - kx_hi + 1 : n_fft_caf - kx_lo + 1][:, ::-1]
        kxm = min(px_p.shape[-1], px_n.shape[-1])
        pair_x2 = np.minimum(px_p[:, :kxm], px_n[:, :kxm]).max(axis=-1)
        med_x2 = np.maximum(np.median(px2, axis=-1), 1e-12)
        x2_prom = np.log1p(np.clip(pair_x2 / med_x2, 0.0, 60.0)).astype(np.float32)
    else:
        x2_prom = np.zeros((bsz,), dtype=np.float32)

    comb_hr = np.zeros((bsz,), dtype=np.float32)
    for b in range(bsz):
        if alpha_vals.size >= 4:
            pr_b, a_pk, p_v = (prof_c[b], float(alpha_vals[ci[b]]), float(c_pk[b])) if prom_c[b] >= prom_nc[b] else (prof_nc[b], float(alpha_vals[nci[b]]), float(nc_pk[b]))
            if p_v > 1e-6 and 2.0 * a_pk <= float(alpha_vals[-1]):
                i2 = int(np.argmin(np.abs(alpha_vals - 2.0 * a_pk)))
                h2 = float(pr_b[max(0, i2 - 1) : min(alpha_vals.size, i2 + 2)].max())
                comb_hr[b] = min(1.5, h2 / p_v)

    feats = torch.stack((
        cp_pk_mag.clamp(0.0, 1.0).to(torch.float32),
        cp_lag_norm,
        cp_pk_prom,
        cp_re,
        cp_im,
        cp_hr,
        torch.from_numpy(np.clip(c_pk, 0.0, 2.0).astype(np.float32)).to(dev),
        torch.from_numpy(c_al.astype(np.float32)).to(dev),
        torch.from_numpy(np.clip(nc_pk, 0.0, 2.0).astype(np.float32)).to(dev),
        torch.from_numpy(nc_al.astype(np.float32)).to(dev),
        torch.from_numpy(al_prom).to(dev),
        torch.from_numpy(comb_hr).to(dev),
        torch.from_numpy(x2_prom).to(dev),
    ), dim=-1)
    feats = torch.where(is_null.unsqueeze(-1), torch.zeros_like(feats), feats)
    return torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def _v40_parabolic_peak(pwr: np.ndarray, freqs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bsz, nf = pwr.shape
    pk = np.argmax(pwr, axis=-1)
    ba = np.arange(bsz)
    pv = pwr[ba, pk]
    snr_r = pv / np.maximum(pwr.mean(axis=-1), 1e-12)
    ym = np.sqrt(np.maximum(pwr[ba, (pk - 1) % nf], 0.0))
    y0 = np.sqrt(np.maximum(pv, 0.0))
    yp = np.sqrt(np.maximum(pwr[ba, (pk + 1) % nf], 0.0))
    denom = ym - 2.0 * y0 + yp
    on_g = (pk == 0) & (np.abs(ym - yp) < (0.02 * y0))
    delta = np.where((np.abs(denom) > 1e-12) & (~on_g), 0.5 * (ym - yp) / np.where(np.abs(denom) > 1e-12, denom, 1.0), 0.0)
    delta = np.clip(delta, -0.5, 0.5)
    return freqs[pk] + delta / float(nf), snr_r


def _v40_extract_cum_21(u_phys: torch.Tensor, is_null: torch.Tensor) -> torch.Tensor:
    dev = u_phys.device
    bsz, n_samp = u_phys.shape
    u_np = u_phys.detach().cpu().numpy().astype(np.complex128, copy=False)
    null_np = is_null.detach().cpu().numpy()

    abs2_u = u_np.real ** 2 + u_np.imag ** 2
    p_u = abs2_u.mean(axis=-1)
    abs4_u = abs2_u * abs2_u
    m42_u = abs4_u.mean(axis=-1)
    m63_u = (abs4_u * abs2_u).mean(axis=-1)
    c42_rad = m42_u - 2.0 * (p_u * p_u)
    c63_circ = m63_u - 9.0 * p_u * c42_rad - 6.0 * (p_u ** 3)

    if n_samp >= 8:
        r1 = (u_np[:, 1:] * np.conj(u_np[:, :-1])).sum(axis=-1)
        r1_sig = (np.abs(r1) / float(max(1, n_samp - 1))) > max(0.08, 4.0 / math.sqrt(float(max(1, n_samp))))
        nu_cent = np.where(r1_sig, np.arctan2(r1.imag, r1.real) / (2.0 * math.pi), 0.0)
        n_idx = np.arange(n_samp, dtype=np.float64)[None, :] - 0.5 * float(n_samp - 1)
        n_vec0 = np.arange(n_samp, dtype=np.float64)[None, :]
        u1 = u_np * np.exp(-1j * 2.0 * math.pi * nu_cent[:, None] * n_vec0) if np.any(r1_sig) else u_np
        n_fft = max(256, 1 << (2 * n_samp - 1).bit_length())
        freqs_c = np.fft.fftfreq(n_fft, d=1.0)
        u1_2 = u1 * u1
        u1_4 = u1_2 * u1_2
        f4 = np.fft.fft(u1_4, n=n_fft, axis=-1)
        f2 = np.fft.fft(u1_2, n=n_fft, axis=-1)
        nu4_r, snr4 = _v40_parabolic_peak(f4.real ** 2 + f4.imag ** 2, freqs_c)
        nu2_r, snr2 = _v40_parabolic_peak(f2.real ** 2 + f2.imag ** 2, freqs_c)
        dnu4 = (nu4_r - np.round(nu4_r)) * 0.25
        dnu2 = (nu2_r - np.round(nu2_r)) * 0.5
        sig_s = 1.0 / (1.0 + np.exp(-np.clip(4.0 * (snr2 - 0.5 * snr4), -60.0, 60.0)))
        w2 = np.clip(np.maximum(snr2 - 16.0, 0.0) / 8.0, 0.0, 1.0) * sig_s
        w4 = np.clip(np.maximum(snr4 - 16.0, 0.0) / 8.0, 0.0, 1.0) * (1.0 - w2)
        nu_hat = (nu_cent + w2 * dnu2 + w4 * dnu4)
        nu_hat -= np.round(nu_hat)
        u_rot = u_np * np.exp(-1j * 2.0 * math.pi * ((nu_hat[:, None] * n_idx) % 1.0)) if np.any(nu_hat != 0.0) else u_np
    else:
        u_rot = u_np

    u_rot_c = u_rot - u_rot.mean(axis=-1, keepdims=True)
    y_rms_d = np.sqrt(np.maximum((u_rot_c.real ** 2 + u_rot_c.imag ** 2).mean(axis=-1), 0.0))
    has_cv = y_rms_d > 1e-4
    u_derot = np.where(has_cv[:, None], u_rot_c / np.maximum(y_rms_d, 1e-4)[:, None], u_rot)

    u2 = u_derot * u_derot
    u3 = u2 * u_derot
    u4 = u2 * u2
    abs2_d = u_derot.real ** 2 + u_derot.imag ** 2
    abs4_d = abs2_d * abs2_d
    p_d = abs2_d.mean(axis=-1)

    c20 = u2.mean(axis=-1)
    m40 = u4.mean(axis=-1)
    m41 = (abs2_d * u2).mean(axis=-1)
    m42_d = abs4_d.mean(axis=-1)
    m30 = u3.mean(axis=-1)
    m31 = (abs2_d * u_derot).mean(axis=-1)
    m63_d = (abs4_d * abs2_d).mean(axis=-1)

    c40 = m40 - 3.0 * c20 * c20
    c41 = m41 - 3.0 * p_d * c20
    c20_m2 = c20.real ** 2 + c20.imag ** 2
    c42 = m42_d - 2.0 * (p_d ** 2) - c20_m2
    c63_d = (
        m63_d - 9.0 * p_d * m42_d - 6.0 * (np.conj(c20) * m41).real
        - (m30.real ** 2 + m30.imag ** 2) - 9.0 * (m31.real ** 2 + m31.imag ** 2)
        + 12.0 * (p_d ** 3) + 18.0 * p_d * c20_m2
    )

    c20_mag = np.abs(c20)
    c40_mag = np.abs(c40)
    c41_mag = np.abs(c41)
    eta2 = 1e-6
    q_c20 = c20 / np.sqrt(c20_m2 + eta2)
    q_c40 = c40 / np.sqrt((c40.real ** 2 + c40.imag ** 2) + eta2)
    q_c41 = c41 / np.sqrt((c41.real ** 2 + c41.imag ** 2) + eta2)
    rel_40_20 = q_c40 * np.conj(q_c20 * q_c20)
    rel_41_20 = q_c41 * np.conj(q_c20)

    inv_sqn = 1.0 / math.sqrt(float(max(1, n_samp)))
    def _sig_g(x_v: np.ndarray, tau_v: float) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(12.0 * (x_v - tau_v), -60.0, 60.0)))
    g_c20 = _sig_g(c20_mag, max(0.15, 3.0 * inv_sqn))
    g_c40 = _sig_g(c40_mag, max(0.15, 10.5 * inv_sqn))
    g_c41 = _sig_g(c41_mag, max(0.15, 5.2 * inv_sqn))
    g_40_20 = g_c40 * g_c20
    g_41_20 = g_c41 * g_c20

    # Debiased cumulants on bandlimited signals
    h_2 = np.ones((bsz,), dtype=np.float64)
    h_3 = np.ones((bsz,), dtype=np.float64)
    if n_samp >= 64:
        lw_c = 64
        n_frc = n_samp // lw_c
        win_c = np.kaiser(lw_c, 9.0)
        win_c /= np.linalg.norm(win_c)
        uc_s = u_np[:, : n_frc * lw_c].reshape(bsz, n_frc, lw_c) * win_c[None, None, :]
        spec_c = np.fft.fft(uc_s, axis=-1)
        p_c = spec_c.real ** 2 + spec_c.imag ** 2
        p_flat = p_c.reshape(bsz, -1)
        p_tot = np.maximum(p_flat.mean(axis=-1), 1e-18)
        q25 = np.quantile(p_flat, 0.25, axis=-1)
        q50 = np.quantile(p_flat, 0.50, axis=-1)
        fl_c = np.maximum(np.minimum(q25 / 0.28768207, q50 / 0.69314718), 1e-18)
        psd_c = p_c.mean(axis=1)
        pq25 = np.maximum(np.quantile(psd_c, 0.25, axis=-1), 1e-18)
        is_bl = (~null_np) & (((psd_c > 2.5 * pq25[:, None]).mean(axis=-1)) < 0.42) & ((psd_c.max(axis=-1) / pq25) > 5.0)
        u_fr = np.clip(1.0 - (fl_c / p_tot), 0.0, 1.0)
        neff = max(64.0, float(n_samp) * 0.25)
        u4f = u_fr ** 4
        u6f = u4f * (u_fr ** 2)
        ws2 = u4f / (u4f + 24.0 / neff)
        ws3 = u6f / (u6f + 36.0 / neff)
        amax = 3.5
        h_2 = np.where(is_bl, 1.0 + ws2 * (np.minimum(amax, np.maximum(u_fr, amax ** (-0.5)) ** (-2)) - 1.0), 1.0)
        h_3 = np.where(is_bl, 1.0 + ws3 * (np.minimum(amax, np.maximum(u_fr, amax ** (-1.0 / 3.0)) ** (-3)) - 1.0), 1.0)

    sps_valid = np.zeros((bsz,), dtype=np.float64)
    sym_rate_norm = np.zeros((bsz,), dtype=np.float64)
    lc40_1s = np.zeros((bsz,), dtype=np.float64)
    c42_1s = np.zeros((bsz,), dtype=np.float64)
    c63_1s = np.zeros((bsz,), dtype=np.float64)
    m84_1s = np.zeros((bsz,), dtype=np.float64)
    ik_1s = np.zeros((bsz,), dtype=np.float64)
    amp_sp_1s = np.zeros((bsz,), dtype=np.float64)

    if n_samp >= 128:
        amp_u = np.sqrt(abs2_u + 1e-12)
        env_cv_u = amp_u.std(axis=-1) / np.maximum(amp_u.mean(axis=-1), 1e-6)
        act_d_u = (amp_u > 0.15).mean(axis=-1)
        nb = n_samp // 32
        be = abs2_u[:, : nb * 32].reshape(bsz, nb, 32).mean(axis=-1)
        bm = np.maximum(be.mean(axis=-1), 1e-18)
        guard_ok = (~null_np) & (env_cv_u >= 0.08) & (env_cv_u <= 0.58) & (act_d_u >= 0.68) & ((be > 0.25 * bm[:, None]).mean(axis=-1) >= 0.88) & ((np.log1p(np.clip(be.max(axis=-1) / bm, 0.0, 100.0)) / math.log(101.0)) <= 0.32)
        j0, j1 = max(32, int(math.ceil(float(n_samp) / 32.0))), int(math.floor(0.40 * float(n_samp)))
        if j1 > j0 and np.any(guard_ok):
            y_sq = (abs2_u - abs2_u.mean(axis=-1, keepdims=True)).astype(np.float32)
            x_sq = np.fft.rfft(y_sq, axis=-1)
            p_sq = (x_sq.real ** 2 + x_sq.imag ** 2)[:, j0 : j1 + 1]
            k_bins = int(p_sq.shape[-1])
            k_rel = np.argmax(p_sq, axis=-1)
            t_stat = p_sq[np.arange(bsz), k_rel] / np.maximum(np.median(p_sq, axis=-1), 1e-18)
            tau_bonf = 1.4426950408889634 * (math.log(float(max(2, k_bins))) + 5.298317366548036)
            vm1 = guard_ok & (t_stat > tau_bonf)
            if np.any(vm1):
                freqs_n = np.abs(np.fft.fftfreq(n_samp, d=1.0))
                n_vec = np.arange(n_samp, dtype=np.float64)
                for b in np.flatnonzero(vm1):
                    k_pk = j0 + int(k_rel[b])
                    db = 0.0
                    if 1 <= k_pk < x_sq.shape[-1] - 1:
                        denom = 2.0 * x_sq[b, k_pk] - x_sq[b, k_pk - 1] - x_sq[b, k_pk + 1]
                        if abs(denom) > 1e-12:
                            db = max(-0.5, min(0.5, float(((x_sq[b, k_pk - 1] - x_sq[b, k_pk + 1]) / denom).real)))
                    f_sym = max(1.0 / 32.0, min(0.40, (float(k_pk) + db) / float(n_samp)))
                    flo, fhi = 0.5 * f_sym * 0.65, min(0.5, 0.5 * f_sym * 1.35)
                    h_rc = np.zeros_like(freqs_n)
                    h_rc[freqs_n <= flo] = 1.0
                    if fhi > flo:
                        tm = (freqs_n > flo) & (freqs_n < fhi)
                        h_rc[tm] = 0.5 * (1.0 + np.cos(math.pi * (freqs_n[tm] - flo) / (fhi - flo)))
                    h_rrc = np.sqrt(np.maximum(h_rc, 0.0))
                    us = np.fft.fft(u_derot[b])
                    oob = freqs_n >= min(0.42, 0.75 * f_sym)
                    n0 = (float(np.median((np.abs(us[oob]) ** 2) / float(n_samp))) / 0.69314718) if np.any(oob) else 0.0
                    mfs = us * h_rrc
                    p_mf = float(np.sum(np.abs(mfs) ** 2) / float(n_samp * n_samp))
                    n_mf = n0 * float(np.mean(h_rc))
                    rho_n = max(0.0, min(0.60, n_mf / max(1e-12, p_mf)))
                    rho_s = 1.0 - rho_n
                    ptot = float(np.mean(abs2_d[b]))
                    if (max(0.0, p_mf - n_mf) / max(1e-12, ptot - n0)) < 0.50:
                        continue
                    ub_mf = np.fft.ifft(mfs)
                    amp_mf = np.abs(ub_mf)
                    if float(amp_mf.std() / max(float(amp_mf.mean()), 1e-6)) < 0.21:
                        continue
                    ang1 = (-2.0 * math.pi * f_sym) * n_vec
                    a1_re = float(np.sum(y_sq[b] * np.cos(ang1)))
                    a1_im = float(np.sum(y_sq[b] * np.sin(ang1)))
                    esym = (-math.atan2(a1_im, a1_re) / (2.0 * math.pi)) % 1.0
                    m_max = int(math.floor((float(n_samp - 3) * f_sym) - esym))
                    if m_max < 31:
                        continue
                    tj = (esym + np.arange(m_max + 1, dtype=np.float64)) / f_sym
                    tj = tj[(tj >= 1.5) & (tj <= float(n_samp - 2.5))]
                    if tj.size < 32:
                        continue
                    i1 = np.floor(tj).astype(np.int64)
                    fr = tj - i1
                    f2, f3 = fr * fr, fr * fr * fr
                    z_sym = (
                        ub_mf[np.clip(i1 - 1, 0, n_samp - 1)] * (-0.5 * f3 + f2 - 0.5 * fr)
                        + ub_mf[np.clip(i1, 0, n_samp - 1)] * (1.5 * f3 - 2.5 * f2 + 1.0)
                        + ub_mf[np.clip(i1 + 1, 0, n_samp - 1)] * (-1.5 * f3 + 2.0 * f2 + 0.5 * fr)
                        + ub_mf[np.clip(i1 + 2, 0, n_samp - 1)] * (0.5 * f3 - 0.5 * f2)
                    )
                    z_sym -= z_sym.mean()
                    zr = float(np.sqrt(np.mean(np.abs(z_sym) ** 2)))
                    if zr <= 1e-6:
                        continue
                    z_sym /= zr
                    z14 = z_sym ** 4
                    r41 = np.sum(z14[1:] * np.conj(z14[:-1]))
                    nus = float(np.arctan2(r41.imag, r41.real) / (8.0 * math.pi))
                    if abs(nus) > 1e-5:
                        mv = np.arange(z_sym.size, dtype=np.float64) - 0.5 * float(z_sym.size - 1)
                        z_sym = z_sym * np.exp(-1j * 2.0 * math.pi * nus * mv)
                        z_sym -= z_sym.mean()
                        zr2 = float(np.sqrt(np.mean(np.abs(z_sym) ** 2)))
                        if zr2 <= 1e-6:
                            continue
                        z_sym /= zr2
                    az2 = z_sym.real ** 2 + z_sym.imag ** 2
                    az4 = az2 * az2
                    pz = float(az2.mean())
                    c20z = complex((z_sym * z_sym).mean())
                    c20zm2 = abs(c20z) ** 2
                    m40z = complex((z_sym ** 4).mean())
                    m41z = complex((az2 * (z_sym ** 2)).mean())
                    m42z = float(az4.mean())
                    m63z = float((az4 * az2).mean())
                    m84z = float((az4 * az4).mean())
                    c40z = m40z - 3.0 * c20z * c20z
                    c63z = m63z - 9.0 * pz * m42z - 6.0 * (np.conj(c20z) * m41z).real - abs(complex((z_sym ** 3).mean())) ** 2 - 9.0 * abs(complex((az2 * z_sym).mean())) ** 2 + 12.0 * (pz ** 3) + 18.0 * pz * c20zm2
                    th4 = 0.25 * math.atan2(m40z.imag, m40z.real) if abs(m40z) > 1e-4 else 0.0
                    zal = z_sym * complex(math.cos(-th4), math.sin(-th4)) if abs(m40z) > 1e-4 else z_sym
                    iv, qv = zal.real, zal.imag
                    ikv = 0.5 * (float((iv ** 4).mean()) / max(float((iv ** 2).mean()) ** 2, 1e-16) + float((qv ** 4).mean()) / max(float((qv ** 2).mean()) ** 2, 1e-16))

                    sps_valid[b] = 1.0
                    sym_rate_norm[b] = f_sym
                    rs2, rs3, rs4, rn2 = rho_s ** 2, rho_s ** 3, rho_s ** 4, rho_n ** 2
                    m42s = max(0.85, (m42z - 4.0 * rho_s * rho_n - 2.0 * rn2) / rs2)
                    m63s = max(0.80, (m63z - 9.0 * rs2 * rho_n * m42s - 18.0 * rho_s * rn2 - 6.0 * rn2 * rho_n) / rs3)
                    m84s = max(0.75, (m84z - 16.0 * rs3 * rho_n * m63s - 72.0 * rs2 * rn2 * m42s - 96.0 * rho_s * rn2 * rho_n - 24.0 * rn2 * rn2) / rs4)
                    c40s = abs(c40z) / rs2
                    c42s = m42s - 2.0 - c20zm2 / rs2
                    c63s = c63z / rs3
                    lc40_1s[b] = math.log1p(min(1e3, c40s))
                    c42_1s[b] = (1.0 if c42s >= 0.0 else -1.0) * math.log1p(min(1e3, abs(c42s)))
                    c63_1s[b] = (1.0 if c63s >= 0.0 else -1.0) * math.log1p(min(1e3, abs(c63s)))
                    m84_1s[b] = math.log1p(min(1e4, m84s))
                    ik_1s[b] = math.log1p(min(100.0, max(0.0, ikv)))
                    amp_sp_1s[b] = math.log1p(min(20.0, math.sqrt(max(0.0, m42s - 1.0))))

    arr_out = np.stack([
        np.log1p(c20_mag),
        np.log1p(c40_mag),
        np.log1p(c41_mag),
        np.sign(c42) * np.log1p(np.abs(c42)),
        np.sign(c63_circ) * np.log1p(np.abs(c63_circ)),
        np.log1p(np.abs(c63_d)),
        g_40_20 * np.clip(rel_40_20.real, -1.0, 1.0),
        g_40_20 * np.clip(rel_40_20.imag, -1.0, 1.0),
        g_41_20 * np.clip(rel_41_20.real, -1.0, 1.0),
        g_41_20 * np.clip(rel_41_20.imag, -1.0, 1.0),
        np.log1p(h_2 * c40_mag),
        np.sign(c42) * np.log1p(h_2 * np.abs(c42)),
        np.log1p(h_3 * np.abs(c63_d)),
        sps_valid, sym_rate_norm, lc40_1s, c42_1s, c63_1s, m84_1s, ik_1s, amp_sp_1s,
    ], axis=-1).astype(np.float32)
    feats = torch.from_numpy(arr_out).to(dev)
    feats = torch.where(is_null.unsqueeze(-1), torch.zeros_like(feats), feats)
    return torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def _v40_extract_inst_14(u_raw: torch.Tensor, is_null: torch.Tensor) -> torch.Tensor:
    dev = u_raw.device
    bsz, n_samp = u_raw.shape
    u_np = u_raw.detach().cpu().numpy().astype(np.complex64, copy=False)
    pwr = u_np.real ** 2 + u_np.imag ** 2
    amp = np.sqrt(pwr + 1e-12)
    mean_p = np.maximum(pwr.mean(axis=-1), 1e-12)
    papr_s = np.clip((10.0 * np.log10(np.maximum(pwr.max(axis=-1) / mean_p, 1.0))) / 20.0, 0.0, 2.0).astype(np.float32)
    crest = (np.clip(amp.max(axis=-1) / np.sqrt(mean_p), 0.0, 20.0) / 10.0).astype(np.float32)
    amu = amp.mean(axis=-1)
    env_cv = np.clip(amp.std(axis=-1) / np.maximum(amu, 1e-6), 0.0, 5.0).astype(np.float32)
    esk_t, eku_t = _v40_skew_kurt(torch.from_numpy(amp))
    esk = np.clip(esk_t.numpy(), -5.0, 5.0).astype(np.float32)
    eku = eku_t.numpy()
    eku_log = (np.sign(eku) * np.log1p(np.abs(eku))).astype(np.float32)
    q25, q50, q75 = np.quantile(amp, [0.25, 0.50, 0.75], axis=-1) if n_samp > 0 else (np.zeros(bsz), np.ones(bsz), np.zeros(bsz))
    iqr_r = np.clip((q75 - q25) / np.maximum(q50, 0.05), 0.0, 10.0).astype(np.float32)
    cm_dev = np.log1p(np.clip(((pwr - 1.0) ** 2).mean(axis=-1), 0.0, 100.0)).astype(np.float32)
    act = amp > 0.15
    act_duty = act.mean(axis=-1).astype(np.float32)

    if n_samp >= 2:
        pa = act[:, 1:] & act[:, :-1]
        u64_np = u_np.astype(np.complex128)
        du = u64_np[:, 1:] * np.conj(u64_np[:, :-1])
        cnt = np.maximum(pa.sum(axis=-1).astype(np.float64), 1.0)
        dcent = du * np.conj((du * pa).sum(axis=-1, keepdims=True) / cnt[:, None])
        dim = np.where((dcent.real < 0.0) & (np.abs(dcent.imag) < 1e-5 * np.abs(dcent.real)), 0.0, dcent.imag)
        fi = (np.arctan2(dim, dcent.real) / (2.0 * math.pi)).astype(np.float32)
        paf = pa.astype(np.float32)
        c32 = np.maximum(paf.sum(axis=-1), 1.0)
        hp = c32 >= 4.0
        fi_abs = np.where(hp, (np.abs(fi) * paf).sum(axis=-1) / c32, 0.0).astype(np.float32)
        fmu = (fi * paf).sum(axis=-1, keepdims=True) / c32[:, None]
        fdiff = (fi - fmu) * paf
        fvar = (fdiff * fdiff).sum(axis=-1) / c32
        fi_std = np.where(hp, np.sqrt(np.maximum(fvar, 0.0)), 0.0).astype(np.float32)
        zf = (fdiff / np.sqrt(fvar + 1e-8)[:, None]) * paf
        fsk = np.where(hp, (zf ** 3).sum(axis=-1) / c32, 0.0)
        fek = np.where(hp, (zf ** 4).sum(axis=-1) / c32 - 3.0, 0.0)
        fi_kurt = np.where(hp, np.sign(fek) * np.log1p(np.abs(fek)), 0.0).astype(np.float32)
        fi_bim = np.where(hp, np.clip((fsk * fsk + 1.0) / np.maximum(fek + 3.0, 1.0), 0.0, 1.0), 0.0).astype(np.float32)
        df_kurt = np.zeros((bsz,), dtype=np.float32)
        edw = np.zeros((bsz,), dtype=np.float32)
        use3 = (fi_abs < 0.12) & (n_samp >= 10)
        if np.any(use3):
            pa3 = act[:, 3:] & act[:, :-3]
            du3 = u_np[:, 3:] * np.conj(u_np[:, :-3])
            p3f = pa3.astype(np.float32)
            dm3 = (du3 * p3f).sum(axis=-1, keepdims=True) / np.maximum(p3f.sum(axis=-1, keepdims=True), 1.0)
            dc3 = du3 * np.conj(dm3)
            dc3_i = np.where((dc3.real < 0.0) & (np.abs(dc3.imag) < 1e-5 * np.abs(dc3.real)), 0.0, dc3.imag)
            fl3 = (np.arctan2(dc3_i, dc3.real) / np.float32(6.0 * math.pi)).astype(np.float32)
            df3 = fl3[:, 3:] - fl3[:, :-3]
            df3 -= np.round(df3)
            v3 = pa3[:, 3:] & pa3[:, :-3]
            _, dk3_t = _v40_skew_kurt(torch.from_numpy(df3), torch.from_numpy(v3))
            dk3 = dk3_t.numpy()
            df_kurt = np.where(use3 & (v3.sum(axis=-1) >= 8), np.sign(dk3) * np.log1p(np.abs(dk3)), 0.0).astype(np.float32)
            af3 = np.abs(fl3)
            for b in range(bsz):
                vb = af3[b, pa3[b]] if (use3[b] and pa3[b].sum() >= 16) else (np.abs(fi[b, pa[b]]) if hp[b] else np.empty(0))
                if vb.size >= 16:
                    q90 = float(np.quantile(vb, 0.90))
                    if q90 > 1e-5:
                        edw[b] = float((vb >= 0.70 * q90).mean())
        elif n_samp >= 4:
            dfv = pa[:, 1:] & pa[:, :-1]
            dfi = fi[:, 1:] - fi[:, :-1]
            dfi -= np.round(dfi)
            _, dki_t = _v40_skew_kurt(torch.from_numpy(dfi), torch.from_numpy(dfv))
            dki = dki_t.numpy()
            df_kurt = np.where(dfv.sum(axis=-1) >= 8, np.sign(dki) * np.log1p(np.abs(dki)), 0.0).astype(np.float32)
            for b in range(bsz):
                if hp[b] and pa[b].sum() >= 16:
                    vb = np.abs(fi[b, pa[b]])
                    q90 = float(np.quantile(vb, 0.90))
                    if q90 > 1e-5:
                        edw[b] = float((vb >= 0.70 * q90).mean())
    else:
        fi_std = fi_abs = fi_kurt = fi_bim = df_kurt = edw = np.zeros((bsz,), dtype=np.float32)

    arr_out = np.stack([
        papr_s, crest, env_cv, eku_log, esk, iqr_r, cm_dev,
        fi_std, fi_abs, fi_kurt, fi_bim, act_duty, df_kurt, edw,
    ], axis=-1).astype(np.float32)
    feats = torch.from_numpy(arr_out).to(dev)
    feats = torch.where(is_null.unsqueeze(-1), torch.zeros_like(feats), feats)
    return torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def _v40_extract_stream_gdn_24(iq_full: torch.Tensor) -> torch.Tensor:
    """Self-contained 5-scale dyadic chunk-parallel complex GDN (matching `v4.0 C1`, `D=24`)."""
    dev = iq_full.device
    with torch.autocast(device_type=dev.type, enabled=False):
        x_iq = iq_full.to(torch.complex64)
        bsz, n_samp = x_iq.shape
        H, taus, n_f, d_k, d_v = 32, (32.0, 128.0, 512.0, 2048.0, 8192.0), 8, 4, 4
        n_sc = len(taus)
        n_fr = max(1, (n_samp + H - 1) // H)
        pad = n_fr * H - n_samp
        x_pad = F.pad(x_iq, (0, pad)) if pad > 0 else x_iq
        rms = torch.sqrt((x_iq.real ** 2 + x_iq.imag ** 2).mean(dim=-1))
        nz = rms > 1e-12
        x_norm = x_pad / torch.where(nz, rms, torch.ones_like(rms)).unsqueeze(-1).to(torch.complex64)
        frames = x_norm.view(bsz, n_fr, H)
        fp = (frames.real ** 2 + frames.imag ** 2).mean(dim=-1)

        n_t = torch.arange(H, dtype=torch.float32, device=dev)
        Wk, _ = torch.linalg.qr(torch.stack([torch.cos(math.pi * (n_t + 0.5) * i / float(H)) for i in range(d_k)], dim=0).T)
        Wv, _ = torch.linalg.qr(torch.stack([torch.cos(math.pi * (n_t + 0.5) * (i + 0.5) / float(H)) for i in range(d_v)], dim=0).T)
        Wk_c = Wk.T.to(torch.complex64)
        Wv_c = Wv.T.to(torch.complex64)

        tau_s = torch.tensor([max(t / float(H), 1.0) for t in taus], dtype=torch.float32, device=dev)
        x_g = (1.0 / tau_s).view(1, n_sc, 1).expand(bsz, n_sc, n_f).contiguous()
        fgrid = torch.linspace(-0.42, 0.42, n_f, dtype=torch.float32, device=dev)
        om_g = (2.0 * math.pi * fgrid).view(1, 1, n_f).expand(bsz, n_sc, n_f).contiguous()

        # Exact chunk-parallel contractive complex GDN matching `v4.0 C1` (`MultiScaleStreamingComplexGDN`)
        S = torch.zeros((bsz, n_sc, n_f, d_v, d_k), dtype=torch.complex64, device=dev)
        split_s = min(16384, max(1, n_samp - 1)) if n_samp > 16384 else (n_samp // 2)
        split_f = max(1, min(n_fr - 1, split_s // H)) if n_fr >= 2 else 0
        e_early = fp[:, :split_f].sum(dim=-1) if split_f > 0 else fp.sum(dim=-1)
        e_late = fp[:, split_f:].sum(dim=-1) if split_f > 0 else torch.zeros((bsz,), dtype=torch.float32, device=dev)

        K_all = torch.einsum("kh,bth->bkt", Wk_c, frames)
        V_all = torch.einsum("vh,bth->bvt", Wv_c, frames)
        kn = torch.sqrt((K_all.real ** 2 + K_all.imag ** 2).sum(dim=1, keepdim=True))
        Ku = torch.where(kn > 1e-12, K_all / kn.clamp_min(1e-12), torch.zeros_like(K_all))
        eta_all = torch.where(kn.squeeze(1) > 1e-12, 0.65 * (fp / (1.0 + fp)), torch.zeros_like(fp))

        c_step = 64
        for t0 in range(0, n_fr, c_step):
            t1 = min(n_fr, t0 + c_step)
            L_c = t1 - t0
            Kc = Ku[:, :, t0:t1].unsqueeze(1).unsqueeze(2).expand(bsz, n_sc, n_f, d_k, L_c)
            Vc = V_all[:, :, t0:t1].unsqueeze(1).unsqueeze(2).expand(bsz, n_sc, n_f, d_v, L_c)
            ec = eta_all[:, t0:t1].unsqueeze(1).unsqueeze(2).expand(bsz, n_sc, n_f, L_c)

            x_exp = x_g.unsqueeze(-1)
            p_c = (-torch.expm1(-ec * x_exp)).to(torch.complex64)
            g_c = (ec * (-torch.expm1(-(1.0 + ec) * x_exp)) / (1.0 + ec)).to(torch.complex64)
            idx_c = torch.arange(L_c + 1, device=dev, dtype=torch.float32)
            dec_pow = torch.exp(-x_exp * idx_c)
            ph_pow = om_g.unsqueeze(-1) * idx_c
            q_pow = torch.complex(dec_pow * torch.cos(ph_pow), dec_pow * torch.sin(ph_pow)).to(torch.complex64)
            q_1B = q_pow[..., 1:]
            q_rev = torch.flip(q_pow[..., :-1], dims=(-1,))
            q_B = q_pow[..., -1]

            S0K = torch.matmul(S, Kc)
            C_rhs = Vc * g_c.unsqueeze(-2) - S0K * (p_c * q_1B).unsqueeze(-2)
            G_m = torch.matmul(Kc.conj().transpose(-2, -1), Kc)
            ij = torch.arange(L_c, device=dev)
            lag = ij.unsqueeze(0) - ij.unsqueeze(1)
            u_mask = (lag > 0).to(torch.complex64)
            q_lag = q_pow[..., lag.clamp(min=0)]
            U_m = torch.eye(L_c, device=dev, dtype=torch.complex64) + G_m * q_lag * p_c.unsqueeze(-2) * u_mask
            D_T = torch.linalg.solve_triangular(U_m.transpose(-2, -1), C_rhs.transpose(-2, -1), upper=False, unitriangular=True)
            D_m = D_T.transpose(-2, -1)
            S = q_B.unsqueeze(-1).unsqueeze(-1) * S + torch.matmul(D_m * q_rev.unsqueeze(-2), Kc.conj().transpose(-2, -1))

        ce = (S.real ** 2 + S.imag ** 2).sum(dim=(-2, -1))
        tot_e = ce.sum(dim=(-2, -1)).clamp_min(1e-18)
        vs = nz & (ce.sum(dim=(-2, -1)) > 1e-18)
        late_fr = torch.where(vs, e_late / (e_early + e_late).clamp_min(1e-12), torch.zeros_like(e_late)).clamp(0.0, 1.0)
        sc_e = ce.sum(dim=-1)
        sc_sh = sc_e / tot_e.unsqueeze(-1)
        rf = 1e-6 * tot_e
        pr = [torch.log1p((sc_e[:, m + 1] / (sc_e[:, m] + rf)).clamp(0.0, 50.0)) / math.log1p(50.0) for m in range(4)]
        pmf = (ce / tot_e.unsqueeze(-1).unsqueeze(-1)).reshape(bsz, -1).clamp_min(1e-12)
        sf_ent = -(pmf * torch.log(pmf)).sum(dim=-1) / math.log(float(n_sc * n_f))
        fr_p = ce.sum(dim=1) / tot_e.unsqueeze(-1)
        f_cent = (fr_p * fgrid.unsqueeze(0)).sum(dim=-1) / 0.42
        f_conc = fr_p.max(dim=-1).values
        f_asym = fr_p[:, n_f // 2 :].sum(dim=-1) - fr_p[:, : n_f // 2].sum(dim=-1)
        f_spr = torch.sqrt(((fgrid.unsqueeze(0) - (f_cent * 0.42).unsqueeze(-1)) ** 2 * fr_p).sum(dim=-1).clamp_min(0.0)) / 0.42

        Gf = torch.matmul(S[:, 0], S[:, 0].conj().transpose(-2, -1)).sum(dim=1)
        Gs = torch.matmul(S[:, -1], S[:, -1].conj().transpose(-2, -1)).sum(dim=1)
        Gnf = Gf / Gf.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1).clamp_min(1e-18).view(bsz, 1, 1)
        Gns = Gs / Gs.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1).clamp_min(1e-18).view(bsz, 1, 1)
        evf = torch.linalg.eigvalsh(Gnf).clamp_min(0.0)
        evs = torch.linalg.eigvalsh(Gns).clamp_min(0.0)
        inn = (Gnf.conj() * Gns).real.sum(dim=(-2, -1))
        nf_g = torch.sqrt((Gnf.real ** 2 + Gnf.imag ** 2).sum(dim=(-2, -1)).clamp_min(1e-18))
        ns_g = torch.sqrt((Gns.real ** 2 + Gns.imag ** 2).sum(dim=(-2, -1)).clamp_min(1e-18))
        calign = (inn / (nf_g * ns_g)).clamp(-1.0, 1.0)
        ev_avg = 0.5 * (evf + evs)
        ev_avg = ev_avg / ev_avg.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        eff_r = torch.exp(-(ev_avg.clamp_min(1e-12) * torch.log(ev_avg.clamp_min(1e-12))).sum(dim=-1)) / float(d_v)

        fpm = fp.mean(dim=-1, keepdim=True).clamp_min(1e-12)
        mduty = (fp > 0.25 * fpm).float().mean(dim=-1)
        mcv = torch.log1p((fp.std(dim=-1, unbiased=False) / fpm.squeeze(-1)).clamp(0.0, 20.0)) / math.log1p(20.0)
        fpc0 = fp - fpm
        has_em = (fpc0.square().mean(dim=-1) / (fpm.squeeze(-1).square() + 1e-18)) > 1e-4
        nac = 1 << int(math.ceil(math.log2(max(4, 2 * n_fr))))
        fac = torch.fft.rfft(fpc0, n=nac, dim=-1)
        ac = torch.fft.irfft(fac.real ** 2 + fac.imag ** 2, n=nac, dim=-1)[:, :n_fr]
        acn = ac / ac[:, :1].clamp_min(1e-12)
        ac_pk = torch.where(has_em, acn[:, 2 : max(3, n_fr // 2)].max(dim=-1).values.clamp(0.0, 1.0), torch.zeros((bsz,), device=dev)) if n_fr // 2 > 2 else torch.zeros((bsz,), device=dev)
        lln = torch.full((bsz,), min(math.log10(max(n_samp, 10)) / 7.0, 1.0), dtype=torch.float32, device=dev)
        feats = torch.stack([
            sc_sh[:, 0], sc_sh[:, 1], sc_sh[:, 2], sc_sh[:, 3], sc_sh[:, 4],
            pr[0], pr[1], pr[2], pr[3], sf_ent,
            f_cent, f_conc, f_asym, f_spr, evf[:, -1], evs[:, -1], calign, eff_r,
            mduty, mcv, ac_pk, late_fr, lln, vs.float(),
        ], dim=-1)
        feats = torch.where(vs.unsqueeze(-1), feats, torch.zeros_like(feats))
        return torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def _v40_cyc_spec_block(z: np.ndarray, *, n_fft: int, use_hann: bool) -> dict[str, float]:
    n = z.size
    hop = n_fft if not use_hann else max(1, n_fft // 2)
    starts = np.arange(0, n - n_fft + 1, hop) if n >= n_fft else np.empty(0, dtype=np.int64)
    if starts.size < 2:
        return {"max_nonconj": 0.0, "max_conj": 0.0, "mean_top4": 0.0, "alpha_peak_norm": 0.0, "passband_frac": 0.0, "pb_flatness": 0.0}
    blocks = z[starts[:, None] + np.arange(n_fft)[None, :]]
    if use_hann:
        blocks = blocks * np.hanning(n_fft)[None, :]
    Z = np.fft.fftshift(np.fft.fft(blocks, axis=-1), axes=-1)
    P = np.mean(np.abs(Z) ** 2, axis=0)
    p_med, p_max = float(np.median(P)), float(np.max(P))
    if p_max <= 1e-30:
        return {"max_nonconj": 0.0, "max_conj": 0.0, "mean_top4": 0.0, "alpha_peak_norm": 0.0, "passband_frac": 0.0, "pb_flatness": 0.0}
    eps_rel = 1e-4 * max(p_med, 1e-6 * p_max)
    pb_mask = P >= max(2.0 * p_med, 0.02 * p_max)
    if int(np.sum(pb_mask)) < 2:
        pb_mask = P >= 0.1 * p_max
    pb_vals = P[pb_mask]
    pb_flat = float(np.exp(np.mean(np.log(np.maximum(pb_vals, 1e-30 * p_max)))) / max(float(np.mean(pb_vals)), 1e-30))
    L = float(Z.shape[0])
    denom = np.sqrt(np.outer(P, P)) + eps_rel
    M_nc = np.abs((Z.T @ Z.conj()) / L) / denom
    M_cj = np.abs((Z.T @ Z) / L) / denom
    np.fill_diagonal(M_nc, 0.0)
    pm = np.outer(pb_mask, pb_mask)
    M_nc_pb, M_cj_pb = M_nc * pm, M_cj * pm
    i_pk, j_pk = divmod(int(np.argmax(M_nc_pb)), n_fft)
    tv = M_nc_pb[np.triu_indices(n_fft, k=1)]
    top4 = float(np.mean(np.partition(tv, -4)[-4:])) if tv.size >= 4 else (float(np.mean(tv)) if tv.size > 0 else 0.0)
    return {
        "max_nonconj": float(min(float(M_nc_pb[i_pk, j_pk]), 1.0)),
        "max_conj": float(min(float(np.max(M_cj_pb)), 1.0)),
        "mean_top4": float(min(top4, 1.0)),
        "alpha_peak_norm": float(abs(i_pk - j_pk) / float(n_fft)),
        "passband_frac": float(np.mean(pb_mask)),
        "pb_flatness": float(min(pb_flat, 1.0)),
    }


def _v40_extract_deconf_coh_28(iq_univ: torch.Tensor, delta_step: float | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = iq_univ.device
    arr = iq_univ.detach().resolve_conj().cpu().numpy()
    feats_l, w4_l, w6_l = [], [], []
    n_fft_w = 128
    for b in range(arr.shape[0]):
        z = arr[b].astype(np.complex128)
        z0 = z - np.mean(z)
        cr = _v40_cyc_spec_block(z0, n_fft=64, use_hann=False)
        cw = _v40_cyc_spec_block(z0, n_fft=n_fft_w, use_hann=True)
        # Passband shape
        N_z = z0.size
        if N_z >= 256:
            nb = max(1, N_z // 256)
            Z = np.fft.fftshift(np.fft.fft(z0[: nb * 256].reshape(nb, 256) * np.hanning(256)[None, :], axis=-1), axes=-1)
            P = np.mean(np.abs(Z) ** 2, axis=0)
            pmx = float(np.max(P))
            if pmx > 1e-30:
                Ps = P[1:]
                fs = np.linspace(-0.5 + 1.0 / 256.0, 0.5 - 1.0 / 256.0, 255)
                w = Ps / max(float(np.sum(Ps)), 1e-30)
                cent = float(np.sum(w * fs))
                df = fs - cent
                sd = math.sqrt(max(float(np.sum(w * df * df)), 1e-12))
                sk = float(np.sum(w * (df ** 3)) / (sd ** 3))
                ku = float(np.sum(w * (df ** 4)) / (sd ** 4))
                bw3, bw10 = float(np.mean(Ps >= 0.5 * pmx)), float(np.mean(Ps >= 0.1 * pmx))
                sh103 = float(min(bw10 / max(bw3, 1.0 / 256.0), 16.0) / 16.0)
                p2m = float(min(10.0 * math.log10(max(pmx / max(float(np.median(Ps)), 1e-12 * pmx), 1.0)), 40.0) / 40.0)
                mpk = float(min(int(np.sum((Ps[1:-1] > Ps[:-2]) & (Ps[1:-1] > Ps[2:]) & (Ps[1:-1] >= 0.25 * pmx))), 16) / 16.0)
                pb = (bw3, bw10, sh103, float(np.clip(cent * 2.0, -1.0, 1.0)), float(np.tanh(sk / 3.0)), float(math.log1p(max(ku, 0.0)) / math.log1p(50.0)), p2m, mpk)
            else:
                pb = (0.0,) * 8
        else:
            pb = (0.0,) * 8
        # Widely-linear circularity & mirror coherence
        p_z = float(np.mean(np.abs(z0) ** 2))
        if p_z > 1e-18 and z0.size >= 2 * n_fft_w:
            cmag = float(min(abs(np.mean(z0 * z0)) / p_z, 1.0))
            nbw = z0.size // n_fft_w
            Zw = np.fft.fft(z0[: nbw * n_fft_w].reshape(nbw, n_fft_w), axis=-1)
            ki = np.arange(1, n_fft_w // 2)
            Zp, Zn = Zw[:, ki], Zw[:, (-ki) % n_fft_w]
            Pp, Pn = np.mean(np.abs(Zp) ** 2, axis=0), np.mean(np.abs(Zn) ** 2, axis=0)
            Sc = np.mean(Zp * Zn, axis=0)
            pmed = float(np.median(np.concatenate([Pp, Pn])))
            cohv = np.abs(Sc) / (np.sqrt(Pp * Pn) + 1e-3 * max(pmed, 1e-30 * p_z))
            act_w = (Pp > 0.5 * pmed) | (Pn > 0.5 * pmed)
            if np.any(act_w):
                mcm, mcx = float(min(np.mean(cohv[act_w]), 1.0)), float(min(np.max(cohv[act_w]), 1.0))
                rph = float(abs(np.mean(np.exp(1j * np.angle(Sc[act_w])))))
                mps = float(min(math.sqrt(max(0.0, -2.0 * math.log(max(rph, 1e-6)))) / math.pi, 1.0))
            else:
                mcm = mcx = 0.0
                mps = 1.0
            tceil = 2.0 * 0.15 / (1.0 + 0.15 ** 2)
            compat = 1.0 if cmag <= tceil else 0.0
            nonc = 0.0 if cmag <= tceil else 1.0
        else:
            cmag = mcm = mcx = mps = compat = nonc = 0.0
        qc = certify_quantization_cumulant_bounds(z, delta_step=delta_step)
        feats_l.append([
            cr["max_nonconj"], cr["max_conj"], cr["mean_top4"], cr["alpha_peak_norm"],
            cw["max_nonconj"], cw["max_conj"], cw["passband_frac"], cw["pb_flatness"],
            *pb,
            cmag, mcm, mcx, mps, compat, nonc,
            float(qc["eff_bits"] / 24.0), float(qc["overload_frac"]),
            float(math.log1p(min(qc["B4"], 1e4)) / math.log1p(1e4)),
            float(math.log1p(min(qc["B6"], 1e4)) / math.log1p(1e4)),
            float(qc["w_cum4"]), float(qc["w_cum6"]),
        ])
        w4_l.append(float(qc["w_cum4"]))
        w6_l.append(float(qc["w_cum6"]))

    feats = torch.nan_to_num(torch.tensor(feats_l, dtype=torch.float32, device=dev), nan=0.0, posinf=0.0, neginf=0.0)
    return feats, torch.tensor(w4_l, dtype=torch.float32, device=dev), torch.tensor(w6_l, dtype=torch.float32, device=dev)


def _v40_extract_sep_cert_12(iq_univ: torch.Tensor, sep_np: CochannelSubspaceSeparator) -> torch.Tensor:
    dev = iq_univ.device
    arr = iq_univ.detach().resolve_conj().cpu().numpy()
    rows = []
    for b in range(arr.shape[0]):
        z = arr[b].astype(np.complex128)
        z0 = z - np.mean(z)
        p2 = float(np.mean(np.abs(z0) ** 2))
        if p2 <= 1e-18 or z0.size < 128:
            rows.append([0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            continue
        m42 = float(np.mean(np.abs(z0) ** 4))
        c20 = complex(np.mean(z0 * z0))
        c42_norm = abs(m42 - abs(c20) ** 2 - 2.0 * p2 * p2) / (p2 * p2)
        sr = sep_np.separate(z0[: min(z0.size, 4096)])
        if sr.status == "SEPARATED":
            bal = float(sr.diagnostics.get("energy_balance", 0.0))
            conf = float(sr.identifiability_confidence)
            rows.append([1.0, 0.0, 0.0, max(0.0, 1.0 - conf), max(0.0, conf), 0.25, max(0.0, 1.0 - conf), bal, 0.5, 0.5, min(c42_norm, 2.0) / 2.0, conf])
        else:
            rows.append([0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, min(c42_norm, 2.0) / 2.0, 0.0])
    return torch.tensor(rows, dtype=torch.float32, device=dev)


def _v40_extract_roi_and_ugate(
    iq_univ: torch.Tensor,
    *,
    hw_tf_feats: torch.Tensor,
    caf_feats: torch.Tensor,
    cum_feats: torch.Tensor,
    inst_feats: torch.Tensor,
    is_null_u: torch.Tensor,
    valid_gate_universal: torch.Tensor,
    ood_ref: _Known8MahalanobisRef,
    hw_lift_op: _GeneralizedHWComplexLiftOp,
    k_max_roi: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `[B, K, 73]` ROI features, `[B, K]` valid mask, and 24-D `U_GATE` tensor."""
    dev = iq_univ.device
    bsz, n_samp = iq_univ.shape
    u64, _, _ = _v40_rms_unit_norm(iq_univ, zero_mean=True, out_dtype=torch.complex128)
    _, pwr_s = _v40_stft_power(u64, win_len=min(64, max(16, n_samp // 2)), hop_len=max(4, min(64, max(16, n_samp // 2)) // 4), window="kaiser")
    psm = pwr_s.to(torch.float32)
    q25 = torch.quantile(psm.reshape(bsz, -1), 0.25, dim=-1) / 0.6211
    q50 = torch.quantile(psm.reshape(bsz, -1), 0.50, dim=-1) / 0.8957
    nf_g = torch.minimum(q25, q50).clamp_min(1e-12)
    cfar_ratio = psm / nf_g.view(bsz, 1, 1)
    cfar_snr_db = 10.0 * torch.log10(cfar_ratio.amax(dim=(1, 2)).clamp_min(1.0))
    cfar_occ = (cfar_ratio >= 3.6).to(torch.float32).mean(dim=(1, 2))

    roi_feats = torch.zeros((bsz, k_max_roi, 73), dtype=torch.float32, device=dev)
    roi_valid = torch.zeros((bsz, k_max_roi), dtype=torch.float32, device=dev)
    g_comb = torch.cat((hw_tf_feats, caf_feats, cum_feats, inst_feats), dim=-1)  # [B, 64]

    ratio_np = cfar_ratio.detach().cpu().numpy()
    for b in range(bsz):
        if float(valid_gate_universal[b].item()) > 0.25 and not bool(is_null_u[b].item()):
            psd_b = ratio_np[b].mean(axis=0)
            active_f = psd_b >= 2.2
            bw_n = float(np.clip(np.mean(active_f), 0.05, 1.0))
            fc_n = float(np.clip(np.sum(np.linspace(-0.5, 0.5, psd_b.size) * psd_b) / max(float(np.sum(psd_b)), 1e-12), -0.5, 0.5))
            roi_valid[b, 0] = 1.0
            roi_feats[b, 0, :9] = torch.tensor(
                [1.0, fc_n, bw_n, 0.0, 1.0, float(cfar_snr_db[b].item() / 20.0), 1.0, float(cfar_occ[b].item()), 0.0],
                dtype=torch.float32,
                device=dev,
            )
            roi_feats[b, 0, 9:73] = g_comb[b]

    ood_sc = ood_ref.score(hw_tf_feats=hw_tf_feats, caf_feats=caf_feats, cum_feats=cum_feats, inst_feats=inst_feats)
    n_rois_f = roi_valid.sum(dim=-1)
    n_rois_i = torch.round(n_rois_f).to(torch.long)
    ov_f = torch.zeros((bsz,), dtype=torch.float32, device=dev)
    flat = hw_tf_feats[:, 11].clamp(0.0, 1.0)
    head16 = torch.stack((
        is_null_u.to(torch.float32),
        valid_gate_universal.clamp(0.0, 1.0),
        (n_rois_f / 4.0).clamp(0.0, 1.0),
        ov_f,
        torch.log1p(cfar_snr_db.clamp_min(0.0) / 10.0),
        cfar_occ.clamp(0.0, 1.0),
        torch.log1p(ood_sc["ood_min"].clamp_min(0.0)),
        torch.log1p(ood_sc["ood_maxfam"].clamp_min(0.0)),
        torch.log1p(ood_sc["ood_margin"].clamp_min(0.0)),
        ood_sc["ood_excess"].clamp(-1.0, 1.0),
        (n_rois_i == 0).to(torch.float32),
        (n_rois_i == 1).to(torch.float32),
        (n_rois_i == 2).to(torch.float32),
        (n_rois_i == 3).to(torch.float32),
        (n_rois_i >= 4).to(torch.float32),
        torch.log1p((1.0 - flat) * 10.0),
    ), dim=-1)
    u_gate = torch.cat((head16, torch.log1p(ood_sc["dists_norm"].clamp_min(0.0))), dim=-1)
    return (
        roi_feats,
        roi_valid,
        torch.nan_to_num(u_gate, nan=0.0, posinf=0.0, neginf=0.0),
        ood_sc["ood_excess"].clamp(-1.0, 1.0),
    )


def _thin_qr_orthogonal_complement(
    legacy_anchors: torch.Tensor,
    trials: torch.Tensor,
    *,
    tol: float = 1e-6,
) -> torch.Tensor:
    """Project `trials [M_new, D]` strictly onto orthogonal complement of `legacy_anchors [M_old, D]`."""
    A_old = legacy_anchors.detach().to(device="cpu", dtype=torch.float64)
    Z_new = trials.detach().to(device="cpu", dtype=torch.float64)
    _, D = A_old.shape
    M_new = int(Z_new.shape[0])
    if M_new == 0:
        return torch.empty((0, D), dtype=legacy_anchors.dtype, device=legacy_anchors.device)

    _, S_s, Vh_s = torch.linalg.svd(A_old, full_matrices=False)
    rank = int((S_s > tol * max(float(S_s[0].item()), 1.0)).sum().item()) if S_s.numel() else 0
    Q = Vh_s[:rank].T
    Zt = Z_new.T
    Y = Zt - Q @ (Q.T @ Zt) if rank > 0 else Zt.clone()

    if D - rank >= M_new:
        rng = torch.Generator().manual_seed(50401)
        for j in range(M_new):
            if float(Y[:, j].norm().item()) < 1e-6:
                rvec = torch.randn((D,), generator=rng, dtype=torch.float64)
                if rank > 0:
                    rvec = rvec - Q @ (Q.T @ rvec)
                Y[:, j] = rvec
        Q_new, _ = torch.linalg.qr(Y, mode="reduced")
        if rank > 0:
            Q_new = Q_new - Q @ (Q.T @ Q_new)
            Q_new, _ = torch.linalg.qr(Q_new, mode="reduced")
        rows = Q_new.T
    else:
        rows = torch.nn.functional.normalize(Y.T, dim=-1)
    return rows.to(dtype=legacy_anchors.dtype, device=legacy_anchors.device)


class _TypedV22TokenizerCompat(nn.Module):
    """Exact parameter & buffer hierarchy matching `slot_tokenizer.v30_tokenizer.v22_tokenizer`."""

    def __init__(self, hidden_size: int = 2560, *, seed: int = 26200) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.enc_gate = _TypedSlotHead(6, hidden_size, odd_mask=[False] * 6, init_gain=0.45, seed=seed + 1)
        cfo_odd = [False] * 128 + [True, False, True, False, True, True, True]
        self.enc_cfo = _TypedSlotHead(135, hidden_size, odd_mask=cfo_odd, init_gain=0.25, seed=seed + 2)
        self.enc_gap = _TypedSlotHead(
            4, hidden_size, odd_mask=[False, False, True, True], a_min=0.15, a_max=2.0, init_gain=0.55, seed=seed + 3
        )
        self.enc_slot = _TypedSlotHead(3, hidden_size, odd_mask=[False, False, True], init_gain=0.45, seed=seed + 4)
        edge_odd = [
            False, True, False,
            False, True, False,
            False, True, False,
            True, False, False,
            False, True,
            False, False, False, False,
            True, False,
        ]
        self.enc_edge = _TypedSlotHead(20, hidden_size, odd_mask=edge_odd, a_min=0.12, a_max=2.0, init_gain=0.45, seed=seed + 5)
        self.enc_wilson = _TypedSlotHead(12, hidden_size, odd_mask=[False, True, False] * 4, init_gain=0.35, seed=seed + 6)

        gen = torch.Generator(device="cpu").manual_seed(int(seed + 99))
        self.role_embeddings = nn.Parameter(
            torch.randn((V22_NUM_SLOTS, hidden_size), generator=gen, dtype=torch.float32) * (0.12 / math.sqrt(hidden_size))
        )
        self.z_null_content = nn.Parameter(
            torch.randn((V22_NUM_SLOTS - 1, hidden_size), generator=gen, dtype=torch.float32) * (0.10 / math.sqrt(hidden_size))
        )

    def forward(
        self,
        *,
        gate_feats: torch.Tensor,
        cfo_feats: torch.Tensor,
        gap_feats: torch.Tensor,
        slot_feats: torch.Tensor,
        edge12_feats: torch.Tensor,
        wilson_feats: torch.Tensor,
        valid_gate: torch.Tensor,
    ) -> torch.Tensor:
        bsz = int(gate_feats.shape[0])
        h_gate = self.enc_gate(gate_feats, self.role_embeddings[0])
        h_cfo = self.enc_cfo(cfo_feats, self.role_embeddings[1])
        h_gap = self.enc_gap(gap_feats, self.role_embeddings[2])
        h_slots = [self.enc_slot(slot_feats[:, k, :], self.role_embeddings[3 + k]) for k in range(4)]
        h_edges = [self.enc_edge(edge12_feats[:, e, :], self.role_embeddings[7 + e]) for e in range(12)]
        h_wilson = self.enc_wilson(wilson_feats, self.role_embeddings[19])
        content = torch.stack([h_cfo, h_gap] + h_slots + h_edges + [h_wilson], dim=1)
        g = valid_gate.to(torch.float32).view(bsz, 1, 1).clamp(0.0, 1.0)
        z_null = self.z_null_content.unsqueeze(0).expand(bsz, -1, -1)
        content_gated = g * content + (1.0 - g) * z_null
        return torch.cat((h_gate.unsqueeze(1), content_gated), dim=1)


class _TypedV30TokenizerCompat(nn.Module):
    """Exact parameter & buffer hierarchy matching `slot_tokenizer.v30_tokenizer`."""

    def __init__(self, hidden_size: int = 2560, k_max_roi: int = 4, *, seed: int = 26300) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.k_max_roi = int(k_max_roi)
        self.v22_tokenizer = _TypedV22TokenizerCompat(hidden_size=hidden_size, seed=seed - 100)

        self.enc_gate = _TypedSlotHead(6, hidden_size, odd_mask=[False] * 6, init_gain=0.45, seed=seed + 1)
        hw_odd = [i in (0, 2) for i in range(16)]
        caf_odd = [i == 4 for i in range(13)]
        cum_odd = [i in (7, 9) for i in range(21)]
        roi_odd = [False] * 73
        for idx_o in (1, 9, 11, 29, 45, 47):
            roi_odd[idx_o] = True
        self.enc_hw_tf = _TypedSlotHead(16, hidden_size, odd_mask=hw_odd, init_gain=0.35, seed=seed + 2)
        self.enc_caf = _TypedSlotHead(13, hidden_size, odd_mask=caf_odd, init_gain=0.35, seed=seed + 3)
        self.enc_cum = _TypedSlotHead(21, hidden_size, odd_mask=cum_odd, init_gain=0.40, seed=seed + 4)
        self.enc_inst = _TypedSlotHead(14, hidden_size, odd_mask=[False] * 14, init_gain=0.35, seed=seed + 5)
        self.enc_roi = _TypedSlotHead(73, hidden_size, odd_mask=roi_odd, init_gain=0.30, seed=seed + 6)
        self.enc_u_gate = _TypedSlotHead(24, hidden_size, odd_mask=[False] * 24, init_gain=0.45, seed=seed + 7)

        n_univ = 1 + 4 + self.k_max_roi + 1  # 10
        gen = torch.Generator(device="cpu").manual_seed(int(seed + 99))
        self.role_embeddings = nn.Parameter(
            torch.randn((n_univ, hidden_size), generator=gen, dtype=torch.float32) * (0.12 / math.sqrt(hidden_size))
        )
        self.z_null_content = nn.Parameter(
            torch.randn((4, hidden_size), generator=gen, dtype=torch.float32) * (0.10 / math.sqrt(hidden_size))
        )
        self.z_null_roi = nn.Parameter(
            torch.randn((hidden_size,), generator=gen, dtype=torch.float32) * (0.10 / math.sqrt(hidden_size))
        )

    @staticmethod
    def _compress_caf(x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        cols = [
            torch.log1p(xf[..., i].clamp_min(0.0)) if i in (2, 10) else xf[..., i]
            for i in range(13)
        ]
        return torch.stack(cols, dim=-1)

    @staticmethod
    def _compress_inst(x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        cols = []
        for i in range(14):
            if i in (2, 5):
                cols.append(torch.log1p(xf[..., i].clamp_min(0.0)))
            elif i == 4:
                v = xf[..., i]
                cols.append(torch.sign(v) * torch.log1p(v.abs()))
            else:
                cols.append(xf[..., i])
        return torch.stack(cols, dim=-1)

    def _compress_roi(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        geom = torch.stack(
            [torch.log1p(xf[..., i].clamp_min(0.0)) if i == 5 else xf[..., i] for i in range(9)],
            dim=-1,
        )
        return torch.cat(
            (
                geom,
                xf[..., 9:25],
                self._compress_caf(xf[..., 25:38]),
                xf[..., 38:59],
                self._compress_inst(xf[..., 59:73]),
            ),
            dim=-1,
        )

    def forward_v30_full(
        self,
        *,
        v22_feats: Mapping[str, torch.Tensor],
        hw_tf_feats: torch.Tensor,
        caf_feats: torch.Tensor,
        cum_feats: torch.Tensor,
        inst_feats: torch.Tensor,
        roi_feats: torch.Tensor,
        v22_valid_gate: torch.Tensor,
        valid_gate_universal: torch.Tensor,
        u_gate_feats: torch.Tensor,
        roi_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz = int(hw_tf_feats.shape[0])
        v22_tokens = self.v22_tokenizer(
            gate_feats=v22_feats["gate_feats"],
            cfo_feats=v22_feats["cfo_feats"],
            gap_feats=v22_feats["gap_feats"],
            slot_feats=v22_feats["slot_feats"],
            edge12_feats=v22_feats["edge12_feats"],
            wilson_feats=v22_feats["wilson_feats"],
            valid_gate=v22_valid_gate,
        )
        h_u_gate = self.enc_u_gate(u_gate_feats, self.role_embeddings[-1]).unsqueeze(1)
        h_hw = self.enc_hw_tf(hw_tf_feats.to(torch.float32), self.role_embeddings[1])
        h_caf = self.enc_caf(self._compress_caf(caf_feats), self.role_embeddings[2])
        h_cum = self.enc_cum(cum_feats.to(torch.float32), self.role_embeddings[3])
        h_inst = self.enc_inst(self._compress_inst(inst_feats), self.role_embeddings[4])
        global_content = torch.stack((h_hw, h_caf, h_cum, h_inst), dim=1)
        g_u = valid_gate_universal.to(torch.float32).view(bsz, 1, 1).clamp(0.0, 1.0)
        z_null_g = self.z_null_content.unsqueeze(0).expand(bsz, -1, -1)
        global_gated = g_u * global_content + (1.0 - g_u) * z_null_g

        k_roi = int(roi_feats.shape[1])
        roi_comp = self._compress_roi(roi_feats)
        h_rois = torch.stack(
            [self.enc_roi(roi_comp[:, k, :], self.role_embeddings[5 + k]) for k in range(k_roi)],
            dim=1,
        )
        g_roi = (g_u * roi_valid_mask.to(torch.float32).unsqueeze(-1)).clamp(0.0, 1.0)
        z_null_r = self.z_null_roi.view(1, 1, -1).expand(bsz, k_roi, -1)
        roi_gated = g_roi * h_rois + (1.0 - g_roi) * z_null_r
        return torch.cat((v22_tokens, h_u_gate, global_gated, roi_gated), dim=1)


class TypedV50SlotTokenizer(nn.Module):
    """37-Slot Physical Tokenizer preserving exact v4.0 33-slot sub-tree + 4 orthogonal v5.0 slots."""

    def __init__(
        self,
        hidden_size: int = 2560,
        num_v_heads: int = 32,
        k_max_roi: int = 4,
        *,
        semantic_role_anchors: Mapping[str, torch.Tensor] | None = None,
        seed: int = 27500,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_v_heads = int(num_v_heads)
        self.k_max_roi = int(k_max_roi)
        _ = semantic_role_anchors

        # Exact v3.0 29-slot tokenizer sub-tree
        self.v30_tokenizer = _TypedV30TokenizerCompat(
            hidden_size=self.hidden_size, k_max_roi=self.k_max_roi, seed=seed - 1200
        )

        # Exact v4.0 4-slot heads + embeddings (1:1 keys & exact odd_mask with em_native_v40.safetensors)
        self.enc_stream_gdn = _TypedSlotHead(
            24, hidden_size, odd_mask=list(_V40_STREAM_ODD_MASK), init_gain=0.35, seed=seed + 101
        )
        self.enc_deconf_coh = _TypedSlotHead(
            28, hidden_size, odd_mask=list(_V40_DECONF_ODD_MASK), init_gain=0.35, seed=seed + 102
        )
        self.enc_sep_cert = _TypedSlotHead(
            12, hidden_size, odd_mask=[False] * 12, init_gain=0.35, seed=seed + 103
        )
        self.enc_conf_cert = _TypedSlotHead(
            20, hidden_size, odd_mask=[False] * 20, init_gain=0.40, seed=seed + 104
        )
        gen = torch.Generator(device="cpu").manual_seed(int(seed + 404))
        self.v40_role_embeddings = nn.Parameter(
            torch.randn((len(V40_EXTRA_SLOT_NAMES), hidden_size), generator=gen, dtype=torch.float32)
            * (0.10 / math.sqrt(hidden_size))
        )
        self.z_null_v40 = nn.Parameter(
            torch.randn((3, hidden_size), generator=gen, dtype=torch.float32) * (0.10 / math.sqrt(hidden_size))
        )

        # v5.0 4-slot orthogonal-complement heads & role embeddings (`V50_STREAM_GDN..V50_REREAD_CONF`)
        self.enc_v50_stream_gdn = _TypedSlotHead(24, hidden_size, odd_mask=[False] * 24, init_gain=0.35, seed=seed + 201)
        self.enc_v50_deconf_l0 = _TypedSlotHead(23, hidden_size, odd_mask=[False] * 23, init_gain=0.35, seed=seed + 202)
        self.enc_v50_sep_subspace = _TypedSlotHead(8, hidden_size, odd_mask=[False] * 8, init_gain=0.35, seed=seed + 203)
        self.enc_v50_reread_conf = _TypedSlotHead(8, hidden_size, odd_mask=[False] * 8, init_gain=0.40, seed=seed + 204)

        trials_v50 = torch.randn((len(V50_EXTRA_SLOT_NAMES), hidden_size), generator=gen, dtype=torch.float32)
        self.v50_role_embeddings = nn.Parameter(
            torch.zeros((len(V50_EXTRA_SLOT_NAMES), hidden_size), dtype=torch.float32)
        )
        self.reorthogonalize_v50_roles_(trial_directions=trials_v50, scale=0.20)
        self.z_null_v50 = nn.Parameter(
            torch.randn((len(V50_EXTRA_SLOT_NAMES), hidden_size), generator=gen, dtype=torch.float32)
            * (0.10 / math.sqrt(hidden_size))
        )

    @torch.no_grad()
    def reorthogonalize_v50_roles_(
        self,
        *,
        trial_directions: torch.Tensor | None = None,
        scale: float = 0.20,
    ) -> None:
        v22_r = self.v30_tokenizer.v22_tokenizer.role_embeddings.detach()
        u_r = self.v30_tokenizer.role_embeddings.detach()
        k_max = int(self.v30_tokenizer.k_max_roi)
        legacy_33 = torch.cat((v22_r, u_r[-1:], u_r[1 : 5 + k_max], self.v40_role_embeddings.detach()), dim=0)
        trials = (
            self.v50_role_embeddings.detach()
            if trial_directions is None
            else trial_directions.detach().to(device=legacy_33.device, dtype=torch.float32)
        )
        ortho = _thin_qr_orthogonal_complement(legacy_33, trials)
        self.v50_role_embeddings.data.copy_(ortho.to(device=self.v50_role_embeddings.device) * float(scale))

    def forward_v40_compat(
        self,
        *,
        v22_feats: Mapping[str, torch.Tensor],
        hw_tf_feats: torch.Tensor,
        caf_feats: torch.Tensor,
        cum_feats: torch.Tensor,
        inst_feats: torch.Tensor,
        roi_feats: torch.Tensor,
        v22_valid_gate: torch.Tensor,
        valid_gate_universal: torch.Tensor,
        u_gate_feats: torch.Tensor,
        roi_valid_mask: torch.Tensor,
        stream_gdn_feats: torch.Tensor,
        deconf_coh_feats: torch.Tensor,
        sep_cert_feats: torch.Tensor,
        conf_cert_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Encode exact 33-slot v4.0 tensor `[B, 33, H]` without touching v5.0 role embeddings."""
        bsz = int(hw_tf_feats.shape[0])
        v30_tokens = self.v30_tokenizer.forward_v30_full(
            v22_feats=v22_feats,
            hw_tf_feats=hw_tf_feats,
            caf_feats=caf_feats,
            cum_feats=cum_feats,
            inst_feats=inst_feats,
            roi_feats=roi_feats,
            v22_valid_gate=v22_valid_gate,
            valid_gate_universal=valid_gate_universal,
            u_gate_feats=u_gate_feats,
            roi_valid_mask=roi_valid_mask,
        )
        h_stream = self.enc_stream_gdn(stream_gdn_feats, self.v40_role_embeddings[0])
        h_deconf = self.enc_deconf_coh(deconf_coh_feats, self.v40_role_embeddings[1])
        h_sep = self.enc_sep_cert(sep_cert_feats, self.v40_role_embeddings[2])
        h_conf = self.enc_conf_cert(conf_cert_feats, self.v40_role_embeddings[3]).unsqueeze(1)

        v40_phys = torch.stack((h_stream, h_deconf, h_sep), dim=1)
        g_u = valid_gate_universal.to(torch.float32).view(bsz, 1, 1).clamp(0.0, 1.0)
        z_null = self.z_null_v40.unsqueeze(0).expand(bsz, -1, -1)
        v40_phys_gated = g_u * v40_phys + (1.0 - g_u) * z_null
        return torch.cat((v30_tokens, v40_phys_gated, h_conf), dim=1)

    def forward_v50_extra(
        self,
        *,
        v50_stream_feats: torch.Tensor,
        v50_deconf_feats: torch.Tensor,
        v50_sep_feats: torch.Tensor,
        v50_reread_conf_feats: torch.Tensor,
        valid_gate: torch.Tensor,
    ) -> torch.Tensor:
        bsz = int(v50_stream_feats.shape[0])
        h0 = self.enc_v50_stream_gdn(v50_stream_feats, self.v50_role_embeddings[0])
        h1 = self.enc_v50_deconf_l0(v50_deconf_feats, self.v50_role_embeddings[1])
        h2 = self.enc_v50_sep_subspace(v50_sep_feats, self.v50_role_embeddings[2])
        h3 = self.enc_v50_reread_conf(v50_reread_conf_feats, self.v50_role_embeddings[3])
        raw = torch.stack((h0, h1, h2, h3), dim=1)
        g = valid_gate.to(torch.float32).view(bsz, 1, 1).clamp(0.0, 1.0)
        z_null = self.z_null_v50.unsqueeze(0).expand(bsz, -1, -1)
        return g * raw + (1.0 - g) * z_null


class _LinearAttnProxyHook(nn.Module):
    """Lightweight hook placed at `layers[0].linear_attn` so `l0_adapter.*` parameters live directly on host wrapper."""

    def __init__(self, native_gdn: nn.Module, l0_adapter_ref: list["UnifiedL0V50SlotAdapter"]) -> None:
        super().__init__()
        self.native_gdn = native_gdn
        for p in self.native_gdn.parameters():
            p.requires_grad_(False)
        self._l0_ref = l0_adapter_ref

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.native_gdn, name)

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self._l0_ref[0].forward_with_native_gdn(self.native_gdn, hidden_states, *args, **kwargs)


class UnifiedL0V50SlotAdapter(nn.Module):
    """Unified L0 Adapter preserving all 213 `v4.0` keys + zero-init `v5.0` residual bridges."""

    def __init__(
        self,
        native_gdn: nn.Module,
        *,
        stiefel_mode: Literal["frozen", "cayley"] = "frozen",
        v22_page_samples: int = 8192,
        universal_max_samples: int = 16384,
        k_max_roi: int = 4,
        semantic_role_anchors: Mapping[str, torch.Tensor] | None = None,
        seed: int = 24201,
    ) -> None:
        super().__init__()
        self._native_gdn_ref = [native_gdn]
        self.layer_idx = int(getattr(native_gdn, "layer_idx", 0))
        self.hidden_size = int(getattr(native_gdn, "hidden_size", 64))
        self.num_k_heads = int(getattr(native_gdn, "num_k_heads", 4))
        self.num_v_heads = int(getattr(native_gdn, "num_v_heads", 4))
        self.head_k_dim = int(getattr(native_gdn, "head_k_dim", 16))
        self.head_v_dim = int(getattr(native_gdn, "head_v_dim", 16))
        self.complex_v_dim = max(1, self.head_v_dim // 2)
        self.complex_in_dim = max(1, self.hidden_size // 2)
        self.v22_page_samples = int(v22_page_samples)
        self.universal_max_samples = int(universal_max_samples)
        self.k_max_roi = int(k_max_roi)
        self._hf_helpers = _resolve_hf_gdn_chunk_fn(native_gdn)

        first_p = next(native_gdn.parameters(), None)
        dev = first_p.device if first_p is not None else torch.device("cpu")

        # 1. Exact v4.0 Stiefel + Resonant GDN controls + HW lift + OOD ref
        r_complex = min(32, self.complex_v_dim)
        self.stiefel_pair = NestedComplexStiefelPair(
            d_complex=self.complex_in_dim,
            q_complex=self.complex_v_dim,
            r_complex=r_complex,
            mode=stiefel_mode,
            seed=seed,
        ).to(dev)

        self.env_dim = self.complex_v_dim + 2
        self.env_to_g = nn.Linear(self.env_dim, self.num_v_heads, bias=True, dtype=torch.float32, device=dev)
        self.env_to_beta = nn.Linear(self.env_dim, self.num_v_heads, bias=True, dtype=torch.float32, device=dev)
        self.env_to_qk = nn.Linear(
            self.env_dim, 2 * self.num_k_heads * self.head_k_dim, bias=False, dtype=torch.float32, device=dev
        )
        nn.init.zeros_(self.env_to_g.weight)
        nn.init.zeros_(self.env_to_beta.weight)
        nn.init.zeros_(self.env_to_qk.weight)
        with torch.no_grad():
            self.env_to_g.bias.fill_(-2.8)
            self.env_to_beta.bias.fill_(-2.0)

        grid_nu = torch.linspace(-0.46, 0.46, self.num_v_heads, dtype=torch.float32, device=dev)
        self.omega_raw = nn.Parameter(torch.atanh((grid_nu / 0.49).clamp(-0.99, 0.99)))

        self.vernier_op = _CrossGapVernierOp(n_coarse_bins=256).to(dev)
        self.gram4_op = _Slot4HermitianGramOp().to(dev)
        self.hw_lift_op = _GeneralizedHWComplexLiftOp(win_len=32, n_windows=2, n_freqs=32).to(dev)
        self.ood_manifold_ref = _Known8MahalanobisRef().to(dev)

        # 2. Exact v4.0 + v5.0 Slot Tokenizer
        self.slot_tokenizer = TypedV50SlotTokenizer(
            hidden_size=self.hidden_size,
            num_v_heads=self.num_v_heads,
            k_max_roi=self.k_max_roi,
            semantic_role_anchors=semantic_role_anchors,
            seed=seed + 3100,
        ).to(dev)

        # 3. Zero-initialized v5.0 residual bridges onto slots 0..32 (Step-0 exact preservation!)
        self.v50_feat_dim = 63  # 24 (GDN) + 23 (L0) + 8 (Sep) + 8 (Reread/Conf)
        self.v50_bridge_gate = nn.Parameter(torch.zeros((), dtype=torch.float32, device=dev))
        self.v50_slot_residual_scale = nn.Parameter(torch.zeros((V40_NUM_SLOTS,), dtype=torch.float32, device=dev))
        self.v50_slot_proj = nn.Linear(self.v50_feat_dim, self.hidden_size, bias=True, dtype=torch.float32, device=dev)
        self.zero_v50_bridges_()

        # Non-trainable math helper instances for v5.0 feature extraction
        self._np_l0 = DeconfoundedL0Frontend()
        self._np_gdn = MultiScaleComplexStreamingGDN(StreamingGDNConfig(num_layers=4, hidden_dim=16, num_heads=4, head_dim=4))
        self._np_sep = CochannelSubspaceSeparator()
        # Non-registered exact frozen v4.0 physical operators (zero state_dict key change, exact 33-slot parity!)
        _v40_univ = _V40ExactUniversalExtractor().to(dev).eval()
        for _p in _v40_univ.parameters():
            _p.requires_grad_(False)
        _v40_stream = _V40ExactStreamGDN().to(dev).eval()
        for _p in _v40_stream.parameters():
            _p.requires_grad_(False)
        _v40_deconf = _V40ExactDeconfOp().to(dev).eval()
        for _p in _v40_deconf.parameters():
            _p.requires_grad_(False)
        _v40_sep = _V40ExactOverlapSep().to(dev).eval()
        for _p in _v40_sep.parameters():
            _p.requires_grad_(False)
        self._v40_exact_ops: dict[str, nn.Module] = {
            "univ": _v40_univ,
            "stream": _v40_stream,
            "deconf": _v40_deconf,
            "sep": _v40_sep,
        }
        # Shared non-registered references to host PyTorch v5.0 modules (zero duplicate state_dict keys)
        self._v50_torch_refs: dict[str, Any] = {}
        self._conformal_ref: list[Any] = []
        self._last_slot_tokens: torch.Tensor | None = None
        self._last_telemetry: list[dict[str, Any]] | None = None

    def attach_v50_torch_modules(
        self,
        *,
        gdn_v50: nn.Module | None = None,
        torch_sep: nn.Module | None = None,
        text_gate: nn.Module | None = None,
    ) -> None:
        """Attach shared PyTorch v5.0 modules without registering duplicate `state_dict()` sub-trees."""
        self._v50_torch_refs = {
            "gdn": gdn_v50,
            "sep": torch_sep,
            "text_gate": text_gate,
        }

    def set_conformal_calibrator(self, calibrator: Any | None) -> None:
        self._conformal_ref = [calibrator] if calibrator is not None else []

    @torch.no_grad()
    def zero_v50_bridges_(self) -> list[str]:
        self.v50_bridge_gate.zero_()
        self.v50_slot_residual_scale.zero_()
        self.v50_slot_proj.weight.zero_()
        self.v50_slot_proj.bias.zero_()
        return [
            "l0_adapter.v50_bridge_gate",
            "l0_adapter.v50_slot_residual_scale",
            "l0_adapter.v50_slot_proj.weight",
            "l0_adapter.v50_slot_proj.bias",
        ]

    def current_omega_rad_per_patch(self) -> torch.Tensor:
        return (2.0 * math.pi * 0.49) * torch.tanh(self.omega_raw)

    @staticmethod
    def _slice_or_pad(raw_iq: torch.Tensor, target: int) -> torch.Tensor:
        n_samp = int(raw_iq.shape[1])
        if n_samp == target:
            return raw_iq
        if n_samp > target:
            return raw_iq[:, :target]
        return F.pad(raw_iq, (0, target - n_samp))

    @staticmethod
    def _normalize_complex_batch(raw_iq: torch.Tensor | np.ndarray, *, device: torch.device) -> tuple[torch.Tensor, bool]:
        was_1d = False
        if isinstance(raw_iq, np.ndarray):
            arr = np.asarray(raw_iq)
            if np.iscomplexobj(arr):
                t = torch.from_numpy(arr.astype(np.complex64, copy=False))
            elif arr.ndim >= 1 and arr.shape[-1] == 2:
                t = torch.complex(torch.from_numpy(arr[..., 0].astype(np.float32)), torch.from_numpy(arr[..., 1].astype(np.float32)))
            else:
                t = torch.complex(torch.from_numpy(arr.astype(np.float32)), torch.zeros(arr.shape, dtype=torch.float32))
        else:
            t = raw_iq
        t = t.to(device=device)
        if not torch.is_complex(t):
            if t.ndim >= 2 and t.shape[-1] == 2:
                t = torch.complex(t[..., 0].float(), t[..., 1].float())
            else:
                t = torch.complex(t.float(), torch.zeros_like(t.float()))
        else:
            t = t.to(torch.complex64)
        if t.ndim == 1:
            t = t.unsqueeze(0)
            was_1d = True
        return t, was_1d

    @torch.no_grad()
    def _extract_v40_physical_bundle(
        self,
        iq_full: torch.Tensor,
        *,
        delta_step: float | None = None,
    ) -> dict[str, torch.Tensor]:
        dev = iq_full.device
        bsz, n_samp = iq_full.shape
        iq_univ = iq_full if n_samp <= self.universal_max_samples else iq_full[:, : self.universal_max_samples]

        # Move non-registered exact frozen v4.0 ops lazily onto `dev` if model was moved via `.to(device)`
        univ_op = self._v40_exact_ops["univ"]
        stream_op = self._v40_exact_ops["stream"]
        deconf_op = self._v40_exact_ops["deconf"]
        sep_op = self._v40_exact_ops["sep"]
        first_buf = next(univ_op.buffers(), None)
        if first_buf is not None and first_buf.device != dev:
            univ_op.to(dev)
            stream_op.to(dev)
            deconf_op.to(dev)
            sep_op.to(dev)

        univ_out = univ_op.extract(iq_univ, k_max_roi=self.k_max_roi)
        hw_tf_feats = univ_out["hw_tf_feats"].to(device=dev, dtype=torch.float32)
        caf_feats = univ_out["caf_feats"].to(device=dev, dtype=torch.float32)
        cum_feats = univ_out["cum_feats"].to(device=dev, dtype=torch.float32)
        inst_feats = univ_out["inst_feats"].to(device=dev, dtype=torch.float32)
        roi_feats = univ_out["roi_feats"].to(device=dev, dtype=torch.float32)
        roi_valid_mask = univ_out["roi_valid_mask"].to(device=dev, dtype=torch.float32)
        valid_gate_u = univ_out["valid_gate"].to(device=dev, dtype=torch.float32)
        univ_telem = univ_out["telemetry"]

        ood_scores = self.ood_manifold_ref.score(
            hw_tf_feats=hw_tf_feats,
            caf_feats=caf_feats,
            cum_feats=cum_feats,
            inst_feats=inst_feats,
        )
        ood_excess = ood_scores["ood_excess"].to(device=dev, dtype=torch.float32)
        is_null_u = torch.tensor(
            [1.0 if bool(ut["is_null"]) else 0.0 for ut in univ_telem], dtype=torch.float32, device=dev
        )
        cfar_snr_t = torch.tensor(
            [float(ut["cfar_peak_snr_db"]) for ut in univ_telem], dtype=torch.float32, device=dev
        )
        cfar_occ_t = torch.tensor(
            [float(ut["cfar_occ_frac"]) for ut in univ_telem], dtype=torch.float32, device=dev
        )
        u_gate_feats = _v40_exact_build_u_gate_feats(
            is_null_u=is_null_u,
            valid_gate_universal=valid_gate_u,
            roi_valid_mask=roi_valid_mask,
            roi_feats=roi_feats,
            cfar_peak_snr_db=cfar_snr_t,
            cfar_occ_frac=cfar_occ_t,
            hw_tf_feats=hw_tf_feats,
            ood_scores=ood_scores,
        )

        c1_out = stream_op(iq_full)
        stream_gdn_feats = c1_out["stream_feats"].to(device=dev, dtype=torch.float32)

        c2_out = deconf_op(iq_univ, delta_step=delta_step)
        deconf_coh_feats = c2_out["deconf_feats"].to(device=dev, dtype=torch.float32)
        w_cum4 = c2_out["w_cum4"].to(device=dev, dtype=torch.float32)
        w_cum6 = c2_out["w_cum6"].to(device=dev, dtype=torch.float32)

        ov_hints = torch.tensor(
            [bool(ut.get("any_overlap_unresolved", False)) for ut in univ_telem],
            dtype=torch.bool,
            device=dev,
        )
        c3_out = sep_op(iq_univ, overlap_hint=ov_hints)
        sep_cert_feats = c3_out["sep_cert_feats"].to(device=dev, dtype=torch.float32)

        # 116-D exact v4.0 conformal feature vector: hw_tf(16) + caf(13) + cum_gated(21) + inst(14) + stream_gdn(24) + deconf_coh(28)
        cum_gated = cum_feats * w_cum4.unsqueeze(-1)
        x116 = torch.cat((hw_tf_feats, caf_feats, cum_gated, inst_feats, stream_gdn_feats, deconf_coh_feats), dim=-1)

        conf_rows = torch.zeros((bsz, 20), dtype=torch.float32, device=dev)
        cal = self._conformal_ref[0] if self._conformal_ref else None
        for b in range(bsz):
            if cal is not None and getattr(cal, "scorer_mode", "") == "v40_mahalanobis_116d" and getattr(cal, "_v40_params", None) is not None:
                c_res = cal.predict_from_116d(x116[b].detach().cpu().numpy())
                p_sup = c_res.audit_metadata.get("p_super", {})
                p_lf = c_res.audit_metadata.get("p_leaf", {})
                m_min_leaf = min_resolvable_sample_size(cal.config.alpha_leaf)
                lf_counts_map = getattr(cal, "_leaf_counts", {})
                s_sup_map = c_res.audit_metadata.get("s_super", {})
                best_fam = (
                    min(c_res.super_family_set, key=lambda f: float(s_sup_map.get(f, 1e18)))
                    if c_res.super_family_set
                    else None
                )
                # Mirror exact v4.0 Slot 32 status bits (0: FAMILY_AND_LEAF_CALIBRATED, 1: FAMILY_OK_LEAF_UNRESOLVED, 2: NO_FAMILY_ACCEPTED_OOD)
                if c_res.decision == "UNKNOWN_NOVEL_EMITTER" or not c_res.super_family_set:
                    conf_rows[b, 2] = 1.0
                else:
                    all_leaves_cal = bool(cal.taxonomy.leaf_protocols) and all(
                        int(lf_counts_map.get(lf, 0)) >= m_min_leaf for lf in cal.taxonomy.leaf_protocols
                    )
                    if all_leaves_cal and len(c_res.certified_leaf_set) == 1:
                        conf_rows[b, 0] = 1.0
                    else:
                        conf_rows[b, 1] = 1.0
                conf_rows[b, 3] = 1.0
                conf_rows[b, 4] = float(np.clip(max(p_sup.values()) if p_sup else 0.0, 0.0, 1.0))
                conf_rows[b, 5] = float(min(len(c_res.super_family_set) / 7.0, 1.0))
                best_lf = None
                best_lf_p = 0.0
                s_lf_map = c_res.audit_metadata.get("s_leaf", {})
                cand_leaves = [
                    lf for lf in cal.taxonomy.leaf_protocols if cal.taxonomy.leaf_to_super.get(lf) == best_fam
                ] if best_fam is not None else list(c_res.certified_leaf_set)
                if cand_leaves and s_lf_map:
                    best_lf = min(cand_leaves, key=lambda c: float(s_lf_map.get(c, 1e18)))
                    best_lf_p = float(p_lf.get(best_lf, 0.0))
                else:
                    for c in c_res.certified_leaf_set:
                        pv = float(p_lf.get(c, 0.0))
                        if best_lf is None or pv > best_lf_p:
                            best_lf = c
                            best_lf_p = pv
                conf_rows[b, 6] = float(np.clip(best_lf_p, 0.0, 1.0))
                lf_cnt = int(lf_counts_map.get(best_lf, 0)) if best_lf is not None else 0
                conf_rows[b, 7] = float(min(math.log1p(max(0, lf_cnt)) / math.log1p(50.0), 1.0))
                for fi, fam in enumerate(CANONICAL_SUPERFAMILIES):
                    conf_rows[b, 8 + fi] = float(np.clip(p_sup.get(fam, 0.0), 0.0, 1.0))
            else:
                is_ood = float(ood_excess[b].item()) > 0.55
                conf_rows[b, 1] = 0.0 if is_ood else 1.0
                conf_rows[b, 2] = 1.0 if is_ood else 0.0
                conf_rows[b, 4] = float(max(0.0, min(1.0, 0.5 * (1.0 - float(ood_excess[b].item())))))
                conf_rows[b, 5] = 0.0 if is_ood else (1.0 / 7.0)
        stream_len_col = stream_gdn_feats[:, _V40_STREAM_FEATURE_NAMES.index("macro_log_length_norm")]
        conf_rows[:, 15] = w_cum4.clamp(0.0, 1.0)
        conf_rows[:, 16] = w_cum6.clamp(0.0, 1.0)
        conf_rows[:, 17] = stream_len_col.clamp(0.0, 1.0)
        conf_rows[:, 18] = valid_gate_u.clamp(0.0, 1.0)
        conf_rows[:, 19] = ood_excess.clamp(-1.0, 1.0)

        return {
            "hw_tf_feats": hw_tf_feats,
            "caf_feats": caf_feats,
            "cum_feats": cum_feats,
            "inst_feats": inst_feats,
            "roi_feats": roi_feats,
            "roi_valid_mask": roi_valid_mask,
            "u_gate_feats": u_gate_feats,
            "valid_gate_universal": valid_gate_u,
            "stream_gdn_feats": stream_gdn_feats,
            "deconf_coh_feats": deconf_coh_feats,
            "sep_cert_feats": sep_cert_feats,
            "conf_cert_feats": conf_rows,
            "x116": x116,
            "w_cum4": w_cum4,
            "w_cum6": w_cum6,
            "ood_excess": ood_excess,
        }

    @torch.no_grad()
    def compute_v40_116d_features(
        self,
        raw_iq: torch.Tensor | np.ndarray,
        *,
        delta_step: float | None = None,
    ) -> np.ndarray:
        """Compute exact 116-D `v4.0` Mahalanobis feature vector (`64 v3.0 + 24 C1 + 28 C2`) for `conformal_calibrator_v40.json`."""
        dev = self.env_to_g.weight.device
        iq_full, was_1d = self._normalize_complex_batch(raw_iq, device=dev)
        bundle = self._extract_v40_physical_bundle(iq_full, delta_step=delta_step)
        arr = bundle["x116"].detach().cpu().numpy().astype(np.float64)
        return arr[0] if was_1d else arr

    def _compute_v50_bridge_vectors(
        self,
        iq_full: torch.Tensor,
        *,
        is_null: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        bsz, n_samp = int(iq_full.shape[0]), int(iq_full.shape[1])
        non_null_f = (1.0 - is_null.to(device=device, dtype=torch.float32)).unsqueeze(-1)

        # L0 & Reread/Conf descriptors from exact DeconfoundedL0Frontend (non-trainable physical frontend)
        iq_np = iq_full.detach().resolve_conj().cpu().numpy()
        s_l0 = np.zeros((bsz, 23), dtype=np.float32)
        s_rc = np.zeros((bsz, 8), dtype=np.float32)
        for b in range(bsz):
            l0_r = self._np_l0.extract(iq_np[b])
            s_l0[b, :] = np.asarray(l0_r.features, dtype=np.float32)[:23]
            s_rc[b, 0] = float(np.clip(l0_r.estimated_snr_db / 30.0, -1.0, 2.0))
            s_rc[b, 1] = float(l0_r.occupied_bw_fraction)
            s_rc[b, 2] = float(abs(l0_r.estimated_iq_kappa))
            s_rc[b, 3] = 1.0 if l0_r.iq_deconfounded else 0.0
            s_rc[b, 4] = 1.0 if l0_r.intrinsic_improper_detected else 0.0
            s_rc[b, 5] = float(np.clip(l0_r.feature_map.get("scf_nonconj_peak", 0.0), 0.0, 2.0))
            s_rc[b, 6] = float(np.clip(l0_r.feature_map.get("chirp_dechirp_tau8", 0.0), 0.0, 2.0))
            s_rc[b, 7] = float(np.clip(l0_r.feature_map.get("ofdm_cp_corr_peak", 0.0), 0.0, 2.0))
        t_l0 = torch.from_numpy(s_l0).to(device=device, dtype=torch.float32) * non_null_f
        t_rc = torch.from_numpy(s_rc).to(device=device, dtype=torch.float32) * non_null_f

        # 1. Differentiable TorchMultiScaleComplexStreamingGDN (`self.gdn_v50`)
        gdn_mod = self._v50_torch_refs.get("gdn")
        gdn_summary_diff: torch.Tensor | None = None
        if gdn_mod is not None:
            n_gdn = min(n_samp, 256)
            gdn_out = gdn_mod(iq_full[:, :n_gdn], iq_present=True)
            g_sum = gdn_out["summary"].to(device=device, dtype=torch.float32)  # [B, 2*out_inv_dim]
            gdn_summary_diff = g_sum * non_null_f
            # Pool all summary channels into 20 dims + 4 octave_stats dims -> [B, 24] keeping full gradient!
            d_sum = int(g_sum.shape[-1])
            rem = d_sum % 20
            g_pad = F.pad(g_sum, (0, (20 - rem) if rem else 0)) if rem else g_sum
            s20 = g_pad.view(bsz, 20, -1).mean(dim=-1)
            oct_s = gdn_out["octave_stats"].to(device=device, dtype=torch.float32).mean(dim=1)  # [B, 4]
            t_gdn = torch.cat((s20, oct_s), dim=-1) * non_null_f
        else:
            s_gdn = np.zeros((bsz, 24), dtype=np.float32)
            for b in range(bsz):
                arr_b = iq_np[b]
                g_out = self._np_gdn.forward_stream(arr_b[: min(arr_b.size, 8192)], return_sequences=False)
                gs = np.asarray(g_out["summary"], dtype=np.float32).reshape(-1)
                take = min(24, gs.size)
                s_gdn[b, :take] = gs[:take]
            t_gdn = torch.from_numpy(s_gdn).to(device=device, dtype=torch.float32) * non_null_f

        # 2. Differentiable TorchDifferentiableFreshSeparator (`self.separator.torch_sep`)
        sep_mod = self._v50_torch_refs.get("sep")
        if sep_mod is not None:
            n_sep = min(n_samp, 1024)
            sep_out = sep_mod.forward_with_diagnostics(iq_full[:, :n_sep])
            coh_sq = sep_out["coh_sq"].to(device=device, dtype=torch.float32)
            gate = sep_out["gate"].to(device=device, dtype=torch.float32)
            s1 = sep_out["stream_1"]
            s2 = sep_out["stream_2"]
            e1 = (s1.real.pow(2) + s1.imag.pow(2)).sum(dim=-1).to(torch.float32)
            e2 = (s2.real.pow(2) + s2.imag.pow(2)).sum(dim=-1).to(torch.float32)
            et = (e1 + e2).clamp_min(1e-12)
            coh_m = coh_sq.mean(dim=-1)
            coh_x = coh_sq.amax(dim=-1)
            g_m = gate.mean(dim=-1)
            g_s = gate.std(dim=-1, unbiased=False)
            bal = torch.minimum(e1, e2) / et
            e1_f = e1 / et
            g_ent = (gate * (1.0 - gate)).mean(dim=-1)
            sep_soft = torch.sigmoid(4.0 * (coh_m - 0.15))
            t_sep = torch.stack((sep_soft, coh_m, bal, coh_x, g_m, g_s, e1_f, g_ent), dim=-1) * non_null_f
        else:
            s_sep = np.zeros((bsz, 8), dtype=np.float32)
            for b in range(bsz):
                sep_r = self._np_sep.separate(iq_np[b][: min(iq_np[b].size, 4096)])
                s_sep[b, 0] = 1.0 if sep_r.status == "SEPARATED" else 0.0
                s_sep[b, 1] = float(sep_r.identifiability_confidence)
                s_sep[b, 2] = float(sep_r.diagnostics.get("energy_balance", 0.0))
                s_sep[b, 3] = float(sep_r.diagnostics.get("mp_excess_ratio", 0.0))
            t_sep = torch.from_numpy(s_sep).to(device=device, dtype=torch.float32) * non_null_f

        return t_gdn, t_l0, t_sep, t_rc, gdn_summary_diff

    def extract_slots_from_raw_iq(
        self,
        raw_iq: torch.Tensor,
        *,
        slot_mode: Literal["auto", "v40_compat", "v50_full"] = "auto",
    ) -> dict[str, Any]:
        """Extract `[B, 33, H]` (v40_compat) or `[B, 37, H]` (v50_full) continuous slot tokens."""
        dev = self.env_to_g.weight.device
        with torch.autocast(device_type=dev.type, enabled=False):
            iq_full, _ = self._normalize_complex_batch(raw_iq, device=dev)
            iq_v22 = self._slice_or_pad(iq_full, self.v22_page_samples)

            cr, ci, raw_rms = self.stiefel_pair.encode_and_project(iq_v22)
            bsz, n_p, _ = cr.shape
            span_iq = torch.ones((bsz, n_p), dtype=torch.bool, device=dev)
            m_f = span_iq.to(torch.float32)

            pow_c = cr.pow(2) + ci.pow(2)
            span_e = (pow_c.mean(dim=-1) * m_f).sum(dim=1)
            is_null = (raw_rms <= 1e-9) | (span_e <= 1e-14)

            mag_c = torch.sqrt(pow_c + 1e-8)
            mean_pow = pow_c.mean(dim=-1, keepdim=True)
            log_pow = torch.log(mean_pow + 1e-6)
            seq_mean_pow = mean_pow.mean(dim=1, keepdim=True)
            rel_pow = mean_pow / (seq_mean_pow + 1e-6)
            env = torch.cat((mag_c, log_pow, rel_pow), dim=-1)

            g = -F.softplus(self.env_to_g(env))
            beta = torch.sigmoid(self.env_to_beta(env))
            qk_delta = self.env_to_qk(env).reshape(bsz, n_p, 2, self.num_k_heads, self.head_k_dim)
            anchor = torch.zeros((1, 1, self.num_k_heads, self.head_k_dim), dtype=torch.float32, device=dev)
            anchor[..., 0] = 1.0
            q = anchor + 0.1 * torch.tanh(qk_delta[:, :, 0])
            k = anchor + 0.1 * torch.tanh(qk_delta[:, :, 1])

            v_single = torch.cat((cr, ci), dim=-1)
            v = v_single.unsqueeze(2).expand(bsz, n_p, self.num_v_heads, self.head_v_dim).contiguous()

            omega = self.current_omega_rad_per_patch()
            step_idx = torch.arange(1, n_p + 1, dtype=torch.float32, device=dev).view(1, n_p, 1)
            theta_seq = (step_idx * omega.view(1, 1, self.num_v_heads)).unsqueeze(-1)

            v_gauge = _rotate_half_split(v, -theta_seq)
            chunk_kw: dict[str, Any] = {"g": g, "beta": beta, "initial_state": None, "output_final_state": False}
            if self._hf_helpers["chunk_accepts_qk_norm"]:
                chunk_kw["use_qk_l2norm_in_kernel"] = True
            try:
                y_gauge, _ = self._hf_helpers["chunk_fn"](q, k, v_gauge, **chunk_kw)
            except TypeError:
                chunk_kw.pop("use_qk_l2norm_in_kernel", None)
                y_gauge, _ = self._hf_helpers["chunk_fn"](q, k, v_gauge, **chunk_kw)
            y_phys = _rotate_half_split(y_gauge.to(torch.float32), theta_seq)

            y_prev = F.pad(y_phys[:, :-1], (0, 0, 0, 0, 1, 0))
            y_pred = _rotate_half_split(y_prev, omega.view(1, 1, self.num_v_heads, 1))

            yp_r = y_pred[..., : self.complex_v_dim]
            yp_i = y_pred[..., self.complex_v_dim :]
            zr, zi = cr.unsqueeze(2), ci.unsqueeze(2)
            inv_sqrt_c = 1.0 / math.sqrt(float(self.complex_v_dim))
            s_re = (zr * yp_r + zi * yp_i).sum(dim=-1) * inv_sqrt_c
            s_im = (zr * yp_i - zi * yp_r).sum(dim=-1) * inv_sqrt_c
            s_mag = torch.sqrt(s_re.pow(2) + s_im.pow(2) + 1e-8)

            s_re_c = torch.sign(s_re) * torch.log1p(s_re.abs())
            s_im_c = torch.sign(s_im) * torch.log1p(s_im.abs())
            s_mag_c = torch.log1p(s_mag)
            res_cfo_raw = torch.cat(
                (s_re_c.mean(dim=1), s_re_c.amax(dim=1), s_im_c.mean(dim=1), s_mag_c.mean(dim=1)),
                dim=-1,
            )  # [B, 4 * num_v_heads]
            if res_cfo_raw.shape[-1] < 128:
                reps = (128 + res_cfo_raw.shape[-1] - 1) // res_cfo_raw.shape[-1]
                res_cfo = res_cfo_raw.repeat(1, reps)[:, :128]
            else:
                res_cfo = res_cfo_raw[:, :128]

            v_out = self.vernier_op(cr, ci, span_iq, is_null)
            g4_out = self.gram4_op(cr, ci, span_iq, is_null)

            nu = v_out["nu_hat"]
            psnr = v_out["peak_snr"]
            cq = v_out["center_quiet"]
            gap_re = v_out["gap_re"]
            gap_im = v_out["gap_im"]

            cfo_vernier = torch.stack(
                (
                    nu,
                    torch.cos(2.0 * math.pi * nu),
                    torch.sin(2.0 * math.pi * nu),
                    (psnr / 25.0).clamp(0.0, 4.0),
                    torch.tanh(12.0 * nu),
                    torch.tanh(12.0 * (nu.abs() - 0.25)),
                    torch.tanh(10.0 * (psnr - 6.0)),
                ),
                dim=-1,
            )
            cfo_feats = torch.cat((res_cfo, cfo_vernier), dim=-1)  # [B, 135]

            is_null_f = is_null.to(torch.float32)
            has_4_1d = g4_out["has_4_1d"]
            has_gap_f = torch.sigmoid(20.0 * (cq - 0.45)) * (1.0 - has_4_1d) * (1.0 - is_null_f)
            gap_feats = torch.stack((cq, has_gap_f, gap_re, gap_im), dim=-1)

            cfo_valid = torch.sigmoid(2.0 * (psnr - 5.5))
            v22_valid_gate = (1.0 - is_null_f) * (has_4_1d * g4_out["coh_flag"] + (1.0 - has_4_1d) * cfo_valid)
            gate_feats = torch.stack(
                (
                    is_null_f,
                    g4_out["n_det_norm"],
                    has_4_1d,
                    g4_out["max_coh"],
                    v22_valid_gate,
                    (psnr / 25.0).clamp(0.0, 4.0),
                ),
                dim=-1,
            )

            # Real v3.0 / v4.0 physical 33-slot feature extraction (no zero-stubs!)
            phys_b = self._extract_v40_physical_bundle(iq_full)
            valid_gate_universal = phys_b["valid_gate_universal"]

            # Differentiable v5.0 branches (`gdn_v50`, `torch_sep`) stay wired into PyTorch autograd
            v50_gdn, v50_l0, v50_sep, v50_rc, gdn_summary_diff = self._compute_v50_bridge_vectors(
                iq_full, is_null=is_null, device=dev
            )

            slots_33 = self.slot_tokenizer.forward_v40_compat(
                v22_feats={
                    "gate_feats": gate_feats,
                    "cfo_feats": cfo_feats,
                    "gap_feats": gap_feats,
                    "slot_feats": g4_out["slot_feats"],
                    "edge12_feats": g4_out["edge12"],
                    "wilson_feats": g4_out["wilson_feats"],
                },
                hw_tf_feats=phys_b["hw_tf_feats"],
                caf_feats=phys_b["caf_feats"],
                cum_feats=phys_b["cum_feats"],
                inst_feats=phys_b["inst_feats"],
                roi_feats=phys_b["roi_feats"],
                v22_valid_gate=v22_valid_gate,
                valid_gate_universal=valid_gate_universal,
                u_gate_feats=phys_b["u_gate_feats"],
                roi_valid_mask=phys_b["roi_valid_mask"],
                stream_gdn_feats=phys_b["stream_gdn_feats"],
                deconf_coh_feats=phys_b["deconf_coh_feats"],
                sep_cert_feats=phys_b["sep_cert_feats"],
                conf_cert_feats=phys_b["conf_cert_feats"],
            )  # [B, 33, H]

            # Always keep v50_bridge_gate / v50_slot_residual_scale / v50_slot_proj in autograd graph!
            # Numerically 0.0 when v50_bridge_gate == 0.0 (Step-0 exact preservation).
            v50_cat = torch.cat((v50_gdn, v50_l0, v50_sep, v50_rc), dim=-1)  # [B, 63]
            proj_res = self.v50_slot_proj(v50_cat).unsqueeze(1)  # [B, 1, H]
            gate_scale = torch.tanh(self.v50_bridge_gate) * self.v50_slot_residual_scale.view(1, V40_NUM_SLOTS, 1)
            slots_33 = slots_33 + gate_scale * proj_res

            bridge_gate_zero = abs(float(self.v50_bridge_gate.detach().item())) == 0.0
            use_v40_compat = (slot_mode == "v40_compat") or (slot_mode == "auto" and bridge_gate_zero)

            if use_v40_compat:
                slot_tokens = slots_33
            else:
                extra_4 = self.slot_tokenizer.forward_v50_extra(
                    v50_stream_feats=v50_gdn,
                    v50_deconf_feats=v50_l0,
                    v50_sep_feats=v50_sep,
                    v50_reread_conf_feats=v50_rc,
                    valid_gate=valid_gate_universal,
                )
                slot_tokens = torch.cat((slots_33, extra_4), dim=1)  # [B, 37, H]

            text_gate_mod = self._v50_torch_refs.get("text_gate")
            if text_gate_mod is not None and gdn_summary_diff is not None:
                slot_tokens = text_gate_mod(slot_tokens, iq_features=gdn_summary_diff.unsqueeze(1), iq_present=True)

            telem = [
                {
                    "slot_mode": "v40_compat" if use_v40_compat else "v50_full",
                    "num_slots": int(slot_tokens.shape[1]),
                    "valid_gate_v22": float(v22_valid_gate[b].detach().item()),
                    "valid_gate_universal": float(valid_gate_universal[b].detach().item()),
                    "is_null": bool(is_null[b].detach().item()),
                    "v50_bridge_gate": float(self.v50_bridge_gate.detach().item()),
                }
                for b in range(bsz)
            ]
            return {
                "slot_tokens": slot_tokens,
                "telemetry": telem,
                "num_slots": int(slot_tokens.shape[1]),
                "gdn_summary_diff": gdn_summary_diff,
            }

    def extract_33_slots_from_raw_iq(self, raw_iq: torch.Tensor) -> dict[str, Any]:
        return self.extract_slots_from_raw_iq(raw_iq, slot_mode="v40_compat")

    def extract_37_slots_from_raw_iq(self, raw_iq: torch.Tensor) -> dict[str, Any]:
        return self.extract_slots_from_raw_iq(raw_iq, slot_mode="v50_full")

    def forward_with_native_gdn(
        self,
        native_gdn: nn.Module,
        hidden_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        session = get_v50_session()
        if session is None or (not session.em_active) or (session.raw_iq is None and session.precomputed_slot_tokens is None):
            self._last_slot_tokens = None
            self._last_telemetry = None
            return native_gdn(hidden_states, *args, **kwargs)

        y_native = native_gdn(hidden_states, *args, **kwargs)
        if session.precomputed_slot_tokens is not None:
            slot_tokens = session.precomputed_slot_tokens.to(device=y_native.device, dtype=y_native.dtype)
            self._last_slot_tokens = session.precomputed_slot_tokens
        else:
            assert session.raw_iq is not None
            res = self.extract_slots_from_raw_iq(session.raw_iq, slot_mode=session.slot_mode)
            slot_tokens = res["slot_tokens"].to(device=y_native.device, dtype=y_native.dtype)
            self._last_slot_tokens = res["slot_tokens"]
            self._last_telemetry = res["telemetry"]

        slot_mask = session.slot_span_mask
        if slot_mask is None:
            return y_native
        slot_mask = slot_mask.to(device=y_native.device, dtype=torch.bool)
        bsz = int(y_native.shape[0])
        out = y_native.clone()
        n_slots_avail = int(slot_tokens.shape[1])
        for b in range(bsz):
            pos = torch.nonzero(slot_mask[b], as_tuple=False).squeeze(-1)
            if pos.numel() > 0:
                take = min(int(pos.numel()), n_slots_avail)
                out[b, pos[:take], :] = slot_tokens[b, :take, :]
        return out

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self.forward_with_native_gdn(self._native_gdn_ref[0], hidden_states, *args, **kwargs)


def inject_v50_native_slot_kernel(
    base_model: nn.Module,
    *,
    stiefel_mode: Literal["frozen", "cayley"] = "frozen",
    v22_page_samples: int = 8192,
    universal_max_samples: int = 16384,
    k_max_roi: int = 4,
    semantic_role_anchors: Mapping[str, torch.Tensor] | None = None,
    seed: int = 24201,
) -> dict[str, Any]:
    """Attach `UnifiedL0V50SlotAdapter` via a non-duplicating proxy at Layer 0 `linear_attn`."""
    prefix, layers = _locate_text_layers(base_model)
    l0 = layers[0]
    if not hasattr(l0, "linear_attn"):
        raise ValueError(f"{prefix}.0 must have linear_attn GatedDeltaNet module")

    orig_linear_attn = l0.linear_attn
    if isinstance(orig_linear_attn, _LinearAttnProxyHook):
        l0_adapter = orig_linear_attn._l0_ref[0]
    else:
        l0_adapter = UnifiedL0V50SlotAdapter(
            orig_linear_attn,
            stiefel_mode=stiefel_mode,
            v22_page_samples=v22_page_samples,
            universal_max_samples=universal_max_samples,
            k_max_roi=k_max_roi,
            semantic_role_anchors=semantic_role_anchors,
            seed=seed,
        )
        l0.linear_attn = _LinearAttnProxyHook(orig_linear_attn, [l0_adapter])

    return {
        "l0_layer": f"{prefix}.0",
        "num_slots": V50_NUM_SLOTS,
        "k_max_roi": int(k_max_roi),
        "stiefel_mode": stiefel_mode,
        "l0_adapter": l0_adapter,
    }


# ===========================================================================
# 5. Hybrid Separator & TinyMockQwen35Host (CPU Dry-Run & Mock Support)
# ===========================================================================

class _HybridCochannelSeparator(nn.Module):
    """Wraps `TorchDifferentiableFreshSeparator` under `separator.*` while exposing `.separate(...)`."""

    def __init__(self, config: CochannelSeparatorConfig | None = None) -> None:
        super().__init__()
        self.np_sep = CochannelSubspaceSeparator(config)
        self.torch_sep = TorchDifferentiableFreshSeparator(config)

    def separate(self, iq_mixture: np.ndarray) -> CochannelSeparationResult:
        return self.np_sep.separate(iq_mixture)

    def forward(
        self,
        y: torch.Tensor,
        *,
        shift_freq_norm: float = 0.0,
        use_exact_sigmoid_gate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.torch_sep(y, shift_freq_norm=shift_freq_norm, use_exact_sigmoid_gate=use_exact_sigmoid_gate)


class _MockLinearAttn(nn.Module):
    def __init__(self, hidden_size: int = 64, num_heads: int = 4, head_dim: int = 16) -> None:
        super().__init__()
        self.layer_idx = 0
        self.hidden_size = int(hidden_size)
        self.num_k_heads = int(num_heads)
        self.num_v_heads = int(num_heads)
        self.head_k_dim = int(head_dim)
        self.head_v_dim = int(head_dim)
        self.in_proj_a = nn.Linear(hidden_size, num_heads, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        return hidden_states + 0.05 * self.out_proj(hidden_states)


class _MockSelfAttn(nn.Module):
    def __init__(self, hidden_size: int = 64, head_dim: int = 16) -> None:
        super().__init__()
        n_q = max(1, hidden_size // head_dim)
        n_kv = max(1, n_q // 2)
        self.q_proj = nn.Linear(hidden_size, 2 * n_q * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_q * head_dim, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)[..., : x.shape[-1]]
        return x + 0.05 * self.o_proj(torch.tanh(q))


class _MockMLP(nn.Module):
    def __init__(self, hidden_size: int = 64, intermediate_size: int = 128) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MockLayer(nn.Module):
    def __init__(self, layer_idx: int, hidden_size: int, intermediate_size: int, head_dim: int, is_full_attn: bool) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        if is_full_attn:
            self.self_attn = _MockSelfAttn(hidden_size, head_dim)
        else:
            self.linear_attn = _MockLinearAttn(hidden_size, max(1, hidden_size // head_dim), head_dim)
        self.mlp = _MockMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "linear_attn"):
            x = self.linear_attn(x)
        else:
            x = self.self_attn(x)
        return x + 0.05 * self.mlp(x)


@dataclass
class _MockCausalLMOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None


class TinyMockQwen35Host(nn.Module):
    """Zero-weight-download tiny host LM backbone (d=64) supporting both NumPy & PyTorch calls."""

    def __init__(
        self,
        *,
        hidden_size: int = 64,
        intermediate_size: int = 128,
        head_dim: int = 16,
        num_hidden_layers: int = 4,
        vocab_size: int = 512,
        seed: int = 20261229,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.config = PretrainedConfig(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            head_dim=head_dim,
            num_hidden_layers=num_hidden_layers,
            vocab_size=vocab_size,
            attn_output_gate=True,
        )
        torch.manual_seed(int(seed))
        self.embed_tokens_layer = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [
                _MockLayer(i, hidden_size, intermediate_size, head_dim, is_full_attn=((i + 1) % 4 == 0 or i == num_hidden_layers - 1))
                for i in range(num_hidden_layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        rng = np.random.default_rng(seed)
        s_e = 1.0 / math.sqrt(float(hidden_size))
        self.embed_table = (rng.standard_normal((vocab_size, hidden_size)) * s_e).astype(np.float32)
        self.w_ff1 = (rng.standard_normal((hidden_size, hidden_size)) * s_e).astype(np.float32)
        self.w_ff2 = (rng.standard_normal((hidden_size, hidden_size)) * s_e).astype(np.float32)
        self.lm_head_w = (rng.standard_normal((hidden_size, vocab_size)) * s_e).astype(np.float32)
        self.rms_weight = np.ones((hidden_size,), dtype=np.float32)
        with torch.no_grad():
            self.embed_tokens_layer.weight.copy_(torch.from_numpy(self.embed_table))
            self.lm_head.weight.copy_(torch.from_numpy(self.lm_head_w.T))

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens_layer

    def embed_tokens(self, token_ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(token_ids, dtype=np.int64) % self.vocab_size
        return self.embed_table[ids].copy()

    def forward_hidden(self, hidden_states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = np.asarray(hidden_states, dtype=np.float32)
        rms = np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + np.float32(1e-6))
        h_n = (h / rms) * self.rms_weight
        act = np.tanh(h_n @ self.w_ff1)
        out_h = (h + np.float32(0.1) * (act @ self.w_ff2)).astype(np.float32)
        logits = (out_h @ self.lm_head_w).astype(np.float32)
        return out_h, logits

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> _MockCausalLMOutput:
        _ = kwargs
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Provide input_ids or inputs_embeds")
            h = self.embed_tokens_layer(input_ids % self.vocab_size)
        else:
            h = inputs_embeds
        for ly in self.layers:
            h = ly(h)
        h_n = self.norm(h)
        logits = self.lm_head(h_n)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        return _MockCausalLMOutput(logits=logits, loss=loss, last_hidden_state=h_n)


# ===========================================================================
# 6. Physical Prototype Reference Bank & Open-Spectrum Diagnostic Helpers
# ===========================================================================

class _ProtocolReferenceBank:
    """Deterministic L0 physical prototype bank for calibrated 8-protocol classification + OOD detection."""

    def __init__(self, frontend: DeconfoundedL0Frontend, seed: int = 7772026) -> None:
        self.frontend = frontend
        rng = np.random.default_rng(seed)
        calib_specs = [
            HardwareImpairmentSpec(colored_noise_snr_db=22.0, colored_noise_ar1=0.0),
            HardwareImpairmentSpec(
                iq_imbalance_mag=0.14,
                iq_imbalance_phase_rad=0.7,
                filter_slope_db=3.5,
                filter_rolloff_strength=0.30,
                colored_noise_snr_db=16.0,
                colored_noise_ar1=0.5 + 0.2j,
                cfo_rad_per_sample=0.04,
            ),
            HardwareImpairmentSpec(
                iq_imbalance_mag=0.20,
                iq_imbalance_phase_rad=-1.5,
                filter_slope_db=-4.0,
                filter_rolloff_strength=0.40,
                colored_noise_snr_db=14.0,
                colored_noise_ar1=-0.45 + 0.25j,
                cfo_rad_per_sample=-0.05,
            ),
        ]
        vecs_by_proto: dict[str, np.ndarray] = {}
        all_list: list[np.ndarray] = []
        for pr in KNOWN_PROTOCOLS:
            rows = []
            for spec in calib_specs:
                for _ in range(2):
                    sig = synthesize_rf_protocol(pr, n_samples=4096, sps=4, rng=rng)
                    obs = apply_hardware_impairments(sig, spec, rng=rng)
                    rows.append(frontend.extract(obs).features)
            mat = np.vstack(rows)
            vecs_by_proto[pr] = mat
            all_list.append(mat)

        all_mat = np.vstack(all_list)
        self.global_mean = np.mean(all_mat, axis=0)
        self.global_std = np.std(all_mat, axis=0) + 1e-6
        self.centroids: dict[str, np.ndarray] = {}
        self.proto_var: dict[str, np.ndarray] = {}
        for pr in KNOWN_PROTOCOLS:
            z = (vecs_by_proto[pr] - self.global_mean) / self.global_std
            self.centroids[pr] = np.mean(z, axis=0)
            self.proto_var[pr] = np.maximum(np.var(z, axis=0), 0.12)

    def score(self, features: np.ndarray) -> dict[str, Any]:
        z = (features - self.global_mean) / self.global_std
        dists: dict[str, float] = {}
        for pr in KNOWN_PROTOCOLS:
            diff = z - self.centroids[pr]
            m_rms = math.sqrt(float(np.mean((diff * diff) / self.proto_var[pr])))
            dists[pr] = m_rms

        ranked = sorted(dists.items(), key=lambda kv: kv[1])
        best_proto, best_dist = ranked[0]
        second_proto, second_dist = ranked[1]
        inv_t = 2.2
        logits = np.array([-inv_t * d for _, d in ranked], dtype=np.float64)
        logits -= float(np.max(logits))
        probs = np.exp(logits)
        probs /= float(np.sum(probs))
        ood_gate = math.exp(-max(0.0, best_dist - 1.35) ** 2 / 1.8)
        calibrated_conf = float(np.clip(float(probs[0]) * ood_gate, 0.0, 0.995))

        return {
            "best_protocol": best_proto,
            "best_distance": float(best_dist),
            "second_protocol": second_proto,
            "second_distance": float(second_dist),
            "margin": float(second_dist - best_dist),
            "calibrated_confidence": calibrated_conf,
            "all_distances": dists,
        }


def _protocol_to_hierarchy_dict(proto: str) -> dict[str, str]:
    sf = PROTOCOL_TO_SUPERFAMILY.get(proto, "MULTI_EMITTER")
    mf = PROTOCOL_TO_MOD_FAMILY.get(proto, f"MOD_{sf}_{proto}")
    return {
        "super_family": sf,
        "modulation_family": mf,
        "protocol": proto,
    }


def _build_physical_attribute_profile(
    l0_res: DeconfoundedL0Result,
    *,
    sample_rate_hz: float | None,
    gdn_summary_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    bw_norm = float(np.clip(l0_res.occupied_bw_fraction, 0.0, 1.0))
    bw_lo_norm = float(max(0.0, bw_norm * 0.85 - 0.015))
    bw_hi_norm = float(min(1.0, bw_norm * 1.15 + 0.015))

    cfo_norm = float(l0_res.estimated_cfo_rad / (2.0 * math.pi))
    cfo_lo_norm = float(cfo_norm - 0.012)
    cfo_hi_norm = float(cfo_norm + 0.012)

    snr = float(np.clip(l0_res.estimated_snr_db, -30.0, 45.0))
    snr_lo = round(snr - 2.5, 2)
    snr_hi = round(snr + 2.5, 2)

    papr_db = float(l0_res.feature_map.get("env_papr_db_scaled", 0.0) * 10.0)
    papr_lo = round(max(0.0, papr_db - 1.0), 2)
    papr_hi = round(papr_db + 1.0, 2)

    cyc_norm = l0_res.estimated_cyclic_rate_norm
    if sample_rate_hz is not None and sample_rate_hz > 0.0:
        fs = float(sample_rate_hz)
        bw_hz_iv = [round(bw_lo_norm * fs, 2), round(bw_hi_norm * fs, 2)]
        cfo_hz_iv = [round(cfo_lo_norm * fs, 2), round(cfo_hi_norm * fs, 2)]
        cyc_hz_iv = (
            [round(max(0.0, cyc_norm * 0.94) * fs, 2), round(min(0.5, cyc_norm * 1.06) * fs, 2)]
            if cyc_norm is not None
            else None
        )
    else:
        bw_hz_iv = None
        cfo_hz_iv = None
        cyc_hz_iv = None

    profile: dict[str, Any] = {
        "occupied_bandwidth_norm_interval": [round(bw_lo_norm, 4), round(bw_hi_norm, 4)],
        "occupied_bandwidth_hz_interval": bw_hz_iv,
        "center_offset_norm_interval": [round(cfo_lo_norm, 5), round(cfo_hi_norm, 5)],
        "center_offset_hz_interval": cfo_hz_iv,
        "estimated_snr_db_interval": [snr_lo, snr_hi],
        "envelope_crest_factor_db_interval": [papr_lo, papr_hi],
        "cyclic_rate_norm_interval": (
            [round(max(0.0, cyc_norm * 0.94), 5), round(min(0.5, cyc_norm * 1.06), 5)]
            if cyc_norm is not None
            else None
        ),
        "cyclic_rate_hz_interval": cyc_hz_iv,
        "impairment_diagnostics": {
            "estimated_iq_imbalance_mag": round(float(abs(l0_res.estimated_iq_kappa)), 5),
            "iq_deconfounded": bool(l0_res.iq_deconfounded),
            "intrinsic_improper_detected": bool(l0_res.intrinsic_improper_detected),
        },
        "l0_cumulant_summary": {
            "cyc_m20_norm": round(l0_res.feature_map["cyc_m20_norm"], 4),
            "cyc_m40_norm": round(l0_res.feature_map["cyc_m40_norm"], 4),
            "cyc_m80_norm": round(l0_res.feature_map["cyc_m80_norm"], 4),
            "sym_c42_norm": round(l0_res.feature_map["sym_c42_norm"], 4),
            "scf_nonconj_peak": round(l0_res.feature_map["scf_nonconj_peak"], 4),
            "scf_conj_excess": round(l0_res.feature_map["scf_conj_excess"], 4),
            "chirp_dechirp_tau8": round(l0_res.feature_map["chirp_dechirp_tau8"], 4),
            "ofdm_cp_corr_peak": round(l0_res.feature_map["ofdm_cp_corr_peak"], 4),
        },
    }
    if gdn_summary_meta is not None:
        profile["streaming_gdn_summary"] = dict(gdn_summary_meta)
    return profile


def _is_pure_noise_or_no_info(iq: np.ndarray, l0_res: DeconfoundedL0Result) -> tuple[bool, str | None]:
    n = int(iq.size)
    if n < 32:
        return True, "INSUFFICIENT_SAMPLE_LENGTH"
    y = np.asarray(iq, dtype=np.complex128).reshape(-1)
    y = y - np.mean(y)
    p = float(np.mean(y.real**2 + y.imag**2))
    if p <= 1e-20:
        return True, "ZERO_ENERGY_INPUT"

    f = l0_res.feature_map
    raw_cp_peak = 0.0
    if n >= 512:
        seg = y[: min(n, 4096)]
        n_ac = 1 << (seg.size * 2 - 1).bit_length()
        X_ac = np.fft.fft(seg, n=n_ac)
        ac = np.fft.ifft(X_ac * np.conj(X_ac))
        r0 = max(float(abs(ac[0])), 1e-30)
        lag_hi = min(280, seg.size // 4)
        ac_band = np.abs(ac[32:lag_hi]) / r0
        raw_cp_peak = float(max(0.0, float(np.max(ac_band)) - float(np.median(ac_band))))

    y_unit = y / math.sqrt(p)
    raw_c20 = complex(np.mean(y_unit * y_unit))
    raw_c42_abs = abs(float(np.mean((y_unit.real**2 + y_unit.imag**2) ** 2)) - abs(raw_c20) ** 2 - 2.0)

    has_strong_spectral_excess = l0_res.estimated_snr_db >= 5.5
    has_non_gaussian_structure = (
        abs(f["sym_c42_norm"]) > 0.38
        or raw_c42_abs > 0.25
        or f["cyc_m20_norm"] > 0.35
    )
    has_cyclostationary_or_cp = (
        f["caf_lag0_cyc_peak"] > 0.11
        or raw_cp_peak > 0.08
        or f["chirp_dechirp_tau8"] > 0.08
        or f["scf_conj_excess"] > 0.30
    )
    has_coherent_angle_mod = f["inst_freq_ac1"] > 0.60 and f["inst_freq_ac4"] > 0.28

    if not (
        has_strong_spectral_excess
        or has_non_gaussian_structure
        or has_cyclostationary_or_cp
        or has_coherent_angle_mod
    ):
        return True, "PURE_NOISE_OR_SUBTHRESHOLD_SNR"
    return False, None


# ===========================================================================
# 7. Qwen3_5EMNativeV5Config & Qwen3_5EMNativeV5ForCausalLM
# ===========================================================================

_IN_FROM_EM_PRETRAINED: ContextVar[bool] = ContextVar("_IN_FROM_EM_V50_PRETRAINED", default=False)


class Qwen3_5EMNativeV5Config(PretrainedConfig):
    model_type = "qwen3_5_em_native_v50"

    def __init__(
        self,
        base_model_name_or_path: str = "Qwen/Qwen3.5-4B",
        base_model_revision: str = "",
        base_text_config: dict[str, Any] | None = None,
        em_page_samples: int = 8192,
        em_universal_max_samples: int = 16384,
        em_stream_max_samples: int = 131072,
        em_stream_split_samples: int = 16384,
        em_stiefel_mode: Literal["frozen", "cayley"] = "frozen",
        em_lora_layers: Sequence[int] = (3, 7, 11, 15, 19, 23, 27, 31),
        em_attn_lora_rank: int = 16,
        em_attn_lora_alpha: float = 16.0,
        em_mlp_lora_rank: int = 8,
        em_mlp_lora_alpha: float = 8.0,
        em_k_max_roi: int = 4,
        em_hard_abstain_guard: bool = True,
        em_v50_num_slots: int = 37,
        em_v50_slot_mode: Literal["auto", "v40_compat", "v50_full"] = "auto",
        em_v50_gdn_layers: int = 8,
        em_v50_gdn_hidden_dim: int = 32,
        em_v50_gdn_heads: int = 4,
        em_v50_reread_epsilon: float = 0.18,
        em_v50_max_reread_windows: int = 3,
        em_v50_cri_curvature_cap: float = 0.5,
        em_v50_bridge_gate_init: float = 0.0,
        em_native_weights_filename: str = "em_native_v50.safetensors",
        em_native_weights_sha256: str = "",
        em_conformal_calibrator_filename: str = "conformal_calibrator_v50.json",
        em_conformal_calibrator_sha256: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.base_model_name_or_path = str(base_model_name_or_path)
        self.base_model_revision = str(base_model_revision)
        self.base_text_config = dict(base_text_config) if base_text_config is not None else None
        self.em_page_samples = int(em_page_samples)
        self.em_universal_max_samples = int(em_universal_max_samples)
        self.em_stream_max_samples = int(em_stream_max_samples)
        self.em_stream_split_samples = max(2, int(em_stream_split_samples))
        self.em_stiefel_mode = str(em_stiefel_mode)
        self.em_lora_layers = [int(x) for x in em_lora_layers]
        self.em_attn_lora_rank = int(em_attn_lora_rank)
        self.em_attn_lora_alpha = float(em_attn_lora_alpha)
        self.em_mlp_lora_rank = int(em_mlp_lora_rank)
        self.em_mlp_lora_alpha = float(em_mlp_lora_alpha)
        self.em_k_max_roi = int(em_k_max_roi)
        self.em_hard_abstain_guard = bool(em_hard_abstain_guard)
        self.em_v50_num_slots = int(em_v50_num_slots)
        self.em_v50_slot_mode = str(em_v50_slot_mode)
        self.em_v50_gdn_layers = int(em_v50_gdn_layers)
        self.em_v50_gdn_hidden_dim = int(em_v50_gdn_hidden_dim)
        self.em_v50_gdn_heads = int(em_v50_gdn_heads)
        self.em_v50_reread_epsilon = float(em_v50_reread_epsilon)
        self.em_v50_max_reread_windows = int(em_v50_max_reread_windows)
        self.em_v50_cri_curvature_cap = float(em_v50_cri_curvature_cap)
        self.em_v50_bridge_gate_init = float(em_v50_bridge_gate_init)
        self.em_native_weights_filename = str(em_native_weights_filename)
        self.em_native_weights_sha256 = str(em_native_weights_sha256)
        self.em_conformal_calibrator_filename = str(em_conformal_calibrator_filename)
        self.em_conformal_calibrator_sha256 = str(em_conformal_calibrator_sha256)

    @classmethod
    def from_v40_config_dict(cls, cfg_dict: Mapping[str, Any]) -> "Qwen3_5EMNativeV5Config":
        """Upgrade an `em_native_v40_config.json` dict cleanly into `Qwen3_5EMNativeV5Config`."""
        kw = dict(cfg_dict)
        kw.pop("model_type", None)
        kw.pop("auto_map", None)
        kw.pop("transformers_version", None)
        # Replace v40 filenames/hashes with v50 defaults (keep v40 source info separate)
        kw.pop("em_native_weights_filename", None)
        kw.pop("em_native_weights_sha256", None)
        kw.pop("em_conformal_calibrator_filename", None)
        kw.pop("em_conformal_calibrator_sha256", None)
        kw["em_v50_num_slots"] = 37
        kw["em_v50_bridge_gate_init"] = 0.0
        kw["em_v50_slot_mode"] = "auto"
        return cls(**kw)


class Qwen3_5EMNativeV5ForCausalLM(PreTrainedModel):
    """Unified `Qwen3.5-4B-EM v5.0 GA` (`EM_NATIVE_V5`) Model Wrapper."""

    config_class = Qwen3_5EMNativeV5Config
    arch_tag: str = ARCH_TAG
    schema_version: str = SCHEMA_VERSION

    def __init__(
        self,
        config: Qwen3_5EMNativeV5Config | None = None,
        base_model: nn.Module | None = None,
        *,
        host_lm: Any | None = None,
        tokenizer_for_anchors: Any | None = None,
        fit_reference_buffers: bool = True,
        ood_distance_threshold: float = 2.45,
        seed: int = 20261229,
    ) -> None:
        if config is None:
            h_sz = int(getattr(host_lm, "hidden_size", 64))
            v_sz = int(getattr(host_lm, "vocab_size", 512))
            config = Qwen3_5EMNativeV5Config(
                base_text_config={
                    "hidden_size": h_sz,
                    "intermediate_size": max(128, 2 * h_sz),
                    "head_dim": max(8, h_sz // 4),
                    "num_hidden_layers": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "linear_num_key_heads": 4,
                    "linear_num_value_heads": 4,
                    "linear_key_head_dim": max(8, h_sz // 4),
                    "linear_value_head_dim": max(8, h_sz // 4),
                    "vocab_size": v_sz,
                    "attn_output_gate": True,
                }
            )
        super().__init__(config)

        if base_model is not None:
            self.qwen_model = base_model
        elif host_lm is not None and isinstance(host_lm, nn.Module):
            self.qwen_model = host_lm
        elif config.base_text_config is not None:
            from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

            self.qwen_model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config.base_text_config))
        else:
            self.qwen_model = AutoModelForCausalLM.from_pretrained(
                config.base_model_name_or_path,
                revision=config.base_model_revision or None,
                trust_remote_code=True,
            )

        for p in self.qwen_model.parameters():
            if getattr(p.device, "type", "") == "meta":
                raise RuntimeError("Qwen3_5EMNativeV5ForCausalLM detected weights on 'meta' device.")
            p.requires_grad_(False)

        self.host_lm = self.qwen_model
        text_cfg = getattr(getattr(self.qwen_model, "config", None), "text_config", getattr(self.qwen_model, "config", config))
        self.hidden_size = int(getattr(text_cfg, "hidden_size", 64))
        dev = self._get_embed_device()

        # Inject L0 adapter via non-duplicating proxy so `l0_adapter.*` lives directly on `self`
        self.native_kernel_info = inject_v50_native_slot_kernel(
            self.qwen_model,
            stiefel_mode=config.em_stiefel_mode,  # type: ignore[arg-type]
            v22_page_samples=config.em_page_samples,
            universal_max_samples=config.em_universal_max_samples,
            k_max_roi=config.em_k_max_roi,
            semantic_role_anchors=None,
            seed=24201,
        )
        self.l0_adapter: UnifiedL0V50SlotAdapter = self.native_kernel_info["l0_adapter"]

        _ = fit_reference_buffers, tokenizer_for_anchors

        self.virtual_slot_placeholders = nn.Parameter(
            torch.zeros((config.em_v50_num_slots, self.hidden_size), dtype=torch.float32, device=dev)
        )

        self.lora_info = inject_em_conditional_lora(
            self.qwen_model,
            target_layers=config.em_lora_layers,
            attn_rank=config.em_attn_lora_rank,
            attn_alpha=config.em_attn_lora_alpha,
            mlp_rank=config.em_mlp_lora_rank,
            mlp_alpha=config.em_mlp_lora_alpha,
        )

        # Pillar 1, 2, 3, 4 components
        gdn_cfg = StreamingGDNConfig(
            input_channels=1,
            num_layers=max(1, min(16, int(config.em_v50_gdn_layers))),
            hidden_dim=int(config.em_v50_gdn_hidden_dim),
            num_heads=int(config.em_v50_gdn_heads),
            head_dim=max(1, int(config.em_v50_gdn_hidden_dim) // max(1, int(config.em_v50_gdn_heads))),
            seed=seed,
        )
        self.gdn_np = MultiScaleComplexStreamingGDN(gdn_cfg)
        self.gdn_v50 = build_torch_streaming_gdn(gdn_cfg).to(dev)
        self.l0_frontend = DeconfoundedL0Frontend()
        self.separator = _HybridCochannelSeparator().to(dev)
        self.reread_controller = AdaptiveRereadController(
            RereadConfig(
                slack_epsilon=config.em_v50_reread_epsilon,
                max_reread_windows=config.em_v50_max_reread_windows,
            )
        )
        self.text_gate = TorchZeroPerturbationTextGate(
            text_dim=self.hidden_size,
            iq_dim=2 * self.gdn_v50.out_inv_dim,
            gate_init=0.0,
            seed=seed,
        ).to(dev)
        self.text_gate_np = ZeroPerturbationTextGate(
            text_dim=self.hidden_size,
            iq_dim=2 * self.gdn_np.out_inv_dim,
            gate_init=0.0,
            seed=seed,
        )
        self.cri_router = M01CRICausalRouter(
            CRIRouterConfig(curvature_cap=config.em_v50_cri_curvature_cap)
        )
        self.conformal_calibrator: HierarchicalMondrianCalibrator | None = None
        self._valid_gate = HardAbstainGuard()
        self.ood_distance_threshold = float(ood_distance_threshold)
        self._ref_bank: _ProtocolReferenceBank | None = None

        # Attach shared PyTorch v5.0 modules into L0 adapter without duplicating state_dict keys
        self.l0_adapter.attach_v50_torch_modules(
            gdn_v50=self.gdn_v50,
            torch_sep=self.separator.torch_sep,
            text_gate=self.text_gate,
        )

    @property
    def v40_compat_l0(self) -> UnifiedL0V50SlotAdapter:
        """Read-only compatibility alias without registering duplicate `state_dict()` keys."""
        return self.l0_adapter

    def _get_ref_bank(self) -> _ProtocolReferenceBank:
        if self._ref_bank is None:
            self._ref_bank = _ProtocolReferenceBank(self.l0_frontend)
        return self._ref_bank

    def get_l0_adapter(self) -> UnifiedL0V50SlotAdapter:
        return self.l0_adapter

    def attach_conformal_calibrator(self, calibrator: HierarchicalMondrianCalibrator | None) -> None:
        self.conformal_calibrator = calibrator
        self.l0_adapter.set_conformal_calibrator(calibrator)

    @torch.no_grad()
    def prepare_v50_bridge_for_training(
        self,
        *,
        proj_init_std: float = 1e-2,
        residual_scale_init: float = 1.0,
        text_gate_init: float = 1e-4,
        seed: int = 20261230,
    ) -> dict[str, Any]:
        """Break the 3-factor zero-product saddle point ONLY when entering v5.0 training.

        Sets `v50_slot_residual_scale = residual_scale_init` (default `1.0`), applies small
        `proj_init_std` (`1e-3`) initialization on `v50_slot_proj.weight` if currently zero,
        and enables tiny `text_gate.gate_scalar` (`1e-4`) when zero — while strictly keeping
        `v50_bridge_gate == 0.0` so Step-0 forward preserves `v4.0` predictions identically!
        """
        l0_ad = self.l0_adapter
        l0_ad.v50_bridge_gate.zero_()
        l0_ad.v50_slot_residual_scale.fill_(float(residual_scale_init))
        proj_reinit = float(l0_ad.v50_slot_proj.weight.abs().max().item()) <= 1e-12
        if proj_reinit:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            w_init = torch.randn(l0_ad.v50_slot_proj.weight.shape, generator=gen, dtype=torch.float32) * float(proj_init_std)
            l0_ad.v50_slot_proj.weight.copy_(w_init.to(device=l0_ad.v50_slot_proj.weight.device))
            l0_ad.v50_slot_proj.bias.zero_()
        if abs(float(self.text_gate.gate_scalar.item())) == 0.0 and float(text_gate_init) != 0.0:
            self.text_gate.gate_scalar.fill_(float(text_gate_init))
        return {
            "v50_bridge_gate": float(l0_ad.v50_bridge_gate.item()),
            "v50_slot_residual_scale_mean": float(l0_ad.v50_slot_residual_scale.mean().item()),
            "v50_slot_proj_reinitialized": proj_reinit,
            "v50_slot_proj_weight_l2": float(torch.linalg.norm(l0_ad.v50_slot_proj.weight).item()),
            "text_gate_scalar": float(self.text_gate.gate_scalar.item()),
        }

    @torch.no_grad()
    def _sync_v50_trained_weights_to_inference(self) -> None:
        """Synchronize trained `gdn_v50`, `separator.torch_sep`, and `text_gate` weights to NumPy inference ops."""
        g_t = self.gdn_v50
        g_n = self.gdn_np
        if len(g_t.layers) == len(g_n.layers):
            w_in = g_t.W_in_re.detach().cpu().numpy().astype(np.float64) + 1j * g_t.W_in_im.detach().cpu().numpy().astype(np.float64)
            g_n.W_in = w_in
            for blk, lp in zip(g_t.layers, g_n.layers):
                lp.w_alpha = blk["alpha"].weight.detach().cpu().numpy().astype(np.float64)
                lp.b_alpha = blk["alpha"].bias.detach().cpu().numpy().astype(np.float64)
                lp.w_beta = blk["beta"].weight.detach().cpu().numpy().astype(np.float64)
                lp.b_beta = blk["beta"].bias.detach().cpu().numpy().astype(np.float64)
                lp.W_k = (blk["k_re"].weight.detach().cpu().numpy() + 1j * blk["k_im"].weight.detach().cpu().numpy()).astype(np.complex128).reshape(lp.W_k.shape)
                lp.W_q = (blk["q_re"].weight.detach().cpu().numpy() + 1j * blk["q_im"].weight.detach().cpu().numpy()).astype(np.complex128).reshape(lp.W_q.shape)
                lp.W_v = (blk["v_re"].weight.detach().cpu().numpy() + 1j * blk["v_im"].weight.detach().cpu().numpy()).astype(np.complex128).reshape(lp.W_v.shape)
                lp.W_g = blk["gate"].weight.detach().cpu().numpy().astype(np.float64).reshape(lp.W_g.shape)
                lp.W_o = (blk["W_o_re"].weight.detach().cpu().numpy() + 1j * blk["W_o_im"].weight.detach().cpu().numpy()).astype(np.complex128)
                lp.W_mlp1 = (blk["W_mlp1_re"].weight.detach().cpu().numpy() + 1j * blk["W_mlp1_im"].weight.detach().cpu().numpy()).astype(np.complex128)
                lp.W_mlp_g = blk["W_mlp_g"].weight.detach().cpu().numpy().astype(np.float64)
                lp.W_mlp2 = (blk["W_mlp2_re"].weight.detach().cpu().numpy() + 1j * blk["W_mlp2_im"].weight.detach().cpu().numpy()).astype(np.complex128)

        if hasattr(self.separator, "torch_sep") and hasattr(self.separator, "np_sep"):
            new_smooth = max(1, int(round(2.5 * math.exp(float(self.separator.torch_sep.log_smooth_sigma.detach().item())))))
            if new_smooth != int(self.separator.np_sep.config.smooth_bins):
                self.separator.np_sep.config = replace(self.separator.np_sep.config, smooth_bins=new_smooth)
        if hasattr(self, "text_gate_np"):
            self.text_gate_np.gate_scalar = float(self.text_gate.gate_scalar.detach().item())
            self.text_gate_np.proj_weight = self.text_gate.proj.weight.detach().cpu().numpy().astype(np.float64)

    def get_input_embeddings(self) -> nn.Module:
        return self.qwen_model.get_input_embeddings()

    def _get_embed_device(self) -> torch.device:
        embed = self.get_input_embeddings()
        if embed is not None:
            for p in embed.parameters():
                if getattr(p.device, "type", "") != "meta":
                    return p.device
        for p in self.qwen_model.parameters():
            if getattr(p.device, "type", "") != "meta":
                return p.device
        return torch.device("cpu")

    def _get_embed_dtype(self) -> torch.dtype:
        embed = self.get_input_embeddings()
        if embed is not None:
            for p in embed.parameters():
                if getattr(p.device, "type", "") != "meta":
                    return p.dtype
        for p in self.qwen_model.parameters():
            if getattr(p.device, "type", "") != "meta":
                return p.dtype
        return torch.float32

    # ------------------------------------------------------------------
    # Plain-Text Bit-Exact Bypass + EM Forward Paths
    # ------------------------------------------------------------------

    @staticmethod
    def _find_slot_positions_in_ids(
        input_ids: torch.Tensor,
        tokenizer: Any | None,
        *,
        slot_mode: Literal["auto", "v40_compat", "v50_full"],
        num_slots: int,
    ) -> list[list[int]]:
        bsz, seq_len = input_ids.shape
        sentinel_list = V40_SLOT_SENTINELS if (slot_mode == "v40_compat" or num_slots == V40_NUM_SLOTS) else V50_SLOT_SENTINELS
        target_ids: list[int] = []
        if tokenizer is not None and hasattr(tokenizer, "convert_tokens_to_ids"):
            for s in sentinel_list[:num_slots]:
                tid = tokenizer.convert_tokens_to_ids(s)
                if isinstance(tid, int) and tid >= 0:
                    target_ids.append(tid)

        positions_batch: list[list[int]] = []
        for b in range(bsz):
            row = input_ids[b].tolist()
            pos: list[int] = []
            if len(target_ids) == num_slots:
                id_set = set(target_ids)
                pos = [i for i, tok_id in enumerate(row) if tok_id in id_set]
            if len(pos) < num_slots:
                raise ValueError(
                    f"Missing required EM slot sentinel tokens for slot_mode={slot_mode!r}: "
                    f"expected {num_slots}, found {len(pos)} in sample {b} (seq_len={seq_len}). "
                    "Pass slot_span_mask explicitly if using custom slot placement."
                )
            positions_batch.append(pos[:num_slots])
        return positions_batch

    def _run_em_forward(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        raw_iq: torch.Tensor,
        tokenizer: Any | None = None,
        slot_span_mask: torch.Tensor | None = None,
        slot_mode: Literal["auto", "v40_compat", "v50_full"] = "auto",
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool = False,
        return_dict: bool = True,
        **kwargs: Any,
    ) -> Any:
        dev = self._get_embed_device()
        model_dtype = self._get_embed_dtype()
        embed = self.get_input_embeddings()

        bridge_zero = abs(float(self.l0_adapter.v50_bridge_gate.detach().item())) == 0.0
        eff_mode: Literal["v40_compat", "v50_full"] = (
            "v40_compat"
            if (slot_mode == "v40_compat" or (slot_mode == "auto" and bridge_zero))
            else "v50_full"
        )
        num_slots = V40_NUM_SLOTS if eff_mode == "v40_compat" else V50_NUM_SLOTS

        if inputs_embeds is None:
            assert input_ids is not None
            ids_dev = input_ids.to(device=dev)
            inputs_embeds = embed(ids_dev).to(dtype=model_dtype)
        else:
            inputs_embeds = inputs_embeds.to(device=dev, dtype=model_dtype)

        bsz, seq_len, _ = inputs_embeds.shape
        if slot_span_mask is None:
            slot_span_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
            if input_ids is not None:
                pos_batch = self._find_slot_positions_in_ids(
                    input_ids, tokenizer, slot_mode=eff_mode, num_slots=num_slots
                )
            else:
                pos_batch = [list(range(min(seq_len, num_slots))) for _ in range(bsz)]

            em_embeds = inputs_embeds.clone()
            for b in range(bsz):
                pos = pos_batch[b]
                if pos:
                    take = min(len(pos), num_slots)
                    slot_span_mask[b, pos[:take]] = True
                    em_embeds[b, pos[:take], :] = self.virtual_slot_placeholders[:take].to(
                        device=dev, dtype=model_dtype
                    )
            inputs_embeds = em_embeds
        else:
            slot_span_mask = slot_span_mask.to(device=dev, dtype=torch.bool)

        lat_mask = build_prefix_latched_mask(slot_span_mask)
        if attention_mask is None:
            attention_mask = torch.ones((bsz, seq_len), dtype=torch.long, device=dev)
        else:
            attention_mask = attention_mask.to(device=dev)
        if position_ids is None:
            position_ids = torch.arange(seq_len, dtype=torch.long, device=dev).unsqueeze(0).expand(bsz, -1)
        else:
            position_ids = position_ids.to(device=dev)

        iq_dev = raw_iq.to(device=dev)
        if iq_dev.ndim == 1:
            iq_dev = iq_dev.unsqueeze(0)
        if iq_dev.shape[0] == 1 and bsz > 1:
            iq_dev = iq_dev.expand(bsz, -1)

        sess = NativeEMV50Session(
            em_active=True,
            raw_iq=iq_dev,
            slot_span_mask=slot_span_mask,
            latched_mask=lat_mask,
            slot_mode=eff_mode,
            training_mode=self.training,
        )
        fwd_kw: dict[str, Any] = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "use_cache": use_cache,
            "return_dict": return_dict,
            **kwargs,
        }
        if labels is not None:
            fwd_kw["labels"] = labels.to(device=dev)

        with em_modality_context(lat_mask), v50_em_session_context(sess):
            return self.qwen_model(**fwd_kw)

    def forward(
        self,
        *args: Any,
        raw_iq: torch.Tensor | None = None,
        iq_signal: torch.Tensor | None = None,
        iq_present: bool = False,
        slot_span_mask: torch.Tensor | None = None,
        slot_mode: Literal["auto", "v40_compat", "v50_full"] = "auto",
        tokenizer: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        """Bit-exact pure-text bypass when no IQ is active; unified EM forward otherwise."""
        iq_src = raw_iq if raw_iq is not None else iq_signal
        if (iq_src is None) and (not iq_present) and (slot_span_mask is None):
            # STRICT ZERO-ARITHMETIC BYPASS -> verbatim Qwen3.5 forward (`byte_equal == True`)
            return self.qwen_model(*args, **kwargs)

        if iq_src is None:
            return self.qwen_model(*args, **kwargs)

        input_ids = args[0] if args else kwargs.pop("input_ids", None)
        return self._run_em_forward(
            input_ids=input_ids,
            raw_iq=iq_src,
            tokenizer=tokenizer,
            slot_span_mask=slot_span_mask,
            slot_mode=slot_mode,
            **kwargs,
        )

    @torch.no_grad()
    def generate(
        self,
        *args: Any,
        em_signal_span_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        if em_signal_span_mask is not None:
            gate = build_prefix_latched_mask(em_signal_span_mask)
            with em_modality_context(gate):
                return self.qwen_model.generate(*args, **kwargs)
        return self.qwen_model.generate(*args, **kwargs)

    def forward_em_33slot_compat(
        self,
        input_ids: torch.Tensor,
        raw_iq: torch.Tensor,
        tokenizer: Any | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Run exact 33-slot v4.0-compatible EM forward pass returning logits `[B, L, V]`."""
        out = self._run_em_forward(
            input_ids=input_ids,
            raw_iq=raw_iq,
            tokenizer=tokenizer,
            slot_mode="v40_compat",
            use_cache=False,
            return_dict=True,
            **kwargs,
        )
        return out.logits

    @staticmethod
    def build_key_anchored_segments(
        tokenizer: Any,
        question: str,
        *,
        slot_mode: Literal["v40_compat", "v50_full"] = "v50_full",
        system_prompt: str = DEFAULT_V50_SYSTEM_PROMPT,
    ) -> list[list[int]]:
        if slot_mode == "v40_compat":
            template = V40_KEY_ANCHORED_IQ_TEMPLATE
            sentinels = V40_SLOT_SENTINELS
        else:
            template = V50_KEY_ANCHORED_IQ_TEMPLATE
            sentinels = V50_SLOT_SENTINELS

        user_msg = f"Observed RF baseband IQ capture:\n<iq_signal>\n{template}\n</iq_signal>\n{question}"
        if hasattr(tokenizer, "apply_chat_template"):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ]
            try:
                rendered = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            rendered = f"{system_prompt}\n{user_msg}\n"

        segs_txt: list[str] = []
        rem = rendered
        for s in sentinels:
            if s not in rem:
                raise RuntimeError(f"Missing sentinel {s} after prompt rendering")
            before, rem = rem.split(s, 1)
            segs_txt.append(before)
        segs_txt.append(rem)
        return [list(tokenizer.encode(t, add_special_tokens=False)) for t in segs_txt]

    def _assemble_interleaved_prompt_embeds(
        self,
        seg_ids: Sequence[Sequence[int]],
    ) -> tuple[torch.Tensor, list[int]]:
        num_slots = len(seg_ids) - 1
        embed = self.get_input_embeddings()
        dev = self._get_embed_device()
        model_dtype = self._get_embed_dtype()
        parts: list[torch.Tensor] = []
        slot_positions: list[int] = []
        cursor = 0
        for k in range(num_slots):
            ids_k = list(seg_ids[k])
            if ids_k:
                e_k = embed(torch.tensor([ids_k], dtype=torch.long, device=dev)).to(dtype=model_dtype)
                parts.append(e_k)
                cursor += len(ids_k)
            slot_positions.append(cursor)
            parts.append(self.virtual_slot_placeholders[k : k + 1].unsqueeze(0).to(device=dev, dtype=model_dtype))
            cursor += 1
        ids_last = list(seg_ids[num_slots])
        if ids_last:
            parts.append(embed(torch.tensor([ids_last], dtype=torch.long, device=dev)).to(dtype=model_dtype))
        return torch.cat(parts, dim=1), slot_positions

    def forward_em_training_step(
        self,
        iq_batch: torch.Tensor,
        seg_ids: Sequence[Sequence[int]],
        tgt_ids: Sequence[int],
        *,
        slot_mode: Literal["auto", "v40_compat", "v50_full"] = "auto",
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Differentiable single-sample EM training forward returning `(logits_sl [n_pred, V], telemetry)`."""
        embed = self.get_input_embeddings()
        dev = self._get_embed_device()
        model_dtype = self._get_embed_dtype()

        prompt_e, slot_positions = self._assemble_interleaved_prompt_embeds(seg_ids)
        prompt_len = int(prompt_e.shape[1])
        tgt_e = embed(torch.tensor([list(tgt_ids[:-1])], dtype=torch.long, device=dev)).to(dtype=model_dtype)
        full_e = torch.cat((prompt_e, tgt_e), dim=1)
        full_len = int(full_e.shape[1])

        slot_mask = torch.zeros((1, full_len), dtype=torch.bool, device=dev)
        slot_mask[0, slot_positions] = True
        lat_mask = build_prefix_latched_mask(slot_mask)
        attn_mask = torch.ones((1, full_len), dtype=torch.long, device=dev)
        pos_ids = torch.arange(full_len, dtype=torch.long, device=dev).unsqueeze(0)

        sess = NativeEMV50Session(
            em_active=True,
            raw_iq=iq_batch.to(device=dev),
            slot_span_mask=slot_mask,
            latched_mask=lat_mask,
            slot_mode=slot_mode,
            training_mode=True,
        )
        with em_modality_context(lat_mask), v50_em_session_context(sess):
            out = self.qwen_model(
                inputs_embeds=full_e,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                use_cache=False,
                return_dict=True,
            )
            telem = (self.l0_adapter._last_telemetry or [{}])[0]
        logits_sl = out.logits[0, prompt_len - 1 : prompt_len - 1 + len(tgt_ids), :].to(torch.float32)
        return logits_sl, telem

    @torch.no_grad()
    def generate_em_response(
        self,
        tokenizer: Any,
        iq_input: np.ndarray | torch.Tensor,
        question: str,
        *,
        slot_mode: Literal["auto", "v40_compat", "v50_full"] = "auto",
        system_prompt: str = DEFAULT_V50_SYSTEM_PROMPT,
        max_new_tokens: int = 64,
        stop_on_newline: bool = True,
    ) -> dict[str, Any]:
        """True 37-slot (or 33-slot) continuous-IQ greedy autoregressive neural decode through Qwen3.5-4B."""
        was_training = self.training
        self.eval()
        try:
            dev = self._get_embed_device()
            model_dtype = self._get_embed_dtype()
            embed = self.get_input_embeddings()

            bridge_zero = abs(float(self.l0_adapter.v50_bridge_gate.detach().item())) == 0.0
            eff_mode: Literal["v40_compat", "v50_full"] = (
                "v40_compat"
                if (slot_mode == "v40_compat" or (slot_mode == "auto" and bridge_zero))
                else "v50_full"
            )

            iq_t, _ = self.l0_adapter._normalize_complex_batch(iq_input, device=dev)
            l0_preview = self.l0_adapter.extract_slots_from_raw_iq(iq_t, slot_mode=eff_mode)
            cached_slots = l0_preview["slot_tokens"].detach()
            telem = (l0_preview.get("telemetry") or [{}])[0]

            seg_ids = self.build_key_anchored_segments(
                tokenizer, question, slot_mode=eff_mode, system_prompt=system_prompt
            )
            cur_emb, slot_positions = self._assemble_interleaved_prompt_embeds(seg_ids)

            stop_ids: set[int] = set()
            if getattr(tokenizer, "eos_token_id", None) is not None:
                stop_ids.add(int(tokenizer.eos_token_id))
            if hasattr(tokenizer, "convert_tokens_to_ids"):
                im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
                if isinstance(im_end, int) and im_end >= 0:
                    stop_ids.add(int(im_end))
            if stop_on_newline and hasattr(tokenizer, "encode"):
                nl_ids = tokenizer.encode("\n", add_special_tokens=False)
                if len(nl_ids) == 1:
                    stop_ids.add(int(nl_ids[0]))

            gen_ids: list[int] = []
            past_kv: Any = None
            prompt_len = int(cur_emb.shape[1])

            for step_i in range(max(1, int(max_new_tokens))):
                if step_i == 0 or past_kv is None:
                    seq_len = int(cur_emb.shape[1])
                    slot_mask = torch.zeros((1, seq_len), dtype=torch.bool, device=dev)
                    slot_mask[0, slot_positions] = True
                    lat_mask = build_prefix_latched_mask(slot_mask)
                    attn_mask = torch.ones((1, seq_len), dtype=torch.long, device=dev)
                    pos_ids = torch.arange(seq_len, dtype=torch.long, device=dev).unsqueeze(0)
                    sess = NativeEMV50Session(
                        em_active=True,
                        raw_iq=None,
                        precomputed_slot_tokens=cached_slots,
                        slot_span_mask=slot_mask,
                        latched_mask=lat_mask,
                        slot_mode=eff_mode,
                        training_mode=False,
                    )
                    with em_modality_context(lat_mask), v50_em_session_context(sess):
                        try:
                            out = self.qwen_model(
                                inputs_embeds=cur_emb,
                                attention_mask=attn_mask,
                                position_ids=pos_ids,
                                use_cache=True,
                                return_dict=True,
                            )
                            past_kv = getattr(out, "past_key_values", None)
                        except TypeError:
                            out = self.qwen_model(
                                inputs_embeds=cur_emb,
                                attention_mask=attn_mask,
                                position_ids=pos_ids,
                                use_cache=False,
                                return_dict=True,
                            )
                            past_kv = None
                else:
                    # Single-token incremental decode with prefix-latched EM LoRA active
                    total_len = prompt_len + len(gen_ids)
                    lat_mask_step = torch.ones((1, 1), dtype=torch.bool, device=dev)
                    attn_mask_step = torch.ones((1, total_len), dtype=torch.long, device=dev)
                    pos_ids_step = torch.tensor([[total_len - 1]], dtype=torch.long, device=dev)
                    tok_emb = embed(torch.tensor([[gen_ids[-1]]], dtype=torch.long, device=dev)).to(dtype=model_dtype)
                    # L0 slot overwrite not needed after prefill; only prefix-latched LoRA stays ON
                    with em_modality_context(lat_mask_step):
                        try:
                            out = self.qwen_model(
                                inputs_embeds=tok_emb,
                                attention_mask=attn_mask_step,
                                position_ids=pos_ids_step,
                                past_key_values=past_kv,
                                use_cache=True,
                                return_dict=True,
                            )
                            past_kv = getattr(out, "past_key_values", None)
                        except Exception:
                            # Fallback to full-sequence recompute if cache format incompatible
                            past_kv = None
                            all_gen_e = embed(torch.tensor([gen_ids], dtype=torch.long, device=dev)).to(dtype=model_dtype)
                            cur_emb = torch.cat((cur_emb[:, :prompt_len, :], all_gen_e), dim=1)
                            seq_len = int(cur_emb.shape[1])
                            slot_mask = torch.zeros((1, seq_len), dtype=torch.bool, device=dev)
                            slot_mask[0, slot_positions] = True
                            lat_mask = build_prefix_latched_mask(slot_mask)
                            attn_mask = torch.ones((1, seq_len), dtype=torch.long, device=dev)
                            pos_ids = torch.arange(seq_len, dtype=torch.long, device=dev).unsqueeze(0)
                            sess = NativeEMV50Session(
                                em_active=True,
                                raw_iq=None,
                                precomputed_slot_tokens=cached_slots,
                                slot_span_mask=slot_mask,
                                latched_mask=lat_mask,
                                slot_mode=eff_mode,
                                training_mode=False,
                            )
                            with em_modality_context(lat_mask), v50_em_session_context(sess):
                                out = self.qwen_model(
                                    inputs_embeds=cur_emb,
                                    attention_mask=attn_mask,
                                    position_ids=pos_ids,
                                    use_cache=False,
                                    return_dict=True,
                                )

                next_id = int(torch.argmax(out.logits[0, -1, :].float()).item())
                if next_id in stop_ids:
                    break
                gen_ids.append(next_id)
                if past_kv is None:
                    tok_e = embed(torch.tensor([[next_id]], dtype=torch.long, device=dev)).to(dtype=model_dtype)
                    cur_emb = torch.cat((cur_emb, tok_e), dim=1)
                if len(gen_ids) >= 10 and hasattr(tokenizer, "decode"):
                    cur_txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
                    if "{" in cur_txt and "}" in cur_txt and cur_txt.count("{") <= cur_txt.count("}"):
                        s_i = cur_txt.find("{")
                        e_i = cur_txt.rfind("}")
                        if 0 <= s_i < e_i:
                            try:
                                if isinstance(json.loads(cur_txt[s_i : e_i + 1]), dict):
                                    break
                            except Exception:
                                pass

            ans_txt = (
                tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                if hasattr(tokenizer, "decode")
                else ""
            )
            parsed_json: dict[str, Any] | None = None
            if ans_txt:
                s_idx = ans_txt.find("{")
                e_idx = ans_txt.rfind("}")
                if 0 <= s_idx < e_idx:
                    try:
                        cand = json.loads(ans_txt[s_idx : e_idx + 1])
                        if isinstance(cand, dict):
                            parsed_json = cand
                    except Exception:
                        parsed_json = None
            return {
                "answer": ans_txt,
                "parsed_json": parsed_json,
                "generated_tokens": len(gen_ids),
                "slot_mode": eff_mode,
                "telemetry": telem,
            }
        finally:
            if was_training:
                self.train()

    # ------------------------------------------------------------------
    # v4.0 -> v5.0 Hot-Start & Persistence
    # ------------------------------------------------------------------

    def load_from_v40_checkpoint(
        self,
        v40_source: str | Path | Mapping[str, torch.Tensor],
        *,
        verify_sha256: bool = True,
        strict_shapes: bool = True,
    ) -> dict[str, Any]:
        """Load a `v4.0` checkpoint (`em_native_v40.safetensors` + `conformal_calibrator_v40.json`) 1:1 with zero-init v5.0 bridges."""
        src_dir: Path | None = None
        v40_cfg: dict[str, Any] = {}
        if isinstance(v40_source, Mapping):
            v40_sd = dict(v40_source)
        else:
            p = Path(v40_source)
            if p.is_dir():
                src_dir = p
                for cfg_name in ("em_native_v40_config.json", "config.json"):
                    cp = p / cfg_name
                    if cp.is_file():
                        v40_cfg = json.loads(cp.read_text(encoding="utf-8"))
                        break
                w_fname = str(v40_cfg.get("em_native_weights_filename", "em_native_v40.safetensors")).strip()
                wpath = p / w_fname
                if not wpath.is_file():
                    wpath = p / "em_native_v40.safetensors"
            else:
                wpath = p
                src_dir = p.parent
            if not wpath.is_file():
                raise FileNotFoundError(f"v4.0 weights file not found: {wpath}")
            if wpath.suffix == ".safetensors" and _HAS_SAFETENSORS:
                v40_sd = safetensors_load_file(str(wpath), device="cpu")
            else:
                v40_sd = torch.load(wpath, map_location="cpu", weights_only=True)

        exp_sha = str(v40_cfg.get("em_native_weights_sha256", "") or "").strip()
        got_sha = hash_adapter_state_dict(v40_sd)
        if verify_sha256 and exp_sha and got_sha != exp_sha:
            raise ValueError(f"v4.0 weights SHA-256 mismatch: expected {exp_sha}, got {got_sha}")

        dev = self._get_embed_device()
        l0_ad = self.get_l0_adapter()
        transferred_count = 0

        # 1. virtual_slot_placeholders[:33] <- v40, [33:] <- 0.0
        if "virtual_slot_placeholders" in v40_sd:
            src_vp = v40_sd["virtual_slot_placeholders"].to(device=dev, dtype=torch.float32)
            if src_vp.shape[0] != V40_NUM_SLOTS or src_vp.shape[1] != self.virtual_slot_placeholders.shape[1]:
                raise ValueError(
                    f"virtual_slot_placeholders shape mismatch: ckpt={tuple(src_vp.shape)} vs expected=(33, {self.virtual_slot_placeholders.shape[1]})"
                )
            with torch.no_grad():
                self.virtual_slot_placeholders.data[:V40_NUM_SLOTS, :].copy_(src_vp)
                self.virtual_slot_placeholders.data[V40_NUM_SLOTS:, :].zero_()
            transferred_count += 1

        # 2. l0_adapter.* 1:1 copy
        l0_target = l0_ad.state_dict()
        l0_sub: dict[str, torch.Tensor] = {}
        for k, v in v40_sd.items():
            if not k.startswith("l0_adapter."):
                continue
            sub_k = k[len("l0_adapter.") :]
            if strict_shapes and sub_k in l0_target and tuple(l0_target[sub_k].shape) != tuple(v.shape):
                raise ValueError(
                    f"Shape mismatch on {k}: model={tuple(l0_target[sub_k].shape)} vs ckpt={tuple(v.shape)}"
                )
            if sub_k in l0_target:
                l0_sub[sub_k] = v.to(device=l0_ad.env_to_g.weight.device, dtype=l0_target[sub_k].dtype)
                transferred_count += 1
        l0_ad.load_state_dict(l0_sub, strict=False)

        # 3. Zero-init v5.0 bridges explicitly
        zero_keys = l0_ad.zero_v50_bridges_()
        with torch.no_grad():
            self.virtual_slot_placeholders.data[V40_NUM_SLOTS:, :].zero_()
        zero_keys.append("virtual_slot_placeholders[33:,:]")

        # 4. LoRA weights with suffix normalization + out-of-range layer tracking
        lora_sub = {k[len("lora.") :]: v for k, v in v40_sd.items() if k.startswith("lora.")}
        lora_res = load_em_adapter_state_dict(self.qwen_model, lora_sub, strict=strict_shapes)
        transferred_count += int(lora_res["loaded_tensors"])

        # 5. Optional conformal_calibrator_v40.json -> 3-level AGY-1 uplift
        conformal_upgraded = False
        if src_dir is not None:
            cal_fname = str(v40_cfg.get("em_conformal_calibrator_filename", "") or "").strip()
            cal_path = (src_dir / cal_fname) if cal_fname else (src_dir / "conformal_calibrator_v40.json")
            if cal_path.is_file():
                cal_bytes = cal_path.read_bytes()
                exp_cal_sha = str(v40_cfg.get("em_conformal_calibrator_sha256", "") or "").strip()
                if verify_sha256 and exp_cal_sha:
                    got_cal_sha = hashlib.sha256(cal_bytes).hexdigest()
                    if got_cal_sha != exp_cal_sha:
                        raise ValueError(
                            f"v4.0 conformal calibrator SHA-256 mismatch: expected {exp_cal_sha}, got {got_cal_sha}"
                        )
                cal_state = json.loads(cal_bytes.decode("utf-8"))
                self.attach_conformal_calibrator(HierarchicalMondrianCalibrator.from_state_dict(cal_state))
                conformal_upgraded = True

        stiefel_err = float(l0_ad.stiefel_pair.composite_gram_error())
        if stiefel_err >= 1e-6:
            raise RuntimeError(f"Post v4.0 hot-start Stiefel error {stiefel_err:.3e} >= 1e-6")

        return {
            "weights_sha256": got_sha,
            "transferred_tensors": transferred_count,
            "l0_loaded_tensors": len(l0_sub),
            "lora_loaded_tensors": int(lora_res["loaded_tensors"]),
            "skipped_out_of_range_lora_layers": list(lora_res["skipped_layers"]),
            "zero_init_bridge_keys": zero_keys,
            "stiefel_composite_gram_error": stiefel_err,
            "conformal_upgraded": conformal_upgraded,
        }

    def export_native_state_dict(self) -> dict[str, torch.Tensor]:
        sd: dict[str, torch.Tensor] = {
            "virtual_slot_placeholders": self.virtual_slot_placeholders.detach().cpu().to(torch.float32).contiguous()
        }
        for name, t in self.l0_adapter.state_dict().items():
            sd[f"l0_adapter.{name}"] = t.detach().cpu().to(torch.float32).contiguous()
        for k, v in extract_em_adapter_state_dict(self.qwen_model).items():
            sd[f"lora.{k}"] = v.detach().cpu().to(torch.float32).contiguous()
        for name, t in self.gdn_v50.state_dict().items():
            sd[f"gdn_v50.{name}"] = t.detach().cpu().to(torch.float32).contiguous()
        for name, t in self.separator.state_dict().items():
            sd[f"separator.{name}"] = t.detach().cpu().to(torch.float32).contiguous()
        for name, t in self.text_gate.state_dict().items():
            sd[f"text_gate.{name}"] = t.detach().cpu().to(torch.float32).contiguous()
        return sd

    def load_native_state_dict(self, sd: Mapping[str, torch.Tensor], *, strict: bool = False) -> None:
        dev = self._get_embed_device()
        if "virtual_slot_placeholders" in sd:
            src_vp = sd["virtual_slot_placeholders"].to(device=dev, dtype=torch.float32)
            with torch.no_grad():
                n_copy = min(src_vp.shape[0], self.virtual_slot_placeholders.shape[0])
                self.virtual_slot_placeholders.data[:n_copy].copy_(src_vp[:n_copy])
                if n_copy < self.virtual_slot_placeholders.shape[0]:
                    self.virtual_slot_placeholders.data[n_copy:].zero_()

        l0_sub = {k[len("l0_adapter.") :]: v for k, v in sd.items() if k.startswith("l0_adapter.")}
        if l0_sub:
            self.l0_adapter.load_state_dict(l0_sub, strict=strict)

        lora_sub = {k[len("lora.") :]: v for k, v in sd.items() if k.startswith("lora.")}
        if lora_sub:
            load_em_adapter_state_dict(self.qwen_model, lora_sub, strict=strict)

        for prefix, mod in (("gdn_v50.", self.gdn_v50), ("separator.", self.separator), ("text_gate.", self.text_gate)):
            sub = {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}
            if sub:
                mod.load_state_dict(sub, strict=False)

    def save_em_native(self, save_directory: str | Path) -> dict[str, Any]:
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        sd = self.export_native_state_dict()
        sha = hash_adapter_state_dict(sd)
        fname = self.config.em_native_weights_filename or "em_native_v50.safetensors"
        wpath = out_dir / fname
        if _HAS_SAFETENSORS and fname.endswith(".safetensors"):
            safetensors_save_file(sd, str(wpath))
        else:
            if fname.endswith(".safetensors"):
                fname = fname[: -len(".safetensors")] + ".pt"
                wpath = out_dir / fname
            torch.save(sd, wpath)

        cal_fname = ""
        cal_sha = ""
        if self.conformal_calibrator is not None:
            cal_fname = "conformal_calibrator_v50.json"
            cal_bytes = (json.dumps(self.conformal_calibrator.to_state_dict(), indent=2) + "\n").encode("utf-8")
            (out_dir / cal_fname).write_bytes(cal_bytes)
            cal_sha = hashlib.sha256(cal_bytes).hexdigest()

        self.config.em_native_weights_filename = fname
        self.config.em_native_weights_sha256 = sha
        self.config.em_conformal_calibrator_filename = cal_fname
        self.config.em_conformal_calibrator_sha256 = cal_sha
        self.config.auto_map = {
            "AutoConfig": "modeling_qwen3_5_em_native_v50.Qwen3_5EMNativeV5Config",
            "AutoModelForCausalLM": "modeling_qwen3_5_em_native_v50.Qwen3_5EMNativeV5ForCausalLM",
        }
        self.config.save_pretrained(out_dir)
        return {
            "save_dir": str(out_dir),
            "weights_file": fname,
            "sha256": sha,
            "conformal_file": cal_fname,
            "conformal_sha256": cal_sha,
            "num_tensors": len(sd),
            "total_params": sum(int(t.numel()) for t in sd.values()),
        }

    @classmethod
    def from_em_pretrained(
        cls,
        pretrained_dir: str | Path,
        *,
        base_model: nn.Module | None = None,
        verify_sha256: bool = True,
        torch_dtype: torch.dtype | str | None = None,
        device_map: Any = None,
        local_files_only: bool = False,
        **kwargs: Any,
    ) -> "Qwen3_5EMNativeV5ForCausalLM":
        pdir = Path(pretrained_dir)
        fit_ref = bool(kwargs.pop("fit_reference_buffers", False))
        cfg_raw = json.loads((pdir / "config.json").read_text(encoding="utf-8"))
        if str(cfg_raw.get("model_type", "")) == "qwen3_5_em_native_v40":
            cfg = Qwen3_5EMNativeV5Config.from_v40_config_dict(cfg_raw)
        else:
            cfg_kw: dict[str, Any] = {"local_files_only": local_files_only}
            for k in ("cache_dir", "token", "proxies", "force_download", "revision"):
                if kwargs.get(k) is not None:
                    cfg_kw[k] = kwargs[k]
            cfg = Qwen3_5EMNativeV5Config.from_pretrained(pdir, **cfg_kw)

        if base_model is None and cfg.base_text_config is None:
            load_kw: dict[str, Any] = {
                "revision": cfg.base_model_revision or None,
                "trust_remote_code": True,
                "local_files_only": local_files_only,
            }
            if torch_dtype is not None:
                load_kw["torch_dtype"] = torch_dtype
            if device_map is not None:
                load_kw["device_map"] = device_map
            base_model = AutoModelForCausalLM.from_pretrained(cfg.base_model_name_or_path, **load_kw)

        model = cls(cfg, base_model=base_model, fit_reference_buffers=fit_ref)
        if str(cfg_raw.get("model_type", "")) == "qwen3_5_em_native_v40":
            model.load_from_v40_checkpoint(pdir, verify_sha256=verify_sha256, strict_shapes=False)
            return model

        wpath = pdir / cfg.em_native_weights_filename
        if not wpath.is_file():
            raise FileNotFoundError(f"v5.0 native weights file not found: {wpath}")
        if wpath.suffix == ".safetensors" and _HAS_SAFETENSORS:
            sd = safetensors_load_file(str(wpath), device="cpu")
        else:
            sd = torch.load(wpath, map_location="cpu", weights_only=True)
        if verify_sha256 and cfg.em_native_weights_sha256:
            got = hash_adapter_state_dict(sd)
            if got != cfg.em_native_weights_sha256:
                raise ValueError(f"v5.0 SHA-256 mismatch: expected {cfg.em_native_weights_sha256}, got {got}")
        model.load_native_state_dict(sd, strict=False)

        cal_fname = str(getattr(cfg, "em_conformal_calibrator_filename", "") or "").strip()
        if cal_fname:
            cal_path = pdir / cal_fname
            if not cal_path.is_file():
                raise FileNotFoundError(f"Configured conformal calibrator file not found: {cal_path}")
            cal_bytes = cal_path.read_bytes()
            exp_cal_sha = str(getattr(cfg, "em_conformal_calibrator_sha256", "") or "").strip()
            if verify_sha256 and exp_cal_sha:
                got_cal_sha = hashlib.sha256(cal_bytes).hexdigest()
                if got_cal_sha != exp_cal_sha:
                    raise ValueError(
                        f"v5.0 conformal calibrator SHA-256 mismatch: expected {exp_cal_sha}, got {got_cal_sha}"
                    )
            cal_state = json.loads(cal_bytes.decode("utf-8"))
            model.attach_conformal_calibrator(HierarchicalMondrianCalibrator.from_state_dict(cal_state))
        return model

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path | None,
        *model_args: Any,
        **kwargs: Any,
    ) -> "Qwen3_5EMNativeV5ForCausalLM":
        if pretrained_model_name_or_path is not None and not _IN_FROM_EM_PRETRAINED.get():
            local_only = bool(kwargs.get("local_files_only", False))
            resolved_dir: Path | None = None
            p_cand = Path(str(pretrained_model_name_or_path))
            if p_cand.is_dir() and (p_cand / "config.json").is_file():
                resolved_dir = p_cand
            else:
                try:
                    from huggingface_hub import snapshot_download

                    snap_kw: dict[str, Any] = {
                        "revision": kwargs.get("revision"),
                        "local_files_only": local_only,
                    }
                    for k in ("cache_dir", "token", "proxies", "force_download"):
                        if kwargs.get(k) is not None:
                            snap_kw[k] = kwargs[k]
                    snap_p = Path(snapshot_download(str(pretrained_model_name_or_path), **snap_kw))
                    if snap_p.is_dir() and (snap_p / "config.json").is_file():
                        resolved_dir = snap_p
                except Exception:
                    resolved_dir = None

            if resolved_dir is not None:
                try:
                    cfg_j = json.loads((resolved_dir / "config.json").read_text(encoding="utf-8"))
                except Exception:
                    cfg_j = {}
                w_fn = str(cfg_j.get("em_native_weights_filename", "") or "").strip()
                if w_fn and (resolved_dir / w_fn).is_file():
                    em_kwargs = dict(kwargs)
                    verify_sha256 = bool(em_kwargs.pop("verify_sha256", True))
                    torch_dtype = em_kwargs.pop("torch_dtype", None)
                    if torch_dtype is None:
                        torch_dtype = em_kwargs.pop("dtype", None)
                    else:
                        em_kwargs.pop("dtype", None)
                    device_map = em_kwargs.pop("device_map", None)
                    local_files_only = bool(em_kwargs.pop("local_files_only", False))
                    base_model = em_kwargs.pop("base_model", None)
                    tok = _IN_FROM_EM_PRETRAINED.set(True)
                    try:
                        return cls.from_em_pretrained(
                            resolved_dir,
                            base_model=base_model,
                            verify_sha256=verify_sha256,
                            torch_dtype=torch_dtype,
                            device_map=device_map,
                            local_files_only=local_files_only,
                            **em_kwargs,
                        )
                    finally:
                        _IN_FROM_EM_PRETRAINED.reset(tok)

        return super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Unified Open-Spectrum `analyze_iq()` (Prompt-Blind & Bilingual)
    # ------------------------------------------------------------------

    def _classify_single_stream(
        self,
        iq_stream: np.ndarray,
        *,
        sample_rate_hz: float | None,
        l0_override: DeconfoundedL0Result | None = None,
        l0_features_override: np.ndarray | None = None,
        gdn_meta: Mapping[str, Any] | None = None,
        ood_threshold_override: float | None = None,
    ) -> dict[str, Any]:
        l0_res = l0_override if l0_override is not None else self.l0_frontend.extract(iq_stream, sample_rate_hz=sample_rate_hz)
        feats_use = l0_features_override if l0_features_override is not None else l0_res.features
        profile = _build_physical_attribute_profile(
            l0_res, sample_rate_hz=sample_rate_hz, gdn_summary_meta=gdn_meta
        )
        is_noise, abst_reason = _is_pure_noise_or_no_info(iq_stream, l0_res)
        if is_noise:
            return {
                "decision_state": "ABSTAIN_NO_INFO",
                "protocol_hierarchy": None,
                "physical_attribute_profile": profile,
                "confidence": 0.0,
                "abstention_reason": abst_reason,
                "ood_distance": float("inf"),
                "l0_result": l0_res,
            }

        sc = self._get_ref_bank().score(feats_use)
        best_dist = float(sc["best_distance"])
        best_proto = str(sc["best_protocol"])
        eff_thresh = float(ood_threshold_override) if ood_threshold_override is not None else self.ood_distance_threshold

        if best_dist > eff_thresh:
            return {
                "decision_state": "UNKNOWN_NOVEL_EMITTER",
                "protocol_hierarchy": None,
                "physical_attribute_profile": profile,
                "confidence": float(np.clip(1.0 - math.exp(-(best_dist - eff_thresh)), 0.50, 0.98)),
                "abstention_reason": "OOD_NOVEL_PHYSICAL_PROFILE",
                "ood_distance": best_dist,
                "l0_result": l0_res,
            }

        return {
            "decision_state": "KNOWN_PROTOCOL",
            "protocol_hierarchy": _protocol_to_hierarchy_dict(best_proto),
            "physical_attribute_profile": profile,
            "confidence": float(sc["calibrated_confidence"]),
            "abstention_reason": None,
            "ood_distance": best_dist,
            "l0_result": l0_res,
        }

    def analyze_iq(
        self,
        iq_input: Any = None,
        *,
        tokenizer: Any | None = None,
        query: str | None = None,
        question: str | None = None,
        iq_source: Any | None = None,
        language: LanguageMode = "bilingual",
        control_mode: ControlModeV5 = "full",
        mode: ControlModeV5 | None = None,
        sample_rate_hz: float | None = None,
        center_freq_hz: float | None = None,
        delta_step: float | None = None,
        int16_scale: float | None = None,
        enable_cochannel_separation: bool = True,
        enable_adaptive_reread: bool = True,
        max_new_tokens: int = 96,
        chunk_size: int = 4096,
        slot_mode: Literal["auto", "v40_compat", "v50_full"] = "auto",
        use_neural_lm: bool = True,
        audit_plain_text_bypass: bool = False,
    ) -> dict[str, Any]:
        """Prompt-blind, hardware-deconfounded open-spectrum IQ diagnostic API (`em_native_v5.0`).

        Strict topological order:
          (1) Load/Normalize IQ (zero-leak allowlist + fail-closed SHA-512)
          (2) Single-Pass GDN & Deconfounded L0 + UMT-1 HardAbstainGuard
          (3) R304-L2 AdaptiveRereadController.assess_and_reread(...) (strictly prompt-blind!)
          (4) Seal prompt-blind `sealed_frontend_sha256`
          (5) Co-channel & AGY-1 3-Level Conformal decisions
          (6) Host LM bit-exact bypass audit & bilingual output + JSON validation
        """
        # Backward-compat argument resolution for both AGY-3 & v4.0 signatures
        if iq_source is not None and iq_input is not None and hasattr(iq_input, "encode"):
            tokenizer = iq_input
            iq_input = iq_source
        elif iq_input is None and iq_source is not None:
            iq_input = iq_source
        eff_query = query if query is not None else question
        eff_mode: ControlModeV5 = mode if mode is not None else control_mode

        if eff_mode not in ("full", "power_only", "null"):
            raise ValueError(f"Unsupported control_mode={eff_mode!r}; expected 'full', 'power_only', or 'null'")
        if language not in ("bilingual", "zh", "en"):
            raise ValueError(f"Unsupported language={language!r}")

        # (0) Sync any trained PyTorch weights (gdn_v50, separator.torch_sep, text_gate) into inference path
        self._sync_v50_trained_weights_to_inference()

        # (1) Load/Normalize IQ
        iq_arr, meta = load_iq_input(
            iq_input,
            sample_rate_hz=sample_rate_hz,
            center_freq_hz=center_freq_hz,
            int16_scale=int16_scale,
        )
        eff_fs = meta["sample_rate_hz"]
        eff_delta = float(delta_step) if delta_step is not None else meta.get("inferred_delta_step")
        if eff_delta is not None:
            _ = certify_quantization_cumulant_bounds(iq_arr, delta_step=eff_delta)

        # Control mode transforms BEFORE physical frontends
        if eff_mode == "null":
            iq_work = np.zeros_like(iq_arr)
        elif eff_mode == "power_only":
            iq_work = np.abs(iq_arr).astype(np.complex64)
        else:
            iq_work = iq_arr

        # (2) Single-Pass GDN & Deconfounded L0 (strictly prompt-blind)
        # Note: for zero-information control modes (`null` / `power_only` / all-zero input),
        # GDN output is mathematically zero or gated off by UMT-1 HardAbstainGuard -> skip redundant O(N) pass.
        _has_nonzero_iq = bool(
            iq_work.size > 0
            and eff_mode == "full"
            and float(np.max(iq_work.real * iq_work.real + iq_work.imag * iq_work.imag)) > 1e-24
        )
        if _has_nonzero_iq:
            emb_dev = self._get_embed_device()
            if emb_dev.type == "cuda" and iq_work.size <= 32768:
                with torch.no_grad():
                    iq_gdn_t = torch.from_numpy(np.ascontiguousarray(iq_work, dtype=np.complex64)).unsqueeze(0).to(emb_dev)
                    gdn_t_out = self.gdn_v50(iq_gdn_t, sample_rate_hz=eff_fs, iq_present=True)
                    gdn_summary = gdn_t_out["summary"][0].detach().cpu().numpy().astype(np.float64)
                    u_last = gdn_t_out["u_hat"][0, -1].detach().cpu().item()
                    tracked_cfo = float(np.angle(u_last)) if abs(u_last) > 1e-12 else 0.0
                gdn_meta = {
                    "samples_processed": int(iq_work.size),
                    "state_bytes": int(self.gdn_np.init_state().state_bytes()),
                    "num_layers": int(self.gdn_np.config.num_layers),
                    "tracked_cfo_rad": round(tracked_cfo, 6),
                    "summary_l2_norm": round(float(np.linalg.norm(gdn_summary)), 5),
                }
            else:
                chunks = [iq_work[i : i + chunk_size] for i in range(0, iq_work.size, chunk_size)]
                gdn_out = self.gdn_np.forward_stream(
                    chunks,
                    sample_rate_hz=eff_fs,
                    return_sequences=False,
                )
                gdn_state = gdn_out["state"]
                gdn_summary = np.asarray(gdn_out["summary"], dtype=np.float64)
                gdn_meta = {
                    "samples_processed": int(gdn_out["samples_processed"]),
                    "state_bytes": int(gdn_out["peak_state_bytes"]),
                    "num_layers": int(self.gdn_np.config.num_layers),
                    "tracked_cfo_rad": round(self.gdn_np.estimate_cfo_rad_per_sample(gdn_state), 6),
                    "summary_l2_norm": round(float(np.linalg.norm(gdn_summary)), 5),
                }
        else:
            gdn_summary = np.zeros((2 * self.gdn_np.out_inv_dim,), dtype=np.float64)
            gdn_meta = {
                "samples_processed": 0,
                "state_bytes": int(self.gdn_np.init_state().state_bytes()),
                "num_layers": int(self.gdn_np.config.num_layers),
                "tracked_cfo_rad": 0.0,
                "summary_l2_norm": 0.0,
            }

        l0_main = self.l0_frontend.extract(iq_work, sample_rate_hz=eff_fs)
        vg_dec: ValidGateDecision = self._valid_gate.guard(
            iq_work,
            control_mode=eff_mode,
            l0_result=l0_main,
            phase_erased=(eff_mode == "power_only"),
        )

        # Optional prompt-blind pre-reread separator & conformal p-values for slack assessment
        sep_res_pre: CochannelSeparationResult | None = None
        sep_diag_pre: dict[str, Any] | None = None
        if eff_mode == "full" and vg_dec.decision == "VALID" and enable_cochannel_separation and iq_work.size >= 256:
            sep_res_pre = self.separator.separate(iq_work)
            sep_diag_pre = {
                "status": sep_res_pre.status,
                "identifiability_confidence": float(sep_res_pre.identifiability_confidence),
                "mechanism": sep_res_pre.mechanism,
                **sep_res_pre.diagnostics,
            }

        conf_pvals_pre: dict[str, float] | None = None
        need_116d = (
            self.conformal_calibrator is not None
            and getattr(self.conformal_calibrator, "scorer_mode", "") == "v40_mahalanobis_116d"
            and getattr(self.conformal_calibrator, "_feat_scorer", None) is None
        )
        v40_116d_vec: np.ndarray | None = (
            self.l0_adapter.compute_v40_116d_features(iq_work, delta_step=eff_delta)
            if (need_116d and eff_mode == "full" and vg_dec.decision == "VALID")
            else None
        )
        if eff_mode == "full" and vg_dec.decision == "VALID" and self.conformal_calibrator is not None:
            if v40_116d_vec is not None:
                pre_conf = self.conformal_calibrator.evaluate_from_features(
                    l0_main.features,
                    gdn_summary=gdn_summary,
                    features_116d=v40_116d_vec,
                )
            else:
                pre_conf = self.conformal_calibrator.evaluate_from_features(l0_main.features, gdn_summary=gdn_summary)
            p_sup = pre_conf.get("audit_metadata", {}).get("p_super")
            if isinstance(p_sup, dict):
                conf_pvals_pre = {str(k): float(v) for k, v in p_sup.items()}

        # (3) R304-L2 Adaptive Active Re-Read (strictly prompt-blind!)
        if enable_adaptive_reread and eff_mode == "full" and vg_dec.decision == "VALID":
            reread_dec: RereadDecision = self.reread_controller.assess_and_reread(
                iq_work,
                sample_rate_hz=float(eff_fs) if eff_fs else 1.0,
                single_pass_summary=gdn_summary,
                l0_result=l0_main,
                conformal_pvalues=conf_pvals_pre,
                sep_diagnostics=sep_diag_pre,
                l0_frontend=self.l0_frontend,
                gdn_op=self.gdn_np,
                separator=self.separator.np_sep,
            )
        else:
            reread_dec = RereadDecision(
                reread_triggered=False,
                trigger_reason="SINGLE_PASS_CONFIDENT",
                slack_epsilon=float(self.reread_controller.config.slack_epsilon),
                observed_uncertainty=0.0,
                reread_budget_k=0,
                selected_windows=(),
                reread_passes=0,
                reread_samples_ratio=0.0,
                refined_features=None,
            )

        if reread_dec.reread_triggered and isinstance(reread_dec.refined_features, dict):
            fused_gdn_summary = np.asarray(reread_dec.refined_features["gdn_summary"], dtype=np.float64)
            refined_snr_db = float(reread_dec.refined_features.get("refined_snr_db", -999.0))
            if (
                reread_dec.trigger_reason == "TRANSIENT_BURST_CONCENTRATION"
                or refined_snr_db > float(l0_main.estimated_snr_db) + 1.5
            ):
                fused_l0_features = np.asarray(reread_dec.refined_features["l0_features"], dtype=np.float64)
            else:
                fused_l0_features = np.asarray(l0_main.features, dtype=np.float64)
        else:
            fused_l0_features = np.asarray(l0_main.features, dtype=np.float64)
            fused_gdn_summary = np.asarray(gdn_summary, dtype=np.float64)

        # (4) Seal prompt-blind physical frontend hash BEFORE touching `eff_query` or `language`!
        win_bytes = json.dumps([list(w) for w in reread_dec.selected_windows]).encode("utf-8")
        seal_payload = (
            str(meta["input_sha256"]).encode("utf-8")
            + fused_l0_features.tobytes()
            + fused_gdn_summary.tobytes()
            + eff_mode.encode("utf-8")
            + win_bytes
        )
        sealed_frontend_sha256 = hashlib.sha256(seal_payload).hexdigest()
        meta["sealed_frontend_sha256"] = sealed_frontend_sha256

        # (5) Co-Channel, UMT-1, and AGY-1 3-Level Conformal Decisions
        primary = self._classify_single_stream(
            iq_work,
            sample_rate_hz=eff_fs,
            l0_override=l0_main,
            l0_features_override=fused_l0_features,
            gdn_meta=gdn_meta,
        )
        decision_state: DecisionState = primary["decision_state"]
        protocol_hierarchy: dict[str, Any] | None = primary["protocol_hierarchy"]
        confidence: float = float(primary["confidence"])
        abstention_reason: str | None = primary["abstention_reason"]
        ood_distance: float = float(primary["ood_distance"])
        conformal_hierarchy: dict[str, Any] | None = None
        neural_decode: dict[str, Any] | None = None

        if eff_mode == "null":
            decision_state = "ABSTAIN_NO_INFO"
            protocol_hierarchy = None
            confidence = 0.0
            abstention_reason = vg_dec.abstention_reason or "NULL_68_ZERO_INFORMATION_CONTROL"
            cochannel_block: dict[str, Any] = {
                "cochannel_detected": False,
                "separation_status": "NO_SIGNAL",
                "identifiability_confidence": 0.0,
                "separation_mechanism": "NO_SIGNAL",
                "emitter_slots": [],
            }
        elif eff_mode == "power_only" or vg_dec.is_phase_erased:
            decision_state = "ABSTAIN_NO_INFO"
            protocol_hierarchy = None
            confidence = 0.0
            abstention_reason = "PHASE_STRIPPED_POWER_ONLY_CONTROL"
            cochannel_block = {
                "cochannel_detected": False,
                "separation_status": "OVERLAP_UNRESOLVED",
                "identifiability_confidence": 0.0,
                "separation_mechanism": "POWER_ONLY_PHASE_ERASED",
                "emitter_slots": [],
            }
        elif vg_dec.decision == "ABSTAIN_NO_INFO" or (
            self.conformal_calibrator is None and decision_state == "ABSTAIN_NO_INFO"
        ):
            decision_state = "ABSTAIN_NO_INFO"
            protocol_hierarchy = None
            confidence = 0.0
            abstention_reason = abstention_reason or vg_dec.abstention_reason
            cochannel_block = {
                "cochannel_detected": False,
                "separation_status": "NO_SIGNAL",
                "identifiability_confidence": 0.0,
                "separation_mechanism": "NO_SIGNAL",
                "emitter_slots": [],
            }
        else:
            # Valid full complex IQ capture
            sep_res = sep_res_pre
            if sep_res is None and enable_cochannel_separation and iq_work.size >= 256:
                sep_res = self.separator.separate(iq_work)

            # Evaluate AGY-1 3-Level Conformal Hierarchy FIRST so known single-emitter captures
            # are not falsely downgraded to MULTI_EMITTER_COCHANNEL by the 8-proto synthetic ref bank.
            pre_conf_single_known = False
            if self.conformal_calibrator is not None:
                phys_vec = np.array(
                    [
                        math.log10(max(10.0, l0_main.occupied_bw_fraction * float(eff_fs or 1e6))),
                        math.log10(max(1.0, float(l0_main.estimated_cyclic_rate_norm or 0.1) * float(eff_fs or 1e6))),
                        float(np.clip(abs(l0_main.feature_map.get("sym_c42_norm", 1.0)) * 2.0, 0.0, 12.0)),
                        float(np.clip(l0_main.feature_map.get("scf_nonconj_mean", 0.5), 0.0, 1.0)),
                        0.9,
                        float(np.clip(l0_main.estimated_snr_db, -30.0, 60.0)),
                    ],
                    dtype=np.float64,
                )
                if v40_116d_vec is not None:
                    conformal_hierarchy = self.conformal_calibrator.evaluate_from_features(
                        fused_l0_features,
                        gdn_summary=fused_gdn_summary,
                        features_116d=v40_116d_vec,
                        phys_pred=phys_vec,
                    )
                else:
                    conformal_hierarchy = self.conformal_calibrator.evaluate_from_features(
                        fused_l0_features,
                        gdn_summary=fused_gdn_summary,
                        phys_pred=phys_vec,
                    )
                _sf_pre = list(conformal_hierarchy.get("super_family_set", []))
                _am_pre = (
                    conformal_hierarchy.get("audit_metadata", {})
                    if isinstance(conformal_hierarchy.get("audit_metadata"), dict)
                    else {}
                )
                _s_sup_pre = _am_pre.get("s_super", {}) if isinstance(_am_pre.get("s_super"), dict) else {}
                _p_sup_pre = _am_pre.get("p_super", {}) if isinstance(_am_pre.get("p_super"), dict) else {}
                if _sf_pre:
                    if _s_sup_pre:
                        _sf_ranked = sorted(_sf_pre, key=lambda k: float(_s_sup_pre.get(k, 1e18)))
                    elif _p_sup_pre:
                        _sf_ranked = sorted(_sf_pre, key=lambda k: float(_p_sup_pre.get(k, -1.0)), reverse=True)
                    else:
                        _sf_ranked = _sf_pre
                    if _sf_ranked[0] != "MULTI_EMITTER":
                        pre_conf_single_known = True

            # Optional 37-Slot Qwen3.5-4B Neural Decoding on real host LM (skip on tiny CPU mock)
            neural_decode: dict[str, Any] | None = None
            neural_sf: str | None = None
            neural_proto: str | None = None
            neural_state: str | None = None
            if (
                use_neural_lm
                and tokenizer is not None
                and self.hidden_size >= 512
                and int(max_new_tokens) >= 16
            ):
                neural_q = (
                    eff_query
                    if eff_query
                    else "Analyze the baseband complex I/Q signal and report its modulation super-family and decision state as compact JSON."
                )
                neural_decode = self.generate_em_response(
                    tokenizer,
                    iq_work,
                    neural_q,
                    slot_mode=slot_mode,
                    max_new_tokens=int(max_new_tokens),
                    stop_on_newline=True,
                )
                pj = neural_decode.get("parsed_json")
                if isinstance(pj, dict):
                    raw_sf = str(pj.get("super_family") or "").strip().upper()
                    if raw_sf in CANONICAL_SUPERFAMILIES:
                        neural_sf = raw_sf
                    raw_pr = str(pj.get("protocol") or "").strip().upper()
                    if raw_pr and raw_pr not in ("NONE", "NULL", "UNKNOWN", "UNKNOWN_OOD"):
                        neural_proto = raw_pr
                    raw_st = str(pj.get("decision_state") or "").strip().upper()
                    if raw_st in ("KNOWN_PROTOCOL", "MULTI_EMITTER_COCHANNEL", "UNKNOWN_NOVEL_EMITTER", "ABSTAIN_NO_INFO"):
                        neural_state = raw_st

            multi_confirmed = False
            is_clean_single = (
                (decision_state == "KNOWN_PROTOCOL" and ood_distance < 1.10)
                or (pre_conf_single_known and neural_sf not in (None, "MULTI_EMITTER"))
                or (pre_conf_single_known and neural_decode is None)
            )
            is_sparse_pulsed = l0_main.feature_map.get("env_cv", 0.0) > 1.35
            s1_cls: dict[str, Any] = {}
            s2_cls: dict[str, Any] = {}

            if (
                sep_res is not None
                and sep_res.status == "SEPARATED"
                and (not is_clean_single)
                and (not is_sparse_pulsed)
                and (neural_sf is None or neural_sf == "MULTI_EMITTER" or neural_state == "MULTI_EMITTER_COCHANNEL")
            ):
                bal = float(sep_res.diagnostics.get("energy_balance", 0.0))
                slot_ood_lim = self.ood_distance_threshold * 1.45
                s1_cls = self._classify_single_stream(
                    sep_res.stream_1, sample_rate_hz=eff_fs, ood_threshold_override=slot_ood_lim
                )
                s2_cls = self._classify_single_stream(
                    sep_res.stream_2, sample_rate_hz=eff_fs, ood_threshold_override=slot_ood_lim
                )
                both_active = (
                    s1_cls["decision_state"] != "ABSTAIN_NO_INFO"
                    and s2_cls["decision_state"] != "ABSTAIN_NO_INFO"
                )
                if both_active and bal >= 0.10:
                    if (
                        sep_res.mechanism == "WIDELY_LINEAR_CONJUGATE_FRESH"
                        and sep_res.diagnostics.get("lam2_over_lam1", 0.0) >= 0.12
                    ):
                        multi_confirmed = True
                    elif (
                        sep_res.mechanism in ("TIME_FREQ_SUBSPACE", "CYCLIC_SHIFT_SUBSPACE")
                        and bal >= 0.14
                    ):
                        multi_confirmed = True

            if multi_confirmed and sep_res is not None:
                decision_state = "MULTI_EMITTER_COCHANNEL"
                protocol_hierarchy = None
                abstention_reason = None
                confidence = float(sep_res.identifiability_confidence)
                p1 = float(np.sum(sep_res.stream_1.real**2 + sep_res.stream_1.imag**2))
                p2 = float(np.sum(sep_res.stream_2.real**2 + sep_res.stream_2.imag**2))
                ptot = max(p1 + p2, 1e-30)
                slots = []
                for idx, (s_c, p_s) in enumerate(((s1_cls, p1), (s2_cls, p2))):
                    slots.append(
                        {
                            "slot_id": f"slot_{idx}",
                            "relative_power_db": round(float(10.0 * math.log10(max(p_s / ptot, 1e-12))), 2),
                            "decision_state": s_c["decision_state"],
                            "protocol_hierarchy": s_c["protocol_hierarchy"],
                            "physical_attribute_profile": s_c["physical_attribute_profile"],
                            "confidence": round(float(s_c["confidence"]), 4),
                            "separation_flag": "SEPARATED",
                        }
                    )
                cochannel_block = {
                    "cochannel_detected": True,
                    "separation_status": "SEPARATED",
                    "identifiability_confidence": round(float(sep_res.identifiability_confidence), 4),
                    "separation_mechanism": sep_res.mechanism,
                    "emitter_slots": slots,
                }
            else:
                # Top-Down AGY-1 3-Level Conformal + 37-Slot 4B Neural Certified Fusion
                if conformal_hierarchy is not None and self.conformal_calibrator is not None:
                    tax = self.conformal_calibrator.taxonomy
                    c_dec = str(conformal_hierarchy.get("decision", ""))
                    sf_set = list(conformal_hierarchy.get("super_family_set", []))
                    mf_set = list(conformal_hierarchy.get("modulation_family_set", []))
                    lf_set = list(conformal_hierarchy.get("certified_leaf_set", []))
                    abstained_tails = {str(x).upper() for x in conformal_hierarchy.get("abstained_tail_leaves", ())}
                    audit_meta = (
                        conformal_hierarchy.get("audit_metadata", {})
                        if isinstance(conformal_hierarchy.get("audit_metadata"), dict)
                        else {}
                    )
                    p_super_map = audit_meta.get("p_super", {}) if isinstance(audit_meta.get("p_super"), dict) else {}
                    p_mod_map = audit_meta.get("p_mod", {}) if isinstance(audit_meta.get("p_mod"), dict) else {}
                    p_leaf_map = audit_meta.get("p_leaf", {}) if isinstance(audit_meta.get("p_leaf"), dict) else {}
                    s_super_map = audit_meta.get("s_super", {}) if isinstance(audit_meta.get("s_super"), dict) else {}
                    s_mod_map = audit_meta.get("s_mod", {}) if isinstance(audit_meta.get("s_mod"), dict) else {}
                    s_leaf_map = audit_meta.get("s_leaf", {}) if isinstance(audit_meta.get("s_leaf"), dict) else {}
                    if sf_set:
                        if s_super_map:
                            sf_set = sorted(sf_set, key=lambda k: float(s_super_map.get(k, 1e18)))
                        elif p_super_map:
                            sf_set = sorted(sf_set, key=lambda k: float(p_super_map.get(k, -1.0)), reverse=True)
                    if mf_set:
                        if s_mod_map:
                            mf_set = sorted(mf_set, key=lambda k: float(s_mod_map.get(k, 1e18)))
                        elif p_mod_map:
                            mf_set = sorted(mf_set, key=lambda k: float(p_mod_map.get(k, -1.0)), reverse=True)
                    if lf_set:
                        if s_leaf_map:
                            lf_set = sorted(lf_set, key=lambda k: float(s_leaf_map.get(k, 1e18)))
                        elif p_leaf_map:
                            lf_set = sorted(lf_set, key=lambda k: float(p_leaf_map.get(k, -1.0)), reverse=True)

                    if c_dec in ("UNKNOWN_NOVEL_EMITTER", "NO_FAMILY_ACCEPTED_OOD") and (
                        neural_sf is None or neural_state in ("UNKNOWN_NOVEL_EMITTER", "ABSTAIN_NO_INFO")
                    ):
                        decision_state = "UNKNOWN_NOVEL_EMITTER"
                        protocol_hierarchy = None
                        abstention_reason = "CONFORMAL_NOVEL_EMITTER_OOD"
                    else:
                        # Top-down super-family selection: trust 4B neural prediction whenever it outputs
                        # a valid canonical super-family (preserving conformal_hierarchy verbatim for audit).
                        decision_state = "KNOWN_PROTOCOL"
                        if neural_sf is not None:
                            sf_top = neural_sf
                        elif sf_set:
                            sf_top = sf_set[0]
                        else:
                            sf_top = protocol_hierarchy["super_family"] if protocol_hierarchy else "PSK_QAM"

                        mf_candidates = [m for m in mf_set if tax.mod_to_super.get(m) == sf_top]
                        lf_candidates = [lf for lf in lf_set if tax.leaf_to_super.get(lf) == sf_top]

                        if c_dec in ("KNOWN_ANCESTOR_ABSTAIN_LEAF", "FAMILY_OK_LEAF_UNRESOLVED") or not lf_candidates:
                            mf_top = mf_candidates[0] if mf_candidates else None
                            protocol_hierarchy = {
                                "super_family": sf_top,
                                "modulation_family": mf_top,
                                "protocol": None,
                            }
                            abstention_reason = "LEAF_CALIBRATION_UNDERPOWERED"
                        else:
                            # Choose certified leaf under sf_top (preferring neural_proto if certified & non-tail)
                            if (
                                neural_proto is not None
                                and neural_proto in lf_candidates
                                and neural_proto not in abstained_tails
                            ):
                                lf_top = neural_proto
                            else:
                                lf_top = lf_candidates[0]
                            protocol_hierarchy = {
                                "super_family": tax.leaf_to_super.get(lf_top, sf_top),
                                "modulation_family": tax.leaf_to_mod.get(lf_top, mf_candidates[0] if mf_candidates else None),
                                "protocol": lf_top,
                            }
                            abstention_reason = None
                elif neural_sf is not None:
                    decision_state = "KNOWN_PROTOCOL"
                    protocol_hierarchy = {
                        "super_family": neural_sf,
                        "modulation_family": PROTOCOL_TO_MOD_FAMILY.get(neural_proto or "", None),
                        "protocol": neural_proto,
                    }
                    abstention_reason = None

                sep_status = "SINGLE_EMITTER"
                sep_mech = "SINGLE_EMITTER_DOMINANT"
                sep_conf = 1.0 - float(sep_res.identifiability_confidence if sep_res is not None else 0.0)
                if sep_res is not None and decision_state == "UNKNOWN_NOVEL_EMITTER" and sep_res.status == "OVERLAP_UNRESOLVED":
                    sep_status = "OVERLAP_UNRESOLVED"
                    sep_mech = sep_res.mechanism
                    sep_conf = float(sep_res.identifiability_confidence)
                cochannel_block = {
                    "cochannel_detected": False,
                    "separation_status": sep_status,
                    "identifiability_confidence": round(float(np.clip(sep_conf, 0.0, 1.0)), 4),
                    "separation_mechanism": sep_mech,
                    "emitter_slots": [
                        {
                            "slot_id": "slot_0",
                            "relative_power_db": 0.0,
                            "decision_state": decision_state,
                            "protocol_hierarchy": protocol_hierarchy,
                            "physical_attribute_profile": primary["physical_attribute_profile"],
                            "confidence": round(confidence, 4),
                            "separation_flag": sep_status,
                        }
                    ],
                }

        # (6) Host LM Forward Trace & Bit-Exact Pure-Text Bypass Audit
        prompt_text = eff_query if eff_query else "Analyze RF baseband IQ capture."
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            enc_ids = tokenizer.encode(prompt_text[:128], add_special_tokens=False)
            tok_list = enc_ids[:64] if enc_ids else [4]
        else:
            tok_list = [4 + (ord(ch) % 250) for ch in prompt_text[:64]] or [4]

        dev = self._get_embed_device()
        ids_t = torch.tensor([tok_list], dtype=torch.long, device=dev)
        with torch.no_grad():
            h_emb = self.get_input_embeddings()(ids_t)
            h_bypass = self.text_gate(h_emb, iq_features=None, iq_present=False)
            bypass_check = verify_bit_exact_identity(h_emb, h_bypass)
            if audit_plain_text_bypass or self.hidden_size < 512:
                logits_native = self.qwen_model(input_ids=ids_t, use_cache=False, return_dict=True).logits
                logits_v5 = self.forward(input_ids=ids_t, use_cache=False, return_dict=True).logits
                model_bypass_check = verify_bit_exact_identity(logits_native, logits_v5)
                active_l2 = round(float(torch.linalg.norm(logits_v5.float()).item()), 5)
            else:
                model_bypass_check = bypass_check
                active_l2 = round(float(torch.linalg.norm(h_bypass.float()).item()), 5)

        host_lm_trace: dict[str, Any] = {
            "host_class": type(self.qwen_model).__name__,
            "hidden_size": self.hidden_size,
            "prompt_tokens": int(ids_t.shape[1]),
            "max_new_tokens": int(max_new_tokens),
            "slot_mode": slot_mode,
            "neural_used": bool(neural_decode is not None),
            "neural_answer": None if neural_decode is None else neural_decode.get("answer"),
            "neural_parsed": None if neural_decode is None else neural_decode.get("parsed_json"),
            "plain_text_bypass_bit_exact": bool(bypass_check["bit_exact"] and model_bypass_check["bit_exact"]),
            "plain_text_byte_equal_diff": float(
                max(bypass_check["byte_equal_diff"], model_bypass_check["byte_equal_diff"])
            ),
            "active_logits_l2": active_l2,
        }

        # (7) Bilingual Diagnostics (ZH & EN)
        snr_iv = primary["physical_attribute_profile"]["estimated_snr_db_interval"]
        bw_iv = primary["physical_attribute_profile"]["occupied_bandwidth_norm_interval"]
        if decision_state == "KNOWN_PROTOCOL" and protocol_hierarchy is not None:
            leaf_str = protocol_hierarchy["protocol"] or "LEAF_ABSTAINED"
            h_path = (
                f"{protocol_hierarchy['super_family']} -> "
                f"{protocol_hierarchy['modulation_family']} -> "
                f"{leaf_str}"
            )
            zh_msg = (
                f"识别为已知协议 [{h_path}]（校准置信度 {confidence:.2%}），"
                f"估计信噪比区间 {snr_iv[0]}~{snr_iv[1]} dB，归一化占用带宽区间 {bw_iv[0]:.3f}~{bw_iv[1]:.3f} fs；"
                f"已完成硬件 I/Q 不平衡去混（|kappa|={abs(l0_main.estimated_iq_kappa):.3f}）。"
            )
            en_msg = (
                f"Identified known protocol [{h_path}] (calibrated confidence {confidence:.2%}), "
                f"estimated SNR interval {snr_iv[0]}..{snr_iv[1]} dB, normalized occupied bandwidth {bw_iv[0]:.3f}..{bw_iv[1]:.3f} fs; "
                f"hardware I/Q deconfounding (|kappa|={abs(l0_main.estimated_iq_kappa):.3f}) applied."
            )
        elif decision_state == "MULTI_EMITTER_COCHANNEL":
            slot_desc_en = ", ".join(
                f"{s['slot_id']}={(s['protocol_hierarchy']['protocol'] if s['protocol_hierarchy'] else s['decision_state'])}({s['relative_power_db']}dB)"
                for s in cochannel_block["emitter_slots"]
            )
            zh_msg = (
                f"检测到共信道多发射机叠加，通过 [{cochannel_block['separation_mechanism']}] 完成子空间解耦"
                f"（可辨识置信度 {confidence:.2%}），拆分为 {len(cochannel_block['emitter_slots'])} 个物理槽位：{slot_desc_en}。"
            )
            en_msg = (
                f"Detected multi-emitter co-channel superposition separated via [{cochannel_block['separation_mechanism']}] "
                f"(identifiability confidence {confidence:.2%}) into {len(cochannel_block['emitter_slots'])} physical slots: {slot_desc_en}."
            )
        elif decision_state == "UNKNOWN_NOVEL_EMITTER":
            zh_msg = (
                f"检测到有效射频发射机信号（估计信噪比 {snr_iv[0]}~{snr_iv[1]} dB），"
                f"但其物理特征超出已知协议流形，诚实判定为未知新型发射机 [UNKNOWN_NOVEL_EMITTER]。"
            )
            en_msg = (
                f"Detected active RF emitter (estimated SNR {snr_iv[0]}..{snr_iv[1]} dB) outside known protocol manifolds; "
                f"honestly classified as [UNKNOWN_NOVEL_EMITTER] with calibrated physical attribute intervals."
            )
        else:
            zh_msg = (
                f"校准拒识 [ABSTAIN_NO_INFO]（原因：{abstention_reason}）："
                f"输入 I/Q 缺乏相位或足够物理结构，拒绝输出虚假协议猜测。"
            )
            en_msg = (
                f"Calibrated abstention [ABSTAIN_NO_INFO] (reason: {abstention_reason}): "
                f"input IQ lacks phase or identifiable physical structure; refusing hallucinated attribution."
            )

        report: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "compat_lineage": {
                "v3_v4_compatible": True,
                "arch_tag": ARCH_TAG,
                "control_mode": eff_mode,
                "prompt_blind_frontend": True,
                "sealed_frontend_sha256": sealed_frontend_sha256,
            },
            "language": language,
            "decision_state": decision_state,
            "calibration": {
                "confidence": round(confidence, 4),
                "abstention_reason": abstention_reason,
                "ood_mahalanobis_distance": None if not math.isfinite(ood_distance) else round(ood_distance, 4),
                "estimated_snr_db": round(float(l0_main.estimated_snr_db), 2),
                "signal_present": bool(decision_state != "ABSTAIN_NO_INFO"),
            },
            "protocol_hierarchy": protocol_hierarchy,
            "physical_attribute_profile": primary["physical_attribute_profile"],
            "cochannel_analysis": cochannel_block,
            "capture_metadata": meta,
            "diagnostics_bilingual": {
                "zh": zh_msg,
                "en": en_msg,
            },
            "host_lm_trace": host_lm_trace,
            "reread_telemetry": reread_dec.to_dict(),
            "conformal_hierarchy": conformal_hierarchy,
        }
        validate_open_spectrum_json(report)
        return report


__all__ = [
    "AllowlistedCaptureMetadata",
    "BackgroundNoveltyGate",
    "CANONICAL_SUPERFAMILIES",
    "DEFAULT_PHYSICAL_ATTRIBUTES",
    "DEFAULT_V50_SYSTEM_PROMPT",
    "DiscoveredProtocolCluster",
    "DiscoveryBoundReport",
    "EMModalityGateState",
    "FORBIDDEN_LEAK_KEYS",
    "HierarchicalConformalConfig",
    "HierarchicalConformalDecision",
    "HierarchicalMondrianCalibrator",
    "HierarchicalPredictionResult",
    "NativeEMV50Session",
    "NovelDiscoveryResult",
    "NovelProtocolDiscoveryEngine",
    "PROTOCOL_TO_MOD_FAMILY",
    "PROTOCOL_TO_SUPERFAMILY",
    "PhysicalAttributeSpec",
    "PhysicalProfileBox",
    "PhysicalProfileConformalCalibrator",
    "PrefixLatchedConditionalLoRALinear",
    "ProtocolTaxonomy",
    "Qwen3_5EMNativeV5Config",
    "Qwen3_5EMNativeV5ForCausalLM",
    "SCHEMA_VERSION",
    "TinyMockQwen35Host",
    "TypedV50SlotTokenizer",
    "UnifiedL0V50SlotAdapter",
    "build_default_100class_em_taxonomy",
    "build_interleaved_q_only_mask",
    "build_prefix_latched_mask",
    "build_wild_rf_taxonomy",
    "compute_discovery_bounds",
    "decode_sigmf_metadata_allowlisted",
    "em_modality_context",
    "exact_rational_mondrian_diagnostics",
    "extract_em_adapter_state_dict",
    "get_em_gate_state",
    "get_v50_session",
    "hash_adapter_state_dict",
    "inject_em_conditional_lora",
    "inject_v50_native_slot_kernel",
    "load_em_adapter_state_dict",
    "load_iq_input",
    "min_resolvable_sample_size",
    "validate_open_spectrum_json",
    "v50_em_session_context",
]
