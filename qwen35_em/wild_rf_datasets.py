"""Public Wild Multi-Protocol RF Survey, Local Cache Manager, and SigMF/IQ Loader.

Provides a reproducible, verified catalog and local cache manager for freely
accessible real-world multi-protocol RF IQ captures (SigMF, `.cf32`, `.sc16`,
`.ci16`, `.cu8`, `.ci8`) across diverse RF protocol families, hardware SDRs,
and independent public repositories.

All cached captures are stored outside git (resolved via explicit `cache_dir`,
`QWEN35_EM_WILD_RF_CACHE`, or `~/.cache/qwen35_em/wild_rf`), aligned to exact
complex sample-frame byte boundaries prior to SHA-256 hashing, and verified to
be finite and non-silent (`rms > 1e-6`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from .em_operator_frontend import load_iq_capture

try:
    from .hierarchical_conformal_v40 import (
        CANONICAL_SUPERFAMILIES,
        MOD_TO_SUPERFAMILY,
        map_mod_to_superfamily,
    )
except ImportError:  # pragma: no cover - standalone fallback
    CANONICAL_SUPERFAMILIES = (
        "FSK_CPM",
        "OOK_ASK",
        "PSK_QAM",
        "OFDM",
        "CSS",
        "FM_ANALOG",
        "MULTI_EMITTER",
    )
    MOD_TO_SUPERFAMILY = {
        "FSK": "FSK_CPM",
        "FSK_2": "FSK_CPM",
        "GFSK": "FSK_CPM",
        "GMSK": "FSK_CPM",
        "MSK": "FSK_CPM",
        "CPM": "FSK_CPM",
        "OOK": "OOK_ASK",
        "ASK": "OOK_ASK",
        "OOK_ADSB": "OOK_ASK",
        "PSK": "PSK_QAM",
        "BPSK": "PSK_QAM",
        "QPSK": "PSK_QAM",
        "D8PSK": "PSK_QAM",
        "DQPSK": "PSK_QAM",
        "QAM": "PSK_QAM",
        "QAM16": "PSK_QAM",
        "QAM64": "PSK_QAM",
        "OFDM": "OFDM",
        "CSS": "CSS",
        "LORA_CSS": "CSS",
        "FM": "FM_ANALOG",
        "WBFM": "FM_ANALOG",
        "AM": "FM_ANALOG",
        "MULTI_EMITTER": "MULTI_EMITTER",
        "CW": "MULTI_EMITTER",
        "DSSS": "DSSS_SPREAD",
        "FHSS": "FHSS_SPREAD",
    }

    def map_mod_to_superfamily(modulation_or_protocol: str) -> str:
        key = str(modulation_or_protocol).strip().upper()
        if key in MOD_TO_SUPERFAMILY:
            return MOD_TO_SUPERFAMILY[key]
        if "OFDM" in key:
            return "OFDM"
        if "CSS" in key or "LORA" in key:
            return "CSS"
        if "OOK" in key or "ASK" in key:
            return "OOK_ASK"
        if "FSK" in key or "MSK" in key or "CPM" in key:
            return "FSK_CPM"
        if "PSK" in key or "QAM" in key:
            return "PSK_QAM"
        if "WBFM" in key or "FM" in key or key == "AM":
            return "FM_ANALOG"
        if "MULTI" in key or "CW" in key:
            return "MULTI_EMITTER"
        return key

ALL_WILD_SUPERFAMILIES: frozenset[str] = frozenset(MOD_TO_SUPERFAMILY.values())
ENV_WILD_RF_CACHE: str = "QWEN35_EM_WILD_RF_CACHE"
DEFAULT_USER_AGENT: str = "Qwen35-EM-WildRF-Survey/1.0 (+https://github.com/QwenLM)"
MIN_VALID_RMS: float = 1e-6

# Demodulated audio containers explicitly rejected by the genuine-IQ intake contract.
REJECTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".ogg", ".oga", ".mp3", ".flac", ".aac", ".m4a", ".opus", ".wma"}
)
REJECTED_AUDIO_FORMATS: frozenset[str] = frozenset(
    {"ogg", "oga", "mp3", "flac", "aac", "m4a", "opus", "wma"}
)

# Exact complex sample-frame sizes in bytes for alignment prior to SHA-256 hashing.
DATATYPE_FRAME_BYTES: dict[str, int] = {
    "cf32": 8,
    "fc32": 8,
    "cf32_le": 8,
    "cf32_be": 8,
    "cfile": 8,
    "dat": 8,
    "iq": 8,
    "cf64": 16,
    "fc64": 16,
    "cf64_le": 16,
    "cf64_be": 16,
    "ci32": 8,
    "ci32_le": 8,
    "ci32_be": 8,
    "sc32": 8,
    "cs32": 8,
    "sc32_be": 8,
    "sc16": 4,
    "cs16": 4,
    "ci16": 4,
    "ci16_le": 4,
    "ci16_be": 4,
    "sc16_be": 4,
    "int16": 4,
    "ri16": 2,
    "ri16_le": 2,
    "ri16_be": 2,
    "ci8": 2,
    "ci8_le": 2,
    "i8": 2,
    "i8_le": 2,
    "cs8": 2,
    "cs8_le": 2,
    "cu8": 2,
    "u8": 2,
    "rtlsdr": 2,
    "npy": 8,
    "wav": 4,
    "wav_iq": 4,
}

DATATYPE_DEFAULT_EXT: dict[str, str] = {
    "cf32": ".cf32",
    "fc32": ".cf32",
    "cf32_le": ".cf32",
    "cf32_be": ".cf32",
    "cfile": ".cfile",
    "cf64": ".cf64",
    "cf64_le": ".cf64",
    "cf64_be": ".cf64",
    "ci32": ".sc32",
    "ci32_le": ".sc32",
    "ci32_be": ".sc32",
    "sc32": ".sc32",
    "cs32": ".sc32",
    "sc32_be": ".sc32",
    "sc16": ".sc16",
    "cs16": ".sc16",
    "ci16": ".sc16",
    "ci16_le": ".sc16",
    "ci16_be": ".sc16",
    "sc16_be": ".sc16",
    "ri16": ".ri16",
    "ci8": ".ci8",
    "ci8_le": ".ci8",
    "i8": ".ci8",
    "i8_le": ".ci8",
    "cs8": ".ci8",
    "cs8_le": ".ci8",
    "cu8": ".cu8",
    "u8": ".cu8",
    "rtlsdr": ".cu8",
    "npy": ".npy",
    "wav": ".wav",
    "wav_iq": ".wav",
}


def resolve_wild_rf_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Resolve external cache directory without storing any personal paths in git.

    Precedence:
      1. Explicit `cache_dir` argument (when non-empty).
      2. `QWEN35_EM_WILD_RF_CACHE` environment variable (when non-empty).
      3. `Path.home() / ".cache" / "qwen35_em" / "wild_rf"`.
    """
    if cache_dir is not None:
        raw = str(cache_dir).strip()
        if raw:
            return Path(raw).expanduser()
    env_val = os.environ.get(ENV_WILD_RF_CACHE, "").strip()
    if env_val:
        return Path(env_val).expanduser()
    return Path.home() / ".cache" / "qwen35_em" / "wild_rf"


@dataclass(frozen=True)
class WildRFCaptureSpec:
    """Catalog entry describing a freely accessible public real-world RF capture."""

    capture_id: str
    protocol: str
    modulation_family: str
    source_name: str
    source_url: str
    license: str
    datatype: str
    sample_rate_hz: float | None
    center_freq_hz: float | None
    hardware: str
    is_wideband_multi_emitter: bool
    max_download_bytes: int
    meta_url: str | None = None
    mirror_urls: tuple[str, ...] = ()
    description: str = ""


_SDRMM_RAW = "https://raw.githubusercontent.com/Newspicel/sdrmm/main/fixtures"

SURVEY_SOURCES: tuple[WildRFCaptureSpec, ...] = (
    WildRFCaptureSpec(
        capture_id="wifi_ofdm_sdrmm_20m",
        protocol="WIFI_OFDM",
        modulation_family="OFDM",
        source_name="Newspicel/sdrmm (SigMF)",
        source_url=f"{_SDRMM_RAW}/remote_id_wifi_ofdm_beacon_20m.sigmf-data",
        meta_url=f"{_SDRMM_RAW}/remote_id_wifi_ofdm_beacon_20m.sigmf-meta",
        license="AGPL-3.0",
        datatype="cf32_le",
        sample_rate_hz=20_000_000.0,
        center_freq_hz=2_412_000_000.0,
        hardware="USRP B210",
        is_wideband_multi_emitter=False,
        max_download_bytes=8 * 1024 * 1024,
        description="Wi-Fi channel 1 off-air 802.11g 6 Mbit/s OFDM beacon",
    ),
    WildRFCaptureSpec(
        capture_id="wifi_dsss_sdrmm_20m",
        protocol="WIFI_DSSS",
        modulation_family="DSSS",
        source_name="Newspicel/sdrmm (SigMF)",
        source_url=f"{_SDRMM_RAW}/remote_id_wifi_dsss_beacon_20m.sigmf-data",
        meta_url=f"{_SDRMM_RAW}/remote_id_wifi_dsss_beacon_20m.sigmf-meta",
        license="AGPL-3.0",
        datatype="cf32_le",
        sample_rate_hz=20_000_000.0,
        center_freq_hz=2_412_000_000.0,
        hardware="USRP X310",
        is_wideband_multi_emitter=False,
        max_download_bytes=8 * 1024 * 1024,
        description="Wi-Fi channel 1 off-air 802.11b 1 Mbit/s DSSS beacon",
    ),
    WildRFCaptureSpec(
        capture_id="ble_gfsk_sdrmm_4m",
        protocol="BLE_GFSK",
        modulation_family="GFSK",
        source_name="Newspicel/sdrmm (SigMF)",
        source_url=f"{_SDRMM_RAW}/remote_id_ble_dji_mini4_4m.sigmf-data",
        meta_url=f"{_SDRMM_RAW}/remote_id_ble_dji_mini4_4m.sigmf-meta",
        license="AGPL-3.0",
        datatype="cf32_le",
        sample_rate_hz=4_000_000.0,
        center_freq_hz=2_426_000_000.0,
        hardware="USRP X310",
        is_wideband_multi_emitter=False,
        max_download_bytes=8 * 1024 * 1024,
        description="Bluetooth LE channel 38 off-air advertisement & scan response",
    ),
    WildRFCaptureSpec(
        capture_id="lora_css_rn2483_250k",
        protocol="LORA_CSS",
        modulation_family="CSS",
        source_name="Newspicel/sdrmm (SigMF)",
        source_url=f"{_SDRMM_RAW}/lora_rn2483_sf7_250k.sigmf-data",
        meta_url=f"{_SDRMM_RAW}/lora_rn2483_sf7_250k.sigmf-meta",
        license="AGPL-3.0",
        datatype="cf32_le",
        sample_rate_hz=250_000.0,
        center_freq_hz=868_100_000.0,
        hardware="USRP + Microchip RN2483",
        is_wideband_multi_emitter=False,
        max_download_bytes=8 * 1024 * 1024,
        description="LoRa SF7 BW125 CR4/8 explicit header from Microchip RN2483",
    ),
    WildRFCaptureSpec(
        capture_id="lora_css_epfl_sf10_500k",
        protocol="LORA_CSS",
        modulation_family="CSS",
        source_name="Newspicel/sdrmm (SigMF)",
        source_url=f"{_SDRMM_RAW}/lora_epfl_sf10_500k.sigmf-data",
        meta_url=f"{_SDRMM_RAW}/lora_epfl_sf10_500k.sigmf-meta",
        license="AGPL-3.0",
        datatype="cf32_le",
        sample_rate_hz=500_000.0,
        center_freq_hz=862_500_000.0,
        hardware="USRP-2920 remote radio head",
        is_wideband_multi_emitter=False,
        max_download_bytes=8 * 1024 * 1024,
        description="LoRa SF10 BW250 CR4/5 drone telemetry capture (500 kS/s)",
    ),
    WildRFCaptureSpec(
        capture_id="adsb_ook_zenodo_8m",
        protocol="ADSB_OOK",
        modulation_family="OOK",
        source_name="Zenodo (23360412)",
        source_url="https://zenodo.org/api/records/23360412/files/ADS-B_8Msps_2026-08-27T08:36:39.sigmf-data/content",
        meta_url="https://zenodo.org/api/records/23360412/files/ADS-B_8Msps_2026-08-27T08:36:39.sigmf-meta/content",
        license="CC-BY-4.0",
        datatype="ci16_le",
        sample_rate_hz=8_000_000.0,
        center_freq_hz=1_090_000_000.0,
        hardware="unknown",
        is_wideband_multi_emitter=False,
        max_download_bytes=8 * 1024 * 1024,
        description="Off-air ADS-B 1090 MHz 8 MS/s recording in Madrid (bounded 8 MiB slice)",
    ),
    WildRFCaptureSpec(
        capture_id="adsb_ook_sdrmm_2m",
        protocol="ADSB_OOK",
        modulation_family="OOK",
        source_name="Newspicel/sdrmm (SigMF)",
        source_url=f"{_SDRMM_RAW}/adsb_offair_2m.sigmf-data",
        meta_url=f"{_SDRMM_RAW}/adsb_offair_2m.sigmf-meta",
        license="AGPL-3.0",
        datatype="cf32_le",
        sample_rate_hz=2_000_000.0,
        center_freq_hz=1_090_000_000.0,
        hardware="Generic RTL2832U OEM",
        is_wideband_multi_emitter=False,
        max_download_bytes=8 * 1024 * 1024,
        description="Mode-S downlink off-air at 1090 MHz (2 MS/s, four aircraft)",
    ),
    WildRFCaptureSpec(
        capture_id="fm_wbfm_pysdr_250k",
        protocol="FM_WBFM",
        modulation_family="FM",
        source_name="PySDR (777arc/498x)",
        source_url="https://raw.githubusercontent.com/777arc/498x/master/fm_rds_250k_1Msamples.iq",
        meta_url=None,
        license="CC-BY-NC-SA-4.0",
        datatype="cf32_le",
        sample_rate_hz=250_000.0,
        center_freq_hz=None,
        hardware="SDR (FM+RDS)",
        is_wideband_multi_emitter=False,
        max_download_bytes=8 * 1024 * 1024,
        description="Off-air commercial FM broadcast with RDS subcarrier (250 kS/s)",
    ),
    WildRFCaptureSpec(
        capture_id="fm_wbfm_sdrmm_240k",
        protocol="FM_WBFM",
        modulation_family="FM",
        source_name="Newspicel/sdrmm (SigMF)",
        source_url=f"{_SDRMM_RAW}/wfm_offair_96m5_240k.sigmf-data",
        meta_url=f"{_SDRMM_RAW}/wfm_offair_96m5_240k.sigmf-meta",
        license="AGPL-3.0",
        datatype="cf32_le",
        sample_rate_hz=240_000.0,
        center_freq_hz=96_500_000.0,
        hardware="HackRF One",
        is_wideband_multi_emitter=False,
        max_download_bytes=4 * 1024 * 1024,
        description="Off-air broadcast FM at 96.5 MHz captured on HackRF One",
    ),
    WildRFCaptureSpec(
        capture_id="dmr_fsk_sdrmm_48k",
        protocol="DMR_FSK",
        modulation_family="FSK",
        source_name="Newspicel/sdrmm (SigMF)",
        source_url=f"{_SDRMM_RAW}/dmr_call_48k.sigmf-data",
        meta_url=f"{_SDRMM_RAW}/dmr_call_48k.sigmf-meta",
        license="AGPL-3.0",
        datatype="cf32_le",
        sample_rate_hz=48_000.0,
        center_freq_hz=446_006_250.0,
        hardware="Nooelec NESDR SMArt v5",
        is_wideband_multi_emitter=False,
        max_download_bytes=4 * 1024 * 1024,
        description="DMR 4FSK direct-mode call on PMR446 channel 1",
    ),
    WildRFCaptureSpec(
        capture_id="gsm_gmsk_sdrmm_541k",
        protocol="GSM_GMSK",
        modulation_family="GMSK",
        source_name="Newspicel/sdrmm (SigMF)",
        source_url=f"{_SDRMM_RAW}/gsm_dcs1800_arfcn725_541k.sigmf-data",
        meta_url=f"{_SDRMM_RAW}/gsm_dcs1800_arfcn725_541k.sigmf-meta",
        license="AGPL-3.0",
        datatype="cf32_le",
        sample_rate_hz=541_666.6666666666,
        center_freq_hz=1_847_800_000.0,
        hardware="unknown",
        is_wideband_multi_emitter=False,
        max_download_bytes=4 * 1024 * 1024,
        description="GSM 1800 cell on ARFCN 725 (paging & SDCCH/8 assignment)",
    ),
    WildRFCaptureSpec(
        capture_id="sat_psk_intelsat37e",
        protocol="SAT_PSK",
        modulation_family="PSK",
        source_name="Zenodo (13371136)",
        source_url="https://zenodo.org/api/records/13371136/files/gr4-packet-modem-intelsat37e-test.sigmf-data/content",
        meta_url="https://zenodo.org/api/records/13371136/files/gr4-packet-modem-intelsat37e-test.sigmf-meta/content",
        license="CC-BY-4.0",
        datatype="cf32_le",
        sample_rate_hz=500.0,
        center_freq_hz=3_671_055_830.0,
        hardware="USRP B200mini (Usingen 19m C-band dish)",
        is_wideband_multi_emitter=False,
        max_download_bytes=8 * 1024 * 1024,
        description="Intelsat 37e C-band satellite transponder packet modem loop",
    ),
    WildRFCaptureSpec(
        capture_id="sat_psk_goes_hrit_1m854",
        protocol="SAT_PSK",
        modulation_family="PSK",
        source_name="Newspicel/sdrmm (SigMF)",
        source_url=f"{_SDRMM_RAW}/goes_hrit_offair_1m854.sigmf-data",
        meta_url=f"{_SDRMM_RAW}/goes_hrit_offair_1m854.sigmf-meta",
        license="CC-BY-SA-4.0",
        datatype="ci16_le",
        sample_rate_hz=1_854_000.0,
        center_freq_hz=1_694_100_000.0,
        hardware="GOES-19 HRIT ground station",
        is_wideband_multi_emitter=False,
        max_download_bytes=8 * 1024 * 1024,
        description="GOES-19 HRIT meteorological satellite L-band BPSK downlink",
    ),
    WildRFCaptureSpec(
        capture_id="nbiot_ofdm_zenodo_320k",
        protocol="NBIOT_OFDM",
        modulation_family="OFDM",
        source_name="Zenodo (19771729)",
        source_url="https://zenodo.org/api/records/19771729/files/V16-beacon-NB-IoT-downlink-20251231.sigmf-data/content",
        meta_url="https://zenodo.org/api/records/19771729/files/V16-beacon-NB-IoT-downlink-20251231.sigmf-meta/content",
        license="CC-BY-4.0",
        datatype="ci16_le",
        sample_rate_hz=320_000.0,
        center_freq_hz=791_300_000.0,
        hardware="unknown",
        is_wideband_multi_emitter=False,
        max_download_bytes=8 * 1024 * 1024,
        description="Cellular NB-IoT downlink recording (bounded 8 MiB slice)",
    ),
    WildRFCaptureSpec(
        capture_id="ism_ook_rtl433_250k",
        protocol="ISM_OOK",
        modulation_family="OOK",
        source_name="merbanan/rtl_433_tests",
        source_url="https://raw.githubusercontent.com/merbanan/rtl_433_tests/master/tests/6sc2/01/g003_315.1M_250k.cu8",
        meta_url=None,
        license="GPL-2.0",
        datatype="cu8",
        sample_rate_hz=250_000.0,
        center_freq_hz=315_100_000.0,
        hardware="RTL-SDR",
        is_wideband_multi_emitter=False,
        max_download_bytes=4 * 1024 * 1024,
        description="ISM 315.1 MHz RTL-SDR unsigned 8-bit IQ sensor capture",
    ),
    WildRFCaptureSpec(
        capture_id="ft8_wideband_sdrmm_12k",
        protocol="FT8_FSK",
        modulation_family="MULTI_EMITTER",
        source_name="Newspicel/sdrmm (SigMF)",
        source_url=f"{_SDRMM_RAW}/ft8_20m_busy_12k.sigmf-data",
        meta_url=f"{_SDRMM_RAW}/ft8_20m_busy_12k.sigmf-meta",
        license="AGPL-3.0",
        datatype="cf32_le",
        sample_rate_hz=12_000.0,
        center_freq_hz=14_074_000.0,
        hardware="ft8_lib off-air 20m",
        is_wideband_multi_emitter=True,
        max_download_bytes=4 * 1024 * 1024,
        description="Crowded 20m HF band carrying ~20 simultaneous FT8 emitters",
    ),
)


_RTL433_RAW = "https://raw.githubusercontent.com/merbanan/rtl_433_tests/master"


def _rtl433_spec(
    capture_id: str,
    protocol: str,
    modulation_family: str,
    rel_path: str,
    sample_rate_hz: float,
    center_freq_hz: float | None,
    description: str,
) -> WildRFCaptureSpec:
    return WildRFCaptureSpec(
        capture_id=capture_id,
        protocol=protocol,
        modulation_family=modulation_family,
        source_name="merbanan/rtl_433_tests",
        source_url=f"{_RTL433_RAW}/{urllib.parse.quote(rel_path, safe='/')}",
        meta_url=None,
        license="GPL-2.0",
        datatype="cu8",
        sample_rate_hz=float(sample_rate_hz),
        center_freq_hz=center_freq_hz,
        hardware="RTL-SDR",
        is_wideband_multi_emitter=False,
        max_download_bytes=4 * 1024 * 1024,
        description=description,
    )


def _sdrmm_spec(
    capture_id: str,
    protocol: str,
    modulation_family: str,
    stem: str,
    datatype: str,
    sample_rate_hz: float,
    center_freq_hz: float | None,
    hardware: str,
    license_str: str,
    max_download_bytes: int,
    description: str,
) -> WildRFCaptureSpec:
    return WildRFCaptureSpec(
        capture_id=capture_id,
        protocol=protocol,
        modulation_family=modulation_family,
        source_name="Newspicel/sdrmm (SigMF)",
        source_url=f"{_SDRMM_RAW}/{stem}.sigmf-data",
        meta_url=f"{_SDRMM_RAW}/{stem}.sigmf-meta",
        license=license_str,
        datatype=datatype,
        sample_rate_hz=float(sample_rate_hz),
        center_freq_hz=center_freq_hz,
        hardware=hardware,
        is_wideband_multi_emitter=False,
        max_download_bytes=int(max_download_bytes),
        description=description,
    )


def _zenodo_sigmf_spec(
    capture_id: str,
    protocol: str,
    modulation_family: str,
    record_id: int,
    data_filename: str,
    meta_filename: str,
    datatype: str,
    sample_rate_hz: float,
    center_freq_hz: float | None,
    hardware: str,
    max_download_bytes: int,
    description: str,
) -> WildRFCaptureSpec:
    return WildRFCaptureSpec(
        capture_id=capture_id,
        protocol=protocol,
        modulation_family=modulation_family,
        source_name=f"Zenodo ({record_id})",
        source_url=f"https://zenodo.org/api/records/{record_id}/files/{urllib.parse.quote(data_filename)}/content",
        meta_url=f"https://zenodo.org/api/records/{record_id}/files/{urllib.parse.quote(meta_filename)}/content",
        license="CC-BY-4.0",
        datatype=datatype,
        sample_rate_hz=float(sample_rate_hz),
        center_freq_hz=center_freq_hz,
        hardware=hardware,
        is_wideband_multi_emitter=False,
        max_download_bytes=int(max_download_bytes),
        description=description,
    )


_EXPANDED_SURVEY_SOURCES: tuple[WildRFCaptureSpec, ...] = (
    # --- ISM_OOK (+29 distinct verified OOK sensor devices from merbanan/rtl_433_tests -> m_c_total=30) ---
    _rtl433_spec("ism_ook_burnhardbbq", "ISM_OOK", "OOK", "tests/BurnhardBBQ/g001_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM OOK BurnhardBBQ 433.92 MHz RTL-SDR capture"),
    _rtl433_spec("ism_ook_cotech_36_7900", "ISM_OOK", "OOK", "tests/Cotech_36_7900/g004_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM OOK Cotech 36-7900 433.92 MHz RTL-SDR capture"),
    _rtl433_spec("ism_ook_ecowitt_wh40", "ISM_OOK", "OOK", "tests/EcoWitt-WH40/WH31_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM OOK EcoWitt WH40 433.92 MHz RTL-SDR capture"),
    _rtl433_spec("ism_ook_eurochron_efth800", "ISM_OOK", "OOK", "tests/Eurochron-EFTH800/g030_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM OOK Eurochron EFTH800 433.92 MHz RTL-SDR capture"),
    _rtl433_spec("ism_ook_gt_wt_03", "ISM_OOK", "OOK", "tests/GT-WT-03/01/g001_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM OOK GT-WT-03 433.92 MHz RTL-SDR capture"),
    _rtl433_spec("ism_ook_ht680_remote", "ISM_OOK", "OOK", "tests/HT680_remote/gfile001.cu8", 250_000.0, 433_920_000.0, "ISM OOK HT680 remote RTL-SDR capture"),
    _rtl433_spec("ism_ook_ibis_beacon", "ISM_OOK", "OOK", "tests/IBIS_beacon/g001_433.92M_2560k.cu8", 2_560_000.0, 433_920_000.0, "ISM OOK IBIS beacon 433.92 MHz RTL-SDR capture"),
    _rtl433_spec("ism_ook_kerui_d026", "ISM_OOK", "OOK", "tests/Kerui-D026/01/gfile001.cu8", 250_000.0, 433_920_000.0, "ISM OOK Kerui D026 door sensor RTL-SDR capture"),
    _rtl433_spec("ism_ook_neptune_r900", "ISM_OOK", "OOK", "tests/Neptune-R900/01/g001_912M_2048k.cu8", 2_048_000.0, 912_000_000.0, "ISM OOK Neptune R900 912 MHz water meter RTL-SDR capture"),
    _rtl433_spec("ism_ook_opus_xt300", "ISM_OOK", "OOK", "tests/Opus-XT300/01/g005_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM OOK Opus XT300 soil sensor 433.92 MHz capture"),
    _rtl433_spec("ism_ook_philips_aj7010", "ISM_OOK", "OOK", "tests/Philips-AJ7010/01/21.1_ch2_B_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM OOK Philips AJ7010 sensor 433.92 MHz capture"),
    _rtl433_spec("ism_ook_rfxmeter", "ISM_OOK", "OOK", "tests/RfxMeter/01/g004_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM OOK RfxMeter 433.92 MHz RTL-SDR capture"),
    _rtl433_spec("ism_ook_schou_72543", "ISM_OOK", "OOK", "tests/Schou/g1085_433.89M_250k.cu8", 250_000.0, 433_890_000.0, "ISM OOK Schou 72543 rain gauge 433.89 MHz capture"),
    _rtl433_spec("ism_ook_shenzhen_wale", "ISM_OOK", "OOK", "tests/Shenzhen Wale/WL-TH6R/01/test_5_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM OOK Shenzhen Wale WL-TH6R 433.92 MHz capture"),
    _rtl433_spec("ism_ook_tfa_303307", "ISM_OOK", "OOK", "tests/TFA-303307/01/g003_868M_1000k.cu8", 1_000_000.0, 868_000_000.0, "ISM OOK TFA 30.3307 868 MHz capture"),
    _rtl433_spec("ism_ook_tfa_drop", "ISM_OOK", "OOK", "tests/TFA-Drop-30.3233.01/g001_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM OOK TFA Drop rain gauge 433.92 MHz capture"),
    _rtl433_spec("ism_ook_tfa_pool", "ISM_OOK", "OOK", "tests/TFA-Pool-thermometer-30.3160/01/25.1.cu8", 250_000.0, 433_920_000.0, "ISM OOK TFA pool thermometer capture"),
    _rtl433_spec("ism_ook_tfa_twin_plus", "ISM_OOK", "OOK", "tests/TFA-Twin-Plus-30.3049/01/gfile001.cu8", 250_000.0, 433_920_000.0, "ISM OOK TFA Twin Plus 30.3049 capture"),
    _rtl433_spec("ism_ook_ts_ft002", "ISM_OOK", "OOK", "tests/TS-FT002/g496_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM OOK TS-FT002 tank level sensor 433.92 MHz capture"),
    _rtl433_spec("ism_ook_thermor_dg950", "ISM_OOK", "OOK", "tests/Thermor DG950/Data 1024k/g001_433.89M_1024k.cu8", 1_024_000.0, 433_890_000.0, "ISM OOK Thermor DG950 433.89 MHz 1024k capture"),
    _rtl433_spec("ism_ook_wallarge_cltx001", "ISM_OOK", "OOK", "tests/WallarGe/CLTX001/01/test_1_433.92M_1000k.cu8", 1_000_000.0, 433_920_000.0, "ISM OOK WallarGe CLTX001 433.92 MHz 1000k capture"),
    _rtl433_spec("ism_ook_watts_wfhtrf", "ISM_OOK", "OOK", "tests/Watts-WFHTRF/01/g004_433.92M_1000k.cu8", 1_000_000.0, 433_920_000.0, "ISM OOK Watts WFHT-RF thermostat 433.92 MHz capture"),
    _rtl433_spec("ism_ook_abmt", "ISM_OOK", "OOK", "tests/abmt/01/g003_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM OOK Amazon Basics meat thermometer 433.92 MHz capture"),
    _rtl433_spec("ism_ook_acurite_606tx", "ISM_OOK", "OOK", "tests/acurite/Acurite_606TX/05/gfile005.cu8", 250_000.0, 433_920_000.0, "ISM OOK Acurite 606TX temperature sensor capture"),
    _rtl433_spec("ism_ook_alecto_ws1200", "ISM_OOK", "OOK", "tests/alecto_ws_1200/03/g000_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM OOK Alecto WS1200 weather sensor 433.92 MHz capture"),
    _rtl433_spec("ism_ook_ambient_f007th", "ISM_OOK", "OOK", "tests/ambient_weather/01/f007th.cu8", 250_000.0, 433_920_000.0, "ISM OOK Ambient Weather F007TH capture"),
    _rtl433_spec("ism_ook_audiovox_pro_oe3b", "ISM_OOK", "OOK", "tests/audiovox/PRO-OE3B/01/option_303.3M_250k.cu8", 250_000.0, 303_300_000.0, "ISM OOK Audiovox PRO-OE3B 303.3 MHz car remote capture"),
    _rtl433_spec("ism_ook_auriol_4ld5661", "ISM_OOK", "OOK", "tests/auriol/Auriol_HG02832D/g006_433.93M_250k.cu8", 250_000.0, 433_930_000.0, "ISM OOK Auriol HG02832D 433.93 MHz capture"),
    _rtl433_spec("ism_ook_baldr_therm", "ISM_OOK", "OOK", "tests/baldr_therm/01/g233_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM OOK Baldr thermo-hygrometer 433.92 MHz capture"),

    # --- ISM_FSK (28 distinct verified FSK sensor devices from merbanan/rtl_433_tests -> m_c_total=28) ---
    _rtl433_spec("ism_fsk_deltadore_x3d", "ISM_FSK", "FSK", "tests/DeltaDore-X3D/g004_868.95M_1000k.cu8", 1_000_000.0, 868_950_000.0, "ISM FSK DeltaDore X3D 868.95 MHz RTL-SDR capture"),
    _rtl433_spec("ism_fsk_esic_emt7110", "ISM_FSK", "FSK", "tests/ESIC-EMT7110_power_meter/g011_868.28M_1024k.cu8", 1_024_000.0, 868_280_000.0, "ISM FSK ESIC EMT7110 power meter 868.28 MHz capture"),
    _rtl433_spec("ism_fsk_ecoeye", "ISM_FSK", "FSK", "tests/EcoEye/01/g033_432.5M_250k.cu8", 250_000.0, 432_500_000.0, "ISM FSK EcoEye energy monitor 432.5 MHz capture"),
    _rtl433_spec("ism_fsk_elsner_solexa", "ISM_FSK", "FSK", "tests/Elsner-Solexa/01/g001_868.25M_1000k.cu8", 1_000_000.0, 868_250_000.0, "ISM FSK Elsner Solexa weather station 868.25 MHz capture"),
    _rtl433_spec("ism_fsk_ikea_sparsnas", "ISM_FSK", "FSK", "tests/IKEA_Sparsnas/01/g001_867.95M_250k.cu8", 250_000.0, 867_950_000.0, "ISM FSK IKEA Sparsnas energy meter 867.95 MHz capture"),
    _rtl433_spec("ism_fsk_tfa_marbella", "ISM_FSK", "FSK", "tests/TFA-Marbella-30.3238.06/g001_868M_1000k.cu8", 1_000_000.0, 868_000_000.0, "ISM FSK TFA Marbella 868 MHz capture"),
    _rtl433_spec("ism_fsk_tfa_303196", "ISM_FSK", "FSK", "tests/TFA_30.3196_TempHumid/g001_868.33M_250k.cu8", 250_000.0, 868_330_000.0, "ISM FSK TFA 30.3196 868.33 MHz capture"),
    _rtl433_spec("ism_fsk_alps_fwb1u545", "ISM_FSK", "FSK", "tests/alps/fwb1u545/01/panic_held_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM FSK Alps FWB1U545 car remote 433.92 MHz capture"),
    _rtl433_spec("ism_fsk_arad_ms_meter", "ISM_FSK", "FSK", "tests/arad_ms_meter/g001_916.2M_1024k.cu8", 1_024_000.0, 916_200_000.0, "ISM FSK Arad water meter 916.2 MHz capture"),
    _rtl433_spec("ism_fsk_archos_tbh", "ISM_FSK", "FSK", "tests/archos-tbh/01/tbh_temp_001_433.901M_250k.cu8", 250_000.0, 433_901_000.0, "ISM FSK Archos TBH weather sensor 433.901 MHz capture"),
    _rtl433_spec("ism_fsk_baylan_um1", "ISM_FSK", "FSK", "tests/baylan_um1/01/g001_868M_1000k.cu8", 1_000_000.0, 868_000_000.0, "ISM FSK Baylan UM-1 water meter 868 MHz capture"),
    _rtl433_spec("ism_fsk_bresser_5in1", "ISM_FSK", "FSK", "tests/bresser_5in1/01/g001_868.3M_250k.cu8", 250_000.0, 868_300_000.0, "ISM FSK Bresser 5-in-1 weather center 868.3 MHz capture"),
    _rtl433_spec("ism_fsk_bresser_6in1", "ISM_FSK", "FSK", "tests/bresser_6in1/01/g015_868.3M_1000k.cu8", 1_000_000.0, 868_300_000.0, "ISM FSK Bresser 6-in-1 weather center 868.3 MHz capture"),
    _rtl433_spec("ism_fsk_bresser_garden", "ISM_FSK", "FSK", "tests/bresser_garden/01/base_ack_0x8a_433.6M_1200k.cu8", 1_200_000.0, 433_600_000.0, "ISM FSK Bresser Garden valve 433.6 MHz capture"),
    _rtl433_spec("ism_fsk_cavius", "ISM_FSK", "FSK", "tests/cavius/door/CLOSE_g036_868.68M_250k.cu8", 250_000.0, 868_680_000.0, "ISM FSK Cavius alarm/door sensor 868.68 MHz capture"),
    _rtl433_spec("ism_fsk_chamberlain_cwpirc", "ISM_FSK", "FSK", "tests/chamberlain_cwpirc/01/g007_915M_1000k.cu8", 1_000_000.0, 915_000_000.0, "ISM FSK Chamberlain CWPIRC motion sensor 915 MHz capture"),
    _rtl433_spec("ism_fsk_continental_car", "ISM_FSK", "FSK", "tests/continental/72147-SNA-A01/01/panic_long_press_313.8M_1024k.cu8", 1_024_000.0, 313_800_000.0, "ISM FSK Continental car remote 313.8 MHz capture"),
    _rtl433_spec("ism_fsk_current_cost", "ISM_FSK", "FSK", "tests/current_cost/01/cc_2352watt.cu8", 250_000.0, 433_920_000.0, "ISM FSK CurrentCost power monitor capture"),
    _rtl433_spec("ism_fsk_danfoss_cfr", "ISM_FSK", "FSK", "tests/danfoss/CFR/dfile001.cu8", 250_000.0, 868_420_000.0, "ISM FSK Danfoss CFR thermostat capture"),
    _rtl433_spec("ism_fsk_directv", "ISM_FSK", "FSK", "tests/directv/01/g003_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM FSK DirecTV RC66RX remote 433.92 MHz capture"),
    _rtl433_spec("ism_fsk_ec3k", "ISM_FSK", "FSK", "tests/ec3k/01/gfile001.cu8", 250_000.0, 868_300_000.0, "ISM FSK Energy Count 3000 capture"),
    _rtl433_spec("ism_fsk_efergy_e2", "ISM_FSK", "FSK", "tests/efergy_e2_classic/02/gfile001.cu8", 250_000.0, 433_520_000.0, "ISM FSK Efergy e2 classic energy monitor capture"),
    _rtl433_spec("ism_fsk_efergy_optical", "ISM_FSK", "FSK", "tests/efergy_optical/01/gfile001.cu8", 250_000.0, 433_520_000.0, "ISM FSK Efergy optical energy monitor capture"),
    _rtl433_spec("ism_fsk_elero", "ISM_FSK", "FSK", "tests/elero/01/g003_869.4M_2048k.cu8", 2_048_000.0, 869_400_000.0, "ISM FSK Elero shutter remote 869.4 MHz capture"),
    _rtl433_spec("ism_fsk_elster_meter", "ISM_FSK", "FSK", "tests/elster/05/elster_t2_cleartext_nbrtable_msg7f_910M_2048k.cu8", 2_048_000.0, 910_000_000.0, "ISM FSK Elster utility meter 910 MHz capture"),
    _rtl433_spec("ism_fsk_emax", "ISM_FSK", "FSK", "tests/emax/01/g012_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM FSK Emax weather station 433.92 MHz capture"),
    _rtl433_spec("ism_fsk_emontx", "ISM_FSK", "FSK", "tests/emontx/01/g001_2500k.cu8", 2_500_000.0, 433_920_000.0, "ISM FSK OpenEnergyMonitor emonTx 2500k capture"),
    _rtl433_spec("ism_fsk_en2058", "ISM_FSK", "FSK", "tests/en2058/01/g004_433.92M_250k.cu8", 250_000.0, 433_920_000.0, "ISM FSK EN2058 sensor 433.92 MHz capture"),

    # --- SAT_PSK (+4 sdrmm + 24 Zenodo ATA distinct spacecraft/session captures -> m_c_total=30) ---
    _sdrmm_spec("sat_psk_meteor_hrpt_2m66", "SAT_PSK", "PSK", "hrpt_meteor_offair_2m66", "ci16_le", 2_661_600.0, 1_700_000_000.0, "Meteor-M N2-4 HRPT station", "CC-BY-SA-4.0", 2 * 1024 * 1024, "Meteor-M N2-4 HRPT L-band OQPSK downlink"),
    _sdrmm_spec("sat_psk_inmarsat_aero_48k", "SAT_PSK", "PSK", "inmarsat_aero_offair_48k", "ci16_le", 48_000.0, 1_545_000_000.0, "L-band Inmarsat RX", "AGPL-3.0", 2 * 1024 * 1024, "Inmarsat Classic Aero 600 bps P-channel BPSK downlink"),
    _sdrmm_spec("sat_psk_inmarsat_stdc_24k", "SAT_PSK", "PSK", "inmarsat_stdc_egc_24k", "ci16_le", 24_000.0, 1_541_450_000.0, "L-band Inmarsat RX", "CC-BY-SA-4.0", 2 * 1024 * 1024, "Inmarsat-C NCS common channel AOR-E BPSK downlink"),
    _sdrmm_spec("sat_psk_gps_l1_2m048", "SAT_PSK", "PSK", "gps_l1_opensky_2m048", "cf32_le", 2_048_000.0, 1_575_420_000.0, "FGI OSNMA GNSS RX", "AGPL-3.0", 2 * 1024 * 1024, "GPS L1 C/A BPSK-DSSS open-sky recording"),
    _zenodo_sigmf_spec("sat_psk_ce5_20201128_z4315066", "SAT_PSK", "PSK", 4315066, "CE5_2020-11-28T10:08:50.186873_0x.sigmf-data", "CE5_2020-11-28T10:08:50.186873_0x.sigmf-meta", "ci16_le", 1_920_000.0, 8_463_700_000.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "Chang'e 5 X-band telemetry 2020-11-28 (ATA)"),
    _zenodo_sigmf_spec("sat_psk_ce5_20201129_z4323363", "SAT_PSK", "PSK", 4323363, "CE5_2020-11-29T08:26:15.250602_0y.sigmf-data", "CE5_2020-11-29T08:26:15.250602_0y.sigmf-meta", "ci16_le", 40_960_000.0, 8_475_000_000.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "Chang'e 5 X-band wideband telemetry 2020-11-29 (ATA)"),
    _zenodo_sigmf_spec("sat_psk_ce5_20201212_z4331733", "SAT_PSK", "PSK", 4331733, "CE5_2020-12-12T15:47:52.308512_0x_1.sigmf-data", "CE5_2020-12-12T15:47:52.308512_0x_1.sigmf-meta", "ci16_le", 480_000.0, 8_471_252_500.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "Chang'e 5 X-band telemetry 2020-12-12 (ATA)"),
    _zenodo_sigmf_spec("sat_psk_ce5_20201213_z4347577", "SAT_PSK", "PSK", 4347577, "CE5_2020-12-13T16:29:22.310469_0x_1.sigmf-data", "CE5_2020-12-13T16:29:22.310469_0x_1.sigmf-meta", "ci16_le", 480_000.0, 8_471_252_500.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "Chang'e 5 X-band telemetry 2020-12-13 (ATA)"),
    _zenodo_sigmf_spec("sat_psk_ce5_20201219_z4393318", "SAT_PSK", "PSK", 4393318, "CE5_2020-12-19T15:19:39.013900_0x_1.sigmf-data", "CE5_2020-12-19T15:19:39.013900_0x_1.sigmf-meta", "ci16_le", 480_000.0, 8_471_252_500.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "Chang'e 5 X-band telemetry 2020-12-19 (ATA)"),
    _zenodo_sigmf_spec("sat_psk_ce5_20201220_z4409595", "SAT_PSK", "PSK", 4409595, "CE5_2020-12-20T17:31:55.078986_0x_3.sigmf-data", "CE5_2020-12-20T17:31:55.078986_0x_3.sigmf-meta", "ci16_le", 480_000.0, 8_486_285_000.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "Chang'e 5 X-band telemetry 2020-12-20 (ATA)"),
    _zenodo_sigmf_spec("sat_psk_voyager1_s1_z4521217", "SAT_PSK", "PSK", 4521217, "Voyager-1_2020-11-14T18:48:23.992418_0x.sigmf-data", "Voyager-1_2020-11-14T18:48:23.992418_0x.sigmf-meta", "ci16_le", 960_000.0, 8_419_700_000.0, "Allen Telescope Array USRP N32x", 2 * 1024 * 1024, "Voyager-1 X-band scan 1 2020-11-14 (ATA)"),
    _zenodo_sigmf_spec("sat_psk_voyager1_s2_z4522166", "SAT_PSK", "PSK", 4522166, "Voyager-1_2020-11-14T19:27:10.955064_0x.sigmf-data", "Voyager-1_2020-11-14T19:27:10.955064_0x.sigmf-meta", "ci16_le", 960_000.0, 8_419_700_000.0, "Allen Telescope Array USRP N32x", 2 * 1024 * 1024, "Voyager-1 X-band scan 2 2020-11-14 (ATA)"),
    _zenodo_sigmf_spec("sat_psk_voyager1_s3_z4524683", "SAT_PSK", "PSK", 4524683, "Voyager-1_2020-11-14T20:04:38.919535_0x.sigmf-data", "Voyager-1_2020-11-14T20:04:38.919535_0x.sigmf-meta", "ci16_le", 960_000.0, 8_419_700_000.0, "Allen Telescope Array USRP N32x", 2 * 1024 * 1024, "Voyager-1 X-band scan 3 2020-11-14 (ATA)"),
    _zenodo_sigmf_spec("sat_psk_voyager1_s4_z4527040", "SAT_PSK", "PSK", 4527040, "Voyager-1_2020-11-14T20:41:11.651968_0x.sigmf-data", "Voyager-1_2020-11-14T20:41:11.651968_0x.sigmf-meta", "ci16_le", 960_000.0, 8_419_700_000.0, "Allen Telescope Array USRP N32x", 2 * 1024 * 1024, "Voyager-1 X-band scan 4 2020-11-14 (ATA)"),
    _zenodo_sigmf_spec("sat_psk_tianwen1_z4568100", "SAT_PSK", "PSK", 4568100, "Tianwen-1_2021-02-13T21:42:03.868296_x.sigmf-data", "Tianwen-1_2021-02-13T21:42:03.868296_x.sigmf-meta", "ci16_le", 480_000.0, 8_430_540_000.0, "Allen Telescope Array USRP N320", 2 * 1024 * 1024, "Tianwen-1 Mars orbit X-band telemetry (ATA)"),
    _zenodo_sigmf_spec("sat_psk_queqiao_z5759377", "SAT_PSK", "PSK", 5759377, "Queqiao_2021-09-19_X.sigmf-data", "Queqiao_2021-09-19_X.sigmf-meta", "ci16_le", 480_000.0, 2_234_500_000.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "Queqiao S-band telemetry downlink (ATA)"),
    _zenodo_sigmf_spec("sat_psk_lucy_p1_z5577180", "SAT_PSK", "PSK", 5577180, "Lucy-2021-10-17-ATA-part1-polX.sigmf-data", "Lucy-2021-10-17-ATA-part1-polX.sigmf-meta", "ci16_le", 1_920_000.0, 8_445_600_000.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "Lucy spacecraft X-band part 1 (ATA)"),
    _zenodo_sigmf_spec("sat_psk_lucy_p2_z5582218", "SAT_PSK", "PSK", 5582218, "Lucy-2021-10-17-ATA-part2-polX.sigmf-data", "Lucy-2021-10-17-ATA-part2-polX.sigmf-meta", "ci16_le", 1_920_000.0, 8_445_600_000.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "Lucy spacecraft X-band part 2 (ATA)"),
    _zenodo_sigmf_spec("sat_psk_jwst_z5812277", "SAT_PSK", "PSK", 5812277, "JWST_2021-12-26T07:13:56.865585_0x_excerpt.sigmf-data", "JWST_2021-12-26T07:13:56.865585_0x_excerpt.sigmf-meta", "ci16_le", 3_840_000.0, 2_270_500_000.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "James Webb Space Telescope S-band telemetry (ATA)"),
    _zenodo_sigmf_spec("sat_psk_equuleus_z7422673", "SAT_PSK", "PSK", 7422673, "EQUL_2022-11-16T15:26:59_1ax.sigmf-data", "EQUL_2022-11-16T15:26:59_1ax.sigmf-meta", "ci16_le", 1_920_000.0, 8_443_500_000.0, "Allen Telescope Array USRP N32x", 2 * 1024 * 1024, "Artemis I EQUULEUS X-band telemetry (ATA)"),
    _zenodo_sigmf_spec("sat_psk_euclid_z8111510", "SAT_PSK", "PSK", 8111510, "Euclid_2023-07-02T06:58:19_part2.sigmf-data", "Euclid_2023-07-02T06:58:19_part2.sigmf-meta", "ci8", 2_048_000.0, 8_455_000_000.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "Euclid spacecraft X-band telemetry (ATA)"),
    _zenodo_sigmf_spec("sat_psk_stereoa_z8222648", "SAT_PSK", "PSK", 8222648, "STEREO-A_20230804_4gx.sigmf-data", "STEREO-A_20230804_4gx.sigmf-meta", "ci16_le", 480_000.0, 8_443_540_000.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "STEREO-A space weather beacon X-band (ATA)"),
    _zenodo_sigmf_spec("sat_psk_osirisrex_z8418286", "SAT_PSK", "PSK", 8418286, "ORX_2023-09-24T14_35_35_2048ksps_0x.sigmf-data", "ORX_2023-09-24T14_35_35_2048ksps_0x.sigmf-meta", "ci16_le", 2_048_000.0, 8_445_800_000.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "OSIRIS-REx reentry X-band telemetry (ATA)"),
    _zenodo_sigmf_spec("sat_psk_psyche_s1_z10003647", "SAT_PSK", "PSK", 10003647, "Psyche_2023-10-13T15_51_16_128ksps_0x.sigmf-data", "Psyche_2023-10-13T15_51_16_128ksps_0x.sigmf-meta", "ci16_le", 128_000.0, 8_417_525_000.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "Psyche launch X-band session 1 (ATA)"),
    _zenodo_sigmf_spec("sat_psk_psyche_s2_z10023378", "SAT_PSK", "PSK", 10023378, "Psyche_2023-10-13T18_10_43_0x.sigmf-data", "Psyche_2023-10-13T18_10_43_0x.sigmf-meta", "ci8", 4_096_000.0, 8_417_000_000.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "Psyche launch X-band session 2 (ATA)"),
    _zenodo_sigmf_spec("sat_psk_hera_z14060873", "SAT_PSK", "PSK", 14060873, "HERA_2024-10-07T17_06_x.sigmf-data", "HERA_2024-10-07T17_06_x.sigmf-meta", "ci8", 2_048_000.0, 8_435_750_000.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "Hera spacecraft X-band telemetry (ATA)"),
    _zenodo_sigmf_spec("sat_psk_escapade_z17623374", "SAT_PSK", "PSK", 17623374, "ESCAPADE_Blue_2025-11-14T12_10_3cx.sigmf-data", "ESCAPADE_Blue_2025-11-14T12_10_3cx.sigmf-meta", "ci8", 256_000.0, 8_417_100_000.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "ESCAPADE-Blue X-band telemetry (ATA)"),
    _zenodo_sigmf_spec("sat_psk_roman_z22671458", "SAT_PSK", "PSK", 22671458, "Roman_2026-08-31T05_32_24_carrier.sigmf-data", "Roman_2026-08-31T05_32_24_carrier.sigmf-meta", "ci16_le", 256_000.0, 2_258_078_000.0, "Allen Telescope Array USRP N321", 2 * 1024 * 1024, "Roman Space Telescope S-band telemetry (ATA)"),

    # --- LORA_CSS (+5 independent captures from Newspicel/sdrmm -> m_c_total=7) ---
    _sdrmm_spec("lora_css_epfl_sf10_weak_500k", "LORA_CSS", "CSS", "lora_epfl_sf10_weak_500k", "cf32_le", 500_000.0, 862_500_000.0, "USRP-2920", "AGPL-3.0", 4 * 1024 * 1024, "LoRa SF10 BW250 -14 dB drone telemetry"),
    _sdrmm_spec("lora_css_epfl_sf7_offgrid_250k", "LORA_CSS", "CSS", "lora_epfl_sf7_offgrid_250k", "cf32_le", 250_000.0, 868_100_000.0, "USRP-2920", "AGPL-3.0", 4 * 1024 * 1024, "LoRa SF7 BW125 off-grid capture"),
    _sdrmm_spec("lora_css_epfl_sf7_strong_250k", "LORA_CSS", "CSS", "lora_epfl_sf7_strong_250k", "cf32_le", 250_000.0, 868_100_000.0, "USRP-2920", "AGPL-3.0", 4 * 1024 * 1024, "LoRa SF7 BW125 high-SNR capture"),
    _sdrmm_spec("lora_css_epfl_sf7_weak_250k", "LORA_CSS", "CSS", "lora_epfl_sf7_weak_250k", "cf32_le", 250_000.0, 868_100_000.0, "USRP-2920", "AGPL-3.0", 4 * 1024 * 1024, "LoRa SF7 BW125 low-SNR capture"),
    _sdrmm_spec("lora_css_grlorasdr_sf7_250k", "LORA_CSS", "CSS", "lora_grlorasdr_sf7_250k", "cf32_le", 250_000.0, 868_100_000.0, "gr-lora_sdr", "AGPL-3.0", 4 * 1024 * 1024, "LoRa SF7 BW125 gr-lora_sdr capture"),

    # --- WIFI_OFDM (+8 independent device traces from Zenodo 20186947 -> m_c_total=9) ---
    *(
        WildRFCaptureSpec(
            capture_id=f"wifi_ofdm_rffi_z20186947_{tag}",
            protocol="WIFI_OFDM",
            modulation_family="OFDM",
            source_name="Zenodo (20186947)",
            source_url=f"https://zenodo.org/api/records/20186947/files/{fname}/content",
            meta_url=None,
            license="CC-BY-4.0",
            datatype="npy",
            sample_rate_hz=20_000_000.0,
            center_freq_hz=2_412_000_000.0,
            hardware="GNU Radio Wi-Fi RFFI",
            is_wideband_multi_emitter=False,
            max_download_bytes=2 * 1024 * 1024,
            description=f"Wi-Fi protocol-level complex64 IQ trace ({fname})",
        )
        for tag, fname in (
            ("legit_01", "legitimate_device_01.npy"),
            ("legit_02", "legitimate_device_02.npy"),
            ("legit_03", "legitimate_device_03.npy"),
            ("legit_04", "legitimate_device_04.npy"),
            ("atk_05", "attacker_device_05_impersonates_01.npy"),
            ("atk_06", "attacker_device_06_impersonates_02.npy"),
            ("atk_07", "attacker_device_07_impersonates_03.npy"),
            ("atk_08", "attacker_device_08_impersonates_04.npy"),
        )
    ),

    # --- WIFI_DSSS (+1 from Newspicel/sdrmm -> m_c_total=2) ---
    _sdrmm_spec("wifi_dsss_cck_sdrmm_20m", "WIFI_DSSS", "DSSS", "remote_id_wifi_cck_20m", "cf32_le", 20_000_000.0, 2_412_000_000.0, "USRP X310", "AGPL-3.0", 4 * 1024 * 1024, "Wi-Fi channel 1 802.11b CCK 11 Mbit/s frame"),

    # --- GSM_GMSK (+3 off-air captures from ptrkrysik/test_data -> m_c_total=4) ---
    *(
        WildRFCaptureSpec(
            capture_id=cid,
            protocol="GSM_GMSK",
            modulation_family="GMSK",
            source_name="ptrkrysik/test_data (gr-gsm)",
            source_url=f"https://raw.githubusercontent.com/ptrkrysik/test_data/master/{fname}",
            meta_url=None,
            license="GPL-3.0",
            datatype="cf32_le",
            sample_rate_hz=1_000_000.0,
            center_freq_hz=935_000_000.0,
            hardware="RTL-SDR / USRP (gr-gsm)",
            is_wideband_multi_emitter=False,
            max_download_bytes=4 * 1024 * 1024,
            description=desc,
        )
        for cid, fname, desc in (
            ("gsm_gmsk_vf_call6_cfile", "vf_call6_a725_d174_g5_Kc1EF00BAB3BAC7002.cfile", "Off-air GSM call burst cfile capture (airprobe/gr-gsm)"),
            ("gsm_gmsk_sms_dl_cfile", "sms_multirtl_downlink_tail.cfile", "Off-air GSM SMS downlink cfile capture (gr-gsm)"),
            ("gsm_gmsk_sms_ul_cfile", "sms_multirtl_uplink_tail.cfile", "Off-air GSM SMS uplink cfile capture (gr-gsm)"),
        )
    ),

    # --- DMR_FSK (+2 from Newspicel/sdrmm -> m_c_total=3) ---
    _sdrmm_spec("dmr_fsk_capplus_48k", "DMR_FSK", "FSK", "dmr_capacity_plus_48k", "cf32_le", 48_000.0, 446_000_000.0, "SDR RX", "AGPL-3.0", 4 * 1024 * 1024, "DMR Motorola Capacity Plus rest channel"),
    _sdrmm_spec("dmr_fsk_tier3_48k", "DMR_FSK", "FSK", "dmr_tier3_control_48k", "cf32_le", 48_000.0, 446_000_000.0, "SDR RX", "AGPL-3.0", 4 * 1024 * 1024, "DMR Tier III control channel"),

    # --- ADSB_OOK (+1 from antirez/dump1090 -> m_c_total=3) ---
    WildRFCaptureSpec(
        capture_id="adsb_ook_dump1090_2m",
        protocol="ADSB_OOK",
        modulation_family="OOK",
        source_name="antirez/dump1090",
        source_url="https://raw.githubusercontent.com/antirez/dump1090/master/testfiles/modes1.bin",
        meta_url=None,
        license="BSD-3-Clause",
        datatype="cu8",
        sample_rate_hz=2_000_000.0,
        center_freq_hz=1_090_000_000.0,
        hardware="RTL-SDR",
        is_wideband_multi_emitter=False,
        max_download_bytes=4 * 1024 * 1024,
        description="Off-air 1090 MHz ADS-B RTL-SDR cu8 reference capture (dump1090)",
    ),

    # --- FM_WBFM (+1 from Newspicel/sdrmm -> m_c_total=3) ---
    _sdrmm_spec("fm_wbfm_sdrmm_99m9_240k", "FM_WBFM", "FM", "wfm_offair_99m9_240k", "cf32_le", 240_000.0, 99_900_000.0, "HackRF One", "AGPL-3.0", 4 * 1024 * 1024, "Off-air broadcast FM at 99.9 MHz"),

    # --- NBIOT_OFDM (+1 uplink from Zenodo 18202739 -> m_c_total=2) ---
    _zenodo_sigmf_spec("nbiot_ofdm_zenodo_ul_320k", "NBIOT_OFDM", "OFDM", 18202739, "V16-beacon-NB-IoT-uplink-20251231.sigmf-data", "V16-beacon-NB-IoT-uplink-20251231.sigmf-meta", "ci16_le", 320_000.0, 832_300_000.0, "SDR RX", 2 * 1024 * 1024, "Cellular NB-IoT V16 beacon uplink recording"),

    # --- NR5G_OFDM (4 captures: 3 Zenodo Murcia n78 + 1 GitHub nr-sib1 -> m_c_total=4) ---
    _zenodo_sigmf_spec("nr5g_ofdm_orange_z15966485", "NR5G_OFDM", "OFDM", 15966485, "n78_Orange_2025-07-15_ch0.sigmf-data", "n78_Orange_2025-07-15_ch0.sigmf-meta", "ci16_le", 122_880_000.0, 3_650_000_000.0, "USRP N310", 2 * 1024 * 1024, "5G NR n78 Orange cell capture (Murcia)"),
    _zenodo_sigmf_spec("nr5g_ofdm_movistar_z15966348", "NR5G_OFDM", "OFDM", 15966348, "n78_Movistar_2025-07-15_ch0.sigmf-data", "n78_Movistar_2025-07-15_ch0.sigmf-meta", "ci16_le", 122_880_000.0, 3_550_000_000.0, "USRP N310", 2 * 1024 * 1024, "5G NR n78 Movistar cell capture (Murcia)"),
    _zenodo_sigmf_spec("nr5g_ofdm_vodafone_z15966589", "NR5G_OFDM", "OFDM", 15966589, "n78_Vodafone_2025-07-15_ch0.sigmf-data", "n78_Vodafone_2025-07-15_ch0.sigmf-meta", "ci16_le", 122_880_000.0, 3_750_000_000.0, "USRP N310", 2 * 1024 * 1024, "5G NR n78 Vodafone cell capture (Murcia)"),
    WildRFCaptureSpec(
        capture_id="nr5g_ofdm_nrsib1_pluto",
        protocol="NR5G_OFDM",
        modulation_family="OFDM",
        source_name="zackiles/nr-sib1 (SigMF)",
        source_url="https://raw.githubusercontent.com/zackiles/nr-sib1/main/crates/nr-sib1/tests/fixtures/n3-sib1/capture.sigmf-data",
        meta_url="https://raw.githubusercontent.com/zackiles/nr-sib1/main/crates/nr-sib1/tests/fixtures/n3-sib1/capture.sigmf-meta",
        license="MIT",
        datatype="ci32_le",
        sample_rate_hz=7_680_000.0,
        center_freq_hz=1_876_954_000.0,
        hardware="PlutoSDR",
        is_wideband_multi_emitter=False,
        max_download_bytes=2 * 1024 * 1024,
        description="5G NR Band n3 SIB1 PlutoSDR off-air capture",
    ),

    # --- BT_GFSK (4 off-air USRP captures from greatscottgadgets/gr-bluetooth -> m_c_total=4) ---
    *(
        WildRFCaptureSpec(
            capture_id=f"bt_gfsk_grbt_{stem}",
            protocol="BT_GFSK",
            modulation_family="GFSK",
            source_name="greatscottgadgets/gr-bluetooth",
            source_url=f"https://raw.githubusercontent.com/greatscottgadgets/gr-bluetooth/master/samples/{stem}.cfile",
            meta_url=None,
            license="GPL-2.0",
            datatype="cf32_le",
            sample_rate_hz=sr,
            center_freq_hz=cf,
            hardware="USRP",
            is_wideband_multi_emitter=False,
            max_download_bytes=4 * 1024 * 1024,
            description=desc,
        )
        for stem, sr, cf, desc in (
            ("headset1", 8_000_000.0, 2_476_500_000.0, "Bluetooth headset & phone call 8 Msps USRP capture"),
            ("headset2", 4_000_000.0, 2_476_000_000.0, "Bluetooth headset & phone call 4 Msps USRP capture"),
            ("headset3", 2_000_000.0, 2_476_000_000.0, "Bluetooth headset & phone call 2 Msps USRP capture"),
            ("keyboard1", 8_000_000.0, 2_476_500_000.0, "Bluetooth keyboard typing 8 Msps USRP capture"),
        )
    ),

    # --- TETRA_DQPSK (3 captures from Newspicel/sdrmm -> m_c_total=3) ---
    _sdrmm_spec("tetra_dqpsk_call_48k", "TETRA_DQPSK", "PSK", "tetra_call_offair_48k", "ci16_le", 48_000.0, 390_000_000.0, "SDR RX", "CC-BY-SA-4.0", 2 * 1024 * 1024, "TETRA downlink group call"),
    _sdrmm_spec("tetra_dqpsk_scbs_50k", "TETRA_DQPSK", "PSK", "tetra_scbs_offair_50k", "ci16_le", 50_000.0, 390_000_000.0, "SDR RX", "Apache-2.0", 2 * 1024 * 1024, "TETRA single-carrier base station control channel"),
    _sdrmm_spec("tetra_dqpsk_weak_144k", "TETRA_DQPSK", "PSK", "tetra_weak_offair_144k", "ci16_le", 144_000.0, 390_000_000.0, "SDR RX", "Apache-2.0", 2 * 1024 * 1024, "TETRA control channel with fading"),

    # --- FLEX_FSK (3 captures from Newspicel/sdrmm -> m_c_total=3) ---
    _sdrmm_spec("flex_fsk_p2000_48k", "FLEX_FSK", "FSK", "flex_p2000_offair_48k", "cf32_le", 48_000.0, 169_650_000.0, "SDR RX", "AGPL-3.0", 2 * 1024 * 1024, "FLEX 1600/2 P2000 paging channel"),
    _sdrmm_spec("flex_fsk_us_frag_48k", "FLEX_FSK", "FSK", "flex_us_fragments_48k", "cf32_le", 48_000.0, 929_940_000.0, "SDR RX", "AGPL-3.0", 2 * 1024 * 1024, "FLEX 1600/4 US 929.94 MHz paging capture"),
    _sdrmm_spec("flex_fsk_us_long_48k", "FLEX_FSK", "FSK", "flex_us_long_address_48k", "cf32_le", 48_000.0, 929_615_000.0, "SDR RX", "AGPL-3.0", 2 * 1024 * 1024, "FLEX 3200/4 US 929.615 MHz paging capture"),

    # --- NXDN_FSK (3 captures from Newspicel/sdrmm -> m_c_total=3) ---
    _sdrmm_spec("nxdn_fsk_48_12k", "NXDN_FSK", "FSK", "nxdn48_offair_12k", "cf32_le", 12_000.0, 447_100_000.0, "SDR RX", "AGPL-3.0", 2 * 1024 * 1024, "NXDN48 off-air group voice call"),
    _sdrmm_spec("nxdn_fsk_96_48k", "NXDN_FSK", "FSK", "nxdn96_offair_48k", "cf32_le", 48_000.0, 447_100_000.0, "SDR RX", "AGPL-3.0", 2 * 1024 * 1024, "NXDN96 off-air group voice call"),
    _sdrmm_spec("nxdn_fsk_addr_48k", "NXDN_FSK", "FSK", "nxdn_addressed_48k", "cf32_le", 48_000.0, 447_100_000.0, "SDR RX", "AGPL-3.0", 2 * 1024 * 1024, "NXDN addressed channel capture"),

    # --- P25_FSK (2 captures from Newspicel/sdrmm -> m_c_total=2) ---
    _sdrmm_spec("p25_fsk_p1_city_48k", "P25_FSK", "FSK", "p25_mmr_city_offair_48k", "cf32_le", 48_000.0, 165_000_000.0, "SDR RX", "AGPL-3.0", 2 * 1024 * 1024, "P25 Phase 1 control channel"),
    _sdrmm_spec("p25_fsk_p2_idle_48k", "P25_FSK", "FSK", "p25p2_mmr_idle_48k", "cf32_le", 48_000.0, 165_000_000.0, "SDR RX", "AGPL-3.0", 2 * 1024 * 1024, "P25 Phase 2 idle voice channel"),

    # --- TETRAPOL_GMSK (2 captures from Newspicel/sdrmm -> m_c_total=2) ---
    _sdrmm_spec("tetrapol_gmsk_ctrl_48k", "TETRAPOL_GMSK", "GMSK", "tetrapol_control_48k", "cf32_le", 48_000.0, 390_000_000.0, "SDR RX", "AGPL-3.0", 2 * 1024 * 1024, "Tetrapol control channel"),
    _sdrmm_spec("tetrapol_gmsk_traf_48k", "TETRAPOL_GMSK", "GMSK", "tetrapol_traffic_48k", "cf32_le", 48_000.0, 390_000_000.0, "SDR RX", "AGPL-3.0", 2 * 1024 * 1024, "Tetrapol traffic channel"),

    # --- RADIO_CLOCK_ASK (3 captures from Newspicel/sdrmm -> m_c_total=3) ---
    _sdrmm_spec("radio_clock_dcf77_2k", "RADIO_CLOCK_ASK", "OOK", "radio_clock_dcf77_offair_2k", "cf32_le", 2_000.0, 77_500.0, "KiwiSDR", "AGPL-3.0", 2 * 1024 * 1024, "DCF77 77.5 kHz time signal"),
    _sdrmm_spec("radio_clock_jjy_2k", "RADIO_CLOCK_ASK", "OOK", "radio_clock_jjy_offair_2k", "cf32_le", 2_000.0, 40_000.0, "KiwiSDR", "AGPL-3.0", 2 * 1024 * 1024, "JJY 40 kHz time signal"),
    _sdrmm_spec("radio_clock_wwvb_2k", "RADIO_CLOCK_ASK", "OOK", "radio_clock_wwvb_offair_2k", "cf32_le", 2_000.0, 60_000.0, "KiwiSDR", "AGPL-3.0", 2 * 1024 * 1024, "WWVB 60 kHz time signal"),

    # --- CW_HF_WAV (6 stereo 2-ch PCM .wav wideband HF IQ captures from Zenodo 858422 -> m_c_total=6) ---
    *(
        WildRFCaptureSpec(
            capture_id=f"cw_hf_wav_kc2lrc_{hhmm}",
            protocol="CW_HF_WAV",
            modulation_family="MULTI_EMITTER",
            source_name="Zenodo (858422)",
            source_url=f"https://zenodo.org/api/records/858422/files/KC2LRC_20170821_{hhmm}_14091kHz.wav/content",
            meta_url=None,
            license="CC-BY-4.0",
            datatype="wav_iq",
            sample_rate_hz=192_000.0,
            center_freq_hz=14_091_000.0,
            hardware="20m Wideband SDR (stereo IQ WAV)",
            is_wideband_multi_emitter=True,
            max_download_bytes=2 * 1024 * 1024,
            description=f"20m CW wideband stereo 2-ch PCM WAV IQ recording ({hhmm} UTC)",
        )
        for hhmm in ("120242", "121500", "123000", "124500", "130000", "131500")
    ),

    # --- Additional distinct single-capture unseen-protocol controls (valid >= 8192 samples) ---
    _sdrmm_spec("ais_gmsk_offair_24k", "AIS_GMSK", "GMSK", "ais_offair_24k", "cf32_le", 24_000.0, 161_975_000.0, "SDR RX", "AGPL-3.0", 2 * 1024 * 1024, "AIS maritime GMSK off-air capture"),
    _sdrmm_spec("uat_fsk_ref_2m083", "UAT_FSK", "FSK", "uat_reference_2m083", "cf32_le", 2_083_334.0, 978_000_000.0, "dump978", "AGPL-3.0", 2 * 1024 * 1024, "978 MHz UAT FSK aviation downlink"),
    _sdrmm_spec("vhf_vdl2_d8psk_48k", "VHF_VDL2_D8PSK", "PSK", "vdl2_offair_48k", "cf32_le", 48_000.0, 136_975_000.0, "SDR RX", "AGPL-3.0", 2 * 1024 * 1024, "VDL Mode 2 VHF aviation D8PSK capture"),
)

SURVEY_SOURCES = SURVEY_SOURCES + _EXPANDED_SURVEY_SOURCES

# ---------------------------------------------------------------------------
# v4.0 Wild RF Corpus Expansion (independent real-hardware acquisitions for
# under-calibrated physical super-families + INFO_OK SAT_PSK calibration)
# ---------------------------------------------------------------------------

_DRAMIREZBE_FM_RAW = "https://raw.githubusercontent.com/dramirezbe/DataBase-IQ-FM-88MHz-108MHz/main"
_LCLINKOUS_FM_RAW = "https://raw.githubusercontent.com/LC-Linkous/hackRF_python/main/hackrfpy/tests/fm_reference"
_CODEISFIRE_NR_RAW = "https://raw.githubusercontent.com/CodeIsFire/GNU-RADIO/main/IQsamples"
_OSU_LORA_DAY1 = "https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/LoRa-Dataset/Diff_Days_Indoor_Setup/Day1"


def _zenodo_sigmf_v40_spec(
    capture_id: str,
    protocol: str,
    modulation_family: str,
    record_id: int,
    stem: str,
    datatype: str,
    sample_rate_hz: float,
    center_freq_hz: float,
    hardware: str,
    max_download_bytes: int,
    description: str,
) -> WildRFCaptureSpec:
    base = f"https://zenodo.org/api/records/{record_id}/files/{stem}"
    return WildRFCaptureSpec(
        capture_id=capture_id,
        protocol=protocol,
        modulation_family=modulation_family,
        source_name=f"Zenodo ({record_id})",
        source_url=f"{base}.sigmf-data/content",
        meta_url=f"{base}.sigmf-meta/content",
        license="CC-BY-4.0",
        datatype=datatype,
        sample_rate_hz=sample_rate_hz,
        center_freq_hz=center_freq_hz,
        hardware=hardware,
        is_wideband_multi_emitter=False,
        max_download_bytes=max_download_bytes,
        description=description,
    )


_V40_EXPANSION_SOURCES: tuple[WildRFCaptureSpec, ...] = (
    # --- WIFI_OFDM (+16 independent 802.11ac OFDM recordings from Zenodo 10450181 -> OFDM +16) ---
    *(
        WildRFCaptureSpec(
            capture_id=f"wifi_ofdm_z10450181_{mcs.lower()}_{rep}",
            protocol="WIFI_OFDM",
            modulation_family="OFDM",
            source_name="Zenodo (10450181)",
            source_url=f"https://zenodo.org/api/records/10450181/files/WLAN_laptop_refMeas_{mcs}_{rep}.bin/content",
            meta_url=None,
            license="CC-BY-4.0",
            datatype="cf64_le",
            sample_rate_hz=200_000_000.0,
            center_freq_hz=2_467_000_000.0,
            hardware="Intel 8265NGW / NI PXIe-5840",
            is_wideband_multi_emitter=False,
            max_download_bytes=2 * 1024 * 1024,
            description=f"IEEE 802.11ac OFDM 20 MHz ch12 {mcs} {rep} chamber IQ recording",
        )
        for mcs in ("M3", "M5", "M6", "M8")
        for rep in ("rep1", "rep2", "rep3", "rep4")
    ),

    # --- NR5G_OFDM (+5 independent over-the-air 5G NR captures -> OFDM +5) ---
    WildRFCaptureSpec(
        capture_id="nr5g_ofdm_codeisfire_15m36",
        protocol="NR5G_OFDM",
        modulation_family="OFDM",
        source_name="CodeIsFire/GNU-RADIO (SigMF)",
        source_url=f"{_CODEISFIRE_NR_RAW}/rx-waveform-td-rec-0-2023_02_23-17_01_38_653.sigmf-data",
        meta_url=f"{_CODEISFIRE_NR_RAW}/rx-waveform-td-rec-0-2023_02_23-17_01_38_653.sigmf-meta",
        license="MIT",
        datatype="cf32_le",
        sample_rate_hz=15_360_000.0,
        center_freq_hz=3_600_000_000.0,
        hardware="USRP X310",
        is_wideband_multi_emitter=False,
        max_download_bytes=2 * 1024 * 1024,
        description="5G NR FR1 downlink waveform (15.36 MS/s, USRP X310)",
    ),
    WildRFCaptureSpec(
        capture_id="nr5g_ofdm_codeisfire_30m72",
        protocol="NR5G_OFDM",
        modulation_family="OFDM",
        source_name="CodeIsFire/GNU-RADIO (SigMF)",
        source_url=f"{_CODEISFIRE_NR_RAW}/rx-waveform-td-rec-0-2023_02_23-17_02_40_875.sigmf-data",
        meta_url=f"{_CODEISFIRE_NR_RAW}/rx-waveform-td-rec-0-2023_02_23-17_02_40_875.sigmf-meta",
        license="MIT",
        datatype="cf32_le",
        sample_rate_hz=30_720_000.0,
        center_freq_hz=3_600_000_000.0,
        hardware="USRP X310",
        is_wideband_multi_emitter=False,
        max_download_bytes=2 * 1024 * 1024,
        description="5G NR FR1 downlink waveform (30.72 MS/s, USRP X310)",
    ),

    # --- LORA_CSS (+25 independent LoPy4 devices from OSU NetSTAR LoRa RFFP -> CSS +25) ---
    *(
        WildRFCaptureSpec(
            capture_id=f"lora_css_osu_day1_dev{dev:02d}",
            protocol="LORA_CSS",
            modulation_family="CSS",
            source_name="OSU NetSTAR Lab (LoRa RFFP)",
            source_url=f"{_OSU_LORA_DAY1}/Device{dev}/IQ_1.dat",
            meta_url=None,
            license="OSU-Academic-Research",
            datatype="cf32_le",
            sample_rate_hz=1_000_000.0,
            center_freq_hz=915_000_000.0,
            hardware="USRP B210 / Pycom LoPy4",
            is_wideband_multi_emitter=False,
            max_download_bytes=2 * 1024 * 1024,
            description=f"915 MHz over-the-air LoRa CSS frame from distinct transmitter Device{dev} (USRP B210)",
        )
        for dev in range(1, 26)
    ),

    # --- CW_HF_WAV (+24 stereo 2-ch PCM WAV wideband HF captures -> MULTI_EMITTER +24) ---
    *(
        WildRFCaptureSpec(
            capture_id=f"cw_hf_wav_kc2lrc_{hhmm}",
            protocol="CW_HF_WAV",
            modulation_family="MULTI_EMITTER",
            source_name="Zenodo (858422)",
            source_url=f"https://zenodo.org/api/records/858422/files/KC2LRC_20170821_{hhmm}_14091kHz.wav/content",
            meta_url=None,
            license="CC-BY-4.0",
            datatype="wav_iq",
            sample_rate_hz=192_000.0,
            center_freq_hz=14_091_000.0,
            hardware="20m Wideband SDR (stereo IQ WAV)",
            is_wideband_multi_emitter=True,
            max_download_bytes=2 * 1024 * 1024,
            description=f"20m CW wideband stereo 2-ch PCM WAV IQ recording ({hhmm} UTC)",
        )
        for hhmm in ("133000", "134500", "140000", "141500", "143000", "150000", "151500", "153000")
    ),
    *(
        WildRFCaptureSpec(
            capture_id=f"cw_hf_wav_vu2ptt_30m_{tag.lower()}",
            protocol="CW_HF_WAV",
            modulation_family="MULTI_EMITTER",
            source_name="Zenodo (851363)",
            source_url=f"https://zenodo.org/api/records/851363/files/VU2PTT_wideband_10029_10221kHz_20170821_{tag}.wav/content",
            meta_url=None,
            license="CC-BY-4.0",
            datatype="wav_iq",
            sample_rate_hz=192_000.0,
            center_freq_hz=10_125_000.0,
            hardware="30m Wideband SDR (stereo IQ WAV)",
            is_wideband_multi_emitter=True,
            max_download_bytes=2 * 1024 * 1024,
            description=f"30m wideband stereo 2-ch PCM WAV IQ recording ({tag})",
        )
        for tag in ("1430UT", "1500UT", "1600UT", "1700UT", "1800UT", "1900UT", "2000UT", "2045UT")
    ),
    *(
        WildRFCaptureSpec(
            capture_id=f"cw_hf_wav_vu2ptt_40m_{tag.lower()}",
            protocol="CW_HF_WAV",
            modulation_family="MULTI_EMITTER",
            source_name="Zenodo (848699)",
            source_url=f"https://zenodo.org/api/records/848699/files/VU2PTT_wideband_6974_7166kHz_20170821_{tag}.wav/content",
            meta_url=None,
            license="CC-BY-4.0",
            datatype="wav_iq",
            sample_rate_hz=192_000.0,
            center_freq_hz=7_070_000.0,
            hardware="40m Wideband SDR (stereo IQ WAV)",
            is_wideband_multi_emitter=True,
            max_download_bytes=2 * 1024 * 1024,
            description=f"40m wideband stereo 2-ch PCM WAV IQ recording ({tag})",
        )
        for tag in ("1730UT", "1745UT", "1800UT", "1815UT", "1830UT", "1845UT", "1900UT", "1915UT")
    ),

    # --- FM_WBFM (+28 independent real-hardware WBFM captures -> FM_ANALOG +28) ---
    *(
        WildRFCaptureSpec(
            capture_id=f"fm_wbfm_hackrf_98m_rec{idx:02d}",
            protocol="FM_WBFM",
            modulation_family="WBFM",
            source_name="dramirezbe/DataBase-IQ-FM (SigMF)",
            source_url=f"{_DRAMIREZBE_FM_RAW}/{idx:02d}_98MHz_20Ms_L16dB_G16dB_NoAmp.sigmf-data",
            meta_url=f"{_DRAMIREZBE_FM_RAW}/{idx:02d}_98MHz_20Ms_L16dB_G16dB_NoAmp.sigmf-meta",
            license="Public-Research",
            datatype="ci8_le",
            sample_rate_hz=20_000_000.0,
            center_freq_hz=98_000_000.0,
            hardware="HackRF One",
            is_wideband_multi_emitter=False,
            max_download_bytes=1024 * 1024,
            description=f"88-108 MHz FM broadcast band off-air HackRF capture #{idx:02d} (20 MS/s)",
        )
        for idx in range(1, 25)
    ),
    WildRFCaptureSpec(
        capture_id="fm_wbfm_hackrf_98m1_8m",
        protocol="FM_WBFM",
        modulation_family="WBFM",
        source_name="LC-Linkous/hackRF_python (SigMF)",
        source_url=f"{_LCLINKOUS_FM_RAW}/fm_98.1MHz_8Msps.iq",
        meta_url=f"{_LCLINKOUS_FM_RAW}/fm_98.1MHz_8Msps.sigmf-meta",
        license="GPL-2.0",
        datatype="ci8",
        sample_rate_hz=8_000_000.0,
        center_freq_hz=98_100_000.0,
        hardware="HackRF One",
        is_wideband_multi_emitter=False,
        max_download_bytes=1024 * 1024,
        description="98.1 MHz WBFM off-air capture (HackRF One, 8 MS/s)",
    ),
    WildRFCaptureSpec(
        capture_id="fm_wbfm_hackrf_103m7_8m",
        protocol="FM_WBFM",
        modulation_family="WBFM",
        source_name="LC-Linkous/hackRF_python (SigMF)",
        source_url=f"{_LCLINKOUS_FM_RAW}/fm_103.7MHz_8Msps.iq",
        meta_url=f"{_LCLINKOUS_FM_RAW}/fm_103.7MHz_8Msps.sigmf-meta",
        license="GPL-2.0",
        datatype="ci8",
        sample_rate_hz=8_000_000.0,
        center_freq_hz=103_700_000.0,
        hardware="HackRF One",
        is_wideband_multi_emitter=False,
        max_download_bytes=1024 * 1024,
        description="103.7 MHz WBFM off-air capture (HackRF One, 8 MS/s)",
    ),
    WildRFCaptureSpec(
        capture_id="fm_wbfm_baghdad_100m5_rtlsdr",
        protocol="FM_WBFM",
        modulation_family="WBFM",
        source_name="antoniofloresgil/digitalsignalprocessing (SigMF)",
        source_url="https://raw.githubusercontent.com/antoniofloresgil/digitalsignalprocessing/main/chapters/data/baghdad-fm-100-5.sigmf-data",
        meta_url="https://raw.githubusercontent.com/antoniofloresgil/digitalsignalprocessing/main/chapters/data/baghdad-fm-100-5.sigmf-meta",
        license="CC-BY-4.0",
        datatype="cu8",
        sample_rate_hz=2_048_000.0,
        center_freq_hz=100_500_000.0,
        hardware="RTL-SDR V3",
        is_wideband_multi_emitter=False,
        max_download_bytes=1024 * 1024,
        description="100.5 MHz FM broadcast off-air capture (RTL-SDR V3, 2.048 MS/s)",
    ),
    WildRFCaptureSpec(
        capture_id="fm_wbfm_swinney_raw10",
        protocol="FM_WBFM",
        modulation_family="WBFM",
        source_name="BothrosAspro/gnss-interference-report (SigMF)",
        source_url="https://raw.githubusercontent.com/BothrosAspro/gnss-interference-report/main/data/public/swinney_SingleFM_Training_raw_10.sigmf-data",
        meta_url="https://raw.githubusercontent.com/BothrosAspro/gnss-interference-report/main/data/public/swinney_SingleFM_Training_raw_10.sigmf-meta",
        license="CC-BY-4.0",
        datatype="cf32_le",
        sample_rate_hz=16_368_000.0,
        center_freq_hz=1_575_420_000.0,
        hardware="GNSS SDR RX",
        is_wideband_multi_emitter=False,
        max_download_bytes=2 * 1024 * 1024,
        description="Single FM-chirp interference RF capture (16.368 MS/s)",
    ),

    # --- SAT_PSK (+20 INFO_OK verified real-hardware satellite captures -> PSK_QAM INFO_OK >= 20 train) ---
    _zenodo_sigmf_v40_spec(
        "sat_psk_celesta_1925_z6907821",
        "SAT_PSK",
        "PSK",
        6907821,
        "CELESTA_2022-07-24T19_25_49",
        "ci16_le",
        40_000.0,
        436_500_000.0,
        "USRP B205mini",
        4 * 1024 * 1024,
        "CELESTA Vega-C MEO CubeSat 436.5 MHz telemetry beacon",
    ),
    _zenodo_sigmf_v40_spec(
        "sat_psk_easat2_1x_z5876090",
        "SAT_PSK",
        "PSK",
        5876090,
        "EASAT-2_2022-01-16T17%3A52%3A17.133941_1x",
        "ci16_le",
        3_840_000.0,
        436_500_000.0,
        "ATA antenna 1f / USRP N320",
        4 * 1024 * 1024,
        "EASAT-2 / PocketQube 436.5 MHz ATA antenna 1f capture",
    ),
    _zenodo_sigmf_v40_spec(
        "sat_psk_astrobio_1925_z6907821",
        "SAT_PSK",
        "PSK",
        6907821,
        "ASTROBIO_2022-07-24T19_25_49",
        "ci16_le",
        40_000.0,
        437_425_000.0,
        "USRP B205mini",
        4 * 1024 * 1024,
        "ASTROBIO Vega-C MEO CubeSat 437.425 MHz telemetry beacon (19:25:49 UTC)",
    ),
    _zenodo_sigmf_v40_spec(
        "sat_psk_hmap_1500_5cx_z7416081",
        "SAT_PSK",
        "PSK",
        7416081,
        "HMAP_2022-11-16T15%3A00%3A55_5cx",
        "ci16_le",
        1_920_000.0,
        8_451_500_000.0,
        "ATA antenna 5c / USRP N321",
        4 * 1024 * 1024,
        "Artemis I LunaH-Map X-band telemetry (15:00:55, antenna 5c)",
    ),
    _zenodo_sigmf_v40_spec(
        "sat_psk_mtcube2_1929_z6907821",
        "SAT_PSK",
        "PSK",
        6907821,
        "MTCube2_2022-07-24T19_29_02",
        "ci16_le",
        40_000.0,
        436_750_000.0,
        "USRP B205mini",
        4 * 1024 * 1024,
        "MTCube2 Vega-C MEO CubeSat 436.75 MHz telemetry beacon",
    ),
    _zenodo_sigmf_v40_spec(
        "sat_psk_juice_1a_z7856893",
        "SAT_PSK",
        "PSK",
        7856893,
        "JUICE_2023-04-15T05%3A33%3A31_1a",
        "ci8",
        2_048_000.0,
        8_436_000_000.0,
        "ATA antenna 1a / USRP N321",
        2 * 1024 * 1024,
        "ESA JUICE X-band telemetry (ATA antenna 1a)",
    ),
    _zenodo_sigmf_v40_spec(
        "sat_psk_juice_5c_z7856895",
        "SAT_PSK",
        "PSK",
        7856895,
        "JUICE_2023-04-15T05%3A33%3A31_5c",
        "ci8",
        2_048_000.0,
        8_436_000_000.0,
        "ATA antenna 5c / USRP N320",
        2 * 1024 * 1024,
        "ESA JUICE X-band telemetry (ATA antenna 5c)",
    ),
    _zenodo_sigmf_v40_spec(
        "sat_psk_mmx_0x_z24338486",
        "SAT_PSK",
        "PSK",
        24338486,
        "MMX_2026-10-20T09%3A46%3A28.352426_0x",
        "ci8",
        2_048_000.0,
        8_433_700_000.0,
        "ATA antenna 1a / USRP N321",
        2 * 1024 * 1024,
        "JAXA MMX X-band telemetry (ATA antenna 1a)",
    ),
    WildRFCaptureSpec(
        capture_id="sat_psk_qb50_wav_z6402965",
        protocol="SAT_PSK",
        modulation_family="PSK",
        source_name="Zenodo (6402965)",
        source_url="https://zenodo.org/api/records/6402965/files/qb50-436500kHz-2017-05-29-182529.wav/content",
        meta_url=None,
        license="CC-BY-4.0",
        datatype="wav_iq",
        sample_rate_hz=3_000_000.0,
        center_freq_hz=436_500_000.0,
        hardware="Wideband SDR (stereo IQ WAV)",
        is_wideband_multi_emitter=False,
        max_download_bytes=2 * 1024 * 1024,
        description="QB50-ISS CubeSats 436.5 MHz stereo IQ WAV capture",
    ),
    WildRFCaptureSpec(
        capture_id="sat_psk_pslv_wav_z6403199",
        protocol="SAT_PSK",
        modulation_family="PSK",
        source_name="Zenodo (6403199)",
        source_url="https://zenodo.org/api/records/6403199/files/pslv-436500kHz-2018-01-13-095446.wav/content",
        meta_url=None,
        license="CC-BY-4.0",
        datatype="wav_iq",
        sample_rate_hz=4_000_000.0,
        center_freq_hz=436_500_000.0,
        hardware="Wideband SDR (stereo IQ WAV)",
        is_wideband_multi_emitter=False,
        max_download_bytes=2 * 1024 * 1024,
        description="PSLV 2018-004 CubeSats 436.5 MHz stereo IQ WAV capture",
    ),
    _zenodo_sigmf_v40_spec(
        "sat_psk_roman_0850_z22671458",
        "SAT_PSK",
        "PSK",
        22671458,
        "Roman_2026-08-31T08_50_59_carrier",
        "ci16_le",
        256_000.0,
        2_258_078_000.0,
        "ATA antenna 1d / USRP N321",
        2 * 1024 * 1024,
        "Roman Space Telescope S-band telemetry carrier (08:50:59 UTC)",
    ),
    _zenodo_sigmf_v40_spec(
        "sat_psk_roman_0850_low_z22671458",
        "SAT_PSK",
        "PSK",
        22671458,
        "Roman_2026-08-31T08_50_59_subcarrier_low",
        "ci16_le",
        256_000.0,
        2_256_378_000.0,
        "ATA antenna 1d / USRP N321",
        4 * 1024 * 1024,
        "Roman Space Telescope S-band telemetry lower subcarrier (08:50:59 UTC)",
    ),
    _zenodo_sigmf_v40_spec(
        "sat_psk_ce5_loi2_b0_z4298984",
        "SAT_PSK",
        "PSK",
        4298984,
        "CE5_2020-11-29T09%3A20%3A13.661224_0x_0",
        "cf32_le",
        240_000.0,
        8_463_775_000.0,
        "ATA antenna 1h / USRP N321",
        2 * 1024 * 1024,
        "Chang'e 5 X-band telemetry during LOI-2 (8463.7 MHz)",
    ),
    _zenodo_sigmf_v40_spec(
        "sat_psk_ce5_loi2_b1_z4302444",
        "SAT_PSK",
        "PSK",
        4302444,
        "CE5_2020-11-29T09%3A20%3A13.661224_0x_1",
        "cf32_le",
        240_000.0,
        8_471_252_500.0,
        "ATA antenna 1h / USRP N321",
        2 * 1024 * 1024,
        "Chang'e 5 X-band telemetry during LOI-2 (8471.2 MHz)",
    ),
    _zenodo_sigmf_v40_spec(
        "sat_psk_ce5_loi2_b2_z4309173",
        "SAT_PSK",
        "PSK",
        4309173,
        "CE5_2020-11-29T09%3A20%3A13.661224_0x_2",
        "cf32_le",
        240_000.0,
        8_478_724_150.0,
        "ATA antenna 1h / USRP N321",
        2 * 1024 * 1024,
        "Chang'e 5 X-band telemetry during LOI-2 (8478.7 MHz)",
    ),
    _zenodo_sigmf_v40_spec(
        "sat_psk_ce5_loi2_b3_z4311194",
        "SAT_PSK",
        "PSK",
        4311194,
        "CE5_2020-11-29T09%3A20%3A13.661224_0x_3",
        "cf32_le",
        240_000.0,
        8_486_285_000.0,
        "ATA antenna 1h / USRP N321",
        2 * 1024 * 1024,
        "Chang'e 5 X-band telemetry during LOI-2 (8486.2 MHz)",
    ),
    _zenodo_sigmf_v40_spec(
        "sat_psk_hera_p1_z14060729",
        "SAT_PSK",
        "PSK",
        14060729,
        "HERA_2024-10-07T16_24_x",
        "ci16_le",
        6_144_000.0,
        8_435_000_000.0,
        "ATA antenna 1a / USRP N321",
        4 * 1024 * 1024,
        "ESA Hera X-band telemetry post-launch part 1/2",
    ),
    _zenodo_sigmf_v40_spec(
        "sat_psk_galileo_e31_1hx_z4099129",
        "SAT_PSK",
        "PSK",
        4099129,
        "ATA_Galileo_E31_2ant_2pol_1hx",
        "ci16_le",
        30_720_000.0,
        1_575_420_000.0,
        "ATA antenna 1h / USRP N32x",
        4 * 1024 * 1024,
        "Galileo E31 E1-band navigation signal (ATA antenna 1h)",
    ),
    _zenodo_sigmf_v40_spec(
        "sat_psk_galileo_e31_4gx_z4099129",
        "SAT_PSK",
        "PSK",
        4099129,
        "ATA_Galileo_E31_2ant_2pol_4gx",
        "ci16_le",
        30_720_000.0,
        1_575_420_000.0,
        "ATA antenna 4g / USRP N32x",
        4 * 1024 * 1024,
        "Galileo E31 E1-band navigation signal (ATA antenna 4g)",
    ),
    _zenodo_sigmf_v40_spec(
        "sat_psk_astrobio_1847_z6907821",
        "SAT_PSK",
        "PSK",
        6907821,
        "ASTROBIO_2022-07-24T18_47_38",
        "ci16_le",
        40_000.0,
        437_425_000.0,
        "USRP B205mini",
        4 * 1024 * 1024,
        "ASTROBIO Vega-C MEO CubeSat 437.425 MHz telemetry beacon",
    ),
)

_IDLAB_GHENT_DL = "https://cloud.ilabt.imec.be/index.php/s/qrJCWgzQaGPfHPr/download"
_CAPTURE_LTE_RAW = "https://raw.githubusercontent.com/marcinnoga75/capture_LTE/master/230_MladaBoleslav"
_ONAIR_SDR_DATA = "https://raw.githubusercontent.com/adswill/OnAir-SDR/main/tests/data"


def _ao_wav_spec(
    capture_id: str,
    protocol: str,
    modulation_family: str,
    item: str,
    filename: str,
    sample_rate_hz: float | None,
    center_freq_hz: float | None,
    hardware: str,
    description: str,
    *,
    is_wideband: bool = False,
) -> WildRFCaptureSpec:
    return WildRFCaptureSpec(
        capture_id=capture_id,
        protocol=protocol,
        modulation_family=modulation_family,
        source_name=f"Archive.org ({item})",
        source_url=f"https://archive.org/download/{item}/{urllib.parse.quote(filename)}",
        meta_url=None,
        license="Public-Archive",
        datatype="wav_iq",
        sample_rate_hz=sample_rate_hz,
        center_freq_hz=center_freq_hz,
        hardware=hardware,
        is_wideband_multi_emitter=is_wideband,
        max_download_bytes=2 * 1024 * 1024,
        description=description,
    )


def _idlab_ghent_spec(
    capture_id: str,
    protocol: str,
    loc: str,
    filename: str,
    sample_rate_hz: float,
    center_freq_hz: float,
    description: str,
) -> WildRFCaptureSpec:
    return WildRFCaptureSpec(
        capture_id=capture_id,
        protocol=protocol,
        modulation_family="OFDM",
        source_name=f"IDLab Ghent ({loc})",
        source_url=f"{_IDLAB_GHENT_DL}?path={urllib.parse.quote('/' + loc)}&files={urllib.parse.quote(filename)}",
        meta_url=None,
        license="IDLab-UGent-Research",
        datatype="ci16_le",
        sample_rate_hz=sample_rate_hz,
        center_freq_hz=center_freq_hz,
        hardware="USRP SDR (Ghent Urban Testbed)",
        is_wideband_multi_emitter=False,
        max_download_bytes=2 * 1024 * 1024,
        description=description,
    )


_V40_SESSION_EXPANSION_SOURCES: tuple[WildRFCaptureSpec, ...] = (
    # --- FM_WBFM (+19 independent cities/dates -> FM_ANALOG sessions >= 24) ---
    _ao_wav_spec("fm_wbfm_ao_innsbruck_102m9", "FM_WBFM", "WBFM", "SDR-Recordings-Innsbruck", "FM - Innsbruck - High - 23-May-2025 200600.317 102.900MHz.wav", 10_000_000.0, 102_900_000.0, "SDRplay RSPdx (RF64 IQ)", "Innsbruck 102.9 MHz broadcast FM IQ (2025-05-23)"),
    _ao_wav_spec("fm_wbfm_ao_kufstein_102m9", "FM_WBFM", "WBFM", "fm-kufstein-high-22-may-2025-203100.002-102.900-mhz", "FM - Kufstein - High - 22-May-2025 203100.002 102.900MHz.wav", 10_000_000.0, 102_900_000.0, "SDRplay RSPdx (RF64 IQ)", "Kufstein 102.9 MHz broadcast FM IQ (2025-05-22)"),
    _ao_wav_spec("fm_wbfm_ao_schwangau_92m9", "FM_WBFM", "WBFM", "fm-schwangau-high-28-may-2025-201249.657-102.900-mhz", "FM - Schwangau- High - 28-May-2025 193532.964 92.900MHz.wav", 10_000_000.0, 92_900_000.0, "SDRplay RSPdx (RF64 IQ)", "Schwangau 92.9 MHz broadcast FM IQ (2025-05-28)"),
    _ao_wav_spec("fm_wbfm_ao_berchtesgaden_102m9", "FM_WBFM", "WBFM", "fm-berchtesgaden-low-21-may-2025-182652.141-92.900-mhz", "FM - Berchtesgaden - High - 21-May-2025 184222.945 102.900MHz.wav", 10_000_000.0, 102_900_000.0, "SDRplay RSPdx (RF64 IQ)", "Berchtesgaden 102.9 MHz broadcast FM IQ (2025-05-21)"),
    _ao_wav_spec("fm_wbfm_ao_angostura_102m5", "FM_WBFM", "WBFM", "Spectrum-Recording-Angostura-SD", "29-Sep-2026 023317.359 102.500MHz.wav", 10_000_000.0, 102_500_000.0, "SDRplay RSPdx (RF64 IQ)", "Angostura SD 102.5 MHz broadcast FM IQ (2026-09-29)"),
    _ao_wav_spec("fm_wbfm_ao_houghton_104m0", "FM_WBFM", "WBFM", "Houghton-SDR-Recordings", "FM - Houghton - High - 27-Feb-2026 220800.010 104.000MHz.wav", 10_000_000.0, 104_000_000.0, "SDRplay RSPdx (RF64 IQ)", "Houghton MI 104.0 MHz broadcast FM IQ (2026-02-27)"),
    _ao_wav_spec("fm_wbfm_ao_chadron_104m0", "FM_WBFM", "WBFM", "kg0e-chadron-ne-am-fm-2026-09", "FM - Chadron - High - 30-Sep-2026 021134.098 104.000MHz.wav", 10_000_000.0, 104_000_000.0, "SDRplay RSPdx (RF64 IQ)", "Chadron NE 104.0 MHz broadcast FM IQ (2026-09-30)"),
    _ao_wav_spec("fm_wbfm_ao_whiterock_91m5", "FM_WBFM", "WBFM", "kg0e-white-rock-sd-fm-2026-09", "27-Sep-2026 024146.576 91.500MHz.wav", 10_000_000.0, 91_500_000.0, "SDRplay RSPdx (RF64 IQ)", "White Rock SD 91.5 MHz broadcast FM IQ (2026-09-27)"),
    _ao_wav_spec("fm_wbfm_ao_albuquerque_104m0", "FM_WBFM", "WBFM", "kg0e-albuquerque-nm-sdr-recordings", "FM - Albuqurque - High - 06-Oct-2026 031143.558 104.000MHz.wav", 10_000_000.0, 104_000_000.0, "SDRplay RSPdx (RF64 IQ)", "Albuquerque NM 104.0 MHz broadcast FM IQ (2026-10-06)"),
    _ao_wav_spec("fm_wbfm_ao_badlands_104m0", "FM_WBFM", "WBFM", "kg0e-badlands-sd-am-fm-2026-09", "FM - Badlands - High - 28-Sep-2026 040716.546 104.000MHz.wav", 10_000_000.0, 104_000_000.0, "SDRplay RSPdx (RF64 IQ)", "Badlands SD 104.0 MHz broadcast FM IQ (2026-09-28)"),
    _ao_wav_spec("fm_wbfm_ao_guernsey_104m0", "FM_WBFM", "WBFM", "kg0e-guernsey-wy-spectrum-recordings", "FM - Guernsey - High - 01-Oct-2026 031143.456 104.000MHz.wav", 10_000_000.0, 104_000_000.0, "SDRplay RSPdx (RF64 IQ)", "Guernsey WY 104.0 MHz broadcast FM IQ (2026-10-01)"),
    _ao_wav_spec("fm_wbfm_ao_paloduro_104m0", "FM_WBFM", "WBFM", "kg0e-palo-duro-tx-sdr-recordings", "FM - Palo Duro - High - 11-Oct-2026 021202.151 104.000MHz.wav", 10_000_000.0, 104_000_000.0, "SDRplay RSPdx (RF64 IQ)", "Palo Duro TX 104.0 MHz broadcast FM IQ (2026-10-11)"),
    _ao_wav_spec("fm_wbfm_ao_pueblo_91m5", "FM_WBFM", "WBFM", "kg0e-pueblo-co-sdr-recordings", "02-Oct-2026 021500.003 91.500MHz.wav", 10_000_000.0, 91_500_000.0, "SDRplay RSPdx (RF64 IQ)", "Pueblo CO 91.5 MHz broadcast FM IQ (2026-10-02)"),
    WildRFCaptureSpec(
        capture_id="fm_wbfm_lichfield_98m5",
        protocol="FM_WBFM",
        modulation_family="WBFM",
        source_name="Lichfield-Radio-Observatory (GitHub)",
        source_url="https://raw.githubusercontent.com/Lichfield-Radio-Observatory/FM-IQ-Spectrum-Analyser/main/Test_IQ_file/SDRSharp_20261128_210000Z_98500000Hz_IQ.wav",
        meta_url=None,
        license="GPL-3.0",
        datatype="wav_iq",
        sample_rate_hz=250_000.0,
        center_freq_hz=98_500_000.0,
        hardware="Airspy / SDR# IQ WAV",
        is_wideband_multi_emitter=False,
        max_download_bytes=2 * 1024 * 1024,
        description="Lichfield UK 98.5 MHz broadcast FM IQ WAV (2026-11-28)",
    ),
    _ao_wav_spec("fm_wbfm_ao_106m3_20181002", "FM_WBFM", "WBFM", "SDRSharp20181002041216Z106300000HzIQ", "SDRSharp_20181002_041216Z_106300000Hz_IQ.wav", 2_400_000.0, 106_300_000.0, "RTL-SDR / SDR# IQ WAV", "106.3 MHz broadcast FM IQ WAV (2018-10-02)"),
    _ao_wav_spec("fm_wbfm_ao_26m56_20190524", "FM_WBFM", "FM", "SDRSharp20190524080526Z26561491HzIQ", "SDRSharp_20190524_080526Z_26561491Hz_IQ.wav", 2_400_000.0, 26_561_491.0, "RTL-SDR / SDR# IQ WAV", "26.56 MHz analog FM IQ WAV (2019-05-24)"),
    _ao_wav_spec("fm_wbfm_ao_iss_437m8_20261206", "FM_WBFM", "FM", "sdr-20261206-163803-z-437800000-hz-rf-iss", "SDR_20261206_163803Z_437800000Hz_RF_ISS.wav", 250_000.0, 437_800_000.0, "SDR IQ WAV", "437.8 MHz ISS FM repeater downlink IQ WAV (2026-12-06)"),
    _ao_wav_spec("fm_wbfm_ao_145m4_20201004", "FM_WBFM", "FM", "sdrsharp-20201004-025552-z-145449912-hz-iq", "SDRSharp_20201004_030007Z_145449912Hz_IQ.wav", 1_024_000.0, 145_449_912.0, "SDR# IQ WAV", "145.45 MHz VHF FM pass IQ WAV (2020-10-04)"),
    _ao_wav_spec("fm_wbfm_ao_146m0_20201007", "FM_WBFM", "FM", "sdrsharp-20201007-003629-z-146055104-hz-iq", "SDRSharp_20201007_003629Z_146055104Hz_IQ.wav", 1_024_000.0, 146_055_104.0, "SDR# IQ WAV", "146.05 MHz VHF FM pass IQ WAV (2020-10-07)"),

    # --- AM_BROADCAST (+9 independent city/date analog AM IQ WAVs -> FM_ANALOG +9, total 33) ---
    _ao_wav_spec("am_bc_bbc_r4_198k_20260630", "AM_BROADCAST", "AM", "sdrconnect-iq-20260630-115735-198000-hz", "SDRconnect_IQ_20260630_115735_198000HZ.wav", 125_000.0, 198_000.0, "SDRplay SDRconnect IQ WAV", "BBC Radio 4 198 kHz LW AM broadcast IQ (2026-06-30)"),
    _ao_wav_spec("am_bc_state_college_1000k_20181013", "AM_BROADCAST", "AM", "1000KHz1500UTCStateCollegePAUSA101318", "1000 kHz 1500 UTC State College PA USA 10-13-18.wav", 1_999_000.0, 1_000_000.0, "Perseus SDR IQ WAV", "State College PA 1000 kHz MW AM broadcast IQ (2018-10-13)"),
    _ao_wav_spec("am_bc_wendell_nc_20181001", "AM_BROADCAST", "AM", "20181001005600", "2018-10-01 00'56'00.WAV", 2_000_000.0, 1_000_000.0, "Perseus SDR IQ WAV", "Wendell NC MW/LW AM broadcast IQ (2018-10-01)"),
    _ao_wav_spec("am_bc_outerbanks_nc_20180706", "AM_BROADCAST", "AM", "20180706005600", "2018-07-06 00'56'00.WAV", 2_000_000.0, 1_000_000.0, "Perseus SDR IQ WAV", "Outer Banks NC MW/LW AM broadcast IQ (2018-07-06)"),
    _ao_wav_spec("am_bc_waikoloa_hi_20200204", "AM_BROADCAST", "AM", "sdruno20200204165429z1125khz", "SDRuno_20200204_165429Z_1125kHz.wav", 1_250_000.0, 1_125_000.0, "SDRplay SDRuno IQ WAV", "Waikoloa Beach HI 1125 kHz MW AM IQ (2020-02-04)"),
    _ao_wav_spec("am_bc_hugo_mn_20201210", "AM_BROADCAST", "AM", "am-daytime-hugo-sdruno-20201210-201148-z-1125k-hz", "AM Daytime - Hugo SDRuno_20201210_201148Z_1125kHz.wav", 1_250_000.0, 1_125_000.0, "SDRplay SDRuno IQ WAV", "Hugo MN 1125 kHz daytime MW AM IQ (2020-12-10)"),
    _ao_wav_spec("am_bc_ao_834k_20191119", "AM_BROADCAST", "AM", "sdrsharp20191119005904z834000hziq", "SDRSharp_20191119_005904Z_834000Hz_IQ.wav", 768_000.0, 834_000.0, "SDR# IQ WAV", "834 kHz MW AM bandscan IQ WAV (2019-11-19)"),
    _ao_wav_spec("am_bc_ao_1056k_20150511", "AM_BROADCAST", "AM", "MWBandscan-2100-2015-05-11", "SDRSharp_20150511_205710Z_1056kHz_IQ.wav", 1_536_000.0, 1_056_000.0, "SDR# IQ WAV", "1056 kHz MW AM bandscan IQ WAV (2015-05-11)"),
    _ao_wav_spec("am_bc_zion_pa_20181124", "AM_BROADCAST", "AM", "0551UTC112418000", "0551 UTC 11-24-18_000.wav", 2_000_000.0, 1_000_000.0, "Perseus SDR IQ WAV", "Zion PA MW AM broadcast IQ (2018-11-24)"),

    # --- CW_HF_WAV (+30 independent stations/cities/dates -> MULTI_EMITTER sessions >= 32) ---
    WildRFCaptureSpec("cw_hf_wav_n6gn_z5715673", "CW_HF_WAV", "MULTI_EMITTER", "Zenodo (5715673)", "https://zenodo.org/api/records/5715673/files/20211115T190749Z_15000000_N6GNrm_iq.wav/content", "CC-BY-4.0", "wav_iq", 20_249.0, 15_000_000.0, "KiwiSDR N6GN", True, 2 * 1024 * 1024, description="KiwiSDR N6GN 15 MHz wideband HF IQ (2021-11-15)"),
    WildRFCaptureSpec("cw_hf_wav_wwvh_z8122284", "CW_HF_WAV", "MULTI_EMITTER", "Zenodo (8122284)", "https://zenodo.org/api/records/8122284/files/20230624T004751Z_5000000_WWVH_short_antenna_iq.wav/content", "CC-BY-4.0", "wav_iq", 20_250.0, 5_000_000.0, "KiwiSDR WWVH Hawaii", True, 2 * 1024 * 1024, description="KiwiSDR WWVH 5 MHz wideband HF IQ (2023-06-24)"),
    WildRFCaptureSpec("cw_hf_wav_w3oa_z846927", "CW_HF_WAV", "MULTI_EMITTER", "Zenodo (846927)", "https://zenodo.org/api/records/846927/files/W3OA_wideband_13995_14177kHz_20170821_181500UT.wav/content", "CC-BY-4.0", "wav_iq", 192_000.0, 14_086_000.0, "W3OA Wideband SDR", True, 2 * 1024 * 1024, description="W3OA 20m wideband HF IQ (2017-08-21)"),
    WildRFCaptureSpec("cw_hf_wav_k5jbt_z846933", "CW_HF_WAV", "MULTI_EMITTER", "Zenodo (846933)", "https://zenodo.org/api/records/846933/files/K5JBT_wideband_14005_14101kHz_20170821_182001UT.wav/content", "CC-BY-4.0", "wav_iq", 96_000.0, 14_053_000.0, "K5JBT Wideband SDR", True, 2 * 1024 * 1024, description="K5JBT 20m wideband HF IQ (2017-08-21)"),
    _zenodo_sigmf_v40_spec("cw_hf_wav_ea4gpz_z5773779", "CW_HF_WAV", "MULTI_EMITTER", 5773779, "ea4gpz_eclipse_festival_9996kHz_2021-12-08T12%3A57%3A25.366730", "ci16_le", 25_000.0, 9_996_000.0, "EA4GPZ HF SDR (Spain)", 2 * 1024 * 1024, "EA4GPZ Spain 9996 kHz wideband HF IQ (2021-12-08)"),
    WildRFCaptureSpec("cw_hf_wav_kf4fic_z846442", "CW_HF_WAV", "MULTI_EMITTER", "Zenodo (846442)", "https://zenodo.org/api/records/846442/files/KF4FIC_wideband_7000_7300kHz_20170821_1807UT.wav/content", "CC-BY-4.0", "wav_iq", 96_000.0, 7_150_000.0, "KF4FIC Wideband SDR", True, 2 * 1024 * 1024, description="KF4FIC 40m wideband HF IQ (2017-08-21)"),
    WildRFCaptureSpec("cw_hf_wav_n2gz_z999025", "CW_HF_WAV", "MULTI_EMITTER", "Zenodo (999025)", "https://zenodo.org/api/records/999025/files/N2GZ_wideband_14000_14192kHz_201708_1907UT.wav/content", "CC-BY-4.0", "wav_iq", 192_000.0, 14_096_000.0, "N2GZ Wideband SDR", True, 2 * 1024 * 1024, description="N2GZ FN41bk 20m wideband HF IQ (2017-08-21)"),
    WildRFCaptureSpec("cw_hf_wav_wspr12_z25399715", "CW_HF_WAV", "MULTI_EMITTER", "Zenodo (25399715)", "https://zenodo.org/api/records/25399715/files/12-Dec-2026%20063000.033%207.0401MHz.wav/content", "CC-BY-4.0", "wav_iq", 25_000.0, 7_040_100.0, "WSPR HF SDR", True, 2 * 1024 * 1024, description="40m WSPR-band multi-emitter IQ (2026-12-12)"),
    WildRFCaptureSpec("cw_hf_wav_wspr17_z25399715", "CW_HF_WAV", "MULTI_EMITTER", "Zenodo (25399715)", "https://zenodo.org/api/records/25399715/files/17-Dec-2026%20063000.027%207.040MHz.wav/content", "CC-BY-4.0", "wav_iq", 25_000.0, 7_040_000.0, "WSPR HF SDR", True, 2 * 1024 * 1024, description="40m WSPR-band multi-emitter IQ (2026-12-17)"),
    _ao_wav_spec("cw_hf_wav_ao_rac_winter", "CW_HF_WAV", "MULTI_EMITTER", "rac-winter-contest-14225khz-2020-12-19-1752-utc", "RAC Winter Contest 14225khz 2020-12-19 1752 UTC.wav", 250_000.0, 14_225_000.0, "SDR IQ WAV", "RAC Winter Contest 14.225 MHz wideband HF IQ (2020-12-19)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_ao_field_day", "CW_HF_WAV", "MULTI_EMITTER", "first-10-minutes-of-field-day-2021-2021-06-26-14175khz-sdruno", "First 10 Minutes of Field Day 2021 - 2021-06-26 - 14175khz - SDRuno.wav", 388_888.0, 14_175_000.0, "SDRplay SDRuno IQ WAV", "ARRL Field Day 14.175 MHz wideband HF IQ (2021-06-26)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_ao_tucson_49m", "CW_HF_WAV", "MULTI_EMITTER", "49-m-broadcast-band-tuscon-az-13-apr-2021-042740.056-5.500-mhz", "49M Broadcast Band - Tuscon AZ - 13-Apr-2021 042740.056 5.500MHz.wav", 10_000_000.0, 5_500_000.0, "SDRplay RSPdx (RF64 IQ)", "Tucson AZ 10 MHz shortwave wideband IQ (2021-04-13)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_ao_fishlake_31m", "CW_HF_WAV", "MULTI_EMITTER", "31-m-broadcast-band-9.639-mhz-2020-12-22-2218-utc-fish-lake-part-1", "31M Broadcast Band - 9.639Mhz - 2020-12-22 2218UTC - Fish Lake Part 1.wav", 1_000_000.0, 9_639_000.0, "SDR IQ WAV", "Fish Lake 31m shortwave wideband IQ (2020-12-22)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_ao_perseus_eclipse", "CW_HF_WAV", "MULTI_EMITTER", "SolarEclipseDataCollectionProject", "perseus-eclipse_000.wav", 2_000_000.0, 1_000_000.0, "Perseus SDR IQ WAV", "Perseus Solar Eclipse wideband HF/MW IQ", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_ao_9m85_20171024", "CW_HF_WAV", "MULTI_EMITTER", "SDRSharp20171024021945Z9856346HzIQ", "SDRSharp_20171024_021945Z_9856346Hz_IQ.wav", 2_400_000.0, 9_856_346.0, "RTL-SDR / SDR# IQ WAV", "9.85 MHz 31m shortwave wideband IQ (2017-10-24)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_ao_chu_20260611", "CW_HF_WAV", "MULTI_EMITTER", "CHU-Canada-14mhz-20260611-015500", "20260611_015500.wav", 16_000.0, 14_670_000.0, "HF SDR IQ WAV", "CHU Canada 14.670 MHz HF IQ (2026-06-11)", is_wideband=True),
    WildRFCaptureSpec("cw_hf_wav_onair_multitone", "CW_HF_WAV", "MULTI_EMITTER", "adswill/OnAir-SDR", f"{_ONAIR_SDR_DATA}/multitone/owner_multitone_8k_s8.raw", "GPL-3.0", "ci8", 8_000.0, 14_100_000.0, "HF SDR RX", True, 512 * 1024, description="HF multi-tone multi-emitter off-air IQ"),
    _ao_wav_spec("cw_hf_wav_kg0e_cavalier", "CW_HF_WAV", "MULTI_EMITTER", "am-night-icelandic-sp-high-23-jun-2024-045500.018-1.344-mhz", "AM - Night - Icelandic SP - High - 23-Jun-2024 045500.018 1.344MHz.wav", 912_000.0, 1_344_000.0, "SDRplay RSPdx (RF64 IQ)", "Icelandic SP ND wideband MW IQ (2024-06-23)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_kg0e_redcliff", "CW_HF_WAV", "MULTI_EMITTER", "am-night-medicine-hat-low-02-oct-2022-045450.011-0.510-mhz", "AM Night - Medicine Hat - High - 02-Oct-2022 035450.001 1.344MHz.wav", 912_000.0, 1_344_000.0, "SDRplay RSPdx (RF64 IQ)", "Red Cliff AB wideband MW IQ (2022-10-02)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_kg0e_grinnell", "CW_HF_WAV", "MULTI_EMITTER", "am-night-grinnell-ia-low-11-jul-2025-025532.537-0.510-mhz", "AM Night - Grinnell, IA - High - 11-Jul-2025 035528.093 1.344MHz.wav", 912_000.0, 1_344_000.0, "SDRplay RSPdx (RF64 IQ)", "Grinnell IA wideband MW IQ (2025-07-11)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_kg0e_brandon", "CW_HF_WAV", "MULTI_EMITTER", "am-night-brandon-low-03-oct-2022-035450.005-0.510-mhz", "AM Night - Brandon - High - 03-Oct-2022 025450.010 1.344MHz.wav", 912_000.0, 1_344_000.0, "SDRplay RSPdx (RF64 IQ)", "Brandon MB wideband MW IQ (2022-10-03)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_kg0e_cramer", "CW_HF_WAV", "MULTI_EMITTER", "am-night-cramer-high-09-sep-2023-095500.012-1.344-mhz", "AM Night - Cramer - High - 09-Sep-2023 095500.012 1.344MHz.wav", 912_000.0, 1_344_000.0, "SDRplay RSPdx (RF64 IQ)", "Cramer MN wideband MW IQ (2023-09-09)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_kg0e_blackhills", "CW_HF_WAV", "MULTI_EMITTER", "am-night-black-hills-low-23-sep-2022-015521.244-0.510-mhz", "AM Night - Black Hills - High 23-Sep-2022 025450.012 1.344MHz.wav", 912_000.0, 1_344_000.0, "SDRplay RSPdx (RF64 IQ)", "Custer SD wideband MW IQ (2022-09-23)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_kg0e_ortonville", "CW_HF_WAV", "MULTI_EMITTER", "am-night-ortonville-mn-09-oct-2021-025500.040-0.900-mhz", "AM - Night - Ortonville MN - 09-Oct-2021 025500.040 0.900MHz.wav", 2_000_000.0, 900_000.0, "SDRplay RSPdx (RF64 IQ)", "Ortonville MN wideband MW IQ (2021-10-09)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_kg0e_glacier", "CW_HF_WAV", "MULTI_EMITTER", "am-night-glacier-low-26-sep-2022-035450.004-0.510-mhz", "AM Night - Glacier - High - 27-Sep-2022 035450.011 1.344MHz.wav", 912_000.0, 1_344_000.0, "SDRplay RSPdx (RF64 IQ)", "Glacier MT wideband MW IQ (2022-09-27)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_kg0e_clearlake", "CW_HF_WAV", "MULTI_EMITTER", "ndb-clear-lake-ia-16-jan-2022-001037.443-0.292-mhz", "NDB - Clear Lake IA - 16-Jan-2022 001037.443 0.292MHz.wav", 912_000.0, 292_000.0, "SDRplay RSPdx (RF64 IQ)", "Clear Lake IA NDB/LW wideband IQ (2022-01-16)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_kg0e_muskego", "CW_HF_WAV", "MULTI_EMITTER", "am-night-muskego-low-01-sep-2024-025450.018-0.510-mhz", "AM Night - Muskego - High - 01-Sep-2024 035450.003 1.344MHz.wav", 912_000.0, 1_344_000.0, "SDRplay RSPdx (RF64 IQ)", "Muskego WI wideband MW IQ (2024-09-01)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_kg0e_sidnaw", "CW_HF_WAV", "MULTI_EMITTER", "am-night-sidnaw-mi-16-oct-2021-025458.889-0.935-mhz", "AM - Night - Sidnaw MI - 16-Oct-2021 025458.889 0.935MHz.wav", 2_000_000.0, 935_000.0, "SDRplay RSPdx (RF64 IQ)", "Sidnaw MI wideband MW IQ (2021-10-16)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_kg0e_teton", "CW_HF_WAV", "MULTI_EMITTER", "am-night-teton-high-24-sep-2022-035450.033-1.344-mhz", "AM Night - Teton - High 24-Sep-2022 035450.033 1.344MHz.wav", 912_000.0, 1_344_000.0, "SDRplay RSPdx (RF64 IQ)", "Grand Teton WY wideband MW IQ (2022-09-24)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_kg0e_banff", "CW_HF_WAV", "MULTI_EMITTER", "am-night-banff-low-29-sep-2022-035450.003-0.510-mhz", "AM Night - Banff - High - 29-Sep-2022 045450.019 1.344MHz.wav", 912_000.0, 1_344_000.0, "SDRplay RSPdx (RF64 IQ)", "Banff AB wideband MW IQ (2022-09-29)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_kg0e_cabo", "CW_HF_WAV", "MULTI_EMITTER", "am-night-cabo-low-23-feb-2025-045500.006-0.510-mhz", "AM Night - Cabo - High - 23-Feb-2025 055500.007 1.344MHz.wav", 912_000.0, 1_344_000.0, "SDRplay RSPdx (RF64 IQ)", "Cabo San Lucas MX wideband MW IQ (2025-02-23)", is_wideband=True),
    _ao_wav_spec("cw_hf_wav_kg0e_grantsburg", "CW_HF_WAV", "MULTI_EMITTER", "grantsburg-am-04-jan-2022-225602.015-1.360-mhz", "Grantsburg AM 04-Jan-2022 215600.541 0.880MHz.wav", 912_000.0, 880_000.0, "SDRplay RSPdx (RF64 IQ)", "Grantsburg WI wideband MW IQ (2022-01-04)", is_wideband=True),

    # --- OFDM (+25 real-hardware captures across IDLab 6 Ghent neighborhoods, capture_LTE, LTE-Cell-Scanner, open5G_rx, OcuSync) ---
    _idlab_ghent_spec("dvbt_ofdm_idlab_gentbrugge", "DVBT_OFDM", "gentbrugge", "dvbt_g30_gentbrugge_f482MHz_r1.bin", 1_000_000.0, 482_000_000.0, "Ghent Gentbrugge real-world 482 MHz DVB-T OFDM IQ"),
    _idlab_ghent_spec("lte_ofdm_idlab_gentbrugge", "LTE_OFDM", "gentbrugge", "lte_g30_gentbrugge_f806MHz_r1.bin", 1_000_000.0, 806_000_000.0, "Ghent Gentbrugge real-world 806 MHz LTE OFDM IQ"),
    _idlab_ghent_spec("wifi_ofdm_idlab_gentbrugge", "WIFI_OFDM", "gentbrugge", "wf10Msps_g76_gentbrugge_f5240MHz_r1.bin", 10_000_000.0, 5_240_000_000.0, "Ghent Gentbrugge real-world 5.24 GHz Wi-Fi OFDM IQ"),
    _idlab_ghent_spec("dvbt_ofdm_idlab_igent", "DVBT_OFDM", "igent", "dvbt_g30_igent_f482MHz_r1.bin", 1_000_000.0, 482_000_000.0, "Ghent iGent real-world 482 MHz DVB-T OFDM IQ"),
    _idlab_ghent_spec("lte_ofdm_idlab_igent", "LTE_OFDM", "igent", "lte10Msps_g0_igent_f806MHz_r1.bin", 10_000_000.0, 806_000_000.0, "Ghent iGent real-world 806 MHz LTE OFDM IQ"),
    _idlab_ghent_spec("wifi_ofdm_idlab_igent", "WIFI_OFDM", "igent", "wf_g30_igent_f2412MHz_r1.bin", 1_000_000.0, 2_412_000_000.0, "Ghent iGent real-world 2.412 GHz Wi-Fi OFDM IQ"),
    _idlab_ghent_spec("dvbt_ofdm_idlab_merelbeke", "DVBT_OFDM", "merelbeke", "dvbt10Msps_g30_merelbeke_f482MHz_r1.bin", 10_000_000.0, 482_000_000.0, "Ghent Merelbeke real-world 482 MHz DVB-T OFDM IQ"),
    _idlab_ghent_spec("lte_ofdm_idlab_merelbeke", "LTE_OFDM", "merelbeke", "lte10Msps_g30_merelbeke_f806MHz_r1.bin", 10_000_000.0, 806_000_000.0, "Ghent Merelbeke real-world 806 MHz LTE OFDM IQ"),
    _idlab_ghent_spec("wifi_ofdm_idlab_merelbeke", "WIFI_OFDM", "merelbeke", "wf10Msps_g30_merelbeke_f5180MHz_r1.bin", 10_000_000.0, 5_180_000_000.0, "Ghent Merelbeke real-world 5.18 GHz Wi-Fi OFDM IQ"),
    _idlab_ghent_spec("dvbt_ofdm_idlab_rabot", "DVBT_OFDM", "rabot", "dvbt10Msps_g30_rabot_f482MHz_r1.bin", 10_000_000.0, 482_000_000.0, "Ghent Rabot real-world 482 MHz DVB-T OFDM IQ"),
    _idlab_ghent_spec("lte_ofdm_idlab_rabot", "LTE_OFDM", "rabot", "lte10Msps_g30_rabot_f806MHz_r1.bin", 10_000_000.0, 806_000_000.0, "Ghent Rabot real-world 806 MHz LTE OFDM IQ"),
    _idlab_ghent_spec("wifi_ofdm_idlab_rabot", "WIFI_OFDM", "rabot", "wf10Msps_g30_rabot_f5240MHz_r1.bin", 10_000_000.0, 5_240_000_000.0, "Ghent Rabot real-world 5.24 GHz Wi-Fi OFDM IQ"),
    _idlab_ghent_spec("dvbt_ofdm_idlab_reep", "DVBT_OFDM", "reep", "dvbt10Msps_g30_reep_f482MHz_r1.bin", 10_000_000.0, 482_000_000.0, "Ghent Reep real-world 482 MHz DVB-T OFDM IQ"),
    _idlab_ghent_spec("lte_ofdm_idlab_reep", "LTE_OFDM", "reep", "lte10Msps_g30_reep_f806MHz_r1.bin", 10_000_000.0, 806_000_000.0, "Ghent Reep real-world 806 MHz LTE OFDM IQ"),
    _idlab_ghent_spec("wifi_ofdm_idlab_reep", "WIFI_OFDM", "reep", "wf10Msps_g76_reep_f5240MHz_r1.bin", 10_000_000.0, 5_240_000_000.0, "Ghent Reep real-world 5.24 GHz Wi-Fi OFDM IQ"),
    _idlab_ghent_spec("dvbt_ofdm_idlab_uz", "DVBT_OFDM", "uz", "dvbt10Msps_g30_uz_f482MHz_r1.bin", 10_000_000.0, 482_000_000.0, "Ghent UZ real-world 482 MHz DVB-T OFDM IQ"),
    _idlab_ghent_spec("lte_ofdm_idlab_uz", "LTE_OFDM", "uz", "lte10Msps_g30_uz_f806MHz_r1.bin", 10_000_000.0, 806_000_000.0, "Ghent UZ real-world 806 MHz LTE OFDM IQ"),
    _idlab_ghent_spec("wifi_ofdm_idlab_uz", "WIFI_OFDM", "uz", "wf10Msps_g30_uz_f5240MHz_r1.bin", 10_000_000.0, 5_240_000_000.0, "Ghent UZ real-world 5.24 GHz Wi-Fi OFDM IQ"),
    WildRFCaptureSpec("lte_ofdm_capturelte_tmobile_796m", "LTE_OFDM", "OFDM", "marcinnoga75/capture_LTE", f"{_CAPTURE_LTE_RAW}/20180214_2200_a15cm_TmobileCZ_L800_796M.bin", "MIT", "cu8", 1_920_000.0, 796_000_000.0, "RTL-SDR CellSearch", False, 2 * 1024 * 1024, description="Mlada Boleslav T-Mobile CZ 796 MHz LTE B20 IQ"),
    WildRFCaptureSpec("lte_ofdm_capturelte_o2_806m", "LTE_OFDM", "OFDM", "marcinnoga75/capture_LTE", f"{_CAPTURE_LTE_RAW}/20180214_2202_a15cm_O2CZ_L800_806M.bin", "MIT", "cu8", 1_920_000.0, 806_000_000.0, "RTL-SDR CellSearch", False, 2 * 1024 * 1024, description="Mlada Boleslav O2 CZ 806 MHz LTE B20 IQ"),
    WildRFCaptureSpec("lte_ofdm_capturelte_vodafone_816m", "LTE_OFDM", "OFDM", "marcinnoga75/capture_LTE", f"{_CAPTURE_LTE_RAW}/20180214_2203_a15cm_VodafoneCZ_L800_816M.bin", "MIT", "cu8", 1_920_000.0, 816_000_000.0, "RTL-SDR CellSearch", False, 2 * 1024 * 1024, description="Mlada Boleslav Vodafone CZ 816 MHz LTE B20 IQ"),
    WildRFCaptureSpec("lte_ofdm_cell_scanner_1815", "LTE_OFDM", "OFDM", "JiaoXianjun/LTE-Cell-Scanner", "https://raw.githubusercontent.com/JiaoXianjun/LTE-Cell-Scanner/master/regression_test_signal_file/f1815.3_s19.2_bw20_0.08s_hackrf-1.bin", "GPL-2.0", "ci8", 19_200_000.0, 1_815_300_000.0, "HackRF One", False, 2 * 1024 * 1024, description="1815.3 MHz Band 3 20 MHz LTE downlink HackRF IQ"),
    WildRFCaptureSpec("lte_ofdm_open5g_763m", "LTE_OFDM", "OFDM", "JiaoXianjun/open5G_rx (SigMF)", "https://raw.githubusercontent.com/JiaoXianjun/open5G_rx/master/tests/30720KSPS_dl_signal.sigmf-data", "GPL-3.0", "ci32_le", 30_720_000.0, 763_000_000.0, "BladeRF 2.0", False, 2 * 1024 * 1024, meta_url="https://raw.githubusercontent.com/JiaoXianjun/open5G_rx/master/tests/30720KSPS_dl_signal.sigmf-meta", description="763 MHz Band 20 30.72 MS/s downlink cellular OFDM IQ"),
    _sdrmm_spec("ocusync_ofdm_mavic_air_2", "OCUSYNC_OFDM", "OFDM", "remote_id_ocusync_mavic_air_2_15m36", "cf32_le", 15_360_000.0, 2_400_000_000.0, "USRP B210", "AGPL-3.0", 2 * 1024 * 1024, "DJI Mavic Air 2 OcuSync OFDM DroneID burst"),
    _sdrmm_spec("ocusync_ofdm_mini_2", "OCUSYNC_OFDM", "OFDM", "remote_id_ocusync_mini_2_15m36", "cf32_le", 15_360_000.0, 2_400_000_000.0, "USRP B210", "AGPL-3.0", 2 * 1024 * 1024, "DJI Mini 2 OcuSync OFDM DroneID burst"),

    # --- SAT_PSK (+9 INFO_OK verified independent acquisitions -> PSK_QAM INFO_OK >= 24 train sessions) ---
    WildRFCaptureSpec("sat_psk_by70_2_z3941245", "SAT_PSK", "PSK", "Zenodo (3941245)", "https://zenodo.org/api/records/3941245/files/BY02_2020-07-12T11%3A39%3A50_436152kHz_192ksps.raw/content", "CC-BY-4.0", "ci16_le", 192_000.0, 436_152_000.0, "UHF CubeSat RX", False, 2 * 1024 * 1024, description="BY70-2 CubeSat 436.152 MHz BPSK telemetry (2020-07-12)"),
    _zenodo_sigmf_v40_spec("sat_psk_orion_p1_z7395644", "SAT_PSK", "PSK", 7395644, "Orion_2022-11-16T14%3A14%3A20", "ci16_le", 2_048_000.0, 2_216_500_000.0, "ATA / USRP N321", 2 * 1024 * 1024, "Artemis I Orion S-band telemetry pass 1 (2022-11-16 14:14Z)"),
    _zenodo_sigmf_v40_spec("sat_psk_orion_p2_z7396606", "SAT_PSK", "PSK", 7396606, "Orion_2022-11-16T16%3A22%3A38", "ci16_le", 2_048_000.0, 2_216_500_000.0, "ATA / USRP N321", 2 * 1024 * 1024, "Artemis I Orion S-band telemetry pass 2 (2022-11-16 16:22Z)"),
    WildRFCaptureSpec("sat_psk_gps_svn49_0625_z3262118", "SAT_PSK", "PSK", "Zenodo (3262118)", "https://zenodo.org/api/records/3262118/files/2019-06-25T20%3A59%3A36_000000.bin/content", "CC-BY-4.0", "ci16_le", 4_000_000.0, 1_575_420_000.0, "ATA / USRP", False, 2 * 1024 * 1024, description="GPS SVN49 L1 BPSK/QPSK pass (2019-06-25)"),
    WildRFCaptureSpec("sat_psk_gps_svn49_0627_z3262118", "SAT_PSK", "PSK", "Zenodo (3262118)", "https://zenodo.org/api/records/3262118/files/2019-06-27T16%3A52%3A22_000006.bin/content", "CC-BY-4.0", "ci16_le", 4_000_000.0, 1_575_420_000.0, "ATA / USRP", False, 2 * 1024 * 1024, description="GPS SVN49 L1 BPSK/QPSK pass (2019-06-27)"),
    _ao_wav_spec("sat_psk_rs44_20261215", "SAT_PSK", "PSK", "sdr-20261215-150305-z-435640000-hz-rf-rs-44", "SDR_20261215_150305Z_435640000Hz_RF_RS44.wav", 128_000.0, 435_640_000.0, "VHF/UHF Sat RX (IQ WAV)", "RS-44 DOSAAF-85 satellite UHF transponder IQ (2026-12-15)"),
    _ao_wav_spec("sat_psk_rs44_20261211", "SAT_PSK", "PSK", "sdr-20261211-023243-z-435640000-hz-rf-rs-44", "SDR_20261211_023243Z_435640000Hz_RF_RS44.wav", 128_000.0, 435_640_000.0, "VHF/UHF Sat RX (IQ WAV)", "RS-44 DOSAAF-85 satellite UHF transponder IQ (2026-12-11)"),
    _zenodo_sigmf_v40_spec("sat_psk_easat2_0115_z5866602", "SAT_PSK", "PSK", 5866602, "EASAT-2_2022-01-15T18%3A07%3A37.955482_1x", "ci16_le", 3_840_000.0, 436_500_000.0, "ATA antenna 1f / USRP N320", 2 * 1024 * 1024, "EASAT-2 / PocketQube 436.5 MHz pass (2022-01-15)"),
    WildRFCaptureSpec("sat_psk_inmarsat_jaero_48k", "SAT_PSK", "PSK", "adswill/OnAir-SDR", f"{_ONAIR_SDR_DATA}/aero/jaero_c8400_48k.s8", "GPL-3.0", "ci8", 48_000.0, 1_545_000_000.0, "L-band Sat RX", False, 1024 * 1024, description="Inmarsat Aero 8400 bps C-channel OQPSK/BPSK IQ"),
)

_V40_EXPANSION_SOURCES = _V40_EXPANSION_SOURCES + _V40_SESSION_EXPANSION_SOURCES
_V40_EXPANSION_IDS: frozenset[str] = frozenset(s.capture_id for s in _V40_EXPANSION_SOURCES)
SURVEY_SOURCES = SURVEY_SOURCES + _V40_EXPANSION_SOURCES


def _frame_bytes_for_datatype(datatype: str) -> int:
    fmt = datatype.strip().lower()
    if fmt in REJECTED_AUDIO_FORMATS:
        raise ValueError(
            f"Demodulated audio format {datatype!r} is rejected; only genuine complex IQ or stereo 2-ch PCM .wav is permitted"
        )
    if fmt in DATATYPE_FRAME_BYTES:
        return DATATYPE_FRAME_BYTES[fmt]
    if fmt.startswith(("cf64", "fc64")):
        return 16
    if fmt.startswith(("cf32", "fc32", "ci32", "sc32", "cs32")):
        return 8
    if fmt.startswith(("sc16", "cs16", "ci16")):
        return 4
    if fmt.startswith(("ci8", "cu8", "cs8")):
        return 2
    raise ValueError(f"Cannot determine complex frame byte size for datatype {datatype!r}")


def _parse_wav_iq_header(buf: bytes) -> dict[str, Any]:
    """Parse a RIFF/RF64 WAVE header and enforce strictly 2-channel uncompressed PCM/IEEE-float IQ."""
    if len(buf) < 44 or buf[:4] not in (b"RIFF", b"RF64") or buf[8:12] != b"WAVE":
        raise ValueError("Invalid RIFF/WAVE header for .wav IQ capture")

    pos = 12
    ds64_data_size: int | None = None
    has_kiwi_chunk = False
    audio_fmt: int | None = None
    nchannels: int | None = None
    sample_rate_hz: float | None = None
    block_align: int | None = None
    bits_per_sample: int | None = None
    data_offset: int | None = None
    data_size: int | None = None

    while pos + 8 <= len(buf):
        chunk_id = buf[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", buf, pos + 4)[0]
        payload_start = pos + 8
        if chunk_id == b"ds64" and payload_start + 16 <= len(buf):
            ds64_data_size = int(struct.unpack_from("<Q", buf, payload_start + 8)[0])
        elif chunk_id == b"kiwi":
            has_kiwi_chunk = True
        elif chunk_id == b"fmt ":
            if payload_start + 16 > len(buf):
                raise ValueError("Truncated WAV fmt chunk")
            a_fmt, nch, sr, _br, b_align, bps = struct.unpack_from("<HHIIHH", buf, payload_start)
            eff_fmt = int(a_fmt)
            if eff_fmt == 0xFFFE and chunk_size >= 40 and payload_start + 26 <= len(buf):
                eff_fmt = int(struct.unpack_from("<H", buf, payload_start + 24)[0])
            audio_fmt = eff_fmt
            nchannels = int(nch)
            sample_rate_hz = float(sr)
            block_align = int(b_align)
            bits_per_sample = int(bps)
        elif chunk_id == b"data":
            data_offset = payload_start
            data_size = (
                ds64_data_size
                if (chunk_size == 0xFFFFFFFF and ds64_data_size is not None)
                else int(chunk_size)
            )
            break
        pos = payload_start + chunk_size + (chunk_size & 1)

    if audio_fmt is None or nchannels is None or bits_per_sample is None or data_offset is None:
        raise ValueError("Missing required WAV fmt or data chunk")
    if nchannels != 2:
        raise ValueError(
            f"WAV IQ requires strictly 2 channels (ch0=I, ch1=Q); got nchannels={nchannels} (1-channel audio rejected)"
        )
    if audio_fmt == 1:
        if bits_per_sample not in (8, 16, 24, 32):
            raise ValueError(f"Unsupported WAV PCM bits_per_sample={bits_per_sample}")
    elif audio_fmt == 3:
        if bits_per_sample not in (32, 64):
            raise ValueError(f"Unsupported WAV IEEE float bits_per_sample={bits_per_sample}")
    else:
        raise ValueError(f"Unsupported compressed WAV audio_format={audio_fmt}; require uncompressed PCM or IEEE float")

    frame_bytes = block_align if (block_align and block_align > 0) else 2 * (bits_per_sample // 8)
    if frame_bytes != 2 * (bits_per_sample // 8):
        raise ValueError(f"Inconsistent WAV block_align={frame_bytes} vs bits_per_sample={bits_per_sample}")
    return {
        "audio_fmt": audio_fmt,
        "nchannels": nchannels,
        "sample_rate_hz": sample_rate_hz,
        "bits_per_sample": bits_per_sample,
        "frame_bytes": frame_bytes,
        "data_offset": data_offset,
        "data_size": int(data_size or 0),
        "has_kiwi_chunk": has_kiwi_chunk,
    }


def _parse_npy_iq_header(buf: bytes) -> dict[str, Any]:
    """Parse `.npy` header without requiring full file bytes (supports Range-bounded streams)."""
    bio = io.BytesIO(buf)
    ver = np.lib.format.read_magic(bio)
    shape, fortran_order, dtype = np.lib.format._read_array_header(bio, ver)
    if fortran_order:
        raise ValueError("Fortran-ordered .npy IQ arrays are not supported for streaming reads")
    data_offset = bio.tell()
    dt = np.dtype(dtype)
    if np.issubdtype(dt, np.complexfloating):
        frame_bytes = int(dt.itemsize)
        num_total_samples = int(math.prod(shape)) if shape else 1
        mode = "complex"
    elif len(shape) >= 1 and shape[-1] == 2 and np.issubdtype(dt, np.floating):
        frame_bytes = int(2 * dt.itemsize)
        num_total_samples = int(math.prod(shape[:-1])) if len(shape) > 1 else 1
        mode = "real_2ch"
    else:
        raise ValueError(f"Unsupported .npy IQ array shape={shape}, dtype={dt}")
    return {
        "data_offset": data_offset,
        "dtype": dt,
        "shape": shape,
        "frame_bytes": frame_bytes,
        "num_total_samples": num_total_samples,
        "mode": mode,
    }


def _ext_for_datatype(datatype: str, has_sigmf_meta: bool) -> str:
    if has_sigmf_meta:
        return ".sigmf-data"
    fmt = datatype.strip().lower()
    return DATATYPE_DEFAULT_EXT.get(fmt, f".{fmt}" if fmt else ".cf32")


def _compute_rms(iq: np.ndarray) -> float:
    if iq.size == 0:
        return 0.0
    re = iq.real.astype(np.float64, copy=False)
    im = iq.imag.astype(np.float64, copy=False)
    return float(math.sqrt(max(float(np.mean(re * re + im * im)), 0.0)))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _http_fetch_bytes(
    url: str,
    *,
    max_bytes: int | None = None,
    timeout_s: float = 30.0,
    user_agent: str = DEFAULT_USER_AGENT,
) -> tuple[int, bytes]:
    headers: dict[str, str] = {"User-Agent": user_agent}
    if max_bytes is not None and max_bytes > 0:
        headers["Range"] = f"bytes=0-{int(max_bytes) - 1}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
        status = int(getattr(resp, "status", 200))
        chunks: list[bytes] = []
        total = 0
        limit = int(max_bytes) if (max_bytes is not None and max_bytes > 0) else None
        while True:
            to_read = 65536 if limit is None else min(65536, limit - total)
            if to_read <= 0:
                break
            chunk = resp.read(to_read)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        return status, b"".join(chunks)


def load_wild_iq_file(
    data_path: str | Path,
    meta_path: str | Path | None = None,
    *,
    max_samples: int | None = None,
    offset_samples: int = 0,
    dtype_hint: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load complex64 IQ from `.sigmf-meta`/`.sigmf-data`, `.cf32`, `.cf64`, `.ci32`, `.sc16`, `.ci16_be`, `.ci8`, `.cu8`, `.ri16`, `.npy`, or stereo 2-ch PCM `.wav`.

    Explicitly rejects demodulated audio containers (`.ogg`, `.mp3`, `.flac`, etc.)
    and non-2-channel `.wav` files (`nchannels != 2`). Does NOT silently coerce NaN/Inf
    to zero so integrity verifiers can detect corrupted payloads.
    """
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"IQ capture file not found: {path}")
    if offset_samples < 0:
        raise ValueError(f"offset_samples must be >= 0, got {offset_samples}")
    if max_samples is not None and max_samples < 0:
        raise ValueError(f"max_samples must be >= 0 or None, got {max_samples}")

    suf = path.suffix.lower()
    if suf in REJECTED_AUDIO_EXTENSIONS:
        raise ValueError(
            f"Demodulated audio container {suf!r} is rejected ({path.name}); only genuine complex IQ or stereo 2-ch PCM .wav is permitted"
        )
    resolved_meta: Path | None = Path(meta_path) if meta_path is not None else None
    if suf == ".sigmf-meta":
        resolved_meta = path
        path = path.with_suffix(".sigmf-data")
        if not path.is_file():
            raise FileNotFoundError(f"Paired SigMF data file not found: {path}")
        suf = ".sigmf-data"
    elif resolved_meta is None and suf == ".sigmf-data":
        candidate_meta = path.with_suffix(".sigmf-meta")
        if candidate_meta.is_file():
            resolved_meta = candidate_meta

    meta: dict[str, Any] = {
        "source": str(path),
        "sample_rate_hz": None,
        "center_freq_hz": None,
    }

    if resolved_meta is not None and resolved_meta.is_file():
        sm = json.loads(resolved_meta.read_text(encoding="utf-8"))
        g = sm.get("global", {}) if isinstance(sm, dict) else {}
        caps = sm.get("captures", []) if isinstance(sm, dict) else []
        meta["sample_rate_hz"] = g.get("core:sample_rate")
        meta["sigmf_datatype"] = g.get("core:datatype")
        meta["description"] = g.get("core:description")
        meta["hardware"] = g.get("core:hw")
        meta["license"] = g.get("core:license")
        if caps and isinstance(caps[0], dict):
            meta["center_freq_hz"] = caps[0].get("core:frequency")
        if dtype_hint is None and g.get("core:datatype"):
            dtype_hint = str(g["core:datatype"])

    if suf == ".npy" or (dtype_hint and dtype_hint.strip().lower() == "npy"):
        file_bytes = path.stat().st_size
        with path.open("rb") as f:
            hdr_bytes = f.read(4096)
        npy_info = _parse_npy_iq_header(hdr_bytes)
        data_offset = npy_info["data_offset"]
        frame_bytes = npy_info["frame_bytes"]
        expected_end = data_offset + npy_info["num_total_samples"] * frame_bytes
        if file_bytes >= expected_end and suf == ".npy" and dtype_hint is None:
            return load_iq_capture(path, max_samples=max_samples, offset_samples=offset_samples)
        avail_samples = max(0, ((file_bytes - data_offset) // frame_bytes) - offset_samples)
        read_samples = avail_samples if max_samples is None else min(avail_samples, int(max_samples))
        meta["datatype"] = "npy"
        if read_samples == 0:
            meta["num_samples"] = 0
            return np.zeros((0,), dtype=np.complex64), meta
        byte_off = data_offset + offset_samples * frame_bytes
        dt = npy_info["dtype"]
        if npy_info["mode"] == "complex":
            arr = np.fromfile(path, dtype=dt, count=read_samples, offset=byte_off)
            iq = arr.astype(np.complex64, copy=False)
        else:
            arr = np.fromfile(path, dtype=dt, count=read_samples * 2, offset=byte_off).reshape(-1, 2)
            iq = (arr[:, 0].astype(np.float32) + 1j * arr[:, 1].astype(np.float32)).astype(np.complex64)
        meta["num_samples"] = int(iq.shape[0])
        return iq, meta

    fmt = (dtype_hint or suf.lstrip(".")).strip().lower()
    if fmt in REJECTED_AUDIO_FORMATS:
        raise ValueError(
            f"Demodulated audio format {fmt!r} is rejected ({path.name}); only genuine complex IQ or stereo 2-ch PCM .wav is permitted"
        )
    if not fmt and suf == ".sigmf-data":
        fmt = "cf32_le"
    meta["datatype"] = fmt

    if suf == ".wav" or fmt in ("wav", "wav_iq"):
        file_bytes = path.stat().st_size
        with path.open("rb") as f:
            hdr_bytes = f.read(32768)
        wav_info = _parse_wav_iq_header(hdr_bytes)
        if meta["sample_rate_hz"] is None:
            meta["sample_rate_hz"] = wav_info["sample_rate_hz"]
        meta["nchannels"] = wav_info["nchannels"]
        data_offset = wav_info["data_offset"]
        frame_bytes = wav_info["frame_bytes"]
        bps = wav_info["bits_per_sample"]
        afmt = wav_info["audio_fmt"]
        meta["bits_per_sample"] = int(bps)
        meta["audio_fmt"] = int(afmt)
        if wav_info.get("has_kiwi_chunk"):
            full_wav = path.read_bytes()
            wpos = 12
            parts: list[bytes] = []
            while wpos + 8 <= len(full_wav):
                cid_b = full_wav[wpos : wpos + 4]
                csz = struct.unpack_from("<I", full_wav, wpos + 4)[0]
                ps = wpos + 8
                if cid_b == b"data":
                    end_b = min(len(full_wav), ps + int(csz))
                    if end_b > ps:
                        parts.append(full_wav[ps:end_b])
                wpos = ps + int(csz) + (int(csz) & 1)
            raw_cat = b"".join(parts)
            total_samps = len(raw_cat) // frame_bytes
            avail_samples = max(0, total_samps - offset_samples)
            read_samples = avail_samples if max_samples is None else min(avail_samples, int(max_samples))
            if read_samples == 0:
                meta["num_samples"] = 0
                return np.zeros((0,), dtype=np.complex64), meta
            b0 = offset_samples * frame_bytes
            b1 = b0 + read_samples * frame_bytes
            raw_seg = raw_cat[b0:b1]
            if afmt == 3 and bps == 32:
                raw = np.frombuffer(raw_seg, dtype="<f4").reshape(-1, 2)
                iq = (raw[:, 0] + 1j * raw[:, 1]).astype(np.complex64)
            elif afmt == 3 and bps == 64:
                raw = np.frombuffer(raw_seg, dtype="<f8").reshape(-1, 2)
                iq = (raw[:, 0].astype(np.float32) + 1j * raw[:, 1].astype(np.float32)).astype(np.complex64)
            elif bps == 8:
                raw = np.frombuffer(raw_seg, dtype=np.uint8).reshape(-1, 2)
                pairs = (raw.astype(np.float32) - 128.0) / 128.0
                iq = (pairs[:, 0] + 1j * pairs[:, 1]).astype(np.complex64)
            elif bps == 16:
                raw = np.frombuffer(raw_seg, dtype="<i2").reshape(-1, 2)
                pairs = raw.astype(np.float32) / 32768.0
                iq = (pairs[:, 0] + 1j * pairs[:, 1]).astype(np.complex64)
            elif bps == 24:
                raw_u8 = np.frombuffer(raw_seg, dtype=np.uint8).reshape(-1, 2, 3)
                vals = (
                    raw_u8[..., 0].astype(np.int32)
                    | (raw_u8[..., 1].astype(np.int32) << 8)
                    | (raw_u8[..., 2].astype(np.int8).astype(np.int32) << 16)
                )
                pairs = vals.astype(np.float32) / 8388608.0
                iq = (pairs[:, 0] + 1j * pairs[:, 1]).astype(np.complex64)
            else:  # bps == 32 PCM
                raw = np.frombuffer(raw_seg, dtype="<i4").reshape(-1, 2)
                pairs = raw.astype(np.float32) / 2147483648.0
                iq = (pairs[:, 0] + 1j * pairs[:, 1]).astype(np.complex64)
            meta["num_samples"] = int(iq.shape[0])
            return iq, meta
        raw_avail_bytes = max(0, file_bytes - data_offset)
        if wav_info["data_size"] > 0 and file_bytes >= data_offset + wav_info["data_size"]:
            raw_avail_bytes = min(raw_avail_bytes, wav_info["data_size"])
        avail_samples = max(0, (raw_avail_bytes // frame_bytes) - offset_samples)
        read_samples = avail_samples if max_samples is None else min(avail_samples, int(max_samples))
        if read_samples == 0:
            meta["num_samples"] = 0
            return np.zeros((0,), dtype=np.complex64), meta
        byte_off = data_offset + offset_samples * frame_bytes
        if afmt == 3 and bps == 32:
            raw = np.fromfile(path, dtype="<f4", count=read_samples * 2, offset=byte_off).reshape(-1, 2)
            iq = (raw[:, 0] + 1j * raw[:, 1]).astype(np.complex64)
        elif afmt == 3 and bps == 64:
            raw = np.fromfile(path, dtype="<f8", count=read_samples * 2, offset=byte_off).reshape(-1, 2)
            iq = (raw[:, 0].astype(np.float32) + 1j * raw[:, 1].astype(np.float32)).astype(np.complex64)
        elif bps == 8:
            raw = np.fromfile(path, dtype=np.uint8, count=read_samples * 2, offset=byte_off).reshape(-1, 2)
            pairs = (raw.astype(np.float32) - 128.0) / 128.0
            iq = (pairs[:, 0] + 1j * pairs[:, 1]).astype(np.complex64)
        elif bps == 16:
            raw = np.fromfile(path, dtype="<i2", count=read_samples * 2, offset=byte_off).reshape(-1, 2)
            pairs = raw.astype(np.float32) / 32768.0
            iq = (pairs[:, 0] + 1j * pairs[:, 1]).astype(np.complex64)
        elif bps == 24:
            raw_u8 = np.fromfile(path, dtype=np.uint8, count=read_samples * 6, offset=byte_off).reshape(-1, 2, 3)
            vals = (
                raw_u8[..., 0].astype(np.int32)
                | (raw_u8[..., 1].astype(np.int32) << 8)
                | (raw_u8[..., 2].astype(np.int8).astype(np.int32) << 16)
            )
            pairs = vals.astype(np.float32) / 8388608.0
            iq = (pairs[:, 0] + 1j * pairs[:, 1]).astype(np.complex64)
        else:  # bps == 32 PCM
            raw = np.fromfile(path, dtype="<i4", count=read_samples * 2, offset=byte_off).reshape(-1, 2)
            pairs = raw.astype(np.float32) / 2147483648.0
            iq = (pairs[:, 0] + 1j * pairs[:, 1]).astype(np.complex64)
        meta["num_samples"] = int(iq.shape[0])
        return iq, meta

    # Delegate standard formats supported cleanly by em_operator_frontend when aligned,
    # while handling ci8/ci8_le/i8/cs8, ci16_be/sc16_be, ci32/sc32, ri16, cf64_be, and exact frame truncation directly.
    if fmt in ("ci8", "ci8_le", "i8", "i8_le", "cs8", "cs8_le"):
        frame_bytes = 2
        file_bytes = path.stat().st_size
        avail_samples = max(0, (file_bytes // frame_bytes) - offset_samples)
        read_samples = avail_samples if max_samples is None else min(avail_samples, int(max_samples))
        if read_samples == 0:
            meta["num_samples"] = 0
            return np.zeros((0,), dtype=np.complex64), meta
        raw = np.fromfile(path, dtype=np.int8, count=read_samples * 2, offset=offset_samples * frame_bytes)
        pairs = raw[: (len(raw) // 2) * 2].reshape(-1, 2).astype(np.float32) / 128.0
        iq = (pairs[:, 0] + 1j * pairs[:, 1]).astype(np.complex64)
        meta["num_samples"] = int(iq.shape[0])
        return iq, meta

    if fmt in ("ci32", "ci32_le", "sc32", "cs32", "ci32_be", "sc32_be"):
        dt = ">i4" if fmt in ("ci32_be", "sc32_be") else "<i4"
        frame_bytes = 8
        file_bytes = path.stat().st_size
        avail_samples = max(0, (file_bytes // frame_bytes) - offset_samples)
        read_samples = avail_samples if max_samples is None else min(avail_samples, int(max_samples))
        if read_samples == 0:
            meta["num_samples"] = 0
            return np.zeros((0,), dtype=np.complex64), meta
        raw = np.fromfile(path, dtype=dt, count=read_samples * 2, offset=offset_samples * frame_bytes)
        pairs = raw[: (len(raw) // 2) * 2].reshape(-1, 2).astype(np.float32) / 2147483648.0
        iq = (pairs[:, 0] + 1j * pairs[:, 1]).astype(np.complex64)
        meta["num_samples"] = int(iq.shape[0])
        return iq, meta

    if fmt in ("ci16_be", "sc16_be"):
        frame_bytes = 4
        file_bytes = path.stat().st_size
        avail_samples = max(0, (file_bytes // frame_bytes) - offset_samples)
        read_samples = avail_samples if max_samples is None else min(avail_samples, int(max_samples))
        if read_samples == 0:
            meta["num_samples"] = 0
            return np.zeros((0,), dtype=np.complex64), meta
        raw = np.fromfile(path, dtype=">i2", count=read_samples * 2, offset=offset_samples * frame_bytes)
        pairs = raw[: (len(raw) // 2) * 2].reshape(-1, 2).astype(np.float32) / 32768.0
        iq = (pairs[:, 0] + 1j * pairs[:, 1]).astype(np.complex64)
        meta["num_samples"] = int(iq.shape[0])
        return iq, meta

    if fmt in ("ri16", "ri16_le", "ri16_be"):
        dt = ">i2" if fmt == "ri16_be" else "<i2"
        frame_bytes = 2
        file_bytes = path.stat().st_size
        avail_samples = max(0, (file_bytes // frame_bytes) - offset_samples)
        read_samples = avail_samples if max_samples is None else min(avail_samples, int(max_samples))
        if read_samples == 0:
            meta["num_samples"] = 0
            return np.zeros((0,), dtype=np.complex64), meta
        raw = np.fromfile(path, dtype=dt, count=read_samples, offset=offset_samples * frame_bytes)
        re = raw.astype(np.float32) / 32768.0
        iq = (re + 0.0j).astype(np.complex64)
        meta["num_samples"] = int(iq.shape[0])
        return iq, meta

    if fmt == "cf64_be":
        frame_bytes = 16
        file_bytes = path.stat().st_size
        avail_samples = max(0, (file_bytes // frame_bytes) - offset_samples)
        read_samples = avail_samples if max_samples is None else min(avail_samples, int(max_samples))
        if read_samples == 0:
            meta["num_samples"] = 0
            return np.zeros((0,), dtype=np.complex64), meta
        raw = np.fromfile(path, dtype=">c16", count=read_samples, offset=offset_samples * frame_bytes)
        iq = raw.astype(np.complex64)
        meta["num_samples"] = int(iq.shape[0])
        return iq, meta

    # Delegate standard formats (cf32/cf64/sc16/ci16_le/cu8) to em_operator_frontend.load_iq_capture,
    # clamping max_samples to aligned file capacity to avoid trailing-byte partial-read warnings.
    frame_bytes = _frame_bytes_for_datatype(fmt)
    file_bytes = path.stat().st_size
    avail_samples = max(0, (file_bytes // frame_bytes) - offset_samples)
    bounded_max = avail_samples if max_samples is None else min(avail_samples, int(max_samples))
    if bounded_max == 0:
        meta["num_samples"] = 0
        return np.zeros((0,), dtype=np.complex64), meta
    iq, base_meta = load_iq_capture(
        path,
        max_samples=bounded_max,
        offset_samples=offset_samples,
        dtype_hint=fmt,
    )
    for key in ("source", "sample_rate_hz", "center_freq_hz", "sigmf_datatype", "description", "hardware", "license"):
        if meta.get(key) is None and base_meta.get(key) is not None:
            meta[key] = base_meta[key]
    meta["num_samples"] = int(iq.shape[0])
    return iq, meta


def download_wild_rf_corpus(
    cache_dir: str | Path | None = None,
    *,
    protocols: Sequence[str] | None = None,
    max_captures: int = -1,
    force: bool = False,
    timeout_s: float = 30.0,
    sources: Sequence[WildRFCaptureSpec] | None = None,
) -> dict[str, Any]:
    """Download, frame-align, SHA-256 verify, and catalog public wild RF captures.

    Downloads bounded slices via HTTP `Range` + streaming cutoff at `max_download_bytes`,
    truncates payloads to an exact complex sample-frame boundary prior to SHA-256
    hashing, verifies finite non-zero RMS IQ samples, and writes `manifest.json`
    using relative paths (`local_data_path`, `local_meta_path`).
    """
    root = resolve_wild_rf_cache_dir(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"

    existing_by_id: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file() and not force:
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in prev.get("captures", []):
                if isinstance(item, dict) and item.get("capture_id"):
                    existing_by_id[str(item["capture_id"])] = item
        except (OSError, json.JSONDecodeError):
            existing_by_id = {}

    catalog = tuple(SURVEY_SOURCES if sources is None else sources)
    full_catalog_mode = (sources is None) and (protocols is None) and (max_captures < 0)
    if protocols is not None:
        wanted = {str(p).strip().upper() for p in protocols}
        catalog = tuple(s for s in catalog if s.protocol.upper() in wanted)
    if max_captures >= 0:
        catalog = catalog[: int(max_captures)]

    cat_ids = [s.capture_id for s in catalog]
    cat_urls = [s.source_url for s in catalog]
    assert len(cat_ids) == len(set(cat_ids)), "Duplicate capture_id in wild RF catalog!"
    assert len(cat_urls) == len(set(cat_urls)), "Duplicate source_url in wild RF catalog!"
    for s in catalog:
        if any(s.source_url.lower().endswith(ext) for ext in REJECTED_AUDIO_EXTENSIONS) or (
            s.datatype.strip().lower() in REJECTED_AUDIO_FORMATS
        ):
            raise ValueError(f"Demodulated audio source rejected in catalog: {s.capture_id}")

    entries: list[dict[str, Any]] = []
    for spec in catalog:
        cap_dir = root / "captures" / spec.capture_id
        cap_dir.mkdir(parents=True, exist_ok=True)

        has_meta = spec.meta_url is not None
        data_ext = _ext_for_datatype(spec.datatype, has_sigmf_meta=has_meta)
        data_path = cap_dir / f"{spec.capture_id}{data_ext}"
        meta_path = (cap_dir / f"{spec.capture_id}.sigmf-meta") if has_meta else None

        # Reuse verified local cache when `force=False`.
        prev_entry = existing_by_id.get(spec.capture_id)
        if not force and prev_entry and prev_entry.get("verified") and data_path.is_file():
            expected_sha = str(prev_entry.get("sha256", ""))
            if expected_sha and _sha256_file(data_path) == expected_sha:
                try:
                    iq, iq_meta = load_wild_iq_file(data_path, meta_path, dtype_hint=spec.datatype)
                    rms = _compute_rms(iq)
                    if iq.size > 0 and np.all(np.isfinite(iq.real)) and np.all(np.isfinite(iq.imag)) and rms > MIN_VALID_RMS:
                        reused = dict(prev_entry)
                        reused["fetch_status"] = "cached"
                        reused["rms"] = round(rms, 6)
                        reused["num_samples"] = int(iq.size)
                        reused["session_id"] = infer_session_id(reused)
                        if reused.get("sample_rate_hz") is None and iq_meta.get("sample_rate_hz") is not None:
                            reused["sample_rate_hz"] = float(iq_meta["sample_rate_hz"])
                        if reused.get("center_freq_hz") is None and iq_meta.get("center_freq_hz") is not None:
                            reused["center_freq_hz"] = float(iq_meta["center_freq_hz"])
                        entries.append(reused)
                        continue
                except Exception:
                    pass

        entry = asdict(spec)
        entry.update(
            {
                "local_data_path": data_path.relative_to(root).as_posix(),
                "local_meta_path": meta_path.relative_to(root).as_posix() if meta_path is not None else None,
                "sha256": None,
                "num_samples": 0,
                "byte_size": 0,
                "rms": 0.0,
                "verified": False,
                "fetch_status": "pending",
            }
        )

        # Fetch optional SigMF metadata sidecar.
        meta_json: dict[str, Any] | None = None
        if meta_path is not None and spec.meta_url is not None:
            try:
                _, meta_bytes = _http_fetch_bytes(
                    spec.meta_url,
                    max_bytes=2 * 1024 * 1024,
                    timeout_s=timeout_s,
                )
                meta_json = json.loads(meta_bytes.decode("utf-8"))
                meta_path.write_bytes(meta_bytes)
            except Exception as exc:
                entry["local_meta_path"] = None
                entry["meta_warning"] = f"{type(exc).__name__}: {exc}"

        # Fetch IQ data payload with mirror fallback.
        candidate_urls = (spec.source_url, *spec.mirror_urls)
        raw_payload: bytes | None = None
        http_status: int | None = None
        last_err: Exception | None = None
        for url in candidate_urls:
            try:
                http_status, raw_payload = _http_fetch_bytes(
                    url,
                    max_bytes=spec.max_download_bytes,
                    timeout_s=timeout_s,
                )
                break
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
                last_err = exc
                raw_payload = None

        if raw_payload is None:
            entry["fetch_status"] = f"error: {type(last_err).__name__}: {last_err}"
            entries.append(entry)
            continue

        try:
            eff_dtype = spec.datatype
            if isinstance(meta_json, dict):
                g = meta_json.get("global", {})
                if isinstance(g, dict) and g.get("core:datatype"):
                    eff_dtype = str(g["core:datatype"])
                if entry.get("sample_rate_hz") is None and isinstance(g, dict) and g.get("core:sample_rate") is not None:
                    entry["sample_rate_hz"] = float(g["core:sample_rate"])
                caps = meta_json.get("captures", [])
                if entry.get("center_freq_hz") is None and isinstance(caps, list) and caps and isinstance(caps[0], dict):
                    if caps[0].get("core:frequency") is not None:
                        entry["center_freq_hz"] = float(caps[0]["core:frequency"])

            eff_dtype_l = eff_dtype.strip().lower()
            if eff_dtype_l in ("wav", "wav_iq"):
                wav_info = _parse_wav_iq_header(raw_payload[:32768])
                data_offset = wav_info["data_offset"]
                frame_bytes = wav_info["frame_bytes"]
                if entry.get("sample_rate_hz") is None and wav_info.get("sample_rate_hz") is not None:
                    entry["sample_rate_hz"] = float(wav_info["sample_rate_hz"])
                n_frames = (len(raw_payload) - data_offset) // frame_bytes
                aligned_len = data_offset + max(0, n_frames) * frame_bytes
                if n_frames <= 0:
                    raise ValueError(
                        f"Downloaded WAV payload ({len(raw_payload)} B) contains zero complete IQ frames after header ({data_offset} B)"
                    )
            elif eff_dtype_l == "npy":
                npy_info = _parse_npy_iq_header(raw_payload[:4096])
                data_offset = npy_info["data_offset"]
                frame_bytes = npy_info["frame_bytes"]
                n_frames = (len(raw_payload) - data_offset) // frame_bytes
                aligned_len = data_offset + max(0, n_frames) * frame_bytes
                if n_frames <= 0:
                    raise ValueError(
                        f"Downloaded NPY payload ({len(raw_payload)} B) contains zero complete IQ frames after header ({data_offset} B)"
                    )
            else:
                frame_bytes = _frame_bytes_for_datatype(eff_dtype)
                aligned_len = (len(raw_payload) // frame_bytes) * frame_bytes
                if aligned_len <= 0:
                    raise ValueError(
                        f"Downloaded payload ({len(raw_payload)} B) smaller than one {eff_dtype} sample frame ({frame_bytes} B)"
                    )
            aligned_payload = raw_payload[:aligned_len]
            digest = hashlib.sha256(aligned_payload).hexdigest()
            data_path.write_bytes(aligned_payload)

            iq, _ = load_wild_iq_file(data_path, meta_path if meta_path and meta_path.is_file() else None, dtype_hint=eff_dtype)
            if iq.size == 0:
                raise ValueError("Decoded IQ capture is empty")
            if not (np.all(np.isfinite(iq.real)) and np.all(np.isfinite(iq.imag))):
                raise ValueError("Decoded IQ capture contains NaN or Inf samples")
            rms = _compute_rms(iq)
            if rms <= MIN_VALID_RMS:
                raise ValueError(f"Decoded IQ capture is silent (rms={rms:.3e} <= {MIN_VALID_RMS:.1e})")

            entry["datatype"] = eff_dtype
            entry["sha256"] = digest
            entry["num_samples"] = int(iq.size)
            entry["byte_size"] = int(aligned_len)
            entry["rms"] = round(rms, 6)
            entry["session_id"] = infer_session_id(entry)
            entry["verified"] = True
            entry["fetch_status"] = f"ok_http_{http_status}"
        except Exception as exc:
            entry["verified"] = False
            entry["fetch_status"] = f"error: {type(exc).__name__}: {exc}"

        entries.append(entry)

    verified_entries = [e for e in entries if e.get("verified")]
    verified_shas = [str(e.get("sha256", "")) for e in verified_entries]
    assert all(verified_shas) and len(verified_shas) == len(set(verified_shas)), (
        "Duplicate or missing SHA-256 among verified wild RF captures!"
    )
    if full_catalog_mode:
        assert all(int(e.get("num_samples", 0)) >= 8192 for e in verified_entries), (
            "Full-corpus verified wild capture has num_samples < 8192!"
        )
    verified_protocols = sorted({str(e["protocol"]) for e in verified_entries})
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "num_captures": len(entries),
        "num_verified": len(verified_entries),
        "verified_protocols": verified_protocols,
        "captures": entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=False), encoding="utf-8")
    return manifest


def load_cached_wild_captures(
    cache_dir: str | Path | None = None,
    *,
    verified_only: bool = True,
) -> list[dict[str, Any]]:
    """Load cached wild RF captures and their SHA-256 verified IQ arrays."""
    root = resolve_wild_rf_cache_dir(cache_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return []

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    for raw_entry in manifest.get("captures", []):
        if not isinstance(raw_entry, dict):
            continue
        if verified_only and not raw_entry.get("verified", False):
            continue
        rel_data = raw_entry.get("local_data_path")
        if not rel_data:
            continue
        data_path = root / str(rel_data)
        if not data_path.is_file():
            continue

        expected_sha = raw_entry.get("sha256")
        if expected_sha:
            actual_sha = _sha256_file(data_path)
            if actual_sha != str(expected_sha):
                if verified_only:
                    continue

        rel_meta = raw_entry.get("local_meta_path")
        meta_path = (root / str(rel_meta)) if rel_meta else None
        if meta_path is not None and not meta_path.is_file():
            meta_path = None

        iq, iq_meta = load_wild_iq_file(
            data_path,
            meta_path,
            dtype_hint=raw_entry.get("datatype"),
        )
        if iq.size == 0 or not (np.all(np.isfinite(iq.real)) and np.all(np.isfinite(iq.imag))):
            if verified_only:
                continue

        rec = dict(raw_entry)
        rec["iq"] = iq
        rec["data_path"] = data_path
        rec["meta_path"] = meta_path
        rec["session_id"] = infer_session_id(rec)
        if rec.get("sample_rate_hz") is None and iq_meta.get("sample_rate_hz") is not None:
            rec["sample_rate_hz"] = iq_meta["sample_rate_hz"]
        if rec.get("center_freq_hz") is None and iq_meta.get("center_freq_hz") is not None:
            rec["center_freq_hz"] = iq_meta["center_freq_hz"]
        results.append(rec)
    return results


def iter_capture_windows(
    iq: np.ndarray,
    *,
    window_len: int = 8192,
    stride: int = 8192,
    min_rms: float = 1e-6,
    max_windows: int = 32,
) -> list[np.ndarray]:
    """Slice a complex IQ capture into finite, non-silent `complex64` windows."""
    if window_len <= 0:
        raise ValueError(f"window_len must be > 0, got {window_len}")
    if stride <= 0:
        raise ValueError(f"stride must be > 0, got {stride}")
    if max_windows <= 0:
        return []

    c64 = np.asarray(iq, dtype=np.complex64).reshape(-1)
    if c64.shape[0] < window_len:
        return []

    windows: list[np.ndarray] = []
    for start in range(0, c64.shape[0] - window_len + 1, stride):
        win = c64[start : start + window_len]
        if not (np.all(np.isfinite(win.real)) and np.all(np.isfinite(win.imag))):
            continue
        if _compute_rms(win) >= float(min_rms):
            windows.append(np.ascontiguousarray(win, dtype=np.complex64))
            if len(windows) >= max_windows:
                break
    return windows


def _estimate_occupied_bw_norm(sig: np.ndarray) -> float:
    n = int(sig.shape[0])
    if n < 16:
        return 0.0
    n_fft = min(4096, n)
    x = sig[:n_fft].astype(np.complex128, copy=False)
    x = x - np.mean(x)
    spec = np.fft.fftshift(np.fft.fft(x))
    psd = spec.real * spec.real + spec.imag * spec.imag
    total = float(np.sum(psd))
    if total <= 1e-18:
        return 0.0
    psd_sorted = np.sort(psd)[::-1]
    csum = np.cumsum(psd_sorted) / total
    bw_bins = int(np.searchsorted(csum, 0.90)) + 1
    return float(bw_bins) / float(n_fft)


def build_wideband_composite_scene(
    components: Sequence[tuple[np.ndarray, float, float, float, str]],
    *,
    out_len: int = 16384,
    noise_snr_db: float | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Build a labeled synthetic wideband multi-emitter mixture for ROI evaluation.

    Each component tuple is `(iq_component, fc_norm, t_start_norm, rel_gain, label)`.
    Components are unit-RMS normalized before applying `rel_gain`, shifted in time
    to `t_start_norm`, and frequency-shifted by `exp(i * 2*pi * fc_norm * n)`.
    Every ground-truth box dict is strictly tagged `"is_synthetic_mixture": True`.
    """
    if out_len <= 0:
        raise ValueError(f"out_len must be > 0, got {out_len}")

    mix = np.zeros((out_len,), dtype=np.complex128)
    labels: list[dict[str, Any]] = []

    for comp_iq, fc_norm, t_start_norm, rel_gain, label in components:
        c = np.asarray(comp_iq, dtype=np.complex64).reshape(-1)
        rms = _compute_rms(c)
        if rms <= 1e-12 or c.size == 0:
            continue
        u = c.astype(np.complex128) / rms

        start_idx = int(max(0, min(out_len - 1, round(float(t_start_norm) * out_len))))
        avail = out_len - start_idx
        use_len = min(int(u.shape[0]), avail)
        if use_len <= 0:
            continue
        end_idx = start_idx + use_len

        n = np.arange(start_idx, end_idx, dtype=np.float64)
        shifted = (u[:use_len] * float(rel_gain)) * np.exp(1j * 2.0 * math.pi * float(fc_norm) * n)
        mix[start_idx:end_idx] += shifted

        labels.append(
            {
                "label": str(label),
                "fc_norm": float(fc_norm),
                "t_start_norm": float(start_idx) / float(out_len),
                "t_end_norm": float(end_idx) / float(out_len),
                "rel_gain": float(rel_gain),
                "num_samples": int(use_len),
                "est_bw_norm": round(_estimate_occupied_bw_norm(u[:use_len]), 4),
                "is_synthetic_mixture": True,
            }
        )

    if noise_snr_db is not None:
        rng = np.random.default_rng(int(seed))
        sig_pwr = float(np.mean(mix.real * mix.real + mix.imag * mix.imag))
        if sig_pwr <= 1e-18:
            sig_pwr = 1.0
        noise_pwr = sig_pwr / (10.0 ** (float(noise_snr_db) / 10.0))
        sigma = math.sqrt(noise_pwr * 0.5)
        noise = sigma * (rng.standard_normal(out_len) + 1j * rng.standard_normal(out_len))
        mix = mix + noise

    return mix.astype(np.complex64), labels


# ---------------------------------------------------------------------------
# Active-Burst Window Selection & Capture-Disjoint Wild RF Train/Test Splits
# ---------------------------------------------------------------------------

WILD_UNSEEN_OOD_PROTOCOLS: tuple[str, ...] = (
    "AIS_GMSK",
    "BLE_GFSK",
    "FT8_FSK",
    "TETRA_DQPSK",
    "UAT_FSK",
    "VHF_VDL2_D8PSK",
    "WIFI_DSSS",
)


def select_active_capture_windows(
    iq: np.ndarray,
    *,
    window_len: int = 16384,
    max_windows: int = 3,
    min_rms: float = 1e-6,
    max_scan_candidates: int = 64,
) -> list[np.ndarray]:
    """Select up to `max_windows` highest-activity, non-overlapping complex64 windows.

    Avoids leading silence in bursty off-air captures (e.g. ISM OOK/FSK, ADS-B, BLE, LoRa)
    by scanning candidate windows across the capture and greedily picking the strongest
    non-overlapping active segments (falling back to evenly spaced windows when power is flat).
    """
    if window_len <= 0:
        raise ValueError(f"window_len must be > 0, got {window_len}")
    if max_windows <= 0:
        return []

    c64 = np.asarray(iq, dtype=np.complex64).reshape(-1)
    n_tot = int(c64.shape[0])
    if n_tot == 0:
        return []
    if n_tot < window_len:
        if np.all(np.isfinite(c64.real)) and np.all(np.isfinite(c64.imag)) and _compute_rms(c64) >= float(min_rms):
            return [np.ascontiguousarray(c64, dtype=np.complex64)]
        return []

    max_start = n_tot - window_len
    if max_start == 0:
        cand_starts = [0]
    else:
        step = max(window_len // 2, max_start // max(1, int(max_scan_candidates) - 1))
        cand_starts = list(range(0, max_start + 1, step))
        if cand_starts[-1] != max_start:
            cand_starts.append(max_start)

    scored: list[tuple[float, float, int]] = []
    for st in cand_starts:
        w = c64[st : st + window_len]
        if not (np.all(np.isfinite(w.real)) and np.all(np.isfinite(w.imag))):
            continue
        p = w.real * w.real + w.imag * w.imag
        mean_p = float(np.mean(p))
        rms = math.sqrt(max(0.0, mean_p))
        if rms < float(min_rms):
            continue
        # Score by mean power + mild burstiness bonus (p95 / median) to capture pulsed bursts cleanly
        p95 = float(np.quantile(p, 0.95))
        med = max(1e-18, float(np.median(p)))
        burst_ratio = min(20.0, p95 / med)
        score = mean_p * (1.0 + 0.15 * math.log1p(burst_ratio))
        scored.append((score, mean_p, int(st)))

    if not scored:
        return []

    # Check if power across capture is nearly uniform; if so, pick evenly spaced windows for diversity
    powers = [x[1] for x in scored]
    p_hi = max(powers)
    p_lo = max(1e-18, min(powers))
    if p_hi / p_lo < 1.35 and len(scored) >= max_windows:
        idxs = np.linspace(0, len(scored) - 1, num=int(max_windows), dtype=int).tolist()
        chosen_starts = sorted({scored[i][2] for i in idxs})
        return [np.ascontiguousarray(c64[s : s + window_len], dtype=np.complex64) for s in chosen_starts[:max_windows]]

    scored.sort(key=lambda t: (-t[0], t[2]))
    min_sep = max(1, window_len // 2)
    chosen: list[int] = []
    for _sc, _mp, st in scored:
        if all(abs(st - prev) >= min_sep for prev in chosen):
            chosen.append(st)
            if len(chosen) >= int(max_windows):
                break
    return [np.ascontiguousarray(c64[s : s + window_len], dtype=np.complex64) for s in chosen]


def infer_session_id(cap: Mapping[str, Any]) -> str:
    """Deterministically map a wild capture record to its physical acquisition session ID.

    Groups same-session / multi-subband / multi-antenna / same-observation / repeat-trial
    captures so zero correlated captures can straddle `train` and `test_seen`.
    """
    cid = str(cap.get("capture_id", "")).strip()
    c_low = cid.lower()

    # FM_ANALOG: same-campaign / shared-source HackRF recordings
    if c_low.startswith("fm_wbfm_hackrf_98m_rec"):
        return "dramirezbe_hackrf_98m"
    if c_low in (
        "fm_wbfm_hackrf_98m1_8m",
        "fm_wbfm_hackrf_103m7_8m",
        "fm_wbfm_sdrmm_240k",
        "fm_wbfm_sdrmm_99m9_240k",
    ):
        return "lclinkous_hackrf_98m"

    # CSS: shared EPFL LoRa dataset extractions in sdrmm
    if c_low.startswith("lora_css_epfl_"):
        return "sdrmm_epfl_lora_20261007"

    # OFDM: shared-laptop / shared-dataset / shared-campaign acquisitions
    if c_low.startswith("wifi_ofdm_z10450181_"):
        return "z10450181_intel8265"
    if c_low.startswith("wifi_ofdm_z20186947_"):
        return "z20186947_wifi_rffi"
    if c_low.startswith("nr5g_ofdm_codeisfire_"):
        return "codeisfire_usrpx310_20230223"
    if c_low.startswith("nbiot_ofdm_zenodo"):
        return "destevez_nbiot_v16_20251231"
    if c_low.startswith("lte_ofdm_capturelte_"):
        return "capturelte_mladaboleslav_20180214"

    # MULTI_EMITTER: shared station-day HF wideband recordings
    if c_low.startswith("cw_hf_wav_kc2lrc_"):
        return "z858422_kc2lrc_20170821"
    if c_low.startswith("cw_hf_wav_vu2ptt_"):
        return "vu2ptt_20170821"

    # FSK_CPM: multi-RTL / simultaneous subchannel extractions
    if c_low in ("gsm_gmsk_sms_dl_cfile", "gsm_gmsk_sms_ul_cfile"):
        return "grgsm_sms_multirtl"
    if c_low in ("nxdn_fsk_48_12k", "nxdn_fsk_96_48k"):
        return "sdrmm_nxdn_20261125"
    if c_low in ("tetrapol_gmsk_ctrl_48k", "tetrapol_gmsk_traf_48k"):
        return "sdrmm_tetrapol_20261012"

    # PSK_QAM: same-day ATA observations, multi-antenna, multi-subband, shared Zenodo record
    if c_low.startswith("sat_psk_ce5_loi2_") or c_low == "sat_psk_ce5_20201129_z4323363":
        return "ata_ce5_20201129"
    if c_low.startswith("sat_psk_voyager1_"):
        return "ata_voyager1_20201114"
    if c_low.startswith("sat_psk_lucy_"):
        return "ata_lucy_20211017"
    if c_low.startswith("sat_psk_psyche_"):
        return "ata_psyche_20231013"
    if c_low.startswith("sat_psk_hera"):
        return "ata_hera_20241007"
    if c_low.startswith("sat_psk_juice_"):
        return "ata_juice_20230415"
    if c_low.startswith("sat_psk_galileo_e31_"):
        return "z4099129_galileo_e31"
    if "z22671458" in c_low:
        return "z22671458_roman"
    if "z6907821" in c_low:
        return "z6907821_vegac"
    if c_low.startswith("sat_psk_orion_"):
        return "ata_orion_20221116"

    explicit = str(cap.get("session_id", "")).strip()
    if explicit:
        return explicit
    return cid or str(cap.get("source_url", "unknown_session"))


def build_capture_disjoint_wild_split(
    cache_dir: str | Path | None = None,
    *,
    unseen_ood_protocols: Sequence[str] = WILD_UNSEEN_OOD_PROTOCOLS,
) -> dict[str, Any]:
    """Deterministically partition cached verified wild captures with ZERO session, capture, or OOD leakage.

    Groups captures by `(protocol, session_id)` via `infer_session_id(cap)` so all captures
    sharing a physical recording session / multi-subband / multi-antenna / same-observation
    stay strictly in the same split.
    """
    unseen_set = {str(p).strip().upper() for p in unseen_ood_protocols}
    caps = load_cached_wild_captures(cache_dir, verified_only=True)

    cap_ids_all = [str(c.get("capture_id", "")) for c in caps]
    cap_urls_all = [str(c.get("source_url", "")) for c in caps if c.get("source_url")]
    cap_shas_all = [str(c.get("sha256", "")) for c in caps if c.get("sha256")]
    assert all(cap_ids_all) and len(cap_ids_all) == len(set(cap_ids_all)), "Duplicate capture_id in cached wild captures!"
    assert len(cap_urls_all) == len(set(cap_urls_all)), "Duplicate source_url in cached wild captures!"
    assert len(cap_shas_all) == len(caps) and len(cap_shas_all) == len(set(cap_shas_all)), (
        "Duplicate or missing SHA-256 in cached wild captures!"
    )

    by_proto: dict[str, list[dict[str, Any]]] = {}
    for c in caps:
        iq_arr = np.asarray(c["iq"], dtype=np.complex64).reshape(-1)
        assert iq_arr.size >= 8192, f"Capture {c['capture_id']} has num_samples={iq_arr.size} < 8192!"
        assert np.all(np.isfinite(iq_arr.real)) and np.all(np.isfinite(iq_arr.imag)), (
            f"Capture {c['capture_id']} contains non-finite IQ samples!"
        )
        assert _compute_rms(iq_arr) > MIN_VALID_RMS, f"Capture {c['capture_id']} is silent (rms <= {MIN_VALID_RMS})!"
        c["session_id"] = infer_session_id(c)
        proto = str(c.get("protocol", "")).strip().upper()
        if not proto:
            continue
        by_proto.setdefault(proto, []).append(c)

    train_caps: list[dict[str, Any]] = []
    test_seen_caps: list[dict[str, Any]] = []
    test_unseen_caps: list[dict[str, Any]] = []
    single_session_protocols: list[str] = []

    for proto in sorted(by_proto.keys()):
        group = sorted(by_proto[proto], key=lambda d: str(d.get("capture_id", "")))
        if proto in unseen_set:
            test_unseen_caps.extend(group)
            continue
        assert len(group) >= 2, (
            f"Non-unseen protocol {proto!r} has len(group)={len(group)} < 2; refusing silent OOD routing!"
        )
        session_buckets: dict[str, list[dict[str, Any]]] = {}
        for item in group:
            session_buckets.setdefault(str(item["session_id"]), []).append(item)
        session_keys = sorted(session_buckets.keys())
        n_sess = len(session_keys)
        if n_sess == 1:
            # Single physical session with >=2 sub-captures (e.g. control+traffic or DL+UL):
            # keep unbroken in train so zero shared session can leak between train and test_seen.
            single_session_protocols.append(proto)
            train_caps.extend(session_buckets[session_keys[0]])
            continue

        if n_sess >= 20:
            n_test = max(5, int(round(0.25 * n_sess)))
        elif n_sess >= 6:
            n_test = 2
        else:
            n_test = 1
        # Deterministic evenly-spaced holdout indices across sorted session_ids
        if n_test == 1:
            test_idx_set = {n_sess // 2}
        else:
            test_idx_set = set(np.linspace(0, n_sess - 1, num=n_test, dtype=int).tolist())
        for i, sid in enumerate(session_keys):
            if i in test_idx_set:
                test_seen_caps.extend(session_buckets[sid])
            else:
                train_caps.extend(session_buckets[sid])

    train_ids = {str(c["capture_id"]) for c in train_caps}
    test_seen_ids = {str(c["capture_id"]) for c in test_seen_caps}
    test_unseen_ids = {str(c["capture_id"]) for c in test_unseen_caps}
    train_sessions = {str(c["session_id"]) for c in train_caps}
    test_seen_sessions = {str(c["session_id"]) for c in test_seen_caps}
    test_unseen_sessions = {str(c["session_id"]) for c in test_unseen_caps}
    train_protos = sorted({str(c["protocol"]).upper() for c in train_caps})
    unseen_protos = sorted({str(c["protocol"]).upper() for c in test_unseen_caps})

    assert train_ids.isdisjoint(test_seen_ids | test_unseen_ids), "Capture ID leakage between wild train and eval splits!"
    assert test_seen_ids.isdisjoint(test_unseen_ids), "Capture ID leakage between wild test_seen and test_unseen!"
    assert train_sessions.isdisjoint(test_seen_sessions | test_unseen_sessions), (
        f"Session leakage across train vs test splits: {train_sessions & (test_seen_sessions | test_unseen_sessions)}"
    )
    assert test_seen_sessions.isdisjoint(test_unseen_sessions), (
        f"Session leakage between test_seen and test_unseen: {test_seen_sessions & test_unseen_sessions}"
    )
    assert set(train_protos).isdisjoint(set(unseen_protos)), "Protocol leakage into unseen wild OOD!"
    assert set(unseen_protos) == set(unseen_set), (
        f"Unseen OOD protocol set mismatch: got {unseen_protos}, expected {sorted(unseen_set)}"
    )

    train_sf_counts: dict[str, int] = {sf: 0 for sf in CANONICAL_SUPERFAMILIES}
    test_seen_sf_counts: dict[str, int] = {sf: 0 for sf in CANONICAL_SUPERFAMILIES}
    test_unseen_sf_counts: dict[str, int] = {}
    train_sf_sessions: dict[str, set[str]] = {sf: set() for sf in CANONICAL_SUPERFAMILIES}
    test_seen_sf_sessions: dict[str, set[str]] = {sf: set() for sf in CANONICAL_SUPERFAMILIES}
    test_unseen_sf_sessions: dict[str, set[str]] = {}

    for c in train_caps:
        sf = map_mod_to_superfamily(str(c.get("modulation_family", c.get("protocol", ""))))
        assert sf in CANONICAL_SUPERFAMILIES, f"Unexpected train super-family {sf!r} for capture {c['capture_id']}"
        train_sf_counts[sf] += 1
        train_sf_sessions[sf].add(str(c["session_id"]))
    for c in test_seen_caps:
        sf = map_mod_to_superfamily(str(c.get("modulation_family", c.get("protocol", ""))))
        assert sf in CANONICAL_SUPERFAMILIES, f"Unexpected test_seen super-family {sf!r} for capture {c['capture_id']}"
        test_seen_sf_counts[sf] += 1
        test_seen_sf_sessions[sf].add(str(c["session_id"]))
    for c in test_unseen_caps:
        sf = map_mod_to_superfamily(str(c.get("modulation_family", c.get("protocol", ""))))
        assert sf in ALL_WILD_SUPERFAMILIES, (
            f"Unexpected test_unseen_ood super-family {sf!r} for capture {c['capture_id']}"
        )
        test_unseen_sf_counts[sf] = test_unseen_sf_counts.get(sf, 0) + 1
        test_unseen_sf_sessions.setdefault(sf, set()).add(str(c["session_id"]))

    train_session_counts: dict[str, int] = {sf: len(s) for sf, s in train_sf_sessions.items()}
    test_seen_session_counts: dict[str, int] = {sf: len(s) for sf, s in test_seen_sf_sessions.items()}
    test_unseen_session_counts: dict[str, int] = {sf: len(s) for sf, s in test_unseen_sf_sessions.items()}

    assert min(train_sf_counts.values()) >= 20, (
        f"Under-calibrated train super-family capture counts (<20): {train_sf_counts}"
    )
    assert min(train_session_counts.values()) >= 20, (
        f"Under-calibrated train independent session counts (<20): {train_session_counts}"
    )
    assert min(test_seen_session_counts.values()) >= 1, (
        f"All 7 canonical super-families must be populated in test_seen: {test_seen_session_counts}"
    )

    return {
        "train_captures": train_caps,
        "test_seen_captures": test_seen_caps,
        "test_unseen_ood_captures": test_unseen_caps,
        "seen_protocols": train_protos,
        "unseen_protocols": unseen_protos,
        "stats": {
            "num_total": len(caps),
            "num_train_captures": len(train_caps),
            "num_test_seen_captures": len(test_seen_caps),
            "num_test_unseen_ood_captures": len(test_unseen_caps),
            "num_train_sessions": len(train_sessions),
            "num_test_seen_sessions": len(test_seen_sessions),
            "num_test_unseen_ood_sessions": len(test_unseen_sessions),
            "num_seen_protocols": len(train_protos),
            "num_unseen_ood_protocols": len(unseen_protos),
            "single_session_protocols": single_session_protocols,
            "train_superfamily_counts": train_sf_counts,
            "test_seen_superfamily_counts": test_seen_sf_counts,
            "test_unseen_ood_superfamily_counts": test_unseen_sf_counts,
            "train_session_counts": train_session_counts,
            "test_seen_session_counts": test_seen_session_counts,
            "test_unseen_ood_session_counts": test_unseen_session_counts,
        },
    }


def _check_zero_v2_210p_sha256_overlap(
    captures: Sequence[dict[str, Any]],
    window_batches: Sequence[np.ndarray],
) -> tuple[bool, int]:
    """Verify zero SHA-256 overlap against `v2_native_artifacts/realrf_raw_iq_210p.npz` when present."""
    v2_path = Path(__file__).resolve().parent.parent / "v2_native_artifacts" / "realrf_raw_iq_210p.npz"
    if not v2_path.is_file():
        return False, 0
    v2_shas: set[str] = {hashlib.sha256(v2_path.read_bytes()).hexdigest()}
    with np.load(v2_path, allow_pickle=False) as d2:
        if "iq_pages" in d2:
            pages = np.asarray(d2["iq_pages"], dtype=np.complex64)
            for i in range(pages.shape[0]):
                v2_shas.add(hashlib.sha256(np.ascontiguousarray(pages[i], dtype=np.complex64).tobytes()).hexdigest())
    overlap = 0
    for c in captures:
        raw_sha = str(c.get("sha256", ""))
        if raw_sha and raw_sha in v2_shas:
            overlap += 1
        iq_c = np.asarray(c["iq"], dtype=np.complex64).reshape(-1)
        if iq_c.shape[0] >= 8192:
            lead_sha = hashlib.sha256(np.ascontiguousarray(iq_c[:8192], dtype=np.complex64).tobytes()).hexdigest()
            if lead_sha in v2_shas:
                overlap += 1
    for w in window_batches:
        if w.shape[0] >= 8192:
            w_sha = hashlib.sha256(np.ascontiguousarray(w[:8192], dtype=np.complex64).tobytes()).hexdigest()
            if w_sha in v2_shas:
                overlap += 1
    assert overlap == 0, f"Detected {overlap} SHA-256 overlaps with v2_native_artifacts/realrf_raw_iq_210p.npz!"
    return True, overlap


def export_wild_split_bundle_npz(
    cache_dir: str | Path,
    out_npz_path: str | Path,
    *,
    window_len: int = 16384,
    train_windows_per_cap: int = 3,
    eval_windows_per_cap: int = 2,
    unseen_ood_protocols: Sequence[str] = WILD_UNSEEN_OOD_PROTOCOLS,
) -> dict[str, Any]:
    """Pack capture-disjoint active windows from `rf_wild_cache` into a compact `.npz` + JSON sidecar."""
    split = build_capture_disjoint_wild_split(cache_dir, unseen_ood_protocols=unseen_ood_protocols)
    out_p = Path(out_npz_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    from .universal_em_invariants import UniversalEMInvariantExtractor
    import torch

    extractor = UniversalEMInvariantExtractor()
    arrays: dict[str, np.ndarray] = {}
    meta_records: dict[str, list[dict[str, Any]]] = {"train": [], "test_seen": [], "test_unseen_ood": []}
    packed_windows_all: list[np.ndarray] = []
    info_ok_cap_stats: dict[str, Any] = {
        "train_info_ok_superfamily_counts": {sf: 0 for sf in CANONICAL_SUPERFAMILIES},
        "test_seen_info_ok_superfamily_counts": {sf: 0 for sf in CANONICAL_SUPERFAMILIES},
        "train_info_ok_session_counts": {sf: 0 for sf in CANONICAL_SUPERFAMILIES},
        "test_seen_info_ok_session_counts": {sf: 0 for sf in CANONICAL_SUPERFAMILIES},
        "total_captures_with_info_ok": 0,
        "total_captures": 0,
        "new_v40_captures_checked": 0,
        "new_v40_captures_info_ok_passed": 0,
    }
    train_info_ok_sessions: dict[str, set[str]] = {sf: set() for sf in CANONICAL_SUPERFAMILIES}
    test_seen_info_ok_sessions: dict[str, set[str]] = {sf: set() for sf in CANONICAL_SUPERFAMILIES}

    def _pack_group(key: str, caps: Sequence[dict[str, Any]], max_w: int) -> None:
        w_list: list[np.ndarray] = []
        for cap in caps:
            cap_id = str(cap["capture_id"])
            sess_id = str(cap.get("session_id") or infer_session_id(cap))
            wins = select_active_capture_windows(cap["iq"], window_len=window_len, max_windows=max_w)
            ok_wins = 0
            with torch.no_grad():
                for wi, w in enumerate(wins):
                    arr_c = np.asarray(w, dtype=np.complex64).reshape(-1)
                    n_real = int(arr_c.shape[0])
                    if n_real < window_len:
                        arr_pad = np.pad(arr_c, (0, window_len - n_real)).astype(np.complex64, copy=False)
                    else:
                        arr_pad = arr_c[:window_len]
                    telem = extractor.extract(arr_pad, k_max_roi=4)["telemetry"][0]
                    gate = str(telem.get("info_gate", ""))
                    if gate == "INFO_OK":
                        ok_wins += 1
                    idx = len(w_list)
                    w_list.append(arr_pad)
                    packed_windows_all.append(arr_pad)
                    meta_records[key].append(
                        {
                            "row_idx": idx,
                            "capture_id": cap_id,
                            "session_id": sess_id,
                            "protocol": str(cap["protocol"]).upper(),
                            "modulation_family": str(cap.get("modulation_family", "UNKNOWN")).upper(),
                            "window_idx": wi,
                            "valid_len": n_real,
                            "sample_rate_hz": cap.get("sample_rate_hz"),
                            "hardware": str(cap.get("hardware", "unknown")),
                            "info_gate": gate,
                        }
                    )
            info_ok_cap_stats["total_captures"] += 1
            if ok_wins >= 1:
                info_ok_cap_stats["total_captures_with_info_ok"] += 1
            if cap_id in _V40_EXPANSION_IDS:
                info_ok_cap_stats["new_v40_captures_checked"] += 1
                assert ok_wins >= 1, (
                    f"Newly harvested capture {cap_id!r} failed INFO_OK active window check at window_len={window_len}!"
                )
                info_ok_cap_stats["new_v40_captures_info_ok_passed"] += 1
            if ok_wins >= 1:
                sf = map_mod_to_superfamily(str(cap.get("modulation_family", cap.get("protocol", ""))))
                if key == "train" and sf in info_ok_cap_stats["train_info_ok_superfamily_counts"]:
                    info_ok_cap_stats["train_info_ok_superfamily_counts"][sf] += 1
                    train_info_ok_sessions[sf].add(sess_id)
                elif key == "test_seen" and sf in info_ok_cap_stats["test_seen_info_ok_superfamily_counts"]:
                    info_ok_cap_stats["test_seen_info_ok_superfamily_counts"][sf] += 1
                    test_seen_info_ok_sessions[sf].add(sess_id)

        if w_list:
            stacked = np.stack(w_list, axis=0)
            arrays[f"{key}_re"] = stacked.real.astype(np.float32, copy=False)
            arrays[f"{key}_im"] = stacked.imag.astype(np.float32, copy=False)
        else:
            arrays[f"{key}_re"] = np.zeros((0, window_len), dtype=np.float32)
            arrays[f"{key}_im"] = np.zeros((0, window_len), dtype=np.float32)

    _pack_group("train", split["train_captures"], train_windows_per_cap)
    _pack_group("test_seen", split["test_seen_captures"], eval_windows_per_cap)
    _pack_group("test_unseen_ood", split["test_unseen_ood_captures"], eval_windows_per_cap)

    info_ok_cap_stats["train_info_ok_session_counts"] = {
        sf: len(s) for sf, s in train_info_ok_sessions.items()
    }
    info_ok_cap_stats["test_seen_info_ok_session_counts"] = {
        sf: len(s) for sf, s in test_seen_info_ok_sessions.items()
    }
    train_ok_sf = info_ok_cap_stats["train_info_ok_superfamily_counts"]
    train_ok_sess = info_ok_cap_stats["train_info_ok_session_counts"]
    assert min(train_ok_sf.values()) >= 20, (
        f"Every canonical super-family must have >=20 INFO_OK train captures at window_len={window_len}; got {train_ok_sf}"
    )
    assert min(train_ok_sess.values()) >= 20, (
        f"Every canonical super-family must have >=20 INFO_OK independent train sessions at window_len={window_len}; got {train_ok_sess}"
    )

    all_split_caps = split["train_captures"] + split["test_seen_captures"] + split["test_unseen_ood_captures"]
    v2_210p_checked, v2_210p_overlap = _check_zero_v2_210p_sha256_overlap(all_split_caps, packed_windows_all)
    n_tot_caps = max(1, int(info_ok_cap_stats["total_captures"]))

    meta_payload = {
        "schema": "qwen35_em_wild_disjoint_bundle_v1",
        "window_len": int(window_len),
        "seen_protocols": split["seen_protocols"],
        "unseen_protocols": split["unseen_protocols"],
        "stats": {
            **split["stats"],
            **info_ok_cap_stats,
            "info_ok_capture_rate": round(info_ok_cap_stats["total_captures_with_info_ok"] / n_tot_caps, 4),
            "v2_210p_checked": v2_210p_checked,
            "v2_210p_sha256_overlap_count": v2_210p_overlap,
            "num_train_windows": len(meta_records["train"]),
            "num_test_seen_windows": len(meta_records["test_seen"]),
            "num_test_unseen_ood_windows": len(meta_records["test_unseen_ood"]),
        },
        "records": meta_records,
    }
    arrays["meta_json"] = np.frombuffer(json.dumps(meta_payload, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
    np.savez_compressed(out_p, **arrays)
    return {
        "npz_path": str(out_p),
        "size_mb": round(out_p.stat().st_size / (1024 * 1024), 2),
        **meta_payload["stats"],
        "seen_protocols": split["seen_protocols"],
        "unseen_protocols": split["unseen_protocols"],
    }


def load_wild_split_bundle_npz(bundle_npz_path: str | Path) -> dict[str, Any]:
    """Load a capture-disjoint wild RF `.npz` bundle and enforce strict zero-leakage assertions."""
    data = np.load(Path(bundle_npz_path), allow_pickle=False)
    meta = json.loads(bytes(data["meta_json"].tolist()).decode("utf-8"))

    def _unpack(key: str) -> list[dict[str, Any]]:
        re_arr = data[f"{key}_re"]
        im_arr = data[f"{key}_im"]
        out: list[dict[str, Any]] = []
        for rec in meta["records"][key]:
            r_i = int(rec["row_idx"])
            v_len = int(rec["valid_len"])
            iq = (re_arr[r_i, :v_len] + 1j * im_arr[r_i, :v_len]).astype(np.complex64)
            item = dict(rec)
            item["iq"] = np.ascontiguousarray(iq, dtype=np.complex64)
            out.append(item)
        return out

    train_wins = _unpack("train")
    test_seen_wins = _unpack("test_seen")
    test_unseen_wins = _unpack("test_unseen_ood")

    train_ids = {r["capture_id"] for r in train_wins}
    seen_ids = {r["capture_id"] for r in test_seen_wins}
    unseen_ids = {r["capture_id"] for r in test_unseen_wins}
    train_protos = {r["protocol"] for r in train_wins}
    unseen_protos = {r["protocol"] for r in test_unseen_wins}

    assert train_ids.isdisjoint(seen_ids), "Capture leakage in loaded wild bundle (train vs test_seen)!"
    assert train_ids.isdisjoint(unseen_ids), "Capture leakage in loaded wild bundle (train vs test_unseen)!"
    assert seen_ids.isdisjoint(unseen_ids), "Capture leakage in loaded wild bundle (test_seen vs test_unseen)!"
    if all("session_id" in r for r in train_wins + test_seen_wins + test_unseen_wins):
        train_sess = {str(r["session_id"]) for r in train_wins}
        seen_sess = {str(r["session_id"]) for r in test_seen_wins}
        unseen_sess = {str(r["session_id"]) for r in test_unseen_wins}
        assert train_sess.isdisjoint(seen_sess | unseen_sess), (
            "Session leakage in loaded wild bundle (train vs test)!"
        )
        assert seen_sess.isdisjoint(unseen_sess), (
            "Session leakage in loaded wild bundle (test_seen vs test_unseen)!"
        )
    for r in train_wins:
        assert map_mod_to_superfamily(str(r.get("modulation_family", r.get("protocol", "")))) in CANONICAL_SUPERFAMILIES
    for r in test_seen_wins:
        assert map_mod_to_superfamily(str(r.get("modulation_family", r.get("protocol", "")))) in CANONICAL_SUPERFAMILIES
    for r in test_unseen_wins:
        assert map_mod_to_superfamily(str(r.get("modulation_family", r.get("protocol", "")))) in ALL_WILD_SUPERFAMILIES
    assert train_protos.isdisjoint(unseen_protos), "Protocol leakage in loaded wild bundle (train vs test_unseen)!"
    assert set(meta["unseen_protocols"]) == set(WILD_UNSEEN_OOD_PROTOCOLS), (
        f"Unseen OOD protocol set mismatch in bundle: {meta['unseen_protocols']}"
    )

    return {
        "train": train_wins,
        "test_seen": test_seen_wins,
        "test_unseen_ood": test_unseen_wins,
        "seen_protocols": list(meta["seen_protocols"]),
        "unseen_protocols": list(meta["unseen_protocols"]),
        "stats": dict(meta["stats"]),
    }
