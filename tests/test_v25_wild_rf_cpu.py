"""Milestone 5 (Part 2): 100% Offline Deterministic Wild RF I/O, Benchmark & Waterfall CPU Tests.

Strictly offline (NO live internet requests and NO dependency on external user caches):
  1. `resolve_wild_rf_cache_dir` precedence (`arg > env > default`).
  2. SigMF (`.sigmf-meta` + `.sigmf-data`), `.cf32`, `.sc16`, `.ci8`, `.cu8`, `.npy` roundtrip
     plus trailing-byte frame alignment safety.
  3. Local `ThreadingHTTPServer` manifest test for `download_wild_rf_corpus` (HTTP `Range` byte cap,
     frame truncation prior to SHA-256, cache reuse, and graceful dead-URL error handling).
  4. `iter_capture_windows` & `build_wideband_composite_scene` (`"is_synthetic_mixture": True` tagging).
  5. `evaluate_controlled_suite` & `run_benchmark` offline smoke test asserting:
     - controlled `all_universal` Macro-F1 >= 0.85,
     - cross-f_s `rate_invariant` Macro-F1 >= 0.85,
     - multi-ROI recall (IoU >= 0.30) >= 0.90,
     - `--require-wild-protocols` non-zero failure exit when cache is empty,
     - offline synthetic 5-protocol cached LOCO evaluation.
  6. `compute_waterfall_payload`, `render_waterfall_html`, `export_waterfall_report` JSON + standalone
     HTML validation with ZERO external `http://` / `https://` dependencies.
"""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import math
from pathlib import Path
import re
import sys
import threading
from typing import Any
import wave

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen35_em.universal_em_invariants import UniversalEMInvariantExtractor  # noqa: E402
from qwen35_em.waterfall_diagnostic import (  # noqa: E402
    compute_waterfall_payload,
    export_waterfall_report,
    render_waterfall_html,
)
from qwen35_em.wild_rf_benchmark import (  # noqa: E402
    _generate_base_waveform,
    _tf_box_iou,
    evaluate_wild_rf_captures,
    main as benchmark_main,
    run_benchmark,
)
from qwen35_em.wild_rf_datasets import (  # noqa: E402
    ENV_WILD_RF_CACHE,
    SURVEY_SOURCES,
    WildRFCaptureSpec,
    build_wideband_composite_scene,
    download_wild_rf_corpus,
    iter_capture_windows,
    load_cached_wild_captures,
    load_wild_iq_file,
    resolve_wild_rf_cache_dir,
)


def test_resolve_wild_rf_cache_dir_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify cache directory resolution precedence: explicit arg > env > default."""
    arg_dir = tmp_path / "explicit_cache"
    env_dir = tmp_path / "env_cache"

    monkeypatch.setenv(ENV_WILD_RF_CACHE, str(env_dir))
    assert resolve_wild_rf_cache_dir(arg_dir) == arg_dir
    assert resolve_wild_rf_cache_dir(str(arg_dir)) == arg_dir
    assert resolve_wild_rf_cache_dir(None) == env_dir
    assert resolve_wild_rf_cache_dir("") == env_dir

    monkeypatch.delenv(ENV_WILD_RF_CACHE, raising=False)
    assert resolve_wild_rf_cache_dir(None) == Path.home() / ".cache" / "qwen35_em" / "wild_rf"


def test_offline_iq_formats_roundtrip_and_trailing_byte_alignment(tmp_path: Path) -> None:
    """Verify SigMF, .cf32, .sc16, .ci8, .cu8, .npy roundtrip + trailing-byte alignment safety."""
    rng = np.random.default_rng(30301)
    n_samp = 256
    t = np.arange(n_samp, dtype=np.float64)
    iq_ref = (0.6 * np.exp(1j * 2.0 * math.pi * 0.07 * t) + 0.05 * (rng.standard_normal(n_samp) + 1j * rng.standard_normal(n_samp))).astype(np.complex64)
    iq_ref = np.clip(iq_ref.real, -0.85, 0.85).astype(np.float32) + 1j * np.clip(iq_ref.imag, -0.85, 0.85).astype(np.float32)
    iq_ref = iq_ref.astype(np.complex64)

    # 1. SigMF (.sigmf-meta + .sigmf-data) with cf32_le and trailing stray bytes
    sigmf_data = tmp_path / "cap.sigmf-data"
    sigmf_meta = tmp_path / "cap.sigmf-meta"
    interleaved_f32 = np.column_stack((iq_ref.real, iq_ref.imag)).astype("<f4").tobytes()
    sigmf_data.write_bytes(interleaved_f32 + b"\xaa\xbb\xcc")  # +3 stray trailing bytes (< 8 B frame)
    sigmf_meta.write_text(
        json.dumps(
            {
                "global": {
                    "core:datatype": "cf32_le",
                    "core:sample_rate": 2_000_000.0,
                    "core:hw": "Offline-Test-SDR",
                    "core:description": "Synthetic SigMF test",
                    "core:license": "CC0-1.0",
                },
                "captures": [{"core:sample_start": 0, "core:frequency": 915_000_000.0}],
                "annotations": [],
            }
        ),
        encoding="utf-8",
    )
    loaded_d, meta_d = load_wild_iq_file(sigmf_data)
    loaded_m, meta_m = load_wild_iq_file(sigmf_meta)
    assert loaded_d.shape == (n_samp,) and loaded_m.shape == (n_samp,)
    assert np.allclose(loaded_d, iq_ref, atol=1e-6)
    assert np.allclose(loaded_m, iq_ref, atol=1e-6)
    assert meta_d["sample_rate_hz"] == 2_000_000.0
    assert meta_m["center_freq_hz"] == 915_000_000.0
    assert meta_d["hardware"] == "Offline-Test-SDR"

    # 2. .cf32 with 5 trailing stray bytes
    cf32_p = tmp_path / "raw.cf32"
    cf32_p.write_bytes(interleaved_f32 + b"\x01\x02\x03\x04\x05")
    got_cf32, _ = load_wild_iq_file(cf32_p)
    assert got_cf32.shape == (n_samp,) and np.allclose(got_cf32, iq_ref, atol=1e-6)

    # 3. .sc16 (int16 little-endian) with 2 trailing stray bytes
    sc16_p = tmp_path / "raw.sc16"
    sc16_arr = np.round(np.column_stack((iq_ref.real, iq_ref.imag)) * 32768.0).astype("<i2")
    sc16_p.write_bytes(sc16_arr.tobytes() + b"\x11\x22")
    got_sc16, _ = load_wild_iq_file(sc16_p)
    assert got_sc16.shape == (n_samp,) and np.allclose(got_sc16, iq_ref, atol=1e-4)

    # 4. .ci8 (signed int8) with 1 trailing stray byte
    ci8_p = tmp_path / "raw.ci8"
    ci8_arr = np.round(np.column_stack((iq_ref.real, iq_ref.imag)) * 128.0).astype(np.int8)
    ci8_p.write_bytes(ci8_arr.tobytes() + b"\x7f")
    got_ci8, _ = load_wild_iq_file(ci8_p)
    assert got_ci8.shape == (n_samp,) and np.allclose(got_ci8, iq_ref, atol=2e-2)

    # 5. .cu8 (unsigned uint8 RTL-SDR) with 1 trailing stray byte
    cu8_p = tmp_path / "raw.cu8"
    cu8_arr = np.round(np.column_stack((iq_ref.real, iq_ref.imag)) * 127.5 + 127.5).astype(np.uint8)
    cu8_p.write_bytes(cu8_arr.tobytes() + b"\x80")
    got_cu8, _ = load_wild_iq_file(cu8_p)
    assert got_cu8.shape == (n_samp,) and np.allclose(got_cu8, iq_ref, atol=2e-2)

    # 6. .npy roundtrip (plus offset_samples & max_samples slicing)
    npy_p = tmp_path / "raw.npy"
    np.save(npy_p, iq_ref)
    got_npy, _ = load_wild_iq_file(npy_p)
    assert got_npy.shape == (n_samp,) and np.allclose(got_npy, iq_ref, atol=1e-6)
    got_slice, _ = load_wild_iq_file(npy_p, offset_samples=32, max_samples=64)
    assert got_slice.shape == (64,) and np.allclose(got_slice, iq_ref[32:96], atol=1e-6)


def test_local_http_download_manifest_range_sha_and_dead_url(tmp_path: Path) -> None:
    """Verify download_wild_rf_corpus against local HTTP server: Range cap, alignment, SHA-256, & dead URL."""
    rng = np.random.default_rng(30302)
    t = np.arange(512, dtype=np.float64)
    iq_sigmf = (0.5 * np.exp(1j * 2.0 * math.pi * 0.11 * t)).astype(np.complex64)
    cf32_bytes = np.column_stack((iq_sigmf.real, iq_sigmf.imag)).astype("<f4").tobytes()  # 4096 B

    iq_cu8 = (0.4 * np.exp(1j * 2.0 * math.pi * -0.17 * t) + 0.02 * rng.standard_normal(512)).astype(np.complex64)
    cu8_bytes = np.clip(np.round(np.column_stack((iq_cu8.real, iq_cu8.imag)) * 127.5 + 127.5), 0, 255).astype(np.uint8).tobytes()

    meta_bytes = json.dumps(
        {
            "global": {"core:datatype": "cf32_le", "core:sample_rate": 1_000_000.0},
            "captures": [{"core:sample_start": 0, "core:frequency": 433_920_000.0}],
        }
    ).encode("utf-8")

    routes: dict[str, bytes] = {
        "/ok.sigmf-data": cf32_bytes,
        "/ok.sigmf-meta": meta_bytes,
        "/ok.cu8": cu8_bytes,
    }
    observed_ranges: dict[str, str | None] = {}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path not in routes:
                self.send_response(404)
                self.end_headers()
                return
            blob = routes[self.path]
            rng_hdr = self.headers.get("Range")
            observed_ranges[self.path] = rng_hdr
            if rng_hdr and rng_hdr.startswith("bytes="):
                spec = rng_hdr[len("bytes=") :]
                s0, s1 = spec.split("-", 1)
                lo = int(s0) if s0 else 0
                hi = min(len(blob) - 1, int(s1)) if s1 else len(blob) - 1
                sub = blob[lo : hi + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(blob)}")
                self.send_header("Content-Length", str(len(sub)))
                self.end_headers()
                self.wfile.write(sub)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"
        specs = (
            WildRFCaptureSpec(
                capture_id="local_sigmf_cf32",
                protocol="OFDM",
                modulation_family="OFDM",
                source_name="LocalTestHTTP",
                source_url=f"{base}/ok.sigmf-data",
                meta_url=f"{base}/ok.sigmf-meta",
                license="CC0-1.0",
                datatype="cf32_le",
                sample_rate_hz=None,
                center_freq_hz=None,
                hardware="TestSDR",
                is_wideband_multi_emitter=False,
                max_download_bytes=1029,  # non-multiple of 8 -> must align down to 1024 B (128 samples)
            ),
            WildRFCaptureSpec(
                capture_id="local_cu8",
                protocol="ISM_OOK",
                modulation_family="OOK",
                source_name="LocalTestHTTP",
                source_url=f"{base}/ok.cu8",
                meta_url=None,
                license="CC0-1.0",
                datatype="cu8",
                sample_rate_hz=250_000.0,
                center_freq_hz=315_000_000.0,
                hardware="TestRTL",
                is_wideband_multi_emitter=False,
                max_download_bytes=513,  # non-multiple of 2 -> must align down to 512 B (256 samples)
            ),
            WildRFCaptureSpec(
                capture_id="dead_capture",
                protocol="DEAD_PROTO",
                modulation_family="NONE",
                source_name="DeadMirror",
                source_url=f"{base}/does_not_exist.cf32",
                meta_url=None,
                license="CC0-1.0",
                datatype="cf32_le",
                sample_rate_hz=1_000_000.0,
                center_freq_hz=None,
                hardware="unknown",
                is_wideband_multi_emitter=False,
                max_download_bytes=1024,
            ),
        )

        cache_dir = tmp_path / "wild_cache"
        manifest = download_wild_rf_corpus(cache_dir, sources=specs, timeout_s=5.0)
        assert manifest["num_captures"] == 3
        assert manifest["num_verified"] == 2
        assert manifest["verified_protocols"] == ["ISM_OOK", "OFDM"]
        assert observed_ranges["/ok.sigmf-data"] == "bytes=0-1028"
        assert observed_ranges["/ok.cu8"] == "bytes=0-512"

        by_id = {c["capture_id"]: c for c in manifest["captures"]}
        c1 = by_id["local_sigmf_cf32"]
        assert c1["verified"] is True
        assert c1["byte_size"] == 1024
        assert c1["num_samples"] == 128
        assert c1["sample_rate_hz"] == 1_000_000.0
        assert c1["center_freq_hz"] == 433_920_000.0
        assert not Path(c1["local_data_path"]).is_absolute()
        assert hashlib.sha256((cache_dir / c1["local_data_path"]).read_bytes()).hexdigest() == c1["sha256"]

        c2 = by_id["local_cu8"]
        assert c2["verified"] is True
        assert c2["byte_size"] == 512
        assert c2["num_samples"] == 256

        c_dead = by_id["dead_capture"]
        assert c_dead["verified"] is False
        assert str(c_dead["fetch_status"]).startswith("error:")

        # Cache reuse on second call without force=True
        manifest_2 = download_wild_rf_corpus(cache_dir, sources=specs, force=False, timeout_s=5.0)
        by_id_2 = {c["capture_id"]: c for c in manifest_2["captures"]}
        assert by_id_2["local_sigmf_cf32"]["fetch_status"] == "cached"
        assert by_id_2["local_cu8"]["fetch_status"] == "cached"

        # load_cached_wild_captures verifies SHA-256 and skips dead/unverified captures
        loaded_caps = load_cached_wild_captures(cache_dir, verified_only=True)
        assert len(loaded_caps) == 2
        assert {c["capture_id"] for c in loaded_caps} == {"local_sigmf_cf32", "local_cu8"}
    finally:
        srv.shutdown()
        srv.server_close()


def test_iter_capture_windows_and_wideband_composite_scene() -> None:
    """Verify iter_capture_windows silence/NaN filtering & build_wideband_composite_scene tagging."""
    rng = np.random.default_rng(30303)
    w_len = 512
    sig_a = _generate_base_waveform("QPSK", w_len, rng)[:w_len].astype(np.complex64)
    silence = np.zeros((w_len,), dtype=np.complex64)
    nan_seg = sig_a.copy()
    nan_seg[10] = np.nan + 0j
    sig_b = _generate_base_waveform("GFSK", w_len, rng)[:w_len].astype(np.complex64)
    stream = np.concatenate([sig_a, silence, nan_seg, sig_b])

    wins = iter_capture_windows(stream, window_len=w_len, stride=w_len, min_rms=1e-4, max_windows=10)
    assert len(wins) == 2
    assert all(w.dtype == np.complex64 and w.shape == (w_len,) for w in wins)
    assert np.allclose(wins[0], sig_a) and np.allclose(wins[1], sig_b)

    c1 = _generate_base_waveform("OFDM", 4096, rng, narrowband=True).astype(np.complex64)
    c2 = _generate_base_waveform("LORA_CSS", 4096, rng, narrowband=True).astype(np.complex64)
    mix_iq, labels = build_wideband_composite_scene(
        [(c1, -0.25, 0.0, 1.0, "OFDM"), (c2, 0.25, 0.25, 0.9, "LORA_CSS")],
        out_len=8192,
        noise_snr_db=15.0,
        seed=5,
    )
    assert mix_iq.dtype == np.complex64 and mix_iq.shape == (8192,)
    assert np.all(np.isfinite(mix_iq.real)) and np.all(np.isfinite(mix_iq.imag))
    assert len(labels) == 2
    assert all(lbl["is_synthetic_mixture"] is True for lbl in labels)
    assert labels[0]["fc_norm"] == -0.25 and labels[1]["t_start_norm"] == pytest.approx(0.25, abs=1e-3)


def test_offline_benchmark_smoke_and_require_wild_protocols(tmp_path: Path) -> None:
    """Verify controlled macro-F1 >= 0.85, cross-fs >= 0.85, multi-ROI >= 0.90, empty-cache CLI fail, & offline wild LOCO."""
    empty_cache = tmp_path / "empty_cache"
    empty_cache.mkdir(parents=True, exist_ok=True)

    # 1. --require-wild-protocols must fail non-zero on empty cache
    with pytest.raises(RuntimeError, match="require-wild-protocols"):
        run_benchmark(cache_dir=empty_cache, require_wild_protocols=5)
    rc = benchmark_main(["--cache-dir", str(empty_cache), "--require-wild-protocols", "5"])
    assert rc != 0

    # 2. Full controlled + benchmark smoke test (offline, empty wild cache -> controlled + waterfall HTML/JSON)
    out_json = tmp_path / "bench_report.json"
    out_html = tmp_path / "bench_waterfall.html"
    report = run_benchmark(
        cache_dir=empty_cache,
        out_json=out_json,
        html_report=out_html,
        require_wild_protocols=0,
        seed=42,
    )
    assert out_json.is_file() and out_html.is_file()

    ctrl = report["controlled_suite"]
    all_univ_f1 = ctrl["all_universal"]["best_classifier"]["macro_f1"]
    cross_fs_f1 = ctrl["cross_fs_rate_invariant"]["cross_fs_macro_f1"]
    roi_recall = report["multi_roi_eval"]["recall_iou_ge_030"]

    assert all_univ_f1 >= 0.85, f"Controlled all_universal Macro-F1 {all_univ_f1} < 0.85"
    assert cross_fs_f1 >= 0.85, f"Cross-fs rate-invariant Macro-F1 {cross_fs_f1} < 0.85"
    assert roi_recall >= 0.90, f"Multi-ROI recall (IoU>=0.30) {roi_recall} < 0.90"

    # 3. Synthetic offline 5-protocol cached corpus -> verify evaluate_wild_rf_captures capture-disjoint LOCO
    wild_cache = tmp_path / "offline_wild_cache"
    caps_dir = wild_cache / "captures"
    caps_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(30304)
    protos = [
        ("WIFI_OFDM", "OFDM", "OFDM"),
        ("BLE_GFSK", "GFSK", "GFSK"),
        ("LORA_CSS", "CSS", "LORA_CSS"),
        ("ADSB_OOK", "OOK", "OOK_ADSB"),
        ("DMR_FSK", "FSK", "FSK_2"),
    ]
    manifest_entries: list[dict[str, Any]] = []
    for proto, fam, gen_name in protos:
        for rep in range(2):
            cid = f"{proto.lower()}_cap{rep}"
            iq = _generate_base_waveform(gen_name, 16384, rng).astype(np.complex64)
            rel_path = f"captures/{cid}.cf32"
            raw = np.column_stack((iq.real, iq.imag)).astype("<f4").tobytes()
            (wild_cache / rel_path).write_bytes(raw)
            manifest_entries.append(
                {
                    "capture_id": cid,
                    "protocol": proto,
                    "modulation_family": fam,
                    "datatype": "cf32_le",
                    "sample_rate_hz": 1_000_000.0,
                    "hardware": f"OfflineSDR_{rep}",
                    "is_wideband_multi_emitter": False,
                    "local_data_path": rel_path,
                    "local_meta_path": None,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "num_samples": 16384,
                    "byte_size": len(raw),
                    "verified": True,
                }
            )
    (wild_cache / "manifest.json").write_text(
        json.dumps({"schema_version": "1.0", "captures": manifest_entries}, indent=2),
        encoding="utf-8",
    )

    ext = UniversalEMInvariantExtractor().eval()
    wild_eval = evaluate_wild_rf_captures(wild_cache, extractor=ext, require_wild_protocols=5, max_windows_per_capture=2)
    assert wild_eval["num_verified_protocols"] == 5
    assert wild_eval["num_verified_captures"] == 10
    wild_loco_f1 = wild_eval["protocol_loco"]["all_universal"]["best_classifier"]["macro_f1"]
    assert wild_loco_f1 >= 0.85, f"Offline 5-protocol LOCO Macro-F1 {wild_loco_f1} < 0.85"


def test_waterfall_payload_and_standalone_offline_html_export(tmp_path: Path) -> None:
    """Verify compute_waterfall_payload, render_waterfall_html, and export_waterfall_report have zero external URLs."""
    rng = np.random.default_rng(30305)
    c1 = _generate_base_waveform("LORA_CSS", 8192, rng, narrowband=True).astype(np.complex64)
    c2 = _generate_base_waveform("GFSK", 8192, rng, narrowband=True).astype(np.complex64)
    mix_iq, _ = build_wideband_composite_scene(
        [(c1, -0.25, 0.0, 1.0, "LORA_CSS"), (c2, 0.25, 0.0, 1.0, "GFSK")],
        out_len=8192,
        noise_snr_db=14.0,
        seed=9,
    )

    payload = compute_waterfall_payload(
        mix_iq,
        sample_rate_hz=2_000_000.0,
        k_max_roi=4,
        capture_id="offline_wf_test",
        protocol="MULTI_EMITTER",
        modulation_family="MULTI_EMITTER",
    )
    assert payload["schema_version"] == "1.0"
    assert len(payload["roi_boxes"]) >= 2
    assert len(payload["waterfall"]["spectrogram_db"]) > 0
    assert len(payload["caf_curves"]["cp_taus"]) > 0
    assert len(payload["caf_curves"]["alphas"]) > 0
    assert len(payload["constellation_iq"]) > 0

    html_str = render_waterfall_html(payload, title="Offline Waterfall Verification")
    assert "<!DOCTYPE html>" in html_str
    assert '<canvas id="wfCanvas"' in html_str
    assert "<svg" in html_str
    assert "ROI_0" in html_str
    assert not re.search(r"https?://", html_str, flags=re.IGNORECASE), "Standalone HTML must have zero external http/https dependencies"

    out_html = tmp_path / "wf_report.html"
    out_json = tmp_path / "wf_payload.json"
    res = export_waterfall_report(
        mix_iq,
        out_html,
        out_json_path=out_json,
        sample_rate_hz=2_000_000.0,
        capture_id="offline_wf_export",
    )
    assert Path(res["html_path"]).is_file()
    assert Path(res["json_path"]).is_file()
    parsed_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed_json["metadata"]["capture_id"] == "offline_wf_export"
    exported_html = out_html.read_text(encoding="utf-8")
    assert not re.search(r"https?://", exported_html, flags=re.IGNORECASE)


def test_contained_tf_box_iou_and_zero_max_samples_io(tmp_path: Path) -> None:
    """Verify contained _tf_box_iou == 0.10 (not 1.0) and load_wild_iq_file(..., max_samples=0) safety."""
    iou, df_c, dbw = _tf_box_iou(
        {"fc_norm": 0.0, "bw_norm": 0.02, "t_start_norm": 0.0, "t_end_norm": 1.0},
        {"fc_norm": 0.0, "bw_norm": 0.20, "t_start_norm": 0.0, "t_end_norm": 1.0},
    )
    assert iou == pytest.approx(0.10, abs=1e-6)
    assert iou < 0.11
    assert df_c == pytest.approx(0.0, abs=1e-6)
    assert dbw == pytest.approx(0.18, abs=1e-6)

    n_samp = 64
    t = np.arange(n_samp, dtype=np.float64)
    iq_ref = (0.5 * np.exp(1j * 2.0 * math.pi * 0.09 * t)).astype(np.complex64)

    cf32_p = tmp_path / "z.cf32"
    cf32_p.write_bytes(np.column_stack((iq_ref.real, iq_ref.imag)).astype("<f4").tobytes())

    sc16_p = tmp_path / "z.sc16"
    sc16_p.write_bytes(np.round(np.column_stack((iq_ref.real, iq_ref.imag)) * 32768.0).astype("<i2").tobytes())

    cu8_p = tmp_path / "z.cu8"
    cu8_p.write_bytes(np.round(np.column_stack((iq_ref.real, iq_ref.imag)) * 127.5 + 127.5).astype(np.uint8).tobytes())

    sigmf_d = tmp_path / "z.sigmf-data"
    sigmf_m = tmp_path / "z.sigmf-meta"
    sigmf_d.write_bytes(cf32_p.read_bytes())
    sigmf_m.write_text(
        json.dumps(
            {
                "global": {"core:datatype": "cf32_le", "core:sample_rate": 4_000_000.0, "core:hw": "ZeroSliceSDR"},
                "captures": [{"core:sample_start": 0, "core:frequency": 2_412_000_000.0}],
            }
        ),
        encoding="utf-8",
    )

    for p in (cf32_p, sc16_p, cu8_p, sigmf_d):
        iq_zero, meta_zero = load_wild_iq_file(p, max_samples=0)
        assert iq_zero.shape == (0,), f"{p.name} returned {iq_zero.shape} instead of (0,)"
        assert meta_zero["num_samples"] == 0
        if p == sigmf_d:
            assert meta_zero["sample_rate_hz"] == 4_000_000.0
            assert meta_zero["center_freq_hz"] == 2_412_000_000.0
            assert meta_zero["hardware"] == "ZeroSliceSDR"


def _write_pcm_wav(path: Path, samples_interleaved: np.ndarray, *, nchannels: int, sample_rate: int = 192_000) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(int(nchannels))
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(samples_interleaved.astype("<i2").tobytes())


def test_stereo_wav_iq_and_demodulated_audio_rejection(tmp_path: Path) -> None:
    """Verify 2-ch stereo PCM .wav IQ roundtrip + explicit rejection of 1-ch .wav, .ogg, & truncated .npy safety."""
    n_samp = 512
    t = np.arange(n_samp, dtype=np.float64)
    iq_ref = (0.5 * np.exp(1j * 2.0 * math.pi * 0.13 * t)).astype(np.complex64)

    # 1. Valid 2-channel stereo PCM .wav (ch0 -> I, ch1 -> Q)
    wav2 = tmp_path / "stereo_iq.wav"
    pcm2 = np.round(np.column_stack((iq_ref.real, iq_ref.imag)) * 32768.0).astype("<i2")
    _write_pcm_wav(wav2, pcm2, nchannels=2, sample_rate=192_000)
    got_wav2, meta_wav2 = load_wild_iq_file(wav2)
    assert got_wav2.shape == (n_samp,)
    assert meta_wav2["sample_rate_hz"] == 192_000.0
    assert meta_wav2["nchannels"] == 2
    assert np.allclose(got_wav2, iq_ref, atol=1e-4)

    # Truncated streaming stereo .wav (simulating Range-bounded download where header data_size > actual EOF)
    wav2_trunc = tmp_path / "stereo_trunc.wav"
    wav2_trunc.write_bytes(wav2.read_bytes()[:-102])  # cut off last 25.5 frames
    got_trunc, _ = load_wild_iq_file(wav2_trunc)
    assert got_trunc.shape == (n_samp - 26,)
    assert np.allclose(got_trunc, iq_ref[: n_samp - 26], atol=1e-4)

    # 2. Reject 1-channel mono .wav demodulated audio
    wav1 = tmp_path / "mono_audio.wav"
    pcm1 = np.round(iq_ref.real * 32768.0).astype("<i2")
    _write_pcm_wav(wav1, pcm1, nchannels=1, sample_rate=48_000)
    with pytest.raises(ValueError, match="1-channel audio rejected|strictly 2 channels"):
        load_wild_iq_file(wav1)

    # 3. Reject 3-channel .wav
    wav3 = tmp_path / "three_ch.wav"
    pcm3 = np.zeros((n_samp, 3), dtype="<i2")
    _write_pcm_wav(wav3, pcm3, nchannels=3, sample_rate=48_000)
    with pytest.raises(ValueError, match="strictly 2 channels"):
        load_wild_iq_file(wav3)

    # 4. Reject .ogg demodulated audio
    ogg_p = tmp_path / "satnogs_demod.ogg"
    ogg_p.write_bytes(b"OggS\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00")
    with pytest.raises(ValueError, match="rejected"):
        load_wild_iq_file(ogg_p)

    # 5. Range-truncated .npy streaming safety
    npy_full = tmp_path / "full.npy"
    np.save(npy_full, iq_ref)
    npy_trunc = tmp_path / "trunc.npy"
    npy_trunc.write_bytes(npy_full.read_bytes()[:-45])  # drop last ~5.6 complex64 samples
    got_npy_t, _ = load_wild_iq_file(npy_trunc)
    assert got_npy_t.shape == (n_samp - 6,)
    assert np.allclose(got_npy_t, iq_ref[: n_samp - 6], atol=1e-6)

    # 6. Default max_captures == -1
    sig = inspect.signature(download_wild_rf_corpus)
    assert sig.parameters["max_captures"].default == -1


def test_offline_wild_split_conformal_and_jackknife_ood(tmp_path: Path) -> None:
    """Verify capture-level split-conformal (m_c_total >= 24) and CV+/Jackknife+ fallback (19 <= m_c_total < 24)."""
    ext = UniversalEMInvariantExtractor().eval()

    def _build_cache(sub_name: str, m_per_id: int) -> Path:
        root = tmp_path / sub_name
        (root / "captures").mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(40400 + m_per_id)
        entries: list[dict[str, Any]] = []
        for proto, fam, gen_name in (("SIM_QPSK", "PSK", "QPSK"), ("SIM_FSK", "FSK", "FSK_2")):
            for k in range(m_per_id):
                cid = f"{proto.lower()}_{k:02d}"
                iq = _generate_base_waveform(gen_name, 16384, rng)[:16384].astype(np.complex64)
                iq = (iq + 0.05 * (rng.standard_normal(16384) + 1j * rng.standard_normal(16384))).astype(np.complex64)
                rel = f"captures/{cid}.cf32"
                raw = np.column_stack((iq.real, iq.imag)).astype("<f4").tobytes()
                (root / rel).write_bytes(raw)
                entries.append(
                    {
                        "capture_id": cid,
                        "protocol": proto,
                        "modulation_family": fam,
                        "datatype": "cf32_le",
                        "sample_rate_hz": 1_000_000.0,
                        "hardware": "OfflineSDR",
                        "is_wideband_multi_emitter": False,
                        "local_data_path": rel,
                        "local_meta_path": None,
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "num_samples": 16384,
                        "byte_size": len(raw),
                        "verified": True,
                    }
                )
        # Single-capture unseen OOD protocol
        iq_ood = _generate_base_waveform("LORA_CSS", 16384, rng)[:16384].astype(np.complex64)
        raw_ood = np.column_stack((iq_ood.real, iq_ood.imag)).astype("<f4").tobytes()
        (root / "captures" / "unseen_lora_00.cf32").write_bytes(raw_ood)
        entries.append(
            {
                "capture_id": "unseen_lora_00",
                "protocol": "SIM_UNSEEN_LORA",
                "modulation_family": "CSS",
                "datatype": "cf32_le",
                "sample_rate_hz": 250_000.0,
                "hardware": "OfflineSDR",
                "is_wideband_multi_emitter": False,
                "local_data_path": "captures/unseen_lora_00.cf32",
                "local_meta_path": None,
                "sha256": hashlib.sha256(raw_ood).hexdigest(),
                "num_samples": 16384,
                "byte_size": len(raw_ood),
                "verified": True,
            }
        )
        (root / "manifest.json").write_text(
            json.dumps({"schema_version": "1.0", "captures": entries}, indent=2),
            encoding="utf-8",
        )
        return root

    # Case A: m_c_total = 28 -> split-conformal at alpha=0.05 (m_c_cal >= 19)
    cache_28 = _build_cache("cache_28", 28)
    res_28 = evaluate_wild_rf_captures(cache_28, extractor=ext, max_windows_per_capture=2, seed=42)
    ood_28 = res_28["wild_unseen_protocol_ood"]
    assert ood_28["conformal_method"] == "split_conformal"
    assert ood_28["split_conformal_feasible"] is True
    assert ood_28["conformal_alpha_005_feasible"] is True
    assert ood_28["m_c_total_per_class"]["SIM_QPSK"] == 28
    assert ood_28["m_c_cal_per_class"]["SIM_QPSK"] >= 19
    assert ood_28["m_c_cal_per_class"]["SIM_FSK"] >= 19
    assert ood_28["id_conformal_coverage"] >= 0.80
    assert ood_28["auroc"] >= 0.80

    # Case B: m_c_total = 20 -> Jackknife+/CV+ fallback (19 <= m_c_total < 24)
    cache_20 = _build_cache("cache_20", 20)
    res_20 = evaluate_wild_rf_captures(cache_20, extractor=ext, max_windows_per_capture=2, seed=42)
    ood_20 = res_20["wild_unseen_protocol_ood"]
    assert ood_20["conformal_method"] == "jackknife_cv_plus"
    assert ood_20["split_conformal_feasible"] is False
    assert ood_20["jackknife_plus_feasible"] is True
    assert ood_20["m_c_total_per_class"]["SIM_QPSK"] == 20
    assert ood_20["id_conformal_coverage"] >= 0.80
    assert ood_20["auroc"] >= 0.80


def test_survey_sources_catalog_hygiene() -> None:
    """Verify SURVEY_SOURCES expansion, protocol breadth, open licenses, and zero personal paths/audio."""
    assert len(SURVEY_SOURCES) > 16
    protos = {s.protocol for s in SURVEY_SOURCES}
    assert len(protos) >= 12
    ids = [s.capture_id for s in SURVEY_SOURCES]
    urls = [s.source_url for s in SURVEY_SOURCES]
    assert len(ids) == len(set(ids))
    assert len(urls) == len(set(urls))
    counts: dict[str, int] = {}
    for s in SURVEY_SOURCES:
        counts[s.protocol] = counts.get(s.protocol, 0) + 1
        assert s.license.strip() != ""
        assert not s.source_url.lower().endswith((".ogg", ".mp3", ".flac", ".aac", ".m4a"))
        assert not s.source_url.startswith(("file://", "C:", "c:", "/home/", "/Users/"))
    multi_protos = [p for p, cnt in counts.items() if cnt >= 2]
    assert len(multi_protos) >= 8
    conformal_protos = [p for p, cnt in counts.items() if cnt >= 24]
    assert len(conformal_protos) >= 2
