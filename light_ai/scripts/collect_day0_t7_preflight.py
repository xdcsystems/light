#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Day-0 T7 live acoustic, tract-lag, and camera preflight collector.

Collects real hardware measurements on CoolPi RK3588 (or offline WAV/V4L2
fixtures for deterministic testing) and emits strict JSON payloads directly
consumable by ``bio_room_preflight_and_tract_lag.py`` and
``run_day0_dag_wrapper.py --mode t7-preflight``.

Stdlib-only Python 3.9.2+, zero /tmp writes, no-symlink/no-eMMC output guards.
"""

from __future__ import annotations

import argparse
from array import array
import io
import math
import operator
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import wave

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bio_room_preflight_and_tract_lag as t7_eval  # noqa: E402
import exp_b_audio_qc as audio_qc  # noqa: E402
import run_day0_dag_wrapper as dag_wrap  # noqa: E402
import run_day0_t3_burnin as t3_runner  # noqa: E402

SCHEMA_VERSION = "day0_t7_preflight_collector_v1"
SAMPLE_RATE_HZ = audio_qc.EXPECTED_SR_HZ
MAX_WAV_FRAMES = SAMPLE_RATE_HZ * 600  # 10 min cap (matches MAX_PREFLIGHT_DURATION_S)
EXIT_OK = 0
EXIT_GATE_FAIL = 1
EXIT_USAGE_ERROR = 2

DEFAULT_MIN_SNR_DB_05M = 30.0
DEFAULT_MIN_SNR_DB_30M = 30.0
DEFAULT_MAX_DURATION_S = 600.0
DEFAULT_MAX_DC_OFFSET = 0.005
DEFAULT_MAX_RT60_S = 0.55
ROOM_HPF_CUTOFF_HZ = 80.0
DEFAULT_MAX_DRIFT_PPM = 100.0
DEFAULT_MAX_RECAL_INTERVAL_S = 1800.0
DEFAULT_DEAD_ZONE_MARGIN_DB = 1.5
DEFAULT_MAX_EXPOSURE_MS = 30.0
DEFAULT_MANUAL_EXPOSURE_RAW = 300
DEFAULT_MAX_FLICKER_CV = 0.02

_XRUN_RE = re.compile(r"\b(overrun|underrun|xrun)\b", re.IGNORECASE)
_FATAL_ALSA_RE = re.compile(r"(broken pipe|input/output error)", re.IGNORECASE)
_AGC_CTRL_RE = re.compile(r"(agc|auto.?gain|\balc\b)", re.IGNORECASE)
_DENOISE_CTRL_RE = re.compile(
    r"(denoise|noise.?suppress|\bns\b|echo.?cancel|\baec\b|webrtc|rnnoise)",
    re.IGNORECASE,
)
_CTRL_ON_RE = re.compile(r"(values=on|\[on\]|\benabled\b|\btrue\b|value=1)", re.IGNORECASE)
_V4L2_CTRL_RE = re.compile(
    r"^\s*([a-z0-9_]+)\s+0x[0-9a-f]+\s+\((\w+)\)\s*:\s*(.*)$",
    re.IGNORECASE,
)
_V4L2_VAL_RE = re.compile(r"\bvalue=(-?\d+)")
_VIDEO_DEV_RE = re.compile(r"^/dev/video\d+$")

_V4L2_ALIASES: Dict[str, Tuple[str, ...]] = {
    "exposure_auto": ("exposure_auto", "auto_exposure"),
    "exposure_absolute": ("exposure_absolute", "exposure_time_absolute"),
    "wb_auto": ("white_balance_temperature_auto", "white_balance_automatic"),
    "focus_auto": ("focus_auto", "focus_automatic_continuous"),
}


class CollectorError(ValueError):
    """Raised on CLI, path, WAV, or hardware-collection contract violations."""


def _utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _is_finite(val: float) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _req_pos_finite(val: float, name: str) -> float:
    if not _is_finite(val) or float(val) <= 0.0:
        raise CollectorError(f"{name} must be a finite number > 0, got {val!r}")
    return float(val)


def _req_nonneg_finite(val: float, name: str) -> float:
    if not _is_finite(val) or float(val) < 0.0:
        raise CollectorError(f"{name} must be a finite number >= 0, got {val!r}")
    return float(val)


def _req_nonneg_int(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise CollectorError(f"{name} must be an integer >= 0, got {val!r}")
    return val


def _req_pos_int(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise CollectorError(f"{name} must be an integer > 0, got {val!r}")
    return val


def _req_unit_pos_finite(val: float, name: str) -> float:
    if not _is_finite(val) or float(val) <= 0.0 or float(val) > 1.0:
        raise CollectorError(f"{name} must be a finite number in (0, 1], got {val!r}")
    return float(val)


def _validate_work_dir(
    work_dir: Path,
    *,
    emmc_dev: str,
    check_emmc: bool,
    emmc_major_fn: Optional[Callable[[str], int]] = None,
) -> Path:
    """Validate NVMe work directory: no /tmp, no symlinks, no $HOME root, no eMMC."""
    clean = t3_runner.validate_no_tmp_and_no_symlink(work_dir, "work-dir")
    home_dir = Path.home().resolve()
    if clean.resolve() == home_dir:
        raise CollectorError("work-dir must not be $HOME root")

    # Walk up to deepest existing ancestor before creating clean (avoids statting
    # a non-existent directory on first run while still blocking /tmp/eMMC/symlinks).
    ancestor = clean
    while not ancestor.exists():
        parent = ancestor.parent
        if parent == ancestor:
            break
        ancestor = parent
    t3_runner.validate_no_tmp_and_no_symlink(ancestor, "work-dir-ancestor")
    if check_emmc:
        major_fn = emmc_major_fn if emmc_major_fn is not None else dag_wrap.read_emmc_major
        emmc_major = major_fn(emmc_dev)
        t3_runner.verify_paths_not_on_device_major(
            (ancestor,), emmc_major, required_paths=(ancestor,)
        )

    clean.mkdir(parents=True, exist_ok=True)
    return clean


def _ensure_distinct_outputs(out_path: Path, eval_path: Optional[Path]) -> None:
    if eval_path is not None and out_path.resolve() == eval_path.resolve():
        raise CollectorError("--output and --eval-out must refer to different paths")


def _validate_alsa_device(device: str, flag_name: str) -> str:
    if not isinstance(device, str) or not device.strip() or device.startswith("-"):
        raise CollectorError(f"{flag_name} must be a non-empty ALSA device not starting with '-'")
    return device


def read_wav_pcm16_int_24k(path: Path) -> Tuple[array, Dict[str, Any]]:
    """Read uncompressed mono PCM16 24 kHz WAV into signed int16 array('h')."""
    clean = t3_runner.validate_no_tmp_and_no_symlink(path, "wav-path")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    fd = os.open(str(clean), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise CollectorError(f"WAV path is not a regular file: {clean}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            with wave.open(fh, "rb") as wf:
                comp = wf.getcomptype()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                sr = wf.getframerate()
                n_frames = wf.getnframes()
                if comp != "NONE" or ch != 1 or sw != 2 or sr != SAMPLE_RATE_HZ:
                    raise CollectorError(
                        f"WAV must be uncompressed mono PCM16 {SAMPLE_RATE_HZ} Hz: "
                        f"got comp={comp}, ch={ch}, sw={sw}, sr={sr}"
                    )
                if n_frames <= 0:
                    raise CollectorError(f"WAV has zero frames: {clean}")
                if n_frames > MAX_WAV_FRAMES:
                    raise CollectorError(
                        f"WAV exceeds max allowed frames ({n_frames} > {MAX_WAV_FRAMES}): {clean}"
                    )
                raw = wf.readframes(n_frames)
    finally:
        if fd >= 0:
            os.close(fd)

    if len(raw) != n_frames * 2:
        raise CollectorError(f"Truncated WAV payload in {clean}: {len(raw)} != {n_frames * 2}")
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    meta = {
        "sample_rate_hz": sr,
        "channels": ch,
        "sample_width_bytes": sw,
        "n_frames": n_frames,
        "duration_s": float(n_frames) / float(sr),
    }
    return samples, meta


def write_wav_pcm16_int_24k(target: Path, samples: Sequence[int]) -> Path:
    """Write mono PCM16 24 kHz WAV atomically (0644) without symlinks."""
    clean = t3_runner.validate_no_tmp_and_no_symlink(target, "wav-out")
    arr = array("h", (max(-32768, min(32767, int(v))) for v in samples))
    if sys.byteorder != "little":
        arr.byteswap()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE_HZ)
        wf.writeframes(arr.tobytes())
    clean.parent.mkdir(parents=True, exist_ok=True)
    t7_eval.atomic_write_0644(clean, buf.getvalue())
    return clean


def run_subprocess_guarded(
    argv: Sequence[str],
    *,
    timeout_s: float,
) -> Tuple[int, str, str]:
    """Run a subprocess in its own process group with strict timeout cleanup."""
    if not argv:
        raise CollectorError("empty subprocess argv")
    proc = subprocess.Popen(
        list(argv),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout_s)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        dag_wrap._terminate_process_group(proc)
        raise
    finally:
        if proc.poll() is None:
            dag_wrap._terminate_process_group(proc)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
    return int(proc.returncode), out, err


def parse_alsa_xruns(stderr_text: str) -> Tuple[int, bool]:
    """Count ALSA overrun/underrun/xrun events and detect fatal I/O errors."""
    xruns = len(_XRUN_RE.findall(stderr_text))
    fatal = bool(_FATAL_ALSA_RE.search(stderr_text))
    return xruns, fatal


_ALSA_CARD_KV_RE = re.compile(r"CARD=([A-Za-z0-9_.-]+)", re.IGNORECASE)
_ALSA_CARD_POS_RE = re.compile(
    r"^(?:plug)?(?:hw|front|rear|surround\d+|dsnoop|dmix|asym|sysdefault):([A-Za-z0-9_.-]+)(?:,\d+)*$"
)
_AMIXER_VALUES_RE = re.compile(r":\s*values\s*=\s*(.+)$", re.IGNORECASE)
_CTRL_OFF_TOKENS = frozenset({"off", "disabled", "false", "0"})
_CTRL_ON_TOKENS = frozenset({"on", "enabled", "true", "1"})


def _derive_alsa_card(alsa_device: Optional[str]) -> Optional[str]:
    """Derive ALSA card index/name from an explicit --alsa-device string."""
    if not alsa_device:
        return None
    dev = alsa_device.strip()
    if not dev or dev.startswith("-"):
        return None
    m_kv = _ALSA_CARD_KV_RE.search(dev)
    if m_kv:
        cand = m_kv.group(1)
        return None if cand.startswith("-") else cand
    m_pos = _ALSA_CARD_POS_RE.match(dev)
    if m_pos:
        cand = m_pos.group(1)
        return None if cand.startswith("-") else cand
    return None


def inspect_alsa_agc_denoise(
    *,
    card: Optional[int],
    confirm_agc_off: bool,
    confirm_denoise_off: bool,
    alsa_device: Optional[str] = None,
    runner_fn: Callable[..., Tuple[int, str, str]] = run_subprocess_guarded,
) -> Dict[str, Any]:
    """Fail-closed inspection of ALSA/Pulse/PipeWire AGC and denoise toggles."""
    agc_detected = False
    denoise_detected = False
    agc_ctrl_count = 0
    denoise_ctrl_count = 0
    agc_all_off = True
    denoise_all_off = True
    probes_run: List[str] = []

    derived_card = _derive_alsa_card(alsa_device)
    if card is not None and derived_card is not None:
        resolved_derived = derived_card
        if not derived_card.isdigit():
            try:
                cards_txt = Path("/proc/asound/cards").read_text(encoding="utf-8", errors="ignore")
                m_card = re.search(rf"^\s*(\d+)\s+\[{re.escape(derived_card)}\s*\]", cards_txt, re.MULTILINE)
                if m_card:
                    resolved_derived = m_card.group(1)
            except OSError:
                pass
        if str(card) != resolved_derived:
            raise CollectorError(
                f"conflicting --card {card} and --alsa-device {alsa_device!r} (derived card {derived_card!r})"
            )
    effective_card = str(card) if card is not None else derived_card
    amixer_cmd = ["amixer"]
    if effective_card is not None:
        amixer_cmd.extend(["-c", effective_card])
    amixer_cmd.append("contents")
    try:
        rc, out, _ = runner_fn(amixer_cmd, timeout_s=5.0)
        if rc == 0 and out.strip():
            probes_run.append("amixer")
            cur_is_agc = False
            cur_is_denoise = False
            cur_saw_val = False

            def _flush_ctrl() -> None:
                nonlocal agc_all_off, denoise_all_off
                if cur_is_agc and not cur_saw_val:
                    agc_all_off = False
                if cur_is_denoise and not cur_saw_val:
                    denoise_all_off = False

            for line in out.splitlines():
                if line.startswith("numid="):
                    _flush_ctrl()
                    cur_is_agc = bool(_AGC_CTRL_RE.search(line))
                    cur_is_denoise = bool(_DENOISE_CTRL_RE.search(line))
                    cur_saw_val = False
                    if cur_is_agc:
                        agc_ctrl_count += 1
                    if cur_is_denoise:
                        denoise_ctrl_count += 1
                elif cur_is_agc or cur_is_denoise:
                    m_val = _AMIXER_VALUES_RE.search(line)
                    if m_val:
                        cur_saw_val = True
                        toks = [t.strip().lower() for t in m_val.group(1).split(",") if t.strip()]
                        is_on = bool(_CTRL_ON_RE.search(line)) or any(t in _CTRL_ON_TOKENS for t in toks)
                        is_off = bool(toks) and all(t in _CTRL_OFF_TOKENS for t in toks) and not is_on
                        if cur_is_agc:
                            if is_on:
                                agc_detected = True
                                agc_all_off = False
                            elif not is_off:
                                agc_all_off = False
                        if cur_is_denoise:
                            if is_on:
                                denoise_detected = True
                                denoise_all_off = False
                            elif not is_off:
                                denoise_all_off = False
                    elif _CTRL_ON_RE.search(line):
                        cur_saw_val = True
                        if cur_is_agc:
                            agc_detected = True
                            agc_all_off = False
                        if cur_is_denoise:
                            denoise_detected = True
                            denoise_all_off = False
            _flush_ctrl()
    except (OSError, subprocess.SubprocessError):
        pass

    for tool, argv in (("pactl", ["pactl", "list", "sources"]), ("wpctl", ["wpctl", "status"])):
        try:
            rc, out, _ = runner_fn(argv, timeout_s=3.0)
            if rc == 0 and out.strip():
                probes_run.append(tool)
                if _AGC_CTRL_RE.search(out):
                    agc_detected = True
                if _DENOISE_CTRL_RE.search(out):
                    denoise_detected = True
        except (OSError, subprocess.SubprocessError):
            pass

    # Never certify amixer_verified without an unambiguously bound card (fail-closed B1).
    agc_verified_off = (effective_card is not None) and (agc_ctrl_count > 0) and (not agc_detected) and agc_all_off
    denoise_verified_off = (
        (effective_card is not None) and (denoise_ctrl_count > 0) and (not denoise_detected) and denoise_all_off
    )

    if agc_detected:
        agc_enabled = True
        agc_source = "detected_enabled"
    elif agc_verified_off:
        agc_enabled = False
        agc_source = "amixer_verified"
    elif confirm_agc_off:
        agc_enabled = False
        agc_source = "operator_confirmed"
    else:
        agc_enabled = True
        agc_source = "fail_closed_unknown"

    if denoise_detected:
        denoise_enabled = True
        denoise_source = "detected_enabled"
    elif denoise_verified_off:
        denoise_enabled = False
        denoise_source = "amixer_verified"
    elif confirm_denoise_off:
        denoise_enabled = False
        denoise_source = "operator_confirmed"
    else:
        denoise_enabled = True
        denoise_source = "fail_closed_unknown"

    return {
        "alsa_agc_enabled": agc_enabled,
        "alsa_denoise_enabled": denoise_enabled,
        "agc_source": agc_source,
        "denoise_source": denoise_source,
        "effective_card": effective_card,
        "probes_run": probes_run,
    }


def _to_float_samples(samples: Sequence[int]) -> List[float]:
    inv = 1.0 / 32768.0
    return [float(v) * inv for v in samples]


def _frame_rms_list(xs: Sequence[float], frame_len: int = 240) -> List[float]:
    n = len(xs)
    out: List[float] = []
    for start in range(0, n - frame_len + 1, frame_len):
        sl = xs[start : start + frame_len]
        energy = sum(map(operator.mul, sl, sl)) / float(frame_len)
        out.append(math.sqrt(energy))
    return out


def compute_ac_rms_and_dc(xs: Sequence[float]) -> Tuple[float, float]:
    """Return (ac_coupled_rms, dc_mean) for float samples in [-1, 1]."""
    n = len(xs)
    if n == 0:
        raise CollectorError("empty sample buffer")
    mean_val = sum(xs) / float(n)
    var = sum((v - mean_val) * (v - mean_val) for v in xs) / float(n)
    return math.sqrt(max(var, 0.0)), mean_val


def compute_active_speech_rms(xs: Sequence[float], noise_floor_rms: float) -> float:
    """Compute active-frame speech RMS (10 ms frames) with noise-floor gating."""
    frames = _frame_rms_list(xs, frame_len=240)
    if not frames:
        rms, _ = compute_ac_rms_and_dc(xs)
        return rms
    max_fr = max(frames)
    thresh = max(3.0 * noise_floor_rms, 0.08 * max_fr)
    active = [r * r for r in frames if r >= thresh]
    if not active:
        rms, _ = compute_ac_rms_and_dc(xs)
        return rms
    return math.sqrt(sum(active) / float(len(active)))


def estimate_voiced_tail_rt60_s(
    xs: Sequence[float],
    noise_floor_rms: float,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> float:
    """Fail-closed voiced-tail RT60 (s) via noise-subtracted log-energy decay."""
    if not math.isfinite(noise_floor_rms) or noise_floor_rms < 0.0:
        return 5.0
    hop = max(1, sample_rate_hz // 100)  # 10 ms
    frames = _frame_rms_list(xs, frame_len=hop)
    if len(frames) < 6:
        return 5.0
    max_fr = max(frames)
    noise_e = max(noise_floor_rms * noise_floor_rms, 1e-24)
    min_snr_ratio = 10.0 ** (15.0 / 10.0)
    if max_fr <= 0.0 or (max_fr * max_fr) < min_snr_ratio * noise_e:
        return 5.0

    high_idx = [i for i, r in enumerate(frames) if r >= 0.50 * max_fr]
    if not high_idx:
        return 5.0
    k_start = high_idx[-1]
    tail_frames = frames[k_start : min(len(frames), k_start + 300)]  # up to 3.0 s
    if len(tail_frames) < 5:
        return 5.0

    raw_e = [r * r for r in tail_frames]
    if (raw_e[0] / noise_e) < min_snr_ratio:
        return 5.0
    e0 = raw_e[0] - noise_e
    if e0 <= 0.0:
        return 5.0

    dt = float(hop) / float(sample_rate_hz)
    pts: List[Tuple[float, float]] = []
    for idx, e_obs in enumerate(raw_e):
        if idx > 0 and e_obs <= 4.0 * noise_e:
            break
        net_e = e_obs - noise_e
        if net_e <= 0.0:
            break
        pts.append((idx * dt, 10.0 * math.log10(net_e / e0)))

    if len(pts) < 4 or (pts[0][1] - pts[-1][1]) < 10.0:
        return 5.0

    def _fit_ols(sub: Sequence[Tuple[float, float]]) -> Optional[float]:
        if len(sub) < 3:
            return None
        mx = sum(p[0] for p in sub) / float(len(sub))
        my = sum(p[1] for p in sub) / float(len(sub))
        num = sum((p[0] - mx) * (p[1] - my) for p in sub)
        den = sum((p[0] - mx) * (p[0] - mx) for p in sub)
        if den <= 1e-12:
            return None
        return num / den

    fit_pts = [pt for pt in pts if -25.0 <= pt[1] <= -1.0]
    slope = _fit_ols(fit_pts) if len(fit_pts) >= 3 else _fit_ols(pts)
    if slope is None or not math.isfinite(slope) or slope >= -1e-6:
        return 5.0
    rt60 = -60.0 / slope
    if not math.isfinite(rt60):
        return 5.0
    return float(min(max(rt60, 0.0), 5.0))


def _remove_dc_and_hpf(
    xs: Sequence[float],
    sample_rate_hz: int,
    fc_hz: float = ROOM_HPF_CUTOFF_HZ,
) -> List[float]:
    """Remove initial DC offset and apply 1st-order HPF to reject DC drift and mains hum."""
    if not xs:
        return []
    x0 = xs[0]
    return _highpass_1st_order([v - x0 for v in xs], sample_rate_hz, fc_hz=fc_hz)


def compute_room_preflight_payload(
    *,
    silence_pcm: Sequence[int],
    speech_05m_pcm: Sequence[int],
    speech_30m_pcm: Sequence[int],
    mic_device_id: str,
    room_id: str,
    duration_s: float,
    xrun_count: int,
    agc_info: Dict[str, Any],
    preregistered_spec: Dict[str, Any],
    previous_session: Optional[Dict[str, str]] = None,
    alsa_device: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build exact room-preflight input JSON + auxiliary DSP diagnostics."""
    sil_f = _to_float_samples(silence_pcm)
    sp05_f = _to_float_samples(speech_05m_pcm)
    sp30_f = _to_float_samples(speech_30m_pcm)

    _, dc_sil = compute_ac_rms_and_dc(sil_f)
    _, dc_05 = compute_ac_rms_and_dc(sp05_f)
    _, dc_30 = compute_ac_rms_and_dc(sp30_f)
    worst_dc = max((dc_sil, dc_05, dc_30), key=abs)

    sil_ac = _remove_dc_and_hpf(sil_f, SAMPLE_RATE_HZ)
    sp05_ac = _remove_dc_and_hpf(sp05_f, SAMPLE_RATE_HZ)
    sp30_ac = _remove_dc_and_hpf(sp30_f, SAMPLE_RATE_HZ)
    noise_rms, _ = compute_ac_rms_and_dc(sil_ac)

    if noise_rms <= 0.0:
        raise CollectorError(
            "digital-zero silence detected (noise_floor_rms == 0); "
            "refusing to emit room preflight payload"
        )
    noise_db = 20.0 * math.log10(noise_rms)

    sp05_rms = compute_active_speech_rms(sp05_ac, noise_rms)
    sp30_rms = compute_active_speech_rms(sp30_ac, noise_rms)
    sp05_db = 20.0 * math.log10(max(sp05_rms, 1e-12))
    sp30_db = 20.0 * math.log10(max(sp30_rms, 1e-12))

    clip_count = (
        sum(1 for v in silence_pcm if abs(v) >= 32767)
        + sum(1 for v in speech_05m_pcm if abs(v) >= 32767)
        + sum(1 for v in speech_30m_pcm if abs(v) >= 32767)
    )
    rt60_05 = estimate_voiced_tail_rt60_s(sp05_ac, noise_rms, SAMPLE_RATE_HZ)
    rt60_30 = estimate_voiced_tail_rt60_s(sp30_ac, noise_rms, SAMPLE_RATE_HZ)
    rt60_s = max(rt60_05, rt60_30)

    upsample_05 = audio_qc.detect_bandlimited_upsample(sp05_ac, SAMPLE_RATE_HZ)
    upsample_30 = audio_qc.detect_bandlimited_upsample(sp30_ac, SAMPLE_RATE_HZ)

    payload: Dict[str, Any] = {
        "preregistered_spec": dict(preregistered_spec),
        "mic_device_id": mic_device_id,
        "room_id": room_id,
        "duration_s": float(duration_s),
        "alsa_agc_enabled": bool(agc_info["alsa_agc_enabled"]),
        "alsa_denoise_enabled": bool(agc_info["alsa_denoise_enabled"]),
        "xrun_count": int(xrun_count),
        "dc_offset": float(worst_dc),
        "clipping_samples": int(clip_count),
        "voiced_tail_rt60_s": float(rt60_s),
        "noise_floor_rms": float(noise_rms),
        "measurements_m": {
            "0.5": {
                "speech_rms_db": float(sp05_db),
                "noise_floor_db": float(noise_db),
            },
            "3.0": {
                "speech_rms_db": float(sp30_db),
                "noise_floor_db": float(noise_db),
            },
        },
    }
    if previous_session is not None:
        payload["previous_session"] = dict(previous_session)

    diagnostics = {
        "collector_schema": SCHEMA_VERSION,
        "alsa_device": alsa_device,
        "uses_plughw": bool(alsa_device and alsa_device.startswith("plughw:")),
        "rt60_05m_s": rt60_05,
        "rt60_30m_s": rt60_30,
        "agc_probe": agc_info,
        "upsample_check_05m": upsample_05,
        "upsample_check_30m": upsample_30,
    }
    return payload, diagnostics


def synthesize_tract_lag_probe(sample_rate_hz: int = SAMPLE_RATE_HZ) -> List[int]:
    """Synthesize deterministic 1.2 s 24 kHz PCM16 probe (3 clicks + chirp)."""
    sr = sample_rate_hz
    total_n = int(round(1.2 * sr))
    out = [0] * total_n
    peak = 0.65 * 32767.0

    # 3-click sync train at 0.15s, 0.20s, 0.25s (1 ms Hann-windowed 4 kHz burst)
    burst_n = max(2, int(round(0.001 * sr)))
    for offset_s in (0.15, 0.20, 0.25):
        start = int(round(offset_s * sr))
        for i in range(burst_n):
            if start + i < total_n:
                win = 0.5 * (1.0 - math.cos(2.0 * math.pi * i / float(burst_n - 1)))
                val = peak * win * math.sin(2.0 * math.pi * 4000.0 * (i / float(sr)))
                out[start + i] = int(round(val))

    # 0.5 s Hann-windowed linear chirp 300 Hz -> 8000 Hz starting at 0.30 s
    chirp_start = int(round(0.30 * sr))
    chirp_n = int(round(0.50 * sr))
    dur = float(chirp_n) / float(sr)
    f0 = 300.0
    f1 = 8000.0
    for i in range(chirp_n):
        if chirp_start + i < total_n:
            t = float(i) / float(sr)
            win = 0.5 * (1.0 - math.cos(2.0 * math.pi * i / float(chirp_n - 1)))
            phase = 2.0 * math.pi * (f0 * t + 0.5 * (f1 - f0) * t * t / dur)
            out[chirp_start + i] = int(round(peak * win * math.sin(phase)))

    return out


def _highpass_1st_order(
    xs: Sequence[float],
    sample_rate_hz: int,
    fc_hz: float = 250.0,
) -> List[float]:
    """Deterministic 1st-order RC high-pass filter to reject DC and 50/60 Hz hum."""
    rc = 1.0 / (2.0 * math.pi * fc_hz)
    dt = 1.0 / float(sample_rate_hz)
    alpha = rc / (rc + dt)
    out = [0.0] * len(xs)
    prev_y = 0.0
    prev_x = 0.0
    for idx, val in enumerate(xs):
        y = alpha * (prev_y + val - prev_x)
        out[idx] = y
        prev_y = y
        prev_x = val
    return out


def estimate_tract_lag_coarse_to_fine(
    ref_pcm: Sequence[int],
    cand_pcm: Sequence[int],
    *,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    max_lag_ms: float = 800.0,
) -> Dict[str, Any]:
    """Fast stdlib-only HPF centered-envelope coarse-to-fine lag estimator."""
    max_lag_ms = _req_pos_finite(max_lag_ms, "max_lag_ms")
    ref_f = _highpass_1st_order(_to_float_samples(ref_pcm), sample_rate_hz)
    cand_f = _highpass_1st_order(_to_float_samples(cand_pcm), sample_rate_hz)
    max_lag = min(int(round(max_lag_ms * sample_rate_hz / 1000.0)), max(0, len(cand_f) - 1))
    if max_lag <= 0 or len(ref_f) < 64 or len(cand_f) < 64:
        raise CollectorError("insufficient audio length for tract-lag estimation")

    # Stage A: 16-sample centered HPF RMS envelope coarse search (full active probe)
    decim = 16
    env_ref = _frame_rms_list(ref_f, frame_len=decim)
    env_cand = _frame_rms_list(cand_f, frame_len=decim)
    e_max = max(env_ref) if env_ref else 0.0
    if e_max <= 1e-9:
        raise CollectorError("reference probe has zero energy")
    active = [i for i, v in enumerate(env_ref) if v >= 0.05 * e_max]
    r0 = active[0]
    r1 = active[-1] + 1
    er = env_ref[r0:r1]
    n_er = len(er)
    er_mean = sum(er) / float(n_er)
    er_c = [v - er_mean for v in er]
    er_norm = math.sqrt(sum(map(operator.mul, er_c, er_c)))
    max_coarse_lag = min(max_lag // decim, len(env_cand) - n_er - r0)
    if max_coarse_lag < 0 or er_norm <= 1e-12:
        raise CollectorError("candidate clip shorter than reference probe active region")

    coarse_scores: List[Tuple[float, int]] = []
    for clag in range(0, max_coarse_lag + 1):
        c_start = r0 + clag
        ec = env_cand[c_start : c_start + n_er]
        ec_mean = sum(ec) / float(n_er)
        ec_c = [v - ec_mean for v in ec]
        ec_e = sum(map(operator.mul, ec_c, ec_c))
        if ec_e <= 1e-12:
            score = 0.0
        else:
            score = sum(map(operator.mul, er_c, ec_c)) / (er_norm * math.sqrt(ec_e))
        coarse_scores.append((score, clag))

    coarse_scores.sort(key=lambda item: item[0], reverse=True)
    top_peaks: List[int] = []
    for _, clag in coarse_scores:
        if all(abs(clag - prev) >= 16 for prev in top_peaks):
            top_peaks.append(clag)
            if len(top_peaks) >= 3:
                break

    # Stage B: 1-sample-step centered HPF envelope refinement over full active probe
    fine_start = r0 * decim
    n_bins = (min(r1 * decim, len(ref_f)) - fine_start) // decim
    if n_bins < 4:
        raise CollectorError("reference active region too short for fine refinement")
    fine_len = n_bins * decim
    ref_bins = er[:n_bins]
    rb_mean = sum(ref_bins) / float(n_bins)
    rb_c = [v - rb_mean for v in ref_bins]
    rb_norm = math.sqrt(sum(map(operator.mul, rb_c, rb_c)))
    if rb_norm <= 1e-12:
        raise CollectorError("reference envelope has zero variance")

    psq: List[float] = [0.0] * (len(cand_f) + 1)
    acc = 0.0
    for idx, val in enumerate(cand_f):
        acc += val * val
        psq[idx + 1] = acc

    inv_decim = 1.0 / float(decim)
    best_lag = 0
    best_env_corr = -1.0
    for peak_c in top_peaks:
        lo = max(0, peak_c * decim - 48)
        hi = min(max_lag, peak_c * decim + 48, len(cand_f) - fine_start - fine_len)
        for lag in range(lo, hi + 1):
            base = fine_start + lag
            cb = [
                math.sqrt(max((psq[base + b * decim + decim] - psq[base + b * decim]) * inv_decim, 0.0))
                for b in range(n_bins)
            ]
            cb_mean = sum(cb) / float(n_bins)
            cb_c = [v - cb_mean for v in cb]
            cb_e = sum(map(operator.mul, cb_c, cb_c))
            if cb_e <= 1e-12:
                continue
            corr = sum(map(operator.mul, rb_c, cb_c)) / (rb_norm * math.sqrt(cb_e))
            if corr > best_env_corr:
                best_env_corr = corr
                best_lag = lag

    r_slice = ref_f[fine_start : fine_start + fine_len]
    c_slice = cand_f[fine_start + best_lag : fine_start + best_lag + fine_len]
    r_wf_norm = math.sqrt(sum(map(operator.mul, r_slice, r_slice)))
    c_wf_norm = math.sqrt(sum(map(operator.mul, c_slice, c_slice)))
    if r_wf_norm > 1e-12 and c_wf_norm > 1e-12:
        best_signed_corr = sum(map(operator.mul, r_slice, c_slice)) / (r_wf_norm * c_wf_norm)
    else:
        best_signed_corr = 0.0

    return {
        "measured_lag_samples": float(best_lag),
        "peak_corr": float(max(best_env_corr, 0.0)),
        "signed_corr": float(best_signed_corr),
        "polarity_inverted": bool(best_signed_corr < 0.0),
    }


def parse_v4l2_controls(list_ctrls_output: str) -> Dict[str, Dict[str, Any]]:
    """Parse ``v4l2-ctl --list-ctrls`` output into a control-name dictionary."""
    ctrls: Dict[str, Dict[str, Any]] = {}
    for line in list_ctrls_output.splitlines():
        m = _V4L2_CTRL_RE.match(line)
        if not m:
            continue
        name = m.group(1).strip()
        ctrl_type = m.group(2).strip()
        rest = m.group(3).strip()
        val_m = _V4L2_VAL_RE.search(rest)
        val = int(val_m.group(1)) if val_m else None
        ctrls[name] = {"type": ctrl_type, "value": val, "raw": rest}
    return ctrls


def _resolve_v4l2_alias(ctrls: Dict[str, Dict[str, Any]], key: str) -> Optional[str]:
    for cand in _V4L2_ALIASES[key]:
        if cand in ctrls:
            return cand
    return None


def _goertzel_power_db(xs: Sequence[float], sample_rate: float, freq_hz: float) -> float:
    n = len(xs)
    if n < 4 or sample_rate <= 0.0:
        return -120.0
    k = round(freq_hz * n / sample_rate)
    omega = 2.0 * math.pi * k / float(n)
    coeff = 2.0 * math.cos(omega)
    s_prev = 0.0
    s_prev2 = 0.0
    for x in xs:
        s = x + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2
    total_e = sum(x * x for x in xs)
    # Real-signal two-sided DFT factor of 2.0 for non-DC/non-Nyquist bins.
    ratio = max((2.0 * power) / max(total_e * n, 1e-24), 1e-12)
    return 10.0 * math.log10(min(ratio, 1.0))


def evaluate_flicker_luma_series(
    luma_values: Sequence[float],
    *,
    fps: float = 30.0,
    max_cv: float = DEFAULT_MAX_FLICKER_CV,
) -> Dict[str, Any]:
    """Compute LED 50/60 Hz flicker metrics from per-frame mean luma values."""
    fps = _req_pos_finite(fps, "fps")
    max_cv = _req_pos_finite(max_cv, "max_cv")
    if len(luma_values) < 10:
        raise CollectorError("flicker evaluation requires at least 10 frames")
    vals = [float(v) for v in luma_values]
    if not all(_is_finite(v) for v in vals):
        raise CollectorError("non-finite luma value in flicker series")
    mean_y = sum(vals) / float(len(vals))
    if mean_y <= 1e-9:
        return {
            "frames": len(vals),
            "mean_luma": mean_y,
            "flicker_cv": 1.0,
            "flicker_ptp_frac": 1.0,
            "alias_100hz_db": None,
            "alias_120hz_db": None,
            "flicker_ok": False,
        }
    centered = [v - mean_y for v in vals]
    std_y = math.sqrt(sum(c * c for c in centered) / float(len(centered)))
    cv = std_y / mean_y
    ptp_frac = (max(vals) - min(vals)) / mean_y
    f100 = abs(100.0 - round(100.0 / fps) * fps)
    f120 = abs(120.0 - round(120.0 / fps) * fps)
    alias_100 = _goertzel_power_db(centered, fps, f100) if f100 > 1e-6 else None
    alias_120 = _goertzel_power_db(centered, fps, f120) if f120 > 1e-6 else None
    return {
        "frames": len(vals),
        "mean_luma": mean_y,
        "flicker_cv": cv,
        "flicker_ptp_frac": ptp_frac,
        "alias_100hz_db": alias_100,
        "alias_120hz_db": alias_120,
        "flicker_ok": bool(cv <= max_cv),
    }


def evaluate_camera_preflight(
    ctrls: Dict[str, Dict[str, Any]],
    *,
    device: str,
    max_exposure_ms: float = DEFAULT_MAX_EXPOSURE_MS,
    flicker_metrics: Optional[Dict[str, Any]] = None,
    clock_fn: Callable[[], str] = _utc_now_iso,
) -> Dict[str, Any]:
    """Evaluate parsed V4L2 controls against Exp D Day-0 T7 camera rules."""
    max_exposure_ms = _req_pos_finite(max_exposure_ms, "max_exposure_ms")
    exp_auto_name = _resolve_v4l2_alias(ctrls, "exposure_auto")
    exp_abs_name = _resolve_v4l2_alias(ctrls, "exposure_absolute")
    wb_auto_name = _resolve_v4l2_alias(ctrls, "wb_auto")
    focus_auto_name = _resolve_v4l2_alias(ctrls, "focus_auto")

    exp_auto_val = ctrls[exp_auto_name]["value"] if exp_auto_name else None
    exp_abs_val = ctrls[exp_abs_name]["value"] if exp_abs_name else None
    wb_auto_val = ctrls[wb_auto_name]["value"] if wb_auto_name else None
    focus_auto_val = ctrls[focus_auto_name]["value"] if focus_auto_name else None

    auto_exposure_disabled = bool(exp_auto_val == 1)
    manual_exposure_ms = (float(exp_abs_val) * 0.1) if exp_abs_val is not None else None
    exposure_le_limit = bool(
        manual_exposure_ms is not None and 0.0 < manual_exposure_ms <= max_exposure_ms
    )
    awb_locked = bool(wb_auto_val == 0)
    focus_ctrl_absent = focus_auto_name is None
    focus_locked = bool(focus_ctrl_absent or focus_auto_val == 0)

    checks: Dict[str, bool] = {
        "auto_exposure_disabled": auto_exposure_disabled,
        "exposure_le_limit": exposure_le_limit,
        "awb_locked": awb_locked,
        "focus_locked": focus_locked,
    }
    if flicker_metrics is not None:
        checks["flicker_ok"] = bool(flicker_metrics.get("flicker_ok", False))

    failed_checks = [k for k, ok in checks.items() if not ok]
    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": "camera-preflight",
        "timestamp_utc": clock_fn(),
        "device": device,
        "verdict": "PASS" if not failed_checks else "CAMERA_FIX_NEEDED",
        "controls_resolved": {
            "exposure_auto": exp_auto_name,
            "exposure_absolute": exp_abs_name,
            "wb_auto": wb_auto_name,
            "focus_auto": focus_auto_name,
        },
        "auto_exposure_disabled": auto_exposure_disabled,
        "manual_exposure_raw": exp_abs_val,
        "manual_exposure_ms": manual_exposure_ms,
        "max_exposure_ms": max_exposure_ms,
        "awb_locked": awb_locked,
        "focus_ctrl_absent": focus_ctrl_absent,
        "focus_locked": focus_locked,
        "flicker": flicker_metrics,
        "checks": checks,
        "failed_checks": failed_checks,
    }
    report["camera_preflight_sha256"] = t7_eval.canonical_sha256(report)
    return report


def _record_wav_alsa(
    *,
    device: str,
    duration_s: float,
    out_wav: Path,
    timeout_s: float,
    runner_fn: Callable[..., Tuple[int, str, str]] = run_subprocess_guarded,
) -> int:
    duration_s = _req_pos_finite(duration_s, "duration_s")
    timeout_s = _req_pos_finite(timeout_s, "timeout_s")
    dur_int = max(1, int(math.ceil(duration_s)))
    argv = [
        "arecord",
        "-D",
        device,
        "-f",
        "S16_LE",
        "-r",
        str(SAMPLE_RATE_HZ),
        "-c",
        "1",
        "-d",
        str(dur_int),
        "-t",
        "wav",
        str(out_wav),
    ]
    rc, _, err = runner_fn(argv, timeout_s=max(timeout_s, float(dur_int) + 5.0))
    xruns, fatal = parse_alsa_xruns(err)
    if rc != 0 or fatal:
        raise CollectorError(f"arecord failed (rc={rc}, fatal={fatal}): {err.strip()}")
    return xruns


def _run_room_preflight_mode(
    args: argparse.Namespace,
    *,
    unit_state_fn: Callable[[str], str] = t3_runner.default_unit_active_state,
    emmc_major_fn: Optional[Callable[[str], int]] = None,
    runner_fn: Callable[..., Tuple[int, str, str]] = run_subprocess_guarded,
) -> Tuple[int, Dict[str, Any]]:
    from_wavs = bool(args.silence_wav or args.speech_05m_wav or args.speech_30m_wav)
    if from_wavs and not (args.silence_wav and args.speech_05m_wav and args.speech_30m_wav):
        raise CollectorError(
            "offline WAV mode requires --silence-wav, --speech-05m-wav, and --speech-30m-wav"
        )
    if args.dry_run and not from_wavs:
        raise CollectorError(
            "--dry-run is only permitted with offline fixture inputs "
            "(--silence-wav/--speech-05m-wav/--speech-30m-wav)"
        )

    timeout_s = _req_pos_finite(args.timeout_s, "--timeout-s")
    silence_dur_s = _req_pos_finite(args.silence_dur_s, "--silence-dur-s")
    speech_dur_s = _req_pos_finite(args.speech_dur_s, "--speech-dur-s")
    xrun_count = _req_nonneg_int(args.xrun_count, "--xrun-count")
    min_snr_05 = _req_nonneg_finite(args.min_snr_db_05m, "--min-snr-db-05m")
    min_snr_30 = _req_nonneg_finite(args.min_snr_db_30m, "--min-snr-db-30m")
    max_dur_s = _req_pos_finite(args.max_duration_s, "--max-duration-s")
    max_dc = _req_pos_finite(args.max_dc_offset, "--max-dc-offset")
    max_rt60 = _req_pos_finite(args.max_rt60_s, "--max-rt60-s")

    if not from_wavs:
        _validate_alsa_device(args.alsa_device, "--alsa-device")
        dag_wrap.ensure_bridge_inactive(unit_state_fn=unit_state_fn)

    check_emmc = not args.dry_run
    out_path = dag_wrap.ensure_output_safe(
        Path(args.output),
        "output",
        emmc_dev=args.emmc_dev,
        check_emmc=check_emmc,
        emmc_major_fn=emmc_major_fn,
    )
    eval_path = (
        dag_wrap.ensure_output_safe(
            Path(args.eval_out),
            "eval-out",
            emmc_dev=args.emmc_dev,
            check_emmc=check_emmc,
            emmc_major_fn=emmc_major_fn,
        )
        if args.eval_out
        else None
    )
    _ensure_distinct_outputs(out_path, eval_path)

    scratch: List[Path] = []
    t_start = time.monotonic()
    try:
        if from_wavs:
            sil_path = Path(args.silence_wav)
            sp05_path = Path(args.speech_05m_wav)
            sp30_path = Path(args.speech_30m_wav)
            agc_info = {
                "alsa_agc_enabled": not bool(args.confirm_agc_off),
                "alsa_denoise_enabled": not bool(args.confirm_denoise_off),
                "agc_source": "operator_confirmed" if args.confirm_agc_off else "fail_closed_unknown",
                "denoise_source": (
                    "operator_confirmed" if args.confirm_denoise_off else "fail_closed_unknown"
                ),
                "effective_card": None,
                "probes_run": [],
            }
        else:
            work_dir = _validate_work_dir(
                Path(args.work_dir),
                emmc_dev=args.emmc_dev,
                check_emmc=check_emmc,
                emmc_major_fn=emmc_major_fn,
            )
            if args.card is not None:
                _req_nonneg_int(args.card, "--card")
            agc_info = inspect_alsa_agc_denoise(
                card=args.card,
                confirm_agc_off=args.confirm_agc_off,
                confirm_denoise_off=args.confirm_denoise_off,
                alsa_device=args.alsa_device,
                runner_fn=runner_fn,
            )
            sil_path = work_dir / f"t7_room_silence_{os.getpid()}.wav"
            sp05_path = work_dir / f"t7_room_speech_05m_{os.getpid()}.wav"
            sp30_path = work_dir / f"t7_room_speech_30m_{os.getpid()}.wav"
            scratch.extend([sil_path, sp05_path, sp30_path])
            xrun_count = 0
            xrun_count += _record_wav_alsa(
                device=args.alsa_device,
                duration_s=silence_dur_s,
                out_wav=sil_path,
                timeout_s=timeout_s,
                runner_fn=runner_fn,
            )
            xrun_count += _record_wav_alsa(
                device=args.alsa_device,
                duration_s=speech_dur_s,
                out_wav=sp05_path,
                timeout_s=timeout_s,
                runner_fn=runner_fn,
            )
            xrun_count += _record_wav_alsa(
                device=args.alsa_device,
                duration_s=speech_dur_s,
                out_wav=sp30_path,
                timeout_s=timeout_s,
                runner_fn=runner_fn,
            )

        sil_pcm, sil_meta = read_wav_pcm16_int_24k(sil_path)
        sp05_pcm, sp05_meta = read_wav_pcm16_int_24k(sp05_path)
        sp30_pcm, sp30_meta = read_wav_pcm16_int_24k(sp30_path)
    finally:
        if not args.keep_wavs:
            for p in scratch:
                try:
                    p.unlink()
                except OSError:
                    pass

    measured_dur = (
        sil_meta["duration_s"] + sp05_meta["duration_s"] + sp30_meta["duration_s"]
        if from_wavs
        else max(time.monotonic() - t_start, 0.001)
    )
    spec = {
        "min_snr_db_05m": min_snr_05,
        "min_snr_db_30m": min_snr_30,
        "max_duration_s": max_dur_s,
        "max_dc_offset": max_dc,
        "max_rt60_s": max_rt60,
    }
    payload, diag = compute_room_preflight_payload(
        silence_pcm=sil_pcm,
        speech_05m_pcm=sp05_pcm,
        speech_30m_pcm=sp30_pcm,
        mic_device_id=args.mic_device_id,
        room_id=args.room_id,
        duration_s=measured_dur,
        xrun_count=xrun_count,
        agc_info=agc_info,
        preregistered_spec=spec,
        alsa_device=None if from_wavs else args.alsa_device,
    )
    eval_report = t7_eval.evaluate_room_preflight(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t7_eval.atomic_write_0644(out_path, t7_eval.dump_strict_json(payload))
    if eval_path is not None:
        eval_path.parent.mkdir(parents=True, exist_ok=True)
        eval_with_diag = dict(eval_report)
        eval_with_diag["collector_diagnostics"] = diag
        t7_eval.atomic_write_0644(eval_path, t7_eval.dump_strict_json(eval_with_diag))
    rc = EXIT_OK if eval_report["verdict"] == "PASS" else EXIT_GATE_FAIL
    return rc, {"input_payload": payload, "eval_report": eval_report, "diagnostics": diag}


def _run_tract_lag_mode(
    args: argparse.Namespace,
    *,
    unit_state_fn: Callable[[str], str] = t3_runner.default_unit_active_state,
    emmc_major_fn: Optional[Callable[[str], int]] = None,
    runner_fn: Callable[..., Tuple[int, str, str]] = run_subprocess_guarded,
    popen_fn: Callable[..., Any] = subprocess.Popen,
) -> Tuple[int, Dict[str, Any]]:
    from_wavs = bool(args.probe_wav or args.cal_wav)
    if from_wavs:
        if not args.probe_wav or not args.cal_wav or len(args.cal_wav) < 2:
            raise CollectorError("offline tract-lag requires --probe-wav and >=2 --cal-wav")
        if args.cal_mono_ns and len(args.cal_mono_ns) != len(args.cal_wav):
            raise CollectorError("--cal-mono-ns count must match --cal-wav count")
    else:
        if args.dry_run:
            raise CollectorError(
                "--dry-run is only permitted with offline fixture inputs (--probe-wav/--cal-wav)"
            )
        if args.points < 2:
            raise CollectorError("--points must be >= 2")

    timeout_s = _req_pos_finite(args.timeout_s, "--timeout-s")
    recal_gap_s = _req_nonneg_finite(args.recal_gap_s, "--recal-gap-s")
    max_lag_ms = _req_pos_finite(args.max_lag_ms, "--max-lag-ms")
    min_peak_corr = _req_unit_pos_finite(args.min_peak_corr, "--min-peak-corr")
    max_drift_ppm = _req_pos_finite(args.max_drift_ppm, "--max-drift-ppm")
    max_recal_s = _req_pos_finite(args.max_recal_interval_s, "--max-recal-interval-s")
    dead_zone_db = _req_nonneg_finite(args.dead_zone_margin_db, "--dead-zone-margin-db")
    total_xruns = _req_nonneg_int(args.xrun_count, "--xrun-count")

    if not from_wavs:
        _validate_alsa_device(args.capture_device, "--capture-device")
        _validate_alsa_device(args.playback_device, "--playback-device")
        dag_wrap.ensure_bridge_inactive(unit_state_fn=unit_state_fn)

    check_emmc = not args.dry_run
    out_path = dag_wrap.ensure_output_safe(
        Path(args.output),
        "output",
        emmc_dev=args.emmc_dev,
        check_emmc=check_emmc,
        emmc_major_fn=emmc_major_fn,
    )
    eval_path = (
        dag_wrap.ensure_output_safe(
            Path(args.eval_out),
            "eval-out",
            emmc_dev=args.emmc_dev,
            check_emmc=check_emmc,
            emmc_major_fn=emmc_major_fn,
        )
        if args.eval_out
        else None
    )
    _ensure_distinct_outputs(out_path, eval_path)

    scratch: List[Path] = []
    cal_points: List[Dict[str, Any]] = []
    point_diags: List[Dict[str, Any]] = []
    all_dur_ok = True
    all_corr_ok = True

    try:
        if from_wavs:
            probe_pcm, _ = read_wav_pcm16_int_24k(Path(args.probe_wav))
            base_ns = time.monotonic_ns()
            for idx, wav_s in enumerate(args.cal_wav):
                cand_pcm, cand_meta = read_wav_pcm16_int_24k(Path(wav_s))
                mono_ns = (
                    int(args.cal_mono_ns[idx])
                    if args.cal_mono_ns
                    else base_ns + idx * int(round(max(recal_gap_s, 1.0) * 1e9))
                )
                est = estimate_tract_lag_coarse_to_fine(
                    probe_pcm, cand_pcm, sample_rate_hz=SAMPLE_RATE_HZ, max_lag_ms=max_lag_ms
                )
                corr_ok = est["peak_corr"] >= min_peak_corr
                all_corr_ok = all_corr_ok and corr_ok
                cal_points.append(
                    {"mono_ns": mono_ns, "measured_lag_samples": est["measured_lag_samples"]}
                )
                point_diags.append({"index": idx, "n_frames": cand_meta["n_frames"], **est})
        else:
            work_dir = _validate_work_dir(
                Path(args.work_dir),
                emmc_dev=args.emmc_dev,
                check_emmc=check_emmc,
                emmc_major_fn=emmc_major_fn,
            )
            probe_pcm = synthesize_tract_lag_probe(SAMPLE_RATE_HZ)
            sr = SAMPLE_RATE_HZ
            lead_pad_samples = int(round(0.25 * sr))
            step_samples = int(round(max(recal_gap_s, 2.0) * sr))
            trail_pad_samples = int(round(1.0 * sr))
            offsets = [lead_pad_samples + idx * step_samples for idx in range(args.points)]
            total_play_samples = offsets[-1] + len(probe_pcm) + trail_pad_samples
            cap_dur_s = (float(total_play_samples) / float(sr)) + 1.5
            cap_dur_int = int(math.ceil(cap_dur_s))
            if cap_dur_int * sr > MAX_WAV_FRAMES:
                raise CollectorError(
                    f"tract-lag capture duration ({cap_dur_int}s) exceeds MAX_WAV_FRAMES "
                    f"({MAX_WAV_FRAMES // sr}s); reduce --points or --recal-gap-s"
                )

            multi_pcm = [0] * total_play_samples
            probe_len = len(probe_pcm)
            for off in offsets:
                multi_pcm[off : off + probe_len] = probe_pcm

            probe_path = work_dir / f"t7_tract_multiprobe_{os.getpid()}.wav"
            cap_path = work_dir / f"t7_tract_cap_{os.getpid()}.wav"
            write_wav_pcm16_int_24k(probe_path, multi_pcm)
            scratch.extend([probe_path, cap_path])

            expected_frames = cap_dur_int * sr
            frame_tol = max(240, int(round(0.02 * expected_frames)))
            io_timeout_s = max(timeout_s, float(cap_dur_int) + 10.0)
            total_xruns = 0

            rec_proc = popen_fn(
                [
                    "arecord",
                    "-D",
                    args.capture_device,
                    "-f",
                    "S16_LE",
                    "-r",
                    str(sr),
                    "-c",
                    "1",
                    "-d",
                    str(cap_dur_int),
                    "-t",
                    "wav",
                    str(cap_path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                start_new_session=True,
            )
            try:
                time.sleep(0.35)
                t_play_ns = time.monotonic_ns()
                play_rc, _, play_err = runner_fn(
                    ["aplay", "-D", args.playback_device, str(probe_path)],
                    timeout_s=io_timeout_s,
                )
                _, rec_err = rec_proc.communicate(timeout=io_timeout_s)
            finally:
                if rec_proc.poll() is None:
                    dag_wrap._terminate_process_group(rec_proc)
                if getattr(rec_proc, "stdout", None) is not None:
                    rec_proc.stdout.close()
                if getattr(rec_proc, "stderr", None) is not None:
                    rec_proc.stderr.close()

            p_xrun, p_fatal = parse_alsa_xruns(play_err)
            r_xrun, r_fatal = parse_alsa_xruns(rec_err)
            if play_rc != 0 or rec_proc.returncode != 0 or p_fatal or r_fatal:
                raise CollectorError(
                    f"tract-lag capture failed: aplay rc={play_rc}, arecord rc={rec_proc.returncode}"
                )
            total_xruns += p_xrun + r_xrun
            cap_pcm, cap_meta = read_wav_pcm16_int_24k(cap_path)
            cap_dur_ok = abs(cap_meta["n_frames"] - expected_frames) <= frame_tol
            win_pad = int(round(max_lag_ms * sr / 1000.0)) + int(round(0.2 * sr))

            all_dur_ok = all_dur_ok and cap_dur_ok
            anchor_lag_samples: Optional[float] = None
            for idx, off in enumerate(offsets):
                win_end = min(len(cap_pcm), off + probe_len + win_pad)
                if off >= len(cap_pcm) or (win_end - off) < probe_len:
                    raise CollectorError(
                        f"tract-lag capture truncated before probe window {idx} "
                        f"(offset={off}, n_frames={len(cap_pcm)})"
                    )
                cand_slice = cap_pcm[off:win_end]
                est = estimate_tract_lag_coarse_to_fine(
                    probe_pcm, cand_slice, sample_rate_hz=sr, max_lag_ms=max_lag_ms
                )
                raw_lag = float(est["measured_lag_samples"])
                if anchor_lag_samples is None:
                    anchor_lag_samples = raw_lag
                rel_lag = float(raw_lag - anchor_lag_samples)
                corr_ok = est["peak_corr"] >= min_peak_corr
                all_corr_ok = all_corr_ok and corr_ok
                point_mono_ns = t_play_ns + int(round((float(off) / float(sr)) * 1e9))
                cal_points.append(
                    {"mono_ns": point_mono_ns, "measured_lag_samples": rel_lag}
                )
                point_diags.append(
                    {
                        "index": idx,
                        "offset_samples": off,
                        "n_frames": len(cand_slice),
                        "dur_ok": cap_dur_ok,
                        **est,
                        "measured_lag_samples": rel_lag,
                        "raw_measured_lag_samples": raw_lag,
                        "lag_measurement_basis": "relative_single_capture_drift_only",
                    }
                )
    finally:
        if not args.keep_wavs:
            for p in scratch:
                try:
                    p.unlink()
                except OSError:
                    pass

    resync_req = not (total_xruns == 0 and all_dur_ok and all_corr_ok)
    is_live_rel = not bool(from_wavs)
    payload: Dict[str, Any] = {
        "preregistered_spec": {
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "max_drift_ppm": max_drift_ppm,
            "max_recal_interval_s": max_recal_s,
            "dead_zone_margin_db": dead_zone_db,
        },
        "calibration_points": cal_points,
        "alsa_drift_guard_resync_required": resync_req,
        "current_mono_ns": int(cal_points[-1]["mono_ns"]),
        "lag_measurement_mode": "relative_drift_only" if is_live_rel else "offline_wav_reference",
        "absolute_lag_valid": not is_live_rel,
    }
    eval_report = t7_eval.evaluate_tract_lag(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t7_eval.atomic_write_0644(out_path, t7_eval.dump_strict_json(payload))
    if eval_path is not None:
        eval_path.parent.mkdir(parents=True, exist_ok=True)
        eval_with_diag = dict(eval_report)
        eval_with_diag["collector_diagnostics"] = {
            "collector_schema": SCHEMA_VERSION,
            "total_xruns": total_xruns,
            "all_dur_ok": all_dur_ok,
            "all_corr_ok": all_corr_ok,
            "lag_measurement_mode": payload["lag_measurement_mode"],
            "absolute_lag_valid": payload["absolute_lag_valid"],
            "points": point_diags,
        }
        t7_eval.atomic_write_0644(eval_path, t7_eval.dump_strict_json(eval_with_diag))
    rc = EXIT_OK if eval_report["verdict"] == "PASS" else EXIT_GATE_FAIL
    return rc, {"input_payload": payload, "eval_report": eval_report, "points": point_diags}


def _validate_v4l2_device(device: str, *, check_chardev: bool) -> str:
    if not isinstance(device, str) or not _VIDEO_DEV_RE.fullmatch(device):
        raise CollectorError(
            f"--device must match /dev/video<N> (e.g. /dev/video20), got {device!r}"
        )
    if check_chardev:
        try:
            st = os.stat(device)
        except OSError as exc:
            raise CollectorError(f"V4L2 device not accessible: {device}: {exc}") from exc
        if not stat.S_ISCHR(st.st_mode):
            raise CollectorError(f"V4L2 device is not a character device: {device}")
    return device


def _run_camera_preflight_mode(
    args: argparse.Namespace,
    *,
    unit_state_fn: Callable[[str], str] = t3_runner.default_unit_active_state,
    emmc_major_fn: Optional[Callable[[str], int]] = None,
    runner_fn: Callable[..., Tuple[int, str, str]] = run_subprocess_guarded,
) -> Tuple[int, Dict[str, Any]]:
    offline = bool(args.from_v4l2_dump)
    if args.dry_run and not offline:
        raise CollectorError(
            "--dry-run is only permitted with offline fixture inputs (--from-v4l2-dump)"
        )

    timeout_s = _req_pos_finite(args.timeout_s, "--timeout-s")
    max_exposure_ms = _req_pos_finite(args.max_exposure_ms, "--max-exposure-ms")
    max_flicker_cv = _req_pos_finite(args.max_flicker_cv, "--max-flicker-cv")
    manual_exposure = _req_pos_int(args.manual_exposure, "--manual-exposure")
    stream_count = _req_nonneg_int(args.stream_count, "--stream-count")

    if not offline:
        _validate_v4l2_device(args.device, check_chardev=(runner_fn is run_subprocess_guarded))
        dag_wrap.ensure_bridge_inactive(unit_state_fn=unit_state_fn)

    check_emmc = not args.dry_run
    out_path = dag_wrap.ensure_output_safe(
        Path(args.output),
        "output",
        emmc_dev=args.emmc_dev,
        check_emmc=check_emmc,
        emmc_major_fn=emmc_major_fn,
    )

    if offline:
        dump_text = t7_eval.read_regular_file_bytes(Path(args.from_v4l2_dump)).decode("utf-8")
        ctrls = parse_v4l2_controls(dump_text)
    else:
        rc, out, err = runner_fn(
            ["v4l2-ctl", "-d", args.device, "--list-ctrls"], timeout_s=5.0
        )
        if rc != 0:
            raise CollectorError(f"v4l2-ctl --list-ctrls failed (rc={rc}): {err.strip()}")
        ctrls = parse_v4l2_controls(out)
        if args.lock_controls:
            exp_auto = _resolve_v4l2_alias(ctrls, "exposure_auto")
            exp_abs = _resolve_v4l2_alias(ctrls, "exposure_absolute")
            wb_auto = _resolve_v4l2_alias(ctrls, "wb_auto")
            focus_auto = _resolve_v4l2_alias(ctrls, "focus_auto")
            pre_sets: List[str] = []
            if exp_auto:
                pre_sets.append(f"{exp_auto}=1")
            if wb_auto:
                pre_sets.append(f"{wb_auto}=0")
            if focus_auto:
                pre_sets.append(f"{focus_auto}=0")
            if pre_sets:
                s_rc, _, s_err = runner_fn(
                    ["v4l2-ctl", "-d", args.device, f"--set-ctrl={','.join(pre_sets)}"],
                    timeout_s=5.0,
                )
                if s_rc != 0:
                    raise CollectorError(
                        f"v4l2-ctl --set-ctrl failed (rc={s_rc}): {s_err.strip()}"
                    )
            if exp_abs:
                # CoolPi /dev/video20 quirk: set manual exposure while streaming
                if stream_count > 0:
                    s_rc, _, s_err = runner_fn(
                        [
                            "v4l2-ctl",
                            "-d",
                            args.device,
                            f"--set-ctrl={exp_abs}={manual_exposure}",
                            "--stream-mmap",
                            f"--stream-count={stream_count}",
                            "--stream-to=/dev/null",
                        ],
                        timeout_s=max(timeout_s, 10.0),
                    )
                else:
                    s_rc, _, s_err = runner_fn(
                        [
                            "v4l2-ctl",
                            "-d",
                            args.device,
                            f"--set-ctrl={exp_abs}={manual_exposure}",
                        ],
                        timeout_s=5.0,
                    )
                if s_rc != 0:
                    raise CollectorError(
                        f"v4l2-ctl exposure --set-ctrl failed (rc={s_rc}): {s_err.strip()}"
                    )
            rc2, out2, err2 = runner_fn(
                ["v4l2-ctl", "-d", args.device, "--list-ctrls"], timeout_s=5.0
            )
            if rc2 != 0:
                raise CollectorError(f"v4l2-ctl re-read failed (rc={rc2}): {err2.strip()}")
            ctrls = parse_v4l2_controls(out2)

    flicker_metrics: Optional[Dict[str, Any]] = None
    if args.from_luma_json:
        luma_obj = t7_eval.load_strict_json(
            t7_eval.read_regular_file_bytes(Path(args.from_luma_json))
        )
        series = luma_obj.get("luma_values")
        if not isinstance(series, list):
            raise CollectorError("--from-luma-json must contain list key 'luma_values'")
        fps = float(luma_obj.get("fps", 30.0))
        flicker_metrics = evaluate_flicker_luma_series(
            series, fps=fps, max_cv=max_flicker_cv
        )

    report = evaluate_camera_preflight(
        ctrls,
        device=args.device,
        max_exposure_ms=max_exposure_ms,
        flicker_metrics=flicker_metrics,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t7_eval.atomic_write_0644(out_path, t7_eval.dump_strict_json(report))
    rc = EXIT_OK if report["verdict"] == "PASS" else EXIT_GATE_FAIL
    return rc, report


def run_self_check() -> int:
    """Run deterministic synthetic self-check across all 3 T7 collector modes."""
    sr = SAMPLE_RATE_HZ
    # 1. Synthetic room-preflight (SNR > 40 dB, 0 clipping, fast decay RT60 < 0.25 s)
    sil = [int(round(20.0 * math.sin(2.0 * math.pi * 60.0 * i / sr))) for i in range(sr)]
    sp05: List[int] = []
    for i in range(sr):
        env = 1.0 if i < sr // 2 else math.exp(-30.0 * (i - sr // 2) / float(sr))
        sp05.append(int(round(12000.0 * env * math.sin(2.0 * math.pi * 440.0 * i / sr))))
    sp30 = [int(round(v * 0.5)) for v in sp05]
    spec = {
        "min_snr_db_05m": DEFAULT_MIN_SNR_DB_05M,
        "min_snr_db_30m": DEFAULT_MIN_SNR_DB_30M,
        "max_duration_s": DEFAULT_MAX_DURATION_S,
        "max_dc_offset": DEFAULT_MAX_DC_OFFSET,
        "max_rt60_s": DEFAULT_MAX_RT60_S,
    }
    room_payload, _ = compute_room_preflight_payload(
        silence_pcm=sil,
        speech_05m_pcm=sp05,
        speech_30m_pcm=sp30,
        mic_device_id="self_check_mic",
        room_id="self_check_room",
        duration_s=3.0,
        xrun_count=0,
        agc_info={
            "alsa_agc_enabled": False,
            "alsa_denoise_enabled": False,
            "agc_source": "self_check",
            "denoise_source": "self_check",
            "probes_run": [],
        },
        preregistered_spec=spec,
    )
    room_eval = t7_eval.evaluate_room_preflight(room_payload)
    if room_eval["verdict"] != "PASS":
        raise CollectorError(f"self-check room-preflight failed: {room_eval['failed_checks']}")

    # 2. Synthetic tract-lag with known 1234-sample delay
    probe = synthesize_tract_lag_probe(sr)
    true_lag = 1234
    cand = [0] * true_lag + probe + [0] * 1000
    est = estimate_tract_lag_coarse_to_fine(probe, cand, sample_rate_hz=sr)
    if abs(est["measured_lag_samples"] - true_lag) > 1.0 or est["peak_corr"] < 0.95:
        raise CollectorError(f"self-check tract-lag mismatch: {est}")
    lag_eval = t7_eval.evaluate_tract_lag(
        {
            "preregistered_spec": {
                "sample_rate_hz": sr,
                "max_drift_ppm": DEFAULT_MAX_DRIFT_PPM,
                "max_recal_interval_s": DEFAULT_MAX_RECAL_INTERVAL_S,
                "dead_zone_margin_db": DEFAULT_DEAD_ZONE_MARGIN_DB,
            },
            "calibration_points": [
                {"mono_ns": 1_000_000_000, "measured_lag_samples": est["measured_lag_samples"]},
                {"mono_ns": 6_000_000_000, "measured_lag_samples": est["measured_lag_samples"]},
            ],
            "alsa_drift_guard_resync_required": False,
            "current_mono_ns": 6_000_000_000,
        }
    )
    if lag_eval["verdict"] != "PASS":
        raise CollectorError(f"self-check tract-lag eval failed: {lag_eval['failed_checks']}")

    # 3. Synthetic camera-preflight + flicker check
    v4l2_sample = (
        "exposure_auto 0x009a0901 (menu) : min=0 max=3 default=3 value=1\n"
        "exposure_absolute 0x009a0902 (int) : min=1 max=5000 step=1 default=157 value=200\n"
        "white_balance_temperature_auto 0x0098090c (bool) : default=1 value=0\n"
    )
    ctrls = parse_v4l2_controls(v4l2_sample)
    flicker = evaluate_flicker_luma_series([128.0 + 0.2 * math.sin(i) for i in range(60)])
    cam_eval = evaluate_camera_preflight(ctrls, device="/dev/video20", flicker_metrics=flicker)
    if cam_eval["verdict"] != "PASS":
        raise CollectorError(f"self-check camera-preflight failed: {cam_eval['failed_checks']}")

    summary = {
        "schema_version": SCHEMA_VERSION,
        "self_check": "PASS",
        "room_snr_05m_db": round(room_eval["snr_05m_db"], 2),
        "tract_lag_samples": est["measured_lag_samples"],
        "camera_exposure_ms": cam_eval["manual_exposure_ms"],
    }
    sys.stdout.write(t7_eval.dump_strict_json(summary).decode("utf-8"))
    return EXIT_OK


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Day-0 T7 live preflight collector")
    p.add_argument("--self-check", action="store_true", help="Run synthetic self-check and exit")
    p.add_argument(
        "--mode",
        choices=("room-preflight", "tract-lag", "camera-preflight"),
        default=None,
    )
    p.add_argument("--output", default=None, help="Output JSON path (NVMe, no /tmp)")
    p.add_argument("--eval-out", default=None, help="Optional evaluated report JSON path")
    p.add_argument("--work-dir", default="build/t7_preflight_work", help="NVMe scratch directory")
    p.add_argument("--emmc-dev", default=dag_wrap.DEFAULT_EMMC_DEV)
    p.add_argument("--timeout-s", type=float, default=30.0)
    p.add_argument("--keep-wavs", action="store_true")
    p.add_argument("--dry-run", action="store_true")

    # room-preflight flags
    p.add_argument("--alsa-device", default="hw:0,0")
    p.add_argument("--card", type=int, default=None)
    p.add_argument("--mic-device-id", default="usb_mic_default")
    p.add_argument("--room-id", default="room_main")
    p.add_argument("--silence-dur-s", type=float, default=3.0)
    p.add_argument("--speech-dur-s", type=float, default=5.0)
    p.add_argument("--confirm-agc-off", action="store_true")
    p.add_argument("--confirm-denoise-off", action="store_true")
    p.add_argument("--silence-wav", default=None)
    p.add_argument("--speech-05m-wav", default=None)
    p.add_argument("--speech-30m-wav", default=None)
    p.add_argument("--xrun-count", type=int, default=0)
    p.add_argument("--min-snr-db-05m", type=float, default=DEFAULT_MIN_SNR_DB_05M)
    p.add_argument("--min-snr-db-30m", type=float, default=DEFAULT_MIN_SNR_DB_30M)
    p.add_argument("--max-duration-s", type=float, default=DEFAULT_MAX_DURATION_S)
    p.add_argument("--max-dc-offset", type=float, default=DEFAULT_MAX_DC_OFFSET)
    p.add_argument("--max-rt60-s", type=float, default=DEFAULT_MAX_RT60_S)

    # tract-lag flags
    p.add_argument("--capture-device", default="hw:0,0")
    p.add_argument("--playback-device", default="hw:0,0")
    p.add_argument("--points", type=int, default=2)
    p.add_argument("--recal-gap-s", type=float, default=10.0)
    p.add_argument("--max-lag-ms", type=float, default=800.0)
    p.add_argument("--min-peak-corr", type=float, default=0.25)
    p.add_argument("--max-drift-ppm", type=float, default=DEFAULT_MAX_DRIFT_PPM)
    p.add_argument("--max-recal-interval-s", type=float, default=DEFAULT_MAX_RECAL_INTERVAL_S)
    p.add_argument("--dead-zone-margin-db", type=float, default=DEFAULT_DEAD_ZONE_MARGIN_DB)
    p.add_argument("--probe-wav", default=None)
    p.add_argument("--cal-wav", action="append", default=[])
    p.add_argument("--cal-mono-ns", action="append", type=int, default=[])

    # camera-preflight flags
    p.add_argument("--device", default="/dev/video20")
    p.add_argument("--lock-controls", action="store_true")
    p.add_argument("--manual-exposure", type=int, default=DEFAULT_MANUAL_EXPOSURE_RAW)
    p.add_argument("--max-exposure-ms", type=float, default=DEFAULT_MAX_EXPOSURE_MS)
    p.add_argument("--stream-count", type=int, default=15)
    p.add_argument("--from-v4l2-dump", default=None)
    p.add_argument("--from-luma-json", default=None)
    p.add_argument("--max-flicker-cv", type=float, default=DEFAULT_MAX_FLICKER_CV)
    return p


def _sigterm_to_keyboard_interrupt(_signum: int, _frame: Any) -> None:
    raise KeyboardInterrupt("SIGTERM received")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    prev_sigterm = None
    try:
        prev_sigterm = signal.signal(signal.SIGTERM, _sigterm_to_keyboard_interrupt)
    except ValueError:
        prev_sigterm = None
    try:
        if args.self_check:
            return run_self_check()
        if not args.mode or not args.output:
            raise CollectorError("--mode and --output are required unless --self-check is set")
        if args.mode == "room-preflight":
            rc, res = _run_room_preflight_mode(args)
        elif args.mode == "tract-lag":
            rc, res = _run_tract_lag_mode(args)
        else:
            rc, res = _run_camera_preflight_mode(args)
        sys.stdout.write(t7_eval.dump_strict_json(res).decode("utf-8"))
        return rc
    except (
        CollectorError,
        ValueError,
        OverflowError,
        RuntimeError,
        OSError,
        subprocess.TimeoutExpired,
    ) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return EXIT_USAGE_ERROR
    finally:
        if prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except ValueError:
                pass


if __name__ == "__main__":
    sys.exit(main())
