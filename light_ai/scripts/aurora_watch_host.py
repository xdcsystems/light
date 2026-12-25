#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Host-side fail-closed telemetry watcher and heartbeat sender (PR-GUARD-01c).

Reads ABI v3 SSE telemetry snapshots (`GET /api/v1/stream`, `event: telemetry`)
strictly over a local loopback tunnel (`127.0.0.1` or `localhost`), journals
every received snapshot to disk with host timestamps under bounded file/volume
caps, enforces `[limits]` bounds and freshness/safety invariants, and emits
1 Hz protocol v1 heartbeat lines to an external link command over stdin.

On any violation, stream break, stalled disk/link pipe, link process exit,
signal, or internal error, heartbeats stop immediately and permanently (no
auto-reconnect or auto-resume), a best-effort `STOP` line is sent, and the
process exits with a deterministic status code:
  0 = stopped by operator (SIGINT / SIGTERM)
  1 = internal error
  2 = invalid CLI arguments or configuration
  3 = guard violation

Python 3.9+, standard library only. Safe under `python3 -I`.
"""

from __future__ import annotations

import argparse
import configparser
from dataclasses import dataclass
from enum import IntEnum
import json
import math
import os
from pathlib import Path
import queue
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit


EXIT_OPERATOR_STOP = 0
EXIT_INTERNAL_ERROR = 1
EXIT_BAD_CONFIG = 2
EXIT_VIOLATION = 3

DEFAULT_URL = "http://127.0.0.1:8088/api/v1/stream"
DEFAULT_ARM_TIMEOUT_S = 60.0
DEFAULT_STALE_TIMEOUT_S = 1.0
DEFAULT_HB_INTERVAL_S = 1.0
DEFAULT_JOURNAL_MAX_FILE_BYTES = 16 * 1024 * 1024
DEFAULT_JOURNAL_MAX_TOTAL_BYTES = 4 * 1024 * 1024 * 1024
DEFAULT_MAX_LINE_BYTES = 16384
MAX_TOKEN_BYTES = 4096
MAX_HTTP_HEADERS = 64
MAX_AGE_MS = 1000.0
NS_PER_SEC = 1_000_000_000
NS_PER_MS = 1_000_000

_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost"})


class GuardStopReason(IntEnum):
    """Canonical stop reason codes (1-17) from PR-GUARD-01 TZ section 4.2."""

    NONFINITE_OR_INVARIANT = 1
    ION_DRIFT = 2
    SILENCE = 3
    OVEREXCITATION = 4
    WEIGHTS = 5
    TELEMETRY_STALE = 6
    PROCESS_EXITED = 7
    HOST_HEARTBEAT_LOST = 8
    GUARD_HEARTBEAT_LOST = 9
    TEMPERATURE = 10
    MEMORY_OR_OOM = 11
    DISK_WRITE_OR_HASH = 12
    DOSE_MISMATCH = 13
    SENSOR_UNAVAILABLE = 14
    JITTER = 15
    OPERATOR_STOP = 16
    OTHER_CORRIDOR = 17


class ConfigError(Exception):
    """Raised on invalid CLI arguments, URL, token file, or limits INI."""


class SseProtocolError(Exception):
    """Raised on HTTP/SSE framing, status, content-type, or line-limit violations."""


class NonFiniteJsonError(Exception):
    """Raised when a JSON payload contains NaN, Infinity, or -Infinity."""


# Exact known JSON paths from modules/telemetry/telemetry_json.cpp (ABI v3)
# plus PR-GUARD-01a TZ section 4.2 (`age_ms` and `training.*` extension block).
KNOWN_TELEMETRY_PATHS: frozenset[str] = frozenset(
    {
        # Top-level
        "ts_mono_ns",
        "seq",
        "abi_version",
        "bion_generation_id",
        "age_ms",
        "nonfinite_mask",
        "safe_hold_reason",
        # neuromodulators
        "neuromodulators.da",
        "neuromodulators.sht",
        "neuromodulators.ne",
        "neuromodulators.ach",
        "neuromodulators.adenosine",
        "neuromodulators.melatonin",
        # phases
        "phases.bio_phase",
        "phases.circadian_phase",
        "phases.dialog_fsm",
        "phases.thermal_level",
        # topology
        "topology.active_neurons",
        "topology.active_compartments",
        "topology.active_synapses",
        "topology.w_hot_bytes",
        # perf
        "perf.vision_fps",
        "perf.gpu_wall_ms",
        "perf.rt_p99_jitter_ms",
        "perf.biocore_time_scale",
        # temps_c
        "temps_c.soc",
        "temps_c.gpu",
        "temps_c.nvme",
        # rss_kib
        "rss_kib.core",
        "rss_kib.voice",
        "rss_kib.telemetry",
        "rss_kib.curiosity",
        # curiosity
        "curiosity.enabled",
        "curiosity.facts_today",
        # invariants
        "invariants.flags",
        "invariants.fault_count",
        "invariants.first_fault_comp",
        "invariants.max_abs_vm",
        "invariants.max_abs_dv_dt",
        "invariants.min_ion_conc",
        # tier1
        "tier1.active_neurons",
        "tier1.spike_count",
        "tier1.sat_flag",
        "tier1.ticks_bridged",
        "tier1.firing_rate_pct",
        "tier1.mode",
        "tier1.stepped",
        # bg
        "bg.action",
        "bg.conflict_brake",
        "bg.rpe",
        "bg.theta_go",
        "bg.stn_global",
        "bg.mean_go",
        # curator
        "curator.directive",
        "curator.tone_tag",
        "curator.backoff_stage",
        "curator.proactive_allowed",
        "curator.hourly_count",
        "curator.daily_curiosity_count",
        "curator.voice_energy",
        "curator.cooldown_rem_ms",
        # social_reward
        "social_reward.popped",
        "social_reward.accepted",
        "social_reward.clamped",
        "social_reward.rejected",
        "social_reward.da_stdp_gate",
        # voice
        "voice.state",
        "voice.models_loaded",
        "voice.speech_active",
        "voice.running",
        "voice.mem_avail_kib",
        "voice.kws_runs",
        "voice.asr_runs",
        "voice.tts_chunks",
        "voice.barge_in_aborts",
        "voice.lazy_load_denials",
        "voice.barge_in_last_us",
        "voice.barge_in_max_us",
        "voice.alsa_frames_dropped",
        "voice.alsa_xruns",
        "voice.vad_wake_triggers",
        "voice.vad_silence_ms",
        # bion_slot
        "bion_slot.active_slot",
        "bion_slot.horizon_reason",
        "bion_slot.gov_state",
        "bion_slot.ext_flags",
        # vision
        "vision.dropped_frames",
        "vision.stale_frames",
        "vision.vision_to_brain_p99_ms",
        "vision.foa_clamp_events",
        "vision.t_capture_ns",
        "vision.t_brain_inject_ns",
        # training (PR-GUARD-01a TZ section 4.2, offset 392..500)
        "training.session_id",
        "training.train_session_id",
        "training.lesson_seq",
        "training.train_lesson_seq",
        "training.w_curr_fnv1a",
        "training.state",
        "training.train_state",
        "training.trial_idx",
        "training.train_trial_idx",
        "training.slow_stdp_passes",
        "training.rewards_applied",
        "training.rewards_rejected",
        "training.nonfinite_mask",
        "training.ion_drift_max",
        "training.w_min",
        "training.w_p50",
        "training.w_max",
        "training.w_sat_frac",
        "training.dw_mean_rel",
        "training.dw_max_abs",
        "training.rate_hz_win",
        "training.silence_bio_sec",
        "training.high_hz_bio_sec",
        "training.last_da_applied",
        "training.cma_free_kib",
        "training.mem_available_kib",
        "training.cgroup_mem_kib",
        "training.safe_hold_reason",
        # cluster_spike_hz[0..15]
        *(f"cluster_spike_hz.{i}" for i in range(16)),
    }
)


def reason_for_limit_path(path: str, *, missing: bool = False) -> GuardStopReason:
    """Map a violated telemetry JSON path to its GuardStopReason (1-17)."""
    if missing and path.startswith("temps_c."):
        return GuardStopReason.SENSOR_UNAVAILABLE
    if path.startswith("invariants.") or path in ("nonfinite_mask", "training.nonfinite_mask"):
        return GuardStopReason.NONFINITE_OR_INVARIANT
    if path == "training.ion_drift_max":
        return GuardStopReason.ION_DRIFT
    if path == "training.silence_bio_sec":
        return GuardStopReason.SILENCE
    if path in ("training.high_hz_bio_sec", "training.rate_hz_win") or path.startswith("cluster_spike_hz."):
        return GuardStopReason.OVEREXCITATION
    if path in (
        "training.w_min",
        "training.w_p50",
        "training.w_max",
        "training.w_sat_frac",
        "training.dw_mean_rel",
        "training.dw_max_abs",
        "topology.w_hot_bytes",
    ):
        return GuardStopReason.WEIGHTS
    if path in ("age_ms", "seq", "ts_mono_ns"):
        return GuardStopReason.TELEMETRY_STALE
    if path.startswith("temps_c.") or path == "phases.thermal_level":
        return GuardStopReason.TEMPERATURE
    if path.startswith("rss_kib.") or path in (
        "training.cma_free_kib",
        "training.mem_available_kib",
        "training.cgroup_mem_kib",
        "voice.mem_avail_kib",
    ):
        return GuardStopReason.MEMORY_OR_OOM
    if path in ("training.last_da_applied", "training.rewards_rejected", "social_reward.rejected"):
        return GuardStopReason.DOSE_MISMATCH
    if path == "perf.rt_p99_jitter_ms":
        return GuardStopReason.JITTER
    return GuardStopReason.OTHER_CORRIDOR


def format_link_protocol_v1(
    kind: str,
    session_id: str,
    *,
    seq: int = 0,
    mono_ms: int = 0,
    reason_code: int = 0,
) -> bytes:
    """Single-point wire formatter for host-to-board link protocol v1 (ASCII + LF).

    Isolated in one function so protocol v1 adjustments remain a single-site edit:
      HB,1,<session_id>,<seq_from_1>,<mono_ms>\\n
      STOP,1,<session_id>,<reason_code>\\n
    """
    if not _SESSION_ID_RE.fullmatch(session_id):
        raise ValueError("invalid session_id for link protocol v1")
    if kind == "HB":
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 1:
            raise ValueError("HB seq must be an integer >= 1")
        if isinstance(mono_ms, bool) or not isinstance(mono_ms, int) or mono_ms < 0:
            raise ValueError("HB mono_ms must be an integer >= 0")
        return f"HB,1,{session_id},{seq},{mono_ms}\n".encode("ascii")
    if kind == "STOP":
        if isinstance(reason_code, bool) or not isinstance(reason_code, int) or not (1 <= reason_code <= 17):
            raise ValueError("STOP reason_code must be an integer in 1..17")
        return f"STOP,1,{session_id},{reason_code}\n".encode("ascii")
    raise ValueError(f"unsupported link protocol v1 message kind: {kind!r}")


class Clock:
    """Injectable clock interface for deterministic unit tests and real execution."""

    def mono_ns(self) -> int:
        return time.monotonic_ns()

    def wall_ns(self) -> int:
        return time.time_ns()

    def sleep(self, seconds: float) -> None:
        if seconds > 0.0:
            time.sleep(seconds)


@dataclass(frozen=True)
class ParsedEndpoint:
    host: str
    connect_ip: str
    port: int
    path: str
    host_header: str


def parse_and_validate_url(url: str) -> ParsedEndpoint:
    """Validate SSE endpoint URL; allow strictly http://127.0.0.1 or http://localhost."""
    if not url or any(ord(ch) < 0x20 or ord(ch) > 0x7E for ch in url):
        raise ConfigError("URL must be non-empty printable ASCII")
    parts = urlsplit(url)
    if parts.scheme != "http":
        raise ConfigError(f"unsupported URL scheme {parts.scheme!r}; only 'http' is allowed")
    if parts.username is not None or parts.password is not None:
        raise ConfigError("URL userinfo is forbidden")
    if parts.query or parts.fragment:
        raise ConfigError("URL query and fragment are forbidden")
    hostname = (parts.hostname or "").lower()
    if hostname not in _ALLOWED_HOSTS:
        raise ConfigError(f"host {parts.hostname!r} is forbidden; only 127.0.0.1 or localhost is allowed")
    try:
        port = parts.port if parts.port is not None else 80
    except ValueError as exc:
        raise ConfigError("invalid URL port") from exc
    if not (1 <= port <= 65535):
        raise ConfigError(f"URL port out of range: {port}")
    if parts.path != "/api/v1/stream":
        raise ConfigError(f"URL path must be '/api/v1/stream', got {parts.path!r}")
    host_header = f"{hostname}:{port}"
    return ParsedEndpoint(
        host=hostname,
        connect_ip="127.0.0.1",
        port=port,
        path=parts.path,
        host_header=host_header,
    )


def load_bearer_token(token_path: Path) -> str:
    """Read Bearer token from file without ever echoing its value in error messages."""
    try:
        raw = token_path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"cannot read token file {token_path}: {exc.__class__.__name__}") from exc
    if len(raw) > MAX_TOKEN_BYTES + 2:
        raise ConfigError("token file exceeds maximum allowed length")
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ConfigError("token file must contain ASCII bytes only") from exc
    if text.endswith("\r\n"):
        text = text[:-2]
    elif text.endswith("\n") or text.endswith("\r"):
        text = text[:-1]
    if not text or len(text) > MAX_TOKEN_BYTES:
        raise ConfigError("token file is empty or exceeds maximum token size")
    if any(ord(ch) <= 0x20 or ord(ch) >= 0x7F for ch in text):
        raise ConfigError("token contains invalid control or whitespace characters")
    return text


@dataclass(frozen=True)
class LimitRule:
    path: str
    segments: Tuple[str, ...]
    min_val: Optional[float]
    max_val: Optional[float]


def _parse_bound(raw: str, key: str, bound_name: str) -> Optional[float]:
    token = raw.strip()
    if not token:
        return None
    if not _NUM_RE.fullmatch(token):
        raise ConfigError(f"invalid {bound_name} bound for {key!r}: {token!r}")
    try:
        val = float(token)
    except ValueError as exc:
        raise ConfigError(f"invalid numeric {bound_name} bound for {key!r}") from exc
    if not math.isfinite(val):
        raise ConfigError(f"non-finite {bound_name} bound for {key!r}")
    return val


def parse_limits_ini_text(text: str, *, source_name: str = "<ini>") -> List[LimitRule]:
    """Parse and strictly validate `[limits]` INI content."""
    parser = configparser.ConfigParser(
        interpolation=None,
        strict=True,
        comment_prefixes=("#", ";"),
        inline_comment_prefixes=("#", ";"),
        delimiters=("=",),
        allow_no_value=False,
    )
    parser.optionxform = str  # type: ignore[assignment]
    try:
        parser.read_string(text, source=source_name)
    except configparser.Error as exc:
        raise ConfigError(f"malformed limits INI ({source_name}): {exc}") from exc

    sections = parser.sections()
    if sections != ["limits"]:
        raise ConfigError(f"limits INI must contain only section [limits], found: {sections}")

    items = list(parser.items("limits"))
    if not items:
        raise ConfigError("limits INI section [limits] must not be empty")

    rules: List[LimitRule] = []
    seen_keys: set[str] = set()
    for raw_key, raw_val in items:
        key = raw_key.strip()
        if key in seen_keys:
            raise ConfigError(f"duplicate limit key: {key!r}")
        seen_keys.add(key)
        if key not in KNOWN_TELEMETRY_PATHS:
            raise ConfigError(f"unknown telemetry JSON path in [limits]: {key!r}")
        val_str = raw_val.strip()
        if val_str.count("..") != 1:
            raise ConfigError(f"limit for {key!r} must use '<min>..<max>' syntax, got {val_str!r}")
        min_raw, max_raw = val_str.split("..", 1)
        min_val = _parse_bound(min_raw, key, "min")
        max_val = _parse_bound(max_raw, key, "max")
        if min_val is None and max_val is None:
            raise ConfigError(f"limit for {key!r} must specify at least one bound")
        if min_val is not None and max_val is not None and min_val > max_val:
            raise ConfigError(f"limit for {key!r} has min > max ({min_val} > {max_val})")
        rules.append(LimitRule(path=key, segments=tuple(key.split(".")), min_val=min_val, max_val=max_val))
    return rules


def load_limits_ini(ini_path: Path) -> List[LimitRule]:
    """Read and validate a `[limits]` INI file from disk."""
    try:
        raw = ini_path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"cannot read limits INI {ini_path}: {exc.__class__.__name__}") from exc
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ConfigError(f"limits INI {ini_path} must be ASCII") from exc
    return parse_limits_ini_text(text, source_name=str(ini_path))


def _reject_nonfinite_constant(token: str) -> Any:
    raise NonFiniteJsonError(f"non-finite JSON constant: {token}")


def parse_snapshot_json(payload: str) -> Dict[str, Any]:
    """Decode telemetry JSON rejecting NaN/Infinity constants and non-object roots."""
    obj = json.loads(payload, parse_constant=_reject_nonfinite_constant)
    if not isinstance(obj, dict):
        raise ValueError("telemetry JSON root must be an object")
    return obj


def _is_exact_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val: Any) -> Tuple[bool, float]:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False, 0.0
    try:
        fval = float(val)
    except OverflowError:
        return False, 0.0
    if not math.isfinite(fval):
        return False, fval
    return True, fval


def _resolve_json_path(obj: Dict[str, Any], segments: Tuple[str, ...]) -> Tuple[bool, Any]:
    cur: Any = obj
    for seg in segments:
        if isinstance(cur, dict):
            if seg not in cur:
                return False, None
            cur = cur[seg]
        elif isinstance(cur, list):
            if not seg.isdigit():
                return False, None
            idx = int(seg)
            if idx < 0 or idx >= len(cur):
                return False, None
            cur = cur[idx]
        else:
            return False, None
    return True, cur


def _extract_required_int_field(snapshot: Dict[str, Any], name: str) -> Tuple[bool, List[Any]]:
    """Extract a safety integer field from top-level and/or `training.<name>`."""
    found: List[Any] = []
    if name in snapshot:
        found.append(snapshot[name])
    training = snapshot.get("training")
    if isinstance(training, dict) and name in training:
        found.append(training[name])
    return bool(found), found


class SseStreamParser:
    """Incremental bounded HTTP/1.1 + SSE (`text/event-stream`) parser."""

    def __init__(self, max_line_bytes: int = DEFAULT_MAX_LINE_BYTES) -> None:
        if max_line_bytes < 64:
            raise ValueError("max_line_bytes must be >= 64")
        self._max_line_bytes = max_line_bytes
        self._phase = "status"  # status -> headers -> events
        self._buf = bytearray()
        self._pending_cr = False
        self._header_count = 0
        self._content_type_ok = False
        self._current_event: Optional[str] = None
        self._data_lines: List[str] = []
        self._event_bytes = 0
        self._in_event = False

    @property
    def headers_done(self) -> bool:
        return self._phase == "events"

    @property
    def has_partial_data(self) -> bool:
        return bool(self._buf) or self._in_event or bool(self._data_lines)

    def feed(self, chunk: bytes) -> List[Tuple[str, str]]:
        """Feed raw socket bytes and return any completed `(event_type, data)` tuples."""
        events: List[Tuple[str, str]] = []
        idx = 0
        n = len(chunk)
        while idx < n:
            if self._pending_cr:
                self._pending_cr = False
                if chunk[idx] == 0x0A:
                    idx += 1
                    continue

            # Scan for next CR or LF without exceeding max_line_bytes.
            lf = chunk.find(b"\n", idx)
            cr = chunk.find(b"\r", idx)
            if lf == -1:
                nl_pos = cr
            elif cr == -1:
                nl_pos = lf
            else:
                nl_pos = lf if lf < cr else cr

            seg_len = (n - idx) if nl_pos == -1 else (nl_pos - idx)
            if len(self._buf) + seg_len > self._max_line_bytes:
                raise SseProtocolError(f"stream line exceeds limit ({self._max_line_bytes} bytes)")

            if nl_pos == -1:
                self._buf.extend(chunk[idx:])
                break

            self._buf.extend(chunk[idx:nl_pos])
            raw_line = bytes(self._buf)
            self._buf.clear()
            if chunk[nl_pos] == 0x0D:
                self._pending_cr = True
            idx = nl_pos + 1

            ev = self._process_line(raw_line)
            if ev is not None:
                events.append(ev)
        return events

    def finish_eof(self) -> str:
        """Describe EOF condition; never dispatches an incomplete event."""
        if self._phase != "events":
            return "stream closed before HTTP response headers completed"
        if self.has_partial_data:
            return "stream closed mid-event (truncated SSE event)"
        return "stream closed by remote peer (EOF)"

    def _process_line(self, raw_line: bytes) -> Optional[Tuple[str, str]]:
        try:
            line = raw_line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SseProtocolError("non-UTF-8 bytes in HTTP/SSE stream") from exc

        if self._phase == "status":
            parts = line.split(" ", 2)
            if len(parts) < 2 or parts[0] not in ("HTTP/1.1", "HTTP/1.0"):
                raise SseProtocolError(f"malformed HTTP status line: {line!r}")
            try:
                status_code = int(parts[1])
            except ValueError as exc:
                raise SseProtocolError(f"non-integer HTTP status code: {parts[1]!r}") from exc
            if status_code != 200:
                raise SseProtocolError(f"HTTP status {status_code} != 200")
            self._phase = "headers"
            return None

        if self._phase == "headers":
            if line == "":
                if not self._content_type_ok:
                    raise SseProtocolError("missing or invalid Content-Type (expected text/event-stream)")
                self._phase = "events"
                return None
            self._header_count += 1
            if self._header_count > MAX_HTTP_HEADERS:
                raise SseProtocolError("too many HTTP response headers")
            if ":" not in line:
                raise SseProtocolError("malformed HTTP response header")
            name, value = line.split(":", 1)
            lname = name.strip().lower()
            val = value.strip()
            if lname == "content-type":
                media = val.split(";", 1)[0].strip().lower()
                if media == "text/event-stream":
                    self._content_type_ok = True
            elif lname == "transfer-encoding":
                if val.lower() not in ("", "identity"):
                    raise SseProtocolError(f"unsupported Transfer-Encoding: {val!r}")
            return None

        # SSE event phase
        if line == "":
            ev: Optional[Tuple[str, str]] = None
            if self._data_lines:
                ev_type = self._current_event if self._current_event is not None else "message"
                ev = (ev_type, "\n".join(self._data_lines))
            self._current_event = None
            self._data_lines.clear()
            self._event_bytes = 0
            self._in_event = False
            return ev

        if line.startswith(":"):
            return None

        self._in_event = True
        if ":" in line:
            field, val = line.split(":", 1)
            if val.startswith(" "):
                val = val[1:]
        else:
            field, val = line, ""

        if field == "event":
            self._current_event = val
        elif field == "data":
            self._event_bytes += len(val.encode("utf-8")) + (1 if self._data_lines else 0)
            if self._event_bytes > self._max_line_bytes:
                raise SseProtocolError(f"SSE event data exceeds limit ({self._max_line_bytes} bytes)")
            self._data_lines.append(val)
        return None


class SnapshotJournal:
    """Rotated JSONL telemetry journal enforcing per-file and total-directory byte caps."""

    def __init__(
        self,
        journal_dir: Path,
        session_id: str,
        max_file_bytes: int = DEFAULT_JOURNAL_MAX_FILE_BYTES,
        max_total_bytes: int = DEFAULT_JOURNAL_MAX_TOTAL_BYTES,
        write_fn: Optional[Callable[[Any, bytes], None]] = None,
        disk_usage_fn: Optional[Callable[[Path], Any]] = None,
    ) -> None:
        if max_file_bytes < 256:
            raise ConfigError("journal_max_file_bytes must be >= 256")
        if max_total_bytes < max_file_bytes:
            raise ConfigError("journal_max_total_bytes must be >= journal_max_file_bytes")
        self._dir = journal_dir
        self._session_id = session_id
        self._max_file_bytes = max_file_bytes
        self._max_total_bytes = max_total_bytes
        self._write_fn = write_fn
        self._disk_usage_fn = disk_usage_fn if disk_usage_fn is not None else shutil.disk_usage
        self._file_seq = 0
        self._current_path: Optional[Path] = None
        self._current_fh: Optional[Any] = None
        self._current_size = 0
        self._previous_files: List[Tuple[Path, int]] = []
        self._current_session_files: List[Tuple[Path, int]] = []
        self._total_bytes = 0

    def prepare(self) -> None:
        """Verify free disk space and writable journal directory at startup (ConfigError -> exit 2)."""
        check_path = self._dir
        while not check_path.exists():
            parent = check_path.parent
            if parent == check_path:
                break
            check_path = parent
        try:
            usage = self._disk_usage_fn(check_path)
            free_bytes = int(usage.free)
        except OSError as exc:
            raise ConfigError(
                f"cannot check free disk space for journal directory ({self._dir}): {exc.__class__.__name__}"
            ) from exc
        if free_bytes < self._max_total_bytes:
            raise ConfigError(
                f"insufficient free disk space for journal directory ({self._dir}): "
                f"{free_bytes} bytes free < --journal-max-total-bytes {self._max_total_bytes}"
            )
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            if not self._dir.is_dir():
                raise ConfigError(f"journal path is not a directory: {self._dir}")
            probe = self._dir / f".probe_{self._session_id}_{os.getpid()}"
            probe.write_bytes(b"")
            probe.unlink()
        except ConfigError:
            raise
        except OSError as exc:
            raise ConfigError(f"journal directory is not writable ({self._dir}): {exc.__class__.__name__}") from exc
        self._scan_existing()

    def _scan_existing(self) -> None:
        existing: List[Tuple[float, str, Path, int]] = []
        for entry in self._dir.iterdir():
            if entry.is_file() and entry.name.startswith("telemetry_") and entry.name.endswith(".jsonl"):
                st = entry.stat()
                existing.append((st.st_mtime, entry.name, entry, st.st_size))
        existing.sort(key=lambda item: (item[0], item[1]))
        self._previous_files = [(p, sz) for _, _, p, sz in existing]
        self._current_session_files = []
        self._total_bytes = sum(sz for _, sz in self._previous_files)

    def _open_next_file(self) -> None:
        if self._current_fh is not None:
            self._current_fh.close()
            self._current_fh = None
        while True:
            self._file_seq += 1
            path = self._dir / f"telemetry_{self._session_id}_{self._file_seq:06d}.jsonl"
            if not path.exists():
                break
        fh = open(path, "ab")
        self._current_path = path
        self._current_fh = fh
        self._current_size = 0
        self._current_session_files.append((path, 0))

    def _prune_previous_for(self, needed_bytes: int) -> None:
        """Delete only previous-session journal files (oldest first); never delete current-session files."""
        while self._total_bytes + needed_bytes > self._max_total_bytes and self._previous_files:
            oldest_path, oldest_size = self._previous_files[0]
            oldest_path.unlink()
            self._previous_files.pop(0)
            self._total_bytes -= oldest_size

    def write_snapshot(self, snapshot: Dict[str, Any], host_wall_ns: int, host_mono_ns: int) -> None:
        record = {
            "host_wall_ns": host_wall_ns,
            "host_mono_ns": host_mono_ns,
            "session_id": self._session_id,
            "snapshot": snapshot,
        }
        line = (
            json.dumps(record, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n"
        ).encode("ascii")
        nbytes = len(line)
        if nbytes > self._max_file_bytes:
            raise OSError(f"journal record ({nbytes} B) exceeds journal_max_file_bytes ({self._max_file_bytes} B)")

        self._prune_previous_for(nbytes)
        if self._total_bytes + nbytes > self._max_total_bytes:
            raise OSError(
                f"journal_max_total_bytes ({self._max_total_bytes} B) reached; "
                "refusing to delete current-session journal files"
            )

        if self._current_fh is None or (self._current_size + nbytes > self._max_file_bytes):
            self._open_next_file()

        assert self._current_fh is not None
        if self._write_fn is not None:
            self._write_fn(self._current_fh, line)
        else:
            self._current_fh.write(line)
            self._current_fh.flush()

        self._current_size += nbytes
        self._total_bytes += nbytes
        if self._current_session_files and self._current_session_files[-1][0] == self._current_path:
            self._current_session_files[-1] = (self._current_path, self._current_size)

    def close(self) -> None:
        if self._current_fh is not None:
            try:
                self._current_fh.close()
            except OSError:
                pass
            self._current_fh = None


class GuardWatchCore:
    """Thread-safe fail-closed watcher state machine with injectable clock."""

    def __init__(
        self,
        session_id: str,
        limits: Sequence[LimitRule],
        clock: Clock,
        *,
        arm_timeout_s: float = DEFAULT_ARM_TIMEOUT_S,
        stale_timeout_s: float = DEFAULT_STALE_TIMEOUT_S,
        hb_interval_s: float = DEFAULT_HB_INTERVAL_S,
    ) -> None:
        if not _SESSION_ID_RE.fullmatch(session_id):
            raise ConfigError(f"invalid session_id: {session_id!r}")
        if not limits:
            raise ConfigError("limits list must not be empty")
        if not math.isfinite(arm_timeout_s) or arm_timeout_s <= 0.0:
            raise ConfigError("arm_timeout_s must be finite and > 0")
        if not math.isfinite(stale_timeout_s) or stale_timeout_s <= 0.0:
            raise ConfigError("stale_timeout_s must be finite and > 0")
        if not math.isfinite(hb_interval_s) or hb_interval_s <= 0.0:
            raise ConfigError("hb_interval_s must be finite and > 0")

        self._session_id = session_id
        self._limits = list(limits)
        self._clock = clock
        self._arm_timeout_ns = int(arm_timeout_s * NS_PER_SEC)
        self._stale_timeout_ns = int(stale_timeout_s * NS_PER_SEC)
        self._hb_interval_ns = int(hb_interval_s * NS_PER_SEC)

        self._lock = threading.Lock()
        self._start_mono_ns = clock.mono_ns()
        self._armed = False
        self._latched = False
        self._stop_reason: Optional[GuardStopReason] = None
        self._stop_exit_code: Optional[int] = None
        self._stop_detail = ""
        self._last_seq: Optional[int] = None
        self._last_ts_mono_ns: Optional[int] = None
        self._seen_seq: Optional[int] = None
        self._seen_ts_mono_ns: Optional[int] = None
        self._last_advance_mono_ns: Optional[int] = None
        self._next_hb_mono_ns: Optional[int] = None
        self._hb_seq = 0
        self._snapshots_ok = 0

    @property
    def session_id(self) -> str:
        return self._session_id

    def is_latched(self) -> bool:
        with self._lock:
            return self._latched

    def is_armed(self) -> bool:
        with self._lock:
            return self._armed

    def hb_count(self) -> int:
        with self._lock:
            return self._hb_seq

    def snapshots_ok(self) -> int:
        with self._lock:
            return self._snapshots_ok

    def stop_state(self) -> Tuple[Optional[GuardStopReason], Optional[int], str]:
        with self._lock:
            return self._stop_reason, self._stop_exit_code, self._stop_detail

    def latch(self, reason: GuardStopReason, exit_code: int, detail: str) -> bool:
        """Permanently latch stop state; first latch wins, never resets."""
        with self._lock:
            if self._latched:
                return False
            self._latched = True
            self._stop_reason = reason
            self._stop_exit_code = exit_code
            self._stop_detail = detail
            return True

    def validate_and_commit_snapshot(
        self,
        snapshot: Dict[str, Any],
        now_mono_ns: int,
        *,
        journal_ok: bool = True,
        journal_error: Optional[str] = None,
    ) -> bool:
        """Validate a snapshot and advance arm/freshness state only if healthy and journaled."""
        with self._lock:
            if self._latched:
                return False
            if not journal_ok:
                self._latch_locked(
                    GuardStopReason.DISK_WRITE_OR_HASH,
                    EXIT_VIOLATION,
                    journal_error or "snapshot journal write failed",
                )
                return False

            violation = self._validate_snapshot_locked(snapshot, now_mono_ns)
            if violation is not None:
                reason, detail = violation
                self._latch_locked(reason, EXIT_VIOLATION, detail)
                return False

            seq = int(snapshot["seq"])
            ts_mono_ns = int(snapshot["ts_mono_ns"])
            if not self._armed:
                self._armed = True
                self._last_seq = seq
                self._last_ts_mono_ns = ts_mono_ns
                self._seen_seq = seq
                self._seen_ts_mono_ns = ts_mono_ns
                self._last_advance_mono_ns = now_mono_ns
                self._next_hb_mono_ns = now_mono_ns
            else:
                assert self._last_seq is not None and self._last_ts_mono_ns is not None
                self._seen_seq = seq
                self._seen_ts_mono_ns = ts_mono_ns
                if seq > self._last_seq and ts_mono_ns > self._last_ts_mono_ns:
                    self._last_seq = seq
                    self._last_ts_mono_ns = ts_mono_ns
                    self._last_advance_mono_ns = now_mono_ns
            self._snapshots_ok += 1
            return True

    def check_timeouts(self, now_mono_ns: int) -> bool:
        """Check arm timeout and 1 s freshness stall timeout."""
        with self._lock:
            return self._check_timeouts_locked(now_mono_ns)

    def next_heartbeat_frame(self, now_mono_ns: int) -> Optional[bytes]:
        """Return next protocol v1 `HB` frame if armed, healthy, unlatched, and due."""
        with self._lock:
            if not self._check_timeouts_locked(now_mono_ns):
                return None
            if not self._armed or self._next_hb_mono_ns is None:
                return None
            if now_mono_ns < self._next_hb_mono_ns:
                return None
            next_due = self._next_hb_mono_ns + self._hb_interval_ns
            if next_due <= now_mono_ns:
                next_due = now_mono_ns + self._hb_interval_ns
            self._next_hb_mono_ns = next_due
            self._hb_seq += 1
            return format_link_protocol_v1(
                "HB",
                self._session_id,
                seq=self._hb_seq,
                mono_ms=max(0, now_mono_ns // NS_PER_MS),
            )

    def stop_frame(self) -> Optional[bytes]:
        with self._lock:
            if self._stop_reason is None:
                return None
            return format_link_protocol_v1(
                "STOP",
                self._session_id,
                reason_code=int(self._stop_reason),
            )

    def _latch_locked(self, reason: GuardStopReason, exit_code: int, detail: str) -> None:
        if not self._latched:
            self._latched = True
            self._stop_reason = reason
            self._stop_exit_code = exit_code
            self._stop_detail = detail

    def _check_timeouts_locked(self, now_mono_ns: int) -> bool:
        if self._latched:
            return False
        if not self._armed:
            if now_mono_ns - self._start_mono_ns >= self._arm_timeout_ns:
                self._latch_locked(
                    GuardStopReason.TELEMETRY_STALE,
                    EXIT_VIOLATION,
                    "arm timeout exceeded before first valid telemetry snapshot",
                )
                return False
            return True
        assert self._last_advance_mono_ns is not None
        if now_mono_ns - self._last_advance_mono_ns > self._stale_timeout_ns:
            self._latch_locked(
                GuardStopReason.TELEMETRY_STALE,
                EXIT_VIOLATION,
                "telemetry freshness timeout (> 1 s without seq and ts_mono_ns advance)",
            )
            return False
        return True

    def _validate_snapshot_locked(
        self, snapshot: Dict[str, Any], now_mono_ns: int
    ) -> Optional[Tuple[GuardStopReason, str]]:
        if not isinstance(snapshot, dict):
            return GuardStopReason.TELEMETRY_STALE, "telemetry snapshot is not a JSON object"

        # 1. Safety masks: nonfinite_mask and safe_hold_reason must exist and be 0.
        nf_present, nf_vals = _extract_required_int_field(snapshot, "nonfinite_mask")
        if not nf_present:
            return GuardStopReason.NONFINITE_OR_INVARIANT, "missing required field nonfinite_mask"
        for val in nf_vals:
            if not _is_exact_int(val):
                return GuardStopReason.NONFINITE_OR_INVARIANT, f"nonfinite_mask is not an integer: {val!r}"
            if val != 0:
                return GuardStopReason.NONFINITE_OR_INVARIANT, f"nonfinite_mask non-zero: {val}"

        sh_present, sh_vals = _extract_required_int_field(snapshot, "safe_hold_reason")
        if not sh_present:
            return GuardStopReason.OTHER_CORRIDOR, "missing required field safe_hold_reason"
        for val in sh_vals:
            if not _is_exact_int(val):
                return GuardStopReason.OTHER_CORRIDOR, f"safe_hold_reason is not an integer: {val!r}"
            if val != 0:
                mapped = GuardStopReason(val) if 1 <= val <= 17 else GuardStopReason.OTHER_CORRIDOR
                return mapped, f"safe_hold_reason non-zero: {val}"

        # 2. Freshness fields: seq, ts_mono_ns, age_ms.
        seq = snapshot.get("seq")
        if not _is_exact_int(seq) or seq < 0:
            return GuardStopReason.TELEMETRY_STALE, f"invalid or missing seq: {seq!r}"

        ts_mono_ns = snapshot.get("ts_mono_ns")
        if not _is_exact_int(ts_mono_ns) or ts_mono_ns < 0:
            return GuardStopReason.TELEMETRY_STALE, f"invalid or missing ts_mono_ns: {ts_mono_ns!r}"

        if "age_ms" not in snapshot:
            return GuardStopReason.TELEMETRY_STALE, "missing required field age_ms"
        age_ok, age_ms = _is_finite_number(snapshot["age_ms"])
        if not age_ok:
            return GuardStopReason.TELEMETRY_STALE, f"invalid age_ms: {snapshot['age_ms']!r}"
        if age_ms < 0.0 or age_ms > MAX_AGE_MS:
            return GuardStopReason.TELEMETRY_STALE, f"age_ms out of [0, {MAX_AGE_MS}]: {age_ms}"

        if self._armed:
            assert self._last_seq is not None and self._last_ts_mono_ns is not None
            assert self._seen_seq is not None and self._seen_ts_mono_ns is not None
            assert self._last_advance_mono_ns is not None
            if seq < self._seen_seq or ts_mono_ns < self._seen_ts_mono_ns:
                return (
                    GuardStopReason.TELEMETRY_STALE,
                    f"non-monotonic seq/ts_mono_ns ({seq} vs {self._seen_seq}, {ts_mono_ns} vs {self._seen_ts_mono_ns})",
                )
            advanced = (seq > self._last_seq) and (ts_mono_ns > self._last_ts_mono_ns)
            if not advanced and (now_mono_ns - self._last_advance_mono_ns > self._stale_timeout_ns):
                return (
                    GuardStopReason.TELEMETRY_STALE,
                    "seq and ts_mono_ns stalled for > 1 s",
                )

        # 3. Configured INI [limits].
        for rule in self._limits:
            found, raw_val = _resolve_json_path(snapshot, rule.segments)
            if not found:
                return reason_for_limit_path(rule.path, missing=True), f"missing monitored field {rule.path}"
            ok, fval = _is_finite_number(raw_val)
            if not ok:
                if isinstance(raw_val, float) and not math.isfinite(raw_val):
                    return GuardStopReason.NONFINITE_OR_INVARIANT, f"non-finite value at {rule.path}"
                return reason_for_limit_path(rule.path), f"non-numeric value at {rule.path}: {type(raw_val).__name__}"
            if rule.min_val is not None and fval < rule.min_val:
                return reason_for_limit_path(rule.path), f"{rule.path}={fval} < min {rule.min_val}"
            if rule.max_val is not None and fval > rule.max_val:
                return reason_for_limit_path(rule.path), f"{rule.path}={fval} > max {rule.max_val}"

        return None


class JournalWorker:
    """Dedicated bounded daemon thread isolating disk I/O from monitoring/heartbeats."""

    def __init__(
        self,
        journal: SnapshotJournal,
        clock: Clock,
        on_error: Callable[[str], None],
        *,
        max_queue: int = 16,
    ) -> None:
        self._journal = journal
        self._clock = clock
        self._on_error = on_error
        self._queue: queue.Queue[Optional[Tuple[Dict[str, Any], int, int, threading.Event, Dict[str, Any]]]] = (
            queue.Queue(maxsize=max_queue)
        )
        self._lock = threading.Lock()
        self._in_flight_since_ns: Optional[int] = None
        self._error: Optional[str] = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="journal-worker", daemon=True)
        self._thread.start()

    def submit_and_wait(
        self,
        snapshot: Dict[str, Any],
        host_wall_ns: int,
        host_mono_ns: int,
        timeout_s: float,
    ) -> Tuple[bool, Optional[str]]:
        with self._lock:
            if self._error is not None:
                return False, self._error
            if self._closed:
                return False, "journal worker closed"
        done = threading.Event()
        result: Dict[str, Any] = {"ok": False, "err": "journal write did not complete"}
        try:
            self._queue.put_nowait((snapshot, host_wall_ns, host_mono_ns, done, result))
        except queue.Full:
            err = "journal queue full (slow disk)"
            self._record_error(err)
            return False, err
        if not done.wait(timeout=max(0.01, timeout_s)):
            err = f"journal write timed out after {timeout_s:.2f}s (slow disk)"
            self._record_error(err)
            return False, err
        return bool(result["ok"]), result["err"]

    def check_health(self, now_mono_ns: int, max_stall_ns: int) -> Optional[str]:
        with self._lock:
            if self._error is not None:
                return self._error
            if self._in_flight_since_ns is not None and (now_mono_ns - self._in_flight_since_ns) > max_stall_ns:
                return "journal disk write stalled"
        return None

    def close(self, timeout_s: float = 0.5) -> None:
        with self._lock:
            self._closed = True
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=timeout_s)
        if not self._thread.is_alive():
            self._journal.close()

    def _record_error(self, err: str) -> None:
        notify = False
        with self._lock:
            if self._error is None:
                self._error = err
                notify = True
        if notify:
            self._on_error(err)

    def _run(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                snapshot, wall_ns, mono_ns, done, result = item
                with self._lock:
                    self._in_flight_since_ns = self._clock.mono_ns()
                try:
                    self._journal.write_snapshot(snapshot, wall_ns, mono_ns)
                    result["ok"] = True
                    result["err"] = None
                except OSError as exc:
                    err = f"journal write error: {exc.__class__.__name__}: {exc}"
                    result["ok"] = False
                    result["err"] = err
                    self._record_error(err)
                except Exception as exc:  # pragma: no cover - defensive fail-closed
                    err = f"unexpected journal error: {exc.__class__.__name__}"
                    result["ok"] = False
                    result["err"] = err
                    self._record_error(err)
                finally:
                    with self._lock:
                        self._in_flight_since_ns = None
                    done.set()
                with self._lock:
                    if self._closed:
                        break
        finally:
            self._journal.close()


class LinkWorker:
    """Subprocess and non-blocking stdin writer for the board heartbeat link command."""

    def __init__(
        self,
        cmd: Sequence[str],
        clock: Clock,
        can_send_hb: Callable[[], bool],
        on_error: Callable[[str], None],
        *,
        stdin_override: Optional[Any] = None,
    ) -> None:
        self._cmd = list(cmd)
        self._clock = clock
        self._can_send_hb = can_send_hb
        self._on_error = on_error
        self._stdin_override = stdin_override
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._stdin: Optional[Any] = None
        self._queue: queue.Queue[Optional[Tuple[str, bytes, Optional[threading.Event]]]] = queue.Queue(maxsize=2)
        self._lock = threading.Lock()
        self._write_in_flight_since_ns: Optional[int] = None
        self._error: Optional[str] = None
        self._stopping = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._stdin_override is not None:
            self._stdin = self._stdin_override
        else:
            try:
                self._proc = subprocess.Popen(
                    self._cmd,
                    shell=False,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=None,
                )
            except OSError as exc:
                raise ConfigError(f"failed to launch link command {self._cmd[0]!r}: {exc.__class__.__name__}") from exc
            if self._proc.stdin is None:
                raise ConfigError("link command stdin pipe unavailable")
            self._stdin = self._proc.stdin
        self._thread = threading.Thread(target=self._run, name="link-writer", daemon=True)
        self._thread.start()

    def check_health(self, now_mono_ns: int, max_write_stall_ns: int) -> Optional[str]:
        if self._proc is not None:
            rc = self._proc.poll()
            if rc is not None:
                return f"link command exited with code {rc}"
        with self._lock:
            if self._error is not None:
                return self._error
            if (
                self._write_in_flight_since_ns is not None
                and (now_mono_ns - self._write_in_flight_since_ns) > max_write_stall_ns
            ):
                return "link command stdin write stalled (pipe full / peer not reading)"
        return None

    def enqueue_hb(self, frame: bytes) -> bool:
        with self._lock:
            if self._stopping or self._error is not None:
                return False
        try:
            self._queue.put_nowait(("HB", frame, None))
            return True
        except queue.Full:
            self._record_error("link command stdin queue full (peer not reading)")
            return False

    def send_stop_and_close(self, stop_frame: Optional[bytes], timeout_s: float = 0.5) -> None:
        with self._lock:
            self._stopping = True
            in_flight = self._write_in_flight_since_ns is not None
            had_error = self._error is not None

        # Drain any queued HBs so ZERO HBs can be sent after stop is requested.
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        proc_alive = self._proc is None or self._proc.poll() is None
        if stop_frame is not None and not in_flight and not had_error and proc_alive:
            done = threading.Event()
            try:
                self._queue.put_nowait(("STOP", stop_frame, done))
                done.wait(timeout=timeout_s)
            except queue.Full:
                pass

        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

        if self._thread is not None:
            self._thread.join(timeout=timeout_s)

        writer_stuck = self._thread is not None and self._thread.is_alive()
        if not writer_stuck and self._stdin is not None:
            try:
                self._stdin.close()
            except OSError:
                pass

        if self._proc is not None:
            if not writer_stuck:
                try:
                    self._proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    pass
            if self._proc.poll() is None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=0.3)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        self._proc.kill()
                        self._proc.wait(timeout=1.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            if writer_stuck and self._thread is not None:
                self._thread.join(timeout=0.5)
            if self._stdin is not None:
                try:
                    self._stdin.close()
                except OSError:
                    pass

    def _record_error(self, err: str) -> None:
        notify = False
        with self._lock:
            if self._error is None:
                self._error = err
                notify = True
        if notify:
            self._on_error(err)

    def _run(self) -> None:
        assert self._stdin is not None
        while True:
            item = self._queue.get()
            if item is None:
                break
            kind, frame, done = item
            if kind == "HB":
                with self._lock:
                    if self._stopping or self._error is not None:
                        continue
                if not self._can_send_hb():
                    continue
            with self._lock:
                self._write_in_flight_since_ns = self._clock.mono_ns()
            try:
                self._stdin.write(frame)
                self._stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                if kind == "HB":
                    self._record_error(f"link stdin write failed: {exc.__class__.__name__}")
            finally:
                with self._lock:
                    self._write_in_flight_since_ns = None
                if done is not None:
                    done.set()


class AuroraWatchHost:
    """End-to-end host watcher integrating loopback SSE, disk journal, and link command."""

    def __init__(
        self,
        endpoint: ParsedEndpoint,
        token: str,
        limits: Sequence[LimitRule],
        journal: SnapshotJournal,
        link_cmd: Sequence[str],
        *,
        session_id: str,
        arm_timeout_s: float = DEFAULT_ARM_TIMEOUT_S,
        stale_timeout_s: float = DEFAULT_STALE_TIMEOUT_S,
        hb_interval_s: float = DEFAULT_HB_INTERVAL_S,
        max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
        write_stall_timeout_s: float = 0.85,
        socket_timeout_s: float = 0.05,
        clock: Optional[Clock] = None,
        log_stream: Optional[Any] = None,
        link_stdin_override: Optional[Any] = None,
    ) -> None:
        self._endpoint = endpoint
        self._token = token
        self._journal = journal
        self._link_cmd = list(link_cmd)
        self._max_line_bytes = max_line_bytes
        self._stale_timeout_s = stale_timeout_s
        self._hb_interval_s = hb_interval_s
        self._write_stall_ns = int(write_stall_timeout_s * NS_PER_SEC)
        self._socket_timeout_s = socket_timeout_s
        self._clock = clock if clock is not None else Clock()
        self._log_stream = log_stream if log_stream is not None else sys.stderr
        self._link_stdin_override = link_stdin_override
        self._core = GuardWatchCore(
            session_id=session_id,
            limits=limits,
            clock=self._clock,
            arm_timeout_s=arm_timeout_s,
            stale_timeout_s=stale_timeout_s,
            hb_interval_s=hb_interval_s,
        )
        self._signal_num: Optional[int] = None
        self._stop_event = threading.Event()
        self._sock: Optional[socket.socket] = None
        self._sock_lock = threading.Lock()

    @property
    def core(self) -> GuardWatchCore:
        return self._core

    def request_operator_stop(self, detail: str = "operator stop") -> None:
        self._core.latch(GuardStopReason.OPERATOR_STOP, EXIT_OPERATOR_STOP, detail)
        self._stop_event.set()
        self._close_socket_best_effort()

    def _log(self, msg: str) -> None:
        try:
            self._log_stream.write(f"aurora_watch_host: {msg}\n")
            self._log_stream.flush()
        except OSError:
            pass

    def _close_socket_best_effort(self) -> None:
        with self._sock_lock:
            sock = self._sock
            self._sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def _latch_and_wake(self, reason: GuardStopReason, exit_code: int, detail: str) -> None:
        if self._core.latch(reason, exit_code, detail):
            self._log(f"STOP reason={int(reason)} ({reason.name}) exit={exit_code}: {detail}")
        self._stop_event.set()
        self._close_socket_best_effort()

    def _sse_reader_loop(self, journal_worker: JournalWorker) -> None:
        parser = SseStreamParser(max_line_bytes=self._max_line_bytes)
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(min(1.0, max(0.05, self._stale_timeout_s)))
            with self._sock_lock:
                self._sock = sock
            sock.connect((self._endpoint.connect_ip, self._endpoint.port))
            sock.settimeout(self._socket_timeout_s)
            req = (
                f"GET {self._endpoint.path} HTTP/1.1\r\n"
                f"Host: {self._endpoint.host_header}\r\n"
                f"Authorization: Bearer {self._token}\r\n"
                f"Accept: text/event-stream\r\n"
                f"Cache-Control: no-cache\r\n"
                f"Connection: keep-alive\r\n"
                f"\r\n"
            ).encode("ascii")
            sock.sendall(req)

            while not self._core.is_latched() and not self._stop_event.is_set():
                try:
                    chunk = sock.recv(4096)
                except socket.timeout:
                    continue
                except OSError as exc:
                    if self._core.is_latched() or self._stop_event.is_set():
                        break
                    self._latch_and_wake(
                        GuardStopReason.TELEMETRY_STALE,
                        EXIT_VIOLATION,
                        f"SSE socket read failed: {exc.__class__.__name__}",
                    )
                    break

                if not chunk:
                    if self._core.is_latched() or self._stop_event.is_set():
                        break
                    self._latch_and_wake(
                        GuardStopReason.TELEMETRY_STALE,
                        EXIT_VIOLATION,
                        parser.finish_eof(),
                    )
                    break

                try:
                    events = parser.feed(chunk)
                except SseProtocolError as exc:
                    self._latch_and_wake(GuardStopReason.TELEMETRY_STALE, EXIT_VIOLATION, str(exc))
                    break

                for ev_type, payload in events:
                    if self._core.is_latched() or self._stop_event.is_set():
                        break
                    if ev_type != "telemetry":
                        continue
                    try:
                        snap = parse_snapshot_json(payload)
                    except NonFiniteJsonError as exc:
                        self._latch_and_wake(GuardStopReason.NONFINITE_OR_INVARIANT, EXIT_VIOLATION, str(exc))
                        break
                    except (ValueError, json.JSONDecodeError) as exc:
                        self._latch_and_wake(
                            GuardStopReason.TELEMETRY_STALE,
                            EXIT_VIOLATION,
                            f"malformed telemetry JSON: {exc.__class__.__name__}",
                        )
                        break

                    now_mono_ns = self._clock.mono_ns()
                    now_wall_ns = self._clock.wall_ns()
                    j_ok, j_err = journal_worker.submit_and_wait(
                        snap,
                        now_wall_ns,
                        now_mono_ns,
                        timeout_s=max(0.05, min(0.8, self._stale_timeout_s * 0.8)),
                    )
                    if not self._core.validate_and_commit_snapshot(
                        snap,
                        self._clock.mono_ns(),
                        journal_ok=j_ok,
                        journal_error=j_err,
                    ):
                        reason, code, detail = self._core.stop_state()
                        if reason is not None and code is not None:
                            self._log(f"STOP reason={int(reason)} ({reason.name}) exit={code}: {detail}")
                        self._stop_event.set()
                        self._close_socket_best_effort()
                        break
        except OSError as exc:
            if not self._core.is_latched() and not self._stop_event.is_set():
                self._latch_and_wake(
                    GuardStopReason.TELEMETRY_STALE,
                    EXIT_VIOLATION,
                    f"SSE connection failed: {exc.__class__.__name__}",
                )
        except Exception as exc:
            self._latch_and_wake(
                GuardStopReason.OTHER_CORRIDOR,
                EXIT_INTERNAL_ERROR,
                f"internal SSE reader error: {exc.__class__.__name__}",
            )
        finally:
            self._close_socket_best_effort()

    def run(self, *, install_signals: bool = True) -> int:
        """Run the host watcher until operator stop, violation, or internal error."""
        self._journal.prepare()
        link_worker = LinkWorker(
            cmd=self._link_cmd,
            clock=self._clock,
            can_send_hb=lambda: not self._core.is_latched(),
            on_error=lambda err: self._latch_and_wake(GuardStopReason.PROCESS_EXITED, EXIT_VIOLATION, err),
            stdin_override=self._link_stdin_override,
        )
        journal_worker = JournalWorker(
            journal=self._journal,
            clock=self._clock,
            on_error=lambda err: self._latch_and_wake(GuardStopReason.DISK_WRITE_OR_HASH, EXIT_VIOLATION, err),
        )

        prev_sigint = None
        prev_sigterm = None
        installed = False
        if install_signals and threading.current_thread() is threading.main_thread():
            def _handle_sig(signum: int, _frame: Any) -> None:
                self._signal_num = signum
                self._stop_event.set()

            prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _handle_sig)
            if hasattr(signal, "SIGTERM"):
                prev_sigterm = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, _handle_sig)
            installed = True

        reader_thread: Optional[threading.Thread] = None
        try:
            link_worker.start()
            reader_thread = threading.Thread(
                target=self._sse_reader_loop,
                args=(journal_worker,),
                name="sse-reader",
                daemon=True,
            )
            reader_thread.start()

            while not self._core.is_latched():
                if self._signal_num is not None:
                    self._latch_and_wake(
                        GuardStopReason.OPERATOR_STOP,
                        EXIT_OPERATOR_STOP,
                        f"received signal {self._signal_num}",
                    )
                    break

                now_ns = self._clock.mono_ns()

                link_err = link_worker.check_health(now_ns, self._write_stall_ns)
                if link_err is not None:
                    self._latch_and_wake(GuardStopReason.PROCESS_EXITED, EXIT_VIOLATION, link_err)
                    break

                journal_err = journal_worker.check_health(now_ns, self._write_stall_ns)
                if journal_err is not None:
                    self._latch_and_wake(GuardStopReason.DISK_WRITE_OR_HASH, EXIT_VIOLATION, journal_err)
                    break

                if not self._core.check_timeouts(now_ns):
                    reason, code, detail = self._core.stop_state()
                    if reason is not None and code is not None:
                        self._log(f"STOP reason={int(reason)} ({reason.name}) exit={code}: {detail}")
                    self._stop_event.set()
                    self._close_socket_best_effort()
                    break

                hb_frame = self._core.next_heartbeat_frame(now_ns)
                if hb_frame is not None:
                    if not link_worker.enqueue_hb(hb_frame):
                        break

                loop_wait = min(0.02, max(0.0005, self._hb_interval_s / 2.0))
                self._stop_event.wait(timeout=loop_wait)

            if self._signal_num is not None and not self._core.is_latched():
                self._latch_and_wake(
                    GuardStopReason.OPERATOR_STOP,
                    EXIT_OPERATOR_STOP,
                    f"received signal {self._signal_num}",
                )
        except Exception as exc:
            self._latch_and_wake(
                GuardStopReason.OTHER_CORRIDOR,
                EXIT_INTERNAL_ERROR,
                f"internal watchdog loop error: {exc.__class__.__name__}",
            )
        finally:
            self._stop_event.set()
            self._close_socket_best_effort()
            link_worker.send_stop_and_close(self._core.stop_frame(), timeout_s=0.5)
            journal_worker.close(timeout_s=0.5)
            if reader_thread is not None:
                reader_thread.join(timeout=0.5)
            if installed:
                signal.signal(signal.SIGINT, prev_sigint)
                if hasattr(signal, "SIGTERM") and prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)

        _, exit_code, _ = self._core.stop_state()
        return exit_code if exit_code is not None else EXIT_INTERNAL_ERROR


class _StrictArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ConfigError(message)


def parse_cli(argv: Sequence[str]) -> Tuple[argparse.Namespace, List[str]]:
    """Parse CLI options and the link command argv following `--`."""
    if "--" in argv:
        sep = argv.index("--")
        opt_argv = list(argv[:sep])
        link_cmd = list(argv[sep + 1 :])
    else:
        opt_argv = list(argv)
        link_cmd = []

    parser = _StrictArgumentParser(
        prog="aurora_watch_host.py",
        description="Host-side fail-closed Aurora telemetry watcher (PR-GUARD-01c).",
        usage="aurora_watch_host.py [options] -- <link_cmd> [link_arg ...]",
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="Loopback SSE URL (127.0.0.1 or localhost only)")
    parser.add_argument("--token-file", required=True, help="File containing Bearer token (never on CLI)")
    parser.add_argument("--limits-ini", required=True, help="INI file with [limits] section")
    parser.add_argument("--journal-dir", required=True, help="Directory for rotated telemetry JSONL journals")
    parser.add_argument(
        "--arm-timeout",
        type=float,
        default=DEFAULT_ARM_TIMEOUT_S,
        help="Seconds to wait for first valid telemetry snapshot before failing (default: 60)",
    )
    parser.add_argument(
        "--journal-max-file-bytes",
        type=int,
        default=DEFAULT_JOURNAL_MAX_FILE_BYTES,
        help="Maximum bytes per journal JSONL file before rotation (default: 16777216, 16 MiB)",
    )
    parser.add_argument(
        "--journal-max-total-bytes",
        type=int,
        default=DEFAULT_JOURNAL_MAX_TOTAL_BYTES,
        help="Maximum total bytes retained across journal files (default: 4294967296, 4 GiB)",
    )
    parser.add_argument(
        "--max-line-bytes",
        type=int,
        default=DEFAULT_MAX_LINE_BYTES,
        help="Maximum allowed HTTP/SSE line and event size in bytes (default: 16384)",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Optional ASCII session identifier (default: auto-generated)",
    )

    ns = parser.parse_args(opt_argv)
    if not link_cmd or not link_cmd[0].strip():
        raise ConfigError("missing link command after '--'")
    if not math.isfinite(ns.arm_timeout) or ns.arm_timeout <= 0.0:
        raise ConfigError("--arm-timeout must be finite and > 0")
    if ns.journal_max_file_bytes < 256:
        raise ConfigError("--journal-max-file-bytes must be >= 256")
    if ns.journal_max_total_bytes < ns.journal_max_file_bytes:
        raise ConfigError("--journal-max-total-bytes must be >= --journal-max-file-bytes")
    if ns.max_line_bytes < 64:
        raise ConfigError("--max-line-bytes must be >= 64")
    if ns.session_id is None:
        ns.session_id = f"watch_{secrets.token_hex(8)}"
    elif not _SESSION_ID_RE.fullmatch(ns.session_id):
        raise ConfigError("--session-id must match [A-Za-z0-9][A-Za-z0-9_-]{0,63}")
    return ns, link_cmd


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    try:
        ns, link_cmd = parse_cli(args_list)
        endpoint = parse_and_validate_url(ns.url)
        token = load_bearer_token(Path(ns.token_file))
        limits = load_limits_ini(Path(ns.limits_ini))
        journal = SnapshotJournal(
            journal_dir=Path(ns.journal_dir),
            session_id=ns.session_id,
            max_file_bytes=ns.journal_max_file_bytes,
            max_total_bytes=ns.journal_max_total_bytes,
        )
        watcher = AuroraWatchHost(
            endpoint=endpoint,
            token=token,
            limits=limits,
            journal=journal,
            link_cmd=link_cmd,
            session_id=ns.session_id,
            arm_timeout_s=ns.arm_timeout,
            max_line_bytes=ns.max_line_bytes,
        )
        return watcher.run(install_signals=True)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return EXIT_OPERATOR_STOP
        return int(code) if isinstance(code, int) else EXIT_BAD_CONFIG
    except ConfigError as exc:
        sys.stderr.write(f"aurora_watch_host: config error: {exc}\n")
        return EXIT_BAD_CONFIG
    except Exception as exc:
        sys.stderr.write(f"aurora_watch_host: internal error: {exc.__class__.__name__}\n")
        return EXIT_INTERNAL_ERROR


if __name__ == "__main__":
    sys.exit(main())
