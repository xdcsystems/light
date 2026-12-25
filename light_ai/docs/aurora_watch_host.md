<!-- SPDX-License-Identifier: MIT -->
# Host-Side Guard Watcher (`scripts/aurora_watch_host.py`)

`scripts/aurora_watch_host.py` implements the host-side shadow watcher for `PR-GUARD-01c`.
During supervised training sessions on CoolPi RK3588, the on-board `aurora-guard` daemon
enforces hard local safety limits and requires a periodic host heartbeat (`PR-GUARD-01b`, B6).
The host watcher observes telemetry independently over an operator-managed SSH loopback tunnel,
journals every snapshot with host timestamps, validates configured limits and freshness
invariants, and sends 1 Hz heartbeats to an external link command.

If anything fails or goes out of corridor, heartbeats stop immediately and permanently; the
board stops training autonomously when host heartbeats cease (within 5 s per `PR-GUARD-01b` B6).
`aurora_watch_host.py` contains **no** code to start training, start services, or stop services
over SSH.

## Architecture & Fail-Closed Guarantees

1. **Loopback-only SSE client:** Connects strictly to `http://127.0.0.1:<port>/api/v1/stream`
   or `http://localhost:<port>/api/v1/stream` (any other host, scheme, query, fragment, or HTTP
   redirect is rejected). Sends `Authorization: Bearer <token>` loaded from `--token-file`. The
   token is never accepted as a CLI argument and is never written to logs or journals.
2. **Bounded SSE & JSON parsing:** Enforces `--max-line-bytes` (default 16384) on every HTTP
   header, SSE line, and assembled event payload. Rejects non-200 HTTP responses, wrong
   `Content-Type`, non-standard JSON `NaN`/`Infinity`, partial events on disconnect, and stream
   silence beyond 1 s.
3. **Bounded disk journaling:** Every received `event: telemetry` JSON snapshot is appended as
   one JSON line enriched with `host_wall_ns`, `host_mono_ns`, and `session_id` into
   `--journal-dir`, rotated by `--journal-max-file-bytes` (default 16 MiB) and capped by
   `--journal-max-total-bytes` (default 4 GiB). At startup, free disk space on the journal
   filesystem must be at least `--journal-max-total-bytes` (otherwise exit code `2`). When
   approaching the total cap, only files from **previous** sessions are pruned (oldest first);
   files from the **current** session are never deleted, and if pruning previous sessions is
   not enough, the watcher keeps all current-session files intact and immediately latches
   `DISK_WRITE_OR_HASH` (reason `12`, exit `3`). Any disk write failure or stall also latches
   reason `12`. At 10 snapshots/s (~23 KB/s), journaling consumes roughly **83 MB/hour**
   (~2.0 GB/day), so the 4 GiB default retains roughly two days of full history.
4. **Freshness & safety checks:** Every snapshot must carry integer `seq`, `ts_mono_ns`,
   finite numeric `age_ms` in `[0, 1000]`, `nonfinite_mask == 0`, and `safe_hold_reason == 0`.
   Both `seq` and `ts_mono_ns` must strictly advance without stalling longer than 1 s.
5. **Non-blocking isolation:** Disk journaling and link-command stdin writes run on dedicated
   bounded daemon threads. Neither a slow disk nor a stalled link-command stdin pipe can block
   monitoring or allow blind heartbeats to be sent.
6. **Permanent latch:** Zero `HB` lines are sent before the first valid, journaled snapshot.
   If no valid snapshot arrives within `--arm-timeout` (default 60 s), the watcher exits with
   code `3`. Once latched by any violation, stream break, link exit, signal, or internal error,
   no further `HB` is ever sent; a best-effort `STOP` line is attempted and the process exits.
   There is no auto-reconnect or auto-resume.

## CLI Usage

Python 3.9+ standard library only (runs cleanly under `python3 -I`):

```bash
python3 -I scripts/aurora_watch_host.py \
  --url http://127.0.0.1:8088/api/v1/stream \
  --token-file /path/to/telemetry.token \
  --limits-ini config/aurora_watch_host.ini.example \
  --journal-dir ./watch_journal \
  --arm-timeout 60 \
  --journal-max-file-bytes 16777216 \
  --journal-max-total-bytes 4294967296 \
  -- ssh -T -i /path/to/aurora_guard_link_ed25519 \
       -o BatchMode=yes \
       -o ServerAliveInterval=2 \
       -o ServerAliveCountMax=2 \
       <board_user>@<board_host>
```

| Option | Default | Description |
|---|---|---|
| `--url` | `http://127.0.0.1:8088/api/v1/stream` | Loopback SSE endpoint (`127.0.0.1` or `localhost` only). |
| `--token-file` | *(required)* | File containing the Bearer token (single ASCII line). |
| `--limits-ini` | *(required)* | INI file with `[limits]` section. |
| `--journal-dir` | *(required)* | Directory for rotated `telemetry_<session>_<n>.jsonl` files. |
| `--arm-timeout` | `60.0` | Maximum seconds to wait for the first valid snapshot. |
| `--journal-max-file-bytes` | `16777216` (16 MiB) | Per-file size ceiling before rotation (minimum `256`). |
| `--journal-max-total-bytes` | `4294967296` (4 GiB) | Total retained cap (`>= max-file-bytes`; startup free-space check). |
| `--max-line-bytes` | `16384` | Maximum bytes per HTTP/SSE line or event payload (minimum `64`). |
| `--session-id` | auto | ASCII session identifier (`[A-Za-z0-9][A-Za-z0-9_-]{0,63}`). |
| `-- <link_cmd...>` | *(required)* | External link command argv executed with `shell=False`. |

## INI `[limits]` Format

See [`config/aurora_watch_host.ini.example`](../config/aurora_watch_host.ini.example).

```ini
[limits]
temps_c.soc = ..80.0
training.mem_available_kib = 614400..
training.ion_drift_max = 0..1e-9
```

- **Startup checks (exit `2`):** Only the `[limits]` section is allowed; it must be non-empty.
  Every key must be a known ABI v3 / `PR-GUARD-01a` telemetry JSON path. Duplicate keys,
  malformed ranges, empty `..`, `NaN`/`Inf`, or `min > max` are rejected at startup.
- **Runtime checks (exit `3`):** Any configured field that is missing, `null`, boolean,
  non-numeric, non-finite, or outside `[min, max]` immediately latches a violation.
- **Weight bounds (`training.w_min`, `training.w_max`):** The example profile enforces the
  Master Plan Gate 0 operating corridor `[0.02, 3.8]`. Until the board daemon publishes live
  weight quantiles (before `PR-GUARD-01a` G10), both fields report `0`, so the watcher refuses
  to allow training with the example profile. This fail-closed behavior is intentional and
  must not be bypassed.

## Link Protocol v1

All link frames are formatted by one helper (`format_link_protocol_v1` in
`scripts/aurora_watch_host.py`) as ASCII lines terminated by LF (`\n`):

- **Heartbeat (1 Hz while armed and healthy):**
  ```text
  HB,1,<session_id>,<seq_from_1>,<mono_ms>
  ```
- **Final stop notification (best-effort on shutdown or violation):**
  ```text
  STOP,1,<session_id>,<reason_code>
  ```

## Exit Codes & `GuardStopReason` Codes

| Exit Code | Meaning |
|---|---|
| `0` | Stopped cleanly by operator (`SIGINT` / `SIGTERM`, reason `16`). |
| `1` | Internal watcher error. |
| `2` | Invalid CLI arguments, URL, token file, journal dir, or `[limits]` INI. |
| `3` | Guard violation (limit breach, staleness, arm timeout, disk error, link failure). |

| Code | Name | Meaning (`PR-GUARD-01` TZ 4.2) |
|---|---|---|
| `1` | `NONFINITE_OR_INVARIANT` | `NaN`, `Inf`, `nonfinite_mask != 0`, or invariant fault |
| `2` | `ION_DRIFT` | Ion conservation drift exceeded limit |
| `3` | `SILENCE` | Sustained 0 Hz silence during stimulus |
| `4` | `OVEREXCITATION` | Sustained firing above 80 Hz ceiling |
| `5` | `WEIGHTS` | Weight, saturation, or hot-weight memory limit exceeded |
| `6` | `TELEMETRY_STALE` | Stale `age_ms > 1000`, stalled `seq`/`ts_mono_ns`, stream break, or arm timeout |
| `7` | `PROCESS_EXITED` | Link command exited or stdin pipe failed/stalled |
| `8` | `HOST_HEARTBEAT_LOST` | Board-side loss of host heartbeat (5 s) |
| `9` | `GUARD_HEARTBEAT_LOST` | Core-side loss of guard heartbeat |
| `10` | `TEMPERATURE` | Thermal ceiling or L3 emergency reached |
| `11` | `MEMORY_OR_OOM` | RAM, CMA, or cgroup memory threshold exceeded |
| `12` | `DISK_WRITE_OR_HASH` | Journal write failure or board slot/hash integrity fault |
| `13` | `DOSE_MISMATCH` | Applied DA dose or reward rejection exceeded limit |
| `14` | `SENSOR_UNAVAILABLE` | Required sensor telemetry missing |
| `15` | `JITTER` | Real-time p99 jitter exceeded limit |
| `16` | `OPERATOR_STOP` | Operator stop (`SIGINT` / `SIGTERM`) |
| `17` | `OTHER_CORRIDOR` | Other corridor breach or unmapped `safe_hold_reason` |

## Configuring the Three Dedicated SSH Keys

Per `PR-GUARD-01` TZ section 4.4, generate **three separate Ed25519 SSH keys** on the operator
host. Keep private keys strictly under operator control (mode `0600`, inaccessible to any LLM
or automated agent process). Never reuse a general shell key for guard operations.

### 1. Generate the Three Keys on the Host

```bash
ssh-keygen -t ed25519 -f ~/.ssh/aurora_guard_link -C "aurora-guard-link"
ssh-keygen -t ed25519 -f ~/.ssh/aurora_guard_stop -C "aurora-guard-stop"
ssh-keygen -t ed25519 -f ~/.ssh/aurora_telemetry_tunnel -C "aurora-telemetry-tunnel"
chmod 600 ~/.ssh/aurora_guard_link ~/.ssh/aurora_guard_stop ~/.ssh/aurora_telemetry_tunnel
```

### 2. Restrict Each Public Key in `<board_user>`'s `~/.ssh/authorized_keys` on the Board

OpenSSH `restrict` (supported since OpenSSH 7.2; board runs OpenSSH 8.4p1) disables all
forwarding, PTY allocation, X11, agent forwarding, and `~/.ssh/rc` by default. Capabilities
needed by each key are re-enabled minimally:

```text
# Key 1: Heartbeat link ONLY (forced command -> aurora-guard-link, no forwarding, no PTY)
restrict,command="/usr/local/bin/aurora-guard-link" ssh-ed25519 <PUBKEY_1> aurora-guard-link

# Key 2: Emergency stop ONLY (forced command -> single exact systemctl stop via sudoers)
restrict,command="sudo -n /bin/systemctl stop aurora-guard.service" ssh-ed25519 <PUBKEY_2> aurora-guard-stop

# Key 3: Loopback telemetry tunnel ONLY (port-forwarding re-enabled strictly for 127.0.0.1:8088)
restrict,port-forwarding,permitopen="127.0.0.1:8088",command="/bin/false" ssh-ed25519 <PUBKEY_3> aurora-telemetry-tunnel
```

### 3. Configure the Single Exact `sudoers` Rule for Key 2 on the Board

Install `/etc/sudoers.d/aurora-guard-stop` (mode `0440`, validated with `visudo -c`) containing
only this single exact command (no wildcards, no `start`/`restart`):

```text
<board_user> ALL=(root) NOPASSWD: /bin/systemctl stop aurora-guard.service
```

Verify that Key 2 can only stop `aurora-guard.service` and cannot run arbitrary commands, and
that `aurora_watch_host.py` is never given Key 2.

### 4. Start the Tunnel and Watcher (Operator Workflow)

1. In terminal 1, open the read-only telemetry tunnel with Key 3:
   ```bash
   ssh -N -T -i ~/.ssh/aurora_telemetry_tunnel \
     -o BatchMode=yes \
     -o ExitOnForwardFailure=yes \
     -o ServerAliveInterval=5 \
     -o ServerAliveCountMax=2 \
     -L 127.0.0.1:8088:127.0.0.1:8088 \
     <board_user>@<board_host>
   ```
2. In terminal 2, launch `aurora_watch_host.py` using Key 1 after `--` (see CLI Usage above).
3. In an emergency, the operator may manually trigger Key 2:
   ```bash
   ssh -T -i ~/.ssh/aurora_guard_stop -o BatchMode=yes <board_user>@<board_host>
   ```
