<!-- SPDX-License-Identifier: MIT -->
# On-Board Safety Guard systemd Units (`PR-GUARD-01b`)

This document describes the systemd unit, runtime drop-ins, and `sysusers.d`
account for the on-board `aurora-guard` safety supervisor (`PR-GUARD-01b`).
Commands below are reference instructions for board deployment; do not apply
them during offline PC work.

## 1. File Placement

| Repository template | Target path on board | Lifetime | Notes |
|---|---|---|---|
| `config/sysusers.d/light-ai.conf` | `/etc/sysusers.d/light-ai.conf` | Persistent | Adds `light-ai-guard` user and `light-ai` group membership. |
| `config/systemd/aurora-guard.service.example` | `/etc/systemd/system/aurora-guard.service` | Persistent (disabled) | No `[Install]` section; never enable at boot. |
| `config/systemd/aurora-guard.env.example` | `/etc/light_ai/aurora-guard.env` | Persistent (board-local) | Sets `AURORA_GUARD_EXTRA_ARGS=--allowed-uid <operator_uid>` for the SSH tunnel user. |
| `config/systemd/80-aurora-session.conf.example` | `/run/systemd/system/<unit>.d/80-aurora-session.conf` | Transient (cleared on reboot) | Install for `light_ai.service`, `light-ai-voice.service`, and `light-ai-curiosity.service`. |
| `config/systemd/81-aurora-genome-check.conf.example` | `/run/systemd/system/<unit>.d/81-aurora-genome-check.conf` | Transient (cleared on reboot) | Install ONLY for `light_ai.service` and future `aurora-train.service`. |

Prerequisites managed outside this patch:
- `/opt/light_ai/bin/aurora-guard` (installed by `PR-GUARD-01b` code)
- `/etc/light_ai/guard_limits.ini` (operator limits profile)
- `/etc/light_ai/approved_genome.sha256` (operator-approved genome SHA-256 manifest)

## 2. One-Time Persistent Install

```bash
sudo install -m 0644 config/sysusers.d/light-ai.conf /etc/sysusers.d/light-ai.conf
sudo systemd-sysusers
sudo install -d -m 0750 -o light-ai-guard -g light-ai /var/lib/light_ai/incidents
sudo install -m 0644 config/systemd/aurora-guard.service.example /etc/systemd/system/aurora-guard.service
# Set numeric UID of the SSH tunnel operator account (must also be in group light-ai):
printf 'AURORA_GUARD_EXTRA_ARGS=--allowed-uid %s\n' "$(id -u <operator_user>)" \
  | sudo tee /etc/light_ai/aurora-guard.env >/dev/null
sudo chown root:light-ai /etc/light_ai/aurora-guard.env
sudo chmod 0640 /etc/light_ai/aurora-guard.env
sudo usermod -aG light-ai <operator_user>
sudo systemctl daemon-reload
sudo systemd-analyze verify /etc/systemd/system/aurora-guard.service
```

Do not run `systemctl enable aurora-guard.service`: the unit intentionally omits
`[Install]` and runs only during supervised sessions.

### Permissions Summary (`light-ai-guard` and `light-ai-core`)

Both `light-ai-guard` and `light-ai-core` belong to group `light-ai`:
- `/dev/shm/light_ai_telemetry_v1`: created `0640` by `light-ai-core:light-ai`; `light-ai-guard` opens `O_RDONLY`.
- `/dev/shm/light_ai_guard_v1`: created `0640` by `light-ai-guard:light-ai`; `light-ai-core` opens `O_RDONLY`.
- `/var/lib/light_ai/bion/slot_{a,b}.bion`: written `0640` by `light-ai-core:light-ai`; `light-ai-guard` reads under `ReadOnlyPaths=-/var/lib/light_ai/bion` (ensure `/var/lib/light_ai` and `/var/lib/light_ai/bion` are `0750` or `0755` with group `light-ai`).
- `/var/lib/light_ai/incidents`: owned by `light-ai-guard:light-ai` (`0750`), mounted writable via `ReadWritePaths=/dev/shm /var/lib/light_ai/incidents`.
- `/sys/fs/cgroup/light.slice/light-ai.slice/light-ai-rt.slice/light_ai.service/{cgroup.procs,memory.current,memory.events}` and `/proc/<pid>/stat`: world-readable (`0444`/`0644`) under `ProtectControlGroups=yes` (read-only mount, default `/proc` without `hidepid`).
- `/run/light_ai_guard/link.sock`: `0750` dir / `0660` socket (`light-ai-guard:light-ai`); `SO_PEERCRED` admits strictly the UID passed via `--allowed-uid`.

## 3. Memory Budget and `light-ai-nvme-retention.timer`

On the 4 GB CoolPi RK3588, after trimming legacy `light-ai-voice` `MemoryMax`
from `1600M` to `640M` (measured NPU peaks: `DistilHuBERT L2 = 120.2 MiB VmHWM`,
`Vocos 24 kHz = 60.7 MiB VmHWM`, `kVoiceMaxRssBudgetMiB = 260u`), the full
6-unit operational RAM budget is:

- `light_ai` (`1150M`) + `light-ai-voice` (`640M`) + `light-ai-curiosity`
  (`64M`, `MemoryHigh=52M`) + `light-ai-telemetry` (`24M`, `MemoryHigh=20M`)
  + `light-ai-nvme-retention` (`24M`, `MemoryHigh=20M`) + `aurora-guard`
  (`16M`) = **`1918 MiB <= 2867.20 MiB`** (`949.20 MiB` headroom).
  `MemoryHigh=` is intentionally omitted on RT/watchdog units (`light_ai`,
  `light-ai-voice`, `aurora-guard`) to prevent cgroup-v2 reclaim throttling
  stalls against `p99 <= 1.0 ms` and the `500 ms` guard heartbeat. Exp C2
  control runs using `HuBERT-base L6` (`230.6 MiB VmHWM`) execute offline
  without simultaneous Vocos/KWS residency.

`aurora-guard.service` keeps `MemoryMax=16M` (`MemorySwapMax=0`). Because the
6-unit total sits well below `2867.20 MiB`, `light-ai-nvme-retention.timer` can
remain **enabled** during both short supervised sessions and 72-hour continuous
Gen-0 soak runs.

## 4. Session Startup Order

Start the guard first, then the bound core service, then the host watcher:

1. Stop the NVMe retention timer for the session:
   ```bash
   sudo systemctl stop light-ai-nvme-retention.timer light-ai-nvme-retention.service
   ```
2. Install transient session drop-ins under `/run/systemd/system/` and reload:
   ```bash
   for unit in light_ai.service light-ai-voice.service light-ai-curiosity.service; do
     sudo install -d -m 0755 "/run/systemd/system/${unit}.d"
     sudo install -m 0644 config/systemd/80-aurora-session.conf.example \
       "/run/systemd/system/${unit}.d/80-aurora-session.conf"
   done
   sudo install -m 0644 config/systemd/81-aurora-genome-check.conf.example \
     /run/systemd/system/light_ai.service.d/81-aurora-genome-check.conf
   sudo systemctl daemon-reload
   ```
   When `aurora-train.service` is deployed later, install `81-aurora-genome-check.conf`
   into `/run/systemd/system/aurora-train.service.d/` as well; do not start
   `light-ai-voice.service` during `training_harness` sessions (`aurora-train.service`
   conflicts with `light_ai.service`).
3. Start `aurora-guard.service` first and wait until `Type=notify` reports ready:
   ```bash
   sudo systemctl start aurora-guard.service
   ```
4. Start the supervised core service (`ExecStartPre` checks `approved_genome.sha256`):
   ```bash
   sudo systemctl start light_ai.service
   ```
5. Start the host-side heartbeat tunnel and `scripts/aurora_watch_host.py`
   (see [`docs/aurora_watch_host.md`](aurora_watch_host.md)).

## 5. Session Stop Order

- **Emergency or guard-triggered stop:** if `aurora-guard.service` latches a
  violation, exits non-zero, or is stopped/killed, systemd stops all services
  carrying `80-aurora-session.conf` via `BindsTo=aurora-guard.service` with
  `Restart=no` and `TimeoutStopSec=8s` (within the 10 s stop goal; `80-`
  overrides `10-local-soak.conf`). No service auto-restarts.
- **Planned session stop:**
  ```bash
  sudo systemctl stop light_ai.service light-ai-voice.service light-ai-curiosity.service
  sudo systemctl stop aurora-guard.service
  ```
  (Stopping `aurora-guard.service` alone also stops every bound unit.)

## 6. Clean Teardown and Full Removal

To end a session and restore normal operation (also happens automatically for
`/run/systemd/system/` on reboot):

```bash
sudo systemctl stop aurora-guard.service
sudo rm -f \
  /run/systemd/system/light_ai.service.d/80-aurora-session.conf \
  /run/systemd/system/light_ai.service.d/81-aurora-genome-check.conf \
  /run/systemd/system/light-ai-voice.service.d/80-aurora-session.conf \
  /run/systemd/system/light-ai-curiosity.service.d/80-aurora-session.conf \
  /run/systemd/system/aurora-train.service.d/81-aurora-genome-check.conf
sudo rmdir --ignore-fail-on-non-empty \
  /run/systemd/system/light_ai.service.d \
  /run/systemd/system/light-ai-voice.service.d \
  /run/systemd/system/light-ai-curiosity.service.d \
  /run/systemd/system/aurora-train.service.d 2>/dev/null || true
sudo systemctl daemon-reload
sudo systemctl start light-ai-nvme-retention.timer
```

To completely remove the guard unit from the board:

```bash
sudo systemctl stop aurora-guard.service
sudo rm -f /etc/systemd/system/aurora-guard.service
sudo systemctl daemon-reload
```

## 7. Offline Verification

Run the offline structural and negative-mutation test suite (no root or systemd required):

```bash
bash scripts/test_guard_units.sh
```
