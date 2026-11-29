# `ts_fanout` — On-Demand MPEG-TS TCP Fan-Out Relay

Lightweight single-file C++17 `epoll` relay that fans out a single upstream MPEG-TS TCP pull stream (such as `light_ai` on `127.0.0.1:1234`) to multiple concurrent viewers on `0.0.0.0:1236` with `< 1–2 ms` added latency, keeping the `light_ai` single-viewer core and RT cores untouched.

## Architecture & Guarantees

- **On-demand upstream:** While `0` clients are connected, the upstream socket stays closed so `light_ai` keeps its H.264 encoder and GPU overlay asleep. When the first client connects, `ts_fanout` opens a non-blocking TCP connection to upstream (retrying every `250 ms` if unavailable; a `connect()` still pending after `3 s` is abandoned and retried). After the last client disconnects, upstream remains open for `--idle-grace-ms` (`1500 ms` by default) to absorb quick reconnects before closing.
- **Sub-millisecond / `< 1–2 ms` relay latency:** Sets `TCP_NODELAY=1` and `SOCK_NONBLOCK` on upstream and client sockets, plus `SO_SNDBUF=65536` and `TCP_NOTSENT_LOWAT=16384` on client sockets (the upstream socket only receives); forwards raw chunks up to `16 KiB` immediately with zero demuxing or re-encoding.
- **188-byte MPEG-TS packet alignment:** New clients joining mid-stream start receiving from the first `0x47` sync byte verified at `buf[i]`, `buf[i + 188]` and `buf[i + 376]` (three in a row, as in ETSI TR 101 290 sync acquisition), avoiding player resynchronization delays. When the upstream session closes, every client's unsent ring data is dropped and it is realigned the same way on the next session.
- **188-byte boundary across upstream sessions:** Each client counts its sent bytes modulo `188` (`tx_mod`, partial `send()` included). If an upstream close leaves a client inside a packet (`tx_mod != 0`), the relay sends `188 - tx_mod` bytes of `0xFF` stuffing before anything of the next session, so the next `0x47` stays on a packet boundary. A pad that does not fit into the socket is queued, and a repeated close sends only what is still missing. The stuffing restores alignment only: the cut packet itself is damaged, and a player may report it. The framing code is in [`ts_framing.hpp`](ts_framing.hpp).
- **Zero HoL-blocking:** Each client has a dedicated `256 KiB` ring buffer in a fixed pool of `--max-clients` slots, allocated at startup and reused in place; their memory is committed at once (`8` slots = `2 MiB` by default, the maximum of `1024` = `256 MiB`). Slow consumers that overflow are dropped individually without stalling upstream reads or other viewers.
- **`accept4` errors:** `ECONNABORTED` / `EPROTO` are skipped; on `EMFILE` / `ENFILE` / `ENOBUFS` / `ENOMEM` the listener leaves `epoll` (no busy-spin) and returns after `100 ms` or as soon as a client is dropped.
- **CPU isolation:** Intended to run on efficiency cores (`AllowedCPUs=0-3`, `Nice=5`) with no `mlockall` or `SCHED_FIFO`.

## Build & Install

`scripts/build.sh` builds the relay with the project, into `build/ts_fanout/light-ai-fanout` (it does not install it). Stand-alone, in the module directory:

```bash
cd light_ai/modules/ts_fanout
make                # ./light-ai-fanout; OUT_DIR=<dir> changes the output directory
sudo make install   # installs /usr/local/bin/light-ai-fanout
```

## Checks

- [`ts_framing.hpp`](ts_framing.hpp) is covered by [`tests/test_ts_fanout.cpp`](../../tests/test_ts_fanout.cpp) (unit tests and a deterministic `50,000`-step fuzzer, `bash scripts/test.sh`). It passes both `clang-tidy` passes through that test (the test includes it; the header filters of `.clang-tidy`, `tests/.clang-tidy` and `scripts/tidy_rules.yaml` list `modules/`) and `scripts/rules_lint.sh`, which scans the headers under `modules/`.
- `ts_fanout.cpp` itself is outside `scripts/tidy_run.sh` and `rules_lint.sh`: it is only compiled, with `-Wall -Wextra -Werror`.

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `--upstream <ip:port>` | `127.0.0.1:1234` | Upstream MPEG-TS TCP pull endpoint |
| `--listen <ip:port>` | `0.0.0.0:1236` | Listen address for viewer connections |
| `--max-clients <N>` | `8` | Maximum concurrent clients |
| `--idle-grace-ms <ms>` | `1500` | Grace period before closing idle upstream |
| `-h`, `--help` | — | Print usage |

## Systemd Setup

```bash
sudo cp light-ai-fanout.service.example /etc/systemd/system/light-ai-fanout.service
sudo systemctl daemon-reload
sudo systemctl enable --now light-ai-fanout.service
sudo systemctl status light-ai-fanout.service
```

Connect viewers to `tcp://<board-ip>:1236`:

```bash
ffplay -fflags nobuffer tcp://<board-ip>:1236
```
