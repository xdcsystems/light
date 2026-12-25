<!-- SPDX-License-Identifier: MIT -->
# Board Test Guard (`scripts/board_test_guard.sh`)

Pre-flight safety check for on-board test, benchmark, and probe scripts (part of PR-GUARD-01b).
Place it at the start of any board script before touching state directories, starting test
processes, or cleaning temporary outputs so that a test run cannot collide with an active
training session or a production bio-state directory.

## Usage

Execute directly as a separate command (never via `source`):

```bash
bash scripts/board_test_guard.sh \
    --state-dir /var/tmp/aurora_dryrun/bion \
    --protected-dir /var/lib/light_ai/bion \
    --protected-dir /var/backups/light_ai/bion
```

Options:
- `--state-dir <dir>`: required absolute target state directory for the calling script. May be
  specified only once. No default is provided.
- `--protected-dir <dir>`: required absolute protected directory (repeatable; at least one is
  required). Every protected directory must already exist as a directory.

Both `--opt <val>` and `--opt=<val>` forms are accepted.

## Exit Codes

| Code | Meaning | Caller action |
|---|---|---|
| `0` | Allowed (`aurora-guard.service` inactive, paths disjoint) | Proceed |
| `1` | Verification failed (fail-closed: `systemctl`/`stat`/missing dir/loop) | Abort immediately |
| `2` | Invalid arguments or unsafe raw path (`..`, relative, `/`, sourced) | Abort immediately |
| `3` | Refused (guard service active or `--state-dir` overlaps protected dir) | Abort immediately |

On exit `0`, stdout and stderr are silent. On any non-zero exit, exactly one single-line
diagnostic message is written to stderr.

## Checks Performed

1. **Direct execution and clean environment:** rejects `source` with exit `2`, runs with
   `set -euo pipefail`, fixed `PATH=/usr/sbin:/usr/bin:/sbin:/bin`, and `LC_ALL=C`.
2. **Training session state (`aurora-guard.service`):** queries
   `systemctl show -p ActiveState --value aurora-guard.service`.
   - `active`, `activating`, `reloading`, `deactivating` -> exit `3` (refused).
   - `inactive` (including when the unit is not installed) -> allowed to continue.
   - Missing `systemctl`, non-zero exit, empty output, `failed`, or any other state -> exit `1`
     (fail-closed).
3. **Raw path validation:** empty paths, relative paths, paths containing `..` components, and
   root `/` (including `///`, `/.`, `/./`) are rejected with exit `2`.
4. **Protected directory existence:** every `--protected-dir` must exist and resolve to a
   non-root directory; otherwise exit `1` (never treated as safe).
5. **Canonical path overlap (symlink-aware):** resolves symlinks for every `--protected-dir`
   and for `--state-dir` (resolving existing ancestors when `--state-dir` does not exist yet).
   Refuses with exit `3` if resolved `--state-dir` equals, lies inside, or contains any
   resolved `--protected-dir`.
6. **Bind-mount protection (`st_dev:st_ino`):** walks existing ancestors of `--state-dir`
   comparing `(st_dev, st_ino)` against every `--protected-dir`, and when `--state-dir` already
   exists, walks ancestors of every `--protected-dir` comparing against `--state-dir`. This
   blocks bind mounts of a protected directory or of its parent directory with exit `3`.

## Safety Guarantees

- Strictly read-only: creates nothing, deletes nothing, modifies nothing, and stops no services.
- No `sudo`, no `eval`, and no network access.
- Safe with directory names containing spaces, glob metacharacters, and newline characters.

## Self-Tests

Run the deterministic test suite:

```bash
bash scripts/test_board_test_guard.sh
```

For testing only, `scripts/board_test_guard.sh` accepts `--systemctl-bin <path>` and
`--stat-bin <path>` strictly when `BOARD_TEST_GUARD_TESTING=1` is set in the environment;
passing either option without `BOARD_TEST_GUARD_TESTING=1` exits with code `2`.

## Limitations

`scripts/board_test_guard.sh` is a cooperative pre-flight guard: it **cannot** stop a script
that does not invoke it, nor an ad-hoc shell command executed manually on the board.
Protection against unguarded scripts or external deletion/modification of approved genome slots
during a training session is enforced independently by `aurora-guard` rule **B10** (1 Hz check
of approved slot existence, inode, size, and mtime, triggering stop code `12`) together with
off-slot immutable/host reference copies (requirement **T21**).
