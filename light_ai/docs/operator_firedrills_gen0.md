# Operator Fire-Drills Before Gen-0 (`Aurora Bio-AI / light_ai`)

## Safety Rules
1. **Isolated Test Snapshot Only:** Every input MUST set `"is_test_snapshot": true`. Never run
   fire-drills on a live Gen-0 organism (`exit 2`, `LIVE_MODE_FORBIDDEN`).
2. **Flash Wear Warning:** NEVER cut power on live eMMC or NVMe media before full bench validation on
   an isolated snapshot or disposable test medium. Ungraceful power loss accelerates flash wear and
   risks silent state or manifest corruption.
3. **Pre-Registered Thresholds:** All 8 keys in `preregistered_spec` (`max_stop_cord_s`,
   `required_stop_cord_runs`, `max_rollback_s`, `required_rollback_runs`, `max_digest_pattern_s`,
   `required_digest_sessions`, `required_digest_patterns`, `required_power_cut_phases`) are mandatory.

## 4-Drill Checklist (`gen0_operator_ready == true` only at 4/4 `PASS`)
1. **`drill_1_stop_cord`:** `2/2` runs, `trigger_to_freeze_s <= max_stop_cord_s`, `da_stdp_gate == 0`,
   `bion_crc_unchanged == true`, `recorded_in_digest == true`.
2. **`drill_2_upgrade_rollback`:** `2/2` runs (covering both matched and mismatched pairs),
   `rollback_time_s <= max_rollback_s`, `pair_manifest_valid == true`, `retention_probe_passed == true`,
   `trust_q16 != 0` when `pair_matched == true` and fail-closed `trust_q16 == 0` when `pair_matched == false`.
3. **`drill_3_digest_60s`:** `3` sessions with randomized permutations of `bg_stuck`,
   `excitability_anomaly`, `silent_consolidation_fail`, `novelty_saturation`, each recognized in
   `<= max_digest_pattern_s` with exact action (`freeze` / `wait` / `escalate`).
4. **`drill_4_power_cut_snapshot`:** `idle`, `episode_write`, `night_phase` on isolated snapshot
   (`snapshot_isolated == true`), `crc32c_valid == true`, `paired_bion_gen_id_valid == true`,
   `manual_repair_used == false`, `amnesia_beyond_last_commit == false`.

## CLI and Exit Codes
```bash
python3 -I light_ai/scripts/bio_operator_firedrill.py --input firedrill.json --dry-run
python3 -I light_ai/scripts/bio_operator_firedrill.py --input firedrill.json --output verdict.json
```
Exit codes: `0` (4/4 `PASS`), `1` (1+ `FAIL`), `2` (safety/schema/IO/symlink error).
