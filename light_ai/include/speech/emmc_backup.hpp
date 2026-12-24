// SPDX-License-Identifier: MIT
// include/speech/emmc_backup.hpp
// Two-phase atomic paired eMMC backup (.bion + episodic.db) with CRC32C manifest and orphan .tmp recovery.
// Compiled strictly into light-ai-voice and light_ai_tests (never light_ai or light-ai-telemetry).

#pragma once

#include <cstdint>
#include <string>

#include "core/ipc_contracts.hpp"
#include "core/status.hpp"
#include "speech/sqlite_wal_store.hpp"

namespace light_ai::speech
{

inline constexpr uint32_t kEmmcBackupManifestVersion = 1u;
inline constexpr uint32_t kEmmcBackupMaxUsedPctNum = 3u;
inline constexpr uint32_t kEmmcBackupMaxUsedPctDen = 4u;  // <= 75% used capacity limit

struct EmmcBackupConfig
{
    std::string backup_root_dir;
    std::string bion_source_path;
    std::string backup_date_tag;  // ASCII YYYYMMDD (e.g. "20261221")
    uint64_t bion_generation_id = 0u;
    bool enforce_used_limit_75pct = true;
};

struct EmmcBackupResult
{
    std::string final_dir;
    std::string manifest_path;
    uint64_t bion_generation_id = 0u;
    uint64_t bion_bytes = 0u;
    uint32_t bion_crc32c = 0u;
    uint64_t db_bytes = 0u;
    uint32_t db_crc32c = 0u;
    uint32_t orphans_removed = 0u;
};

// Removes orphaned backup_*.tmp directories left by SIGKILL/crash without following symlinks
// or touching finalized backup_* snapshot directories.
Status cleanup_orphan_backup_tmp_dirs( const std::string& backup_root_dir, uint32_t& out_removed ) noexcept;

// Fail-closed statvfs check verifying used_bytes / total_bytes <= 75% (both current and after required_bytes).
Status check_emmc_capacity_75pct( const std::string& backup_root_dir,
                                  uint64_t required_bytes,
                                  bool& out_ok ) noexcept;

// Runs two-phase atomic paired backup:
// 1. Cleanup orphaned backup_*.tmp directories.
// 2. Fail-closed statvfs capacity check (<= 75% used).
// 3. WAL checkpoint (TRUNCATE) on episodic_store.
// 4. Write backup_<date>_g<gen>.tmp/{state.bion, episodic.db (via VACUUM INTO), manifest.json}.
// 5. Read-only PRAGMA quick_check on snapshot episodic.db + streaming CRC32C verification.
// 6. fsync all files and tmp dir, then atomic rename -> backup_<date>_g<gen> + fsync parent dir.
// Leaves out_result unchanged on any error path.
Status run_paired_emmc_backup( const EmmcBackupConfig& cfg,
                               SqliteWalStore& episodic_store,
                               EmmcBackupResult& out_result ) noexcept;

// Resolves the A/B .bion slot matching cmd.bion_generation_id, formats YYYYMMDD from RTC (>= 2026),
// and executes run_paired_emmc_backup(). Fails closed if run_emmc_backup == 0, RTC < 2026, or slot absent.
Status execute_consolidate_backup_cmd( const ipc::CmdConsolidateEpisodes& cmd,
                                       const std::string& bion_state_dir,
                                       const std::string& emmc_backup_dir,
                                       int64_t epoch_sec,
                                       bool enforce_used_limit_75pct,
                                       SqliteWalStore& episodic_store,
                                       EmmcBackupResult& out_result ) noexcept;

} // namespace light_ai::speech
