// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/bion_ab_writer.hpp
// Atomic A/B .bion v15 writer (tmp -> fdatasync -> rename -> fsync(dir)), backup slot pin,
// statvfs preflight, monotonic generation guard, and Recovery Ladder (Master Plan v3.0 s2.2).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/flavour.hpp"
#include "core/bion_format.hpp"
#include "core/status.hpp"

namespace biocore
{
    inline constexpr uint64_t kBionMinFreeMarginBytes = 64uLL * 1024uLL * 1024uLL;  // 64 MiB safety margin

    enum class BionSlotId : uint8_t
    {
        None = 0,
        SlotA = 1,
        SlotB = 2,
    };

    enum class RecoverySource : uint8_t
    {
        None = 0,
        SlotA = 1,
        SlotB = 2,
        EmmcBackup = 3,
        SeedGenome = 4,
    };

    struct BionAbConfig
    {
        // Must be non-empty, NUL-free and short enough that state_dir + "/slot_X.bion.tmp" fits the writer's 1 KiB path
        // buffer (<= 1007 bytes without a trailing '/'); otherwise arm_fresh_state() and recover_latest() return Errc::Invalid.
        std::string state_dir;
        std::string emmc_backup_dir;
        std::string seed_genome_path;
        uint64_t expected_schema_hash = kBioCoreSchemaHashV15;
        uint64_t min_free_margin_bytes = kBionMinFreeMarginBytes;
    };

    struct BionRecoveryResult
    {
        RecoverySource source = RecoverySource::None;
        BionSlotId active_slot = BionSlotId::None;
        uint64_t generation_id = 0uLL;
        std::string loaded_path;
        std::vector<uint8_t> bytes;
    };

    inline namespace BIOCORE_FLAVOUR_NS
    {
        class BionAbWriter
        {
        public:
            explicit BionAbWriter( BionAbConfig config ) noexcept;

            // Recovery Ladder steps 1..6:
            // 1) remove dangling slot_*.bion.tmp; 2) validate slot_A/slot_B (fail-fast on I/O or schema/version mismatch);
            // 3) pick highest valid generation_id; 4) fallback to emmc_backup_dir (fail-fast if only incompatible backups exist)
            // and atomically restore slot_A.bion; 5) fallback to read-only seed_genome.bion.
            Status recover_latest( BionRecoveryResult& out );

            // Explicit opt-in for a brand-new state_dir: Errc::Busy if slot_A or slot_B exists, even a corrupt or unreadable one
            // (moving such a file away is the operator's decision, never the writer's).
            Status arm_fresh_state() noexcept;

            // Atomic A/B write to the inactive slot. Refused with Errc::Failed, slots untouched, until recover_latest() or
            // arm_fresh_state() succeeds (a failed recover_latest() disarms again). Needs a generation_id above the recovered or
            // last written one, an unpinned target slot and the statvfs free-space margin.
            Status write_next_slot( const uint8_t* file_bytes, uint64_t file_len, BionSlotId& out_written_slot ) noexcept;

            // Pin active slot during daily eMMC backup so write_next_slot never overwrites it.
            void pin_backup_slot( BionSlotId slot ) noexcept { pinned_backup_slot_ = slot; }
            void unpin_backup_slot() noexcept { pinned_backup_slot_ = BionSlotId::None; }
            BionSlotId pinned_backup_slot() const noexcept { return pinned_backup_slot_; }
            BionSlotId active_slot() const noexcept { return active_slot_; }
            uint64_t active_generation_id() const noexcept { return active_generation_id_; }
            bool ready_for_writes() const noexcept { return ready_for_writes_; }

#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
            // OpenCL GPU shadow-copy hook compiled ONLY in light_ai::biocore (absent in light_ai::biocore_cpu).
            Status stage_gpu_shadow_snapshot( const uint8_t* mapped_bytes, uint64_t byte_len, BionSlotId& out_slot ) noexcept;
#endif

        private:
            BionSlotId choose_target_slot() const noexcept;
            Status write_slot_atomic( BionSlotId slot, const uint8_t* file_bytes, uint64_t file_len ) noexcept;
            Status check_free_space( uint64_t file_len ) const noexcept;
            Status recover_from_emmc_backup( BionRecoveryResult& out );
            Status recover_from_seed_genome( BionRecoveryResult& out );

        private:
            BionAbConfig config_;
            BionSlotId active_slot_ = BionSlotId::None;
            BionSlotId pinned_backup_slot_ = BionSlotId::None;
            uint64_t active_generation_id_ = 0uLL;
            bool has_generation_ = false;    // active_generation_id_ holds a recovered or written generation
            bool ready_for_writes_ = false;  // armed by recover_latest() / arm_fresh_state() only
        };

        // Separate quarantined post-mortem writer (unlink stale tmp -> O_EXCL tmp -> fdatasync -> link + unlink -> fsync(dir)).
        // Strictly requires valid CRC32C and snapshot_reason != Normal; never touches canonical slot_A/slot_B.
        Status write_quarantined_postmortem( const std::string& state_dir,
                                             uint64_t step_idx,
                                             const uint8_t* file_bytes,
                                             uint64_t file_len,
                                             std::string& out_path ) noexcept;
    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
