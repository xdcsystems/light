// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/bion_sidecar_store.hpp
// Atomic NVMe sidecar shard store (510 blocks <= 600N, 4.58 MiB ping-pong, manifest CRC32C +
// bion_generation_id pin), A/B rollback, 0-write-to-eMMC guard, and emmc_backup.cpp recovery contract.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "biocore/bion_ab_writer.hpp"
#include "biocore/flavour.hpp"
#include "core/bion_format_v16.hpp"
#include "core/bion_sidecar.hpp"
#include "core/status.hpp"

namespace biocore
{
    inline constexpr uint32_t kDefaultMaxDirtyShardsPerCycle = 32u;
    inline constexpr uint32_t kDefaultMaxDirtyShardsPerDay = 64u;
    inline constexpr uint64_t kDefaultMaxDailyLogicalDeltaBytes = 37uLL * 1024uLL * 1024uLL;
    inline constexpr uint64_t kDefaultMaxDailyPhysicalWafBytes = 5uLL * 1024uLL * 1024uLL * 1024uLL;
    inline constexpr uint32_t kDefaultWafMultiplier = 16u;

    enum class SidecarRecoveryAction : uint8_t
    {
        None = 0,
        NotRequiredLegacyFormat = 1,
        LoadedPrimary = 2,
        RolledBackToPreviousSlot = 3,
        ColdReinitFromSeed = 4,
    };

    struct BionSidecarStoreConfig
    {
        std::string nvme_sidecar_dir;
        std::string emmc_backup_dir;
        uint32_t ping_pong_half_bytes = bion::kSidecarPingPongHalfBytes;
        uint32_t max_dirty_shards_per_cycle = kDefaultMaxDirtyShardsPerCycle;
        uint32_t max_dirty_shards_per_day = kDefaultMaxDirtyShardsPerDay;
        uint64_t max_daily_logical_delta_bytes = kDefaultMaxDailyLogicalDeltaBytes;
        uint64_t max_daily_physical_waf_bytes = kDefaultMaxDailyPhysicalWafBytes;
        uint32_t waf_multiplier = kDefaultWafMultiplier;
        bool allow_cold_reinit_full_sweep = false;
    };

    struct BionSidecarRecoveryResult
    {
        SidecarRecoveryAction action = SidecarRecoveryAction::None;
        BionSlotId active_slot = BionSlotId::None;
        uint64_t generation_id = 0uLL;
        uint32_t verified_shards = 0u;
        bion::SidecarManifest manifest {};
    };

    inline namespace BIOCORE_FLAVOUR_NS
    {
        class BionSidecarStore
        {
        public:
            BionSidecarStore() noexcept = default;

            // Initializes 4.58 MiB ping-pong staging buffer and verifies nvme_sidecar_dir is strictly
            // disjoint from emmc_backup_dir (0 sidecar writes to eMMC).
            Status init( const BionSidecarStoreConfig& cfg ) noexcept;

            // Writes a single dirty shard (<= 600N, <= 2.29 MiB) via ping-pong staging -> .tmp ->
            // fdatasync -> atomic rename -> fsync(dir). Zero post-init heap allocation.
            Status write_dirty_shard_atomic( uint32_t shard_id,
                                             uint16_t area_id,
                                             uint16_t neuron_count,
                                             uint64_t shard_generation_id,
                                             const uint8_t* payload,
                                             uint32_t payload_len,
                                             bion::SidecarShardEntry& out_entry ) noexcept;

            // Atomically commits manifest_A.bin or manifest_B.bin pinned to bion_generation_id.
            Status commit_manifest_slot_atomic( BionSlotId slot,
                                                const bion::SidecarManifest& manifest,
                                                uint32_t& out_manifest_crc32c ) noexcept;

            // Reads and CRC32C-verifies a single shard into caller's buffer (zero error-path mutation).
            Status read_and_verify_shard( const bion::SidecarShardEntry& entry,
                                          std::vector<uint8_t>& out_payload ) const noexcept;

            // Fail-closed recovery paired with BionAbWriter::recover_latest():
            // - EmmcBackup / SeedGenome -> never loads orphan NVMe shards -> ColdReinitFromSeed.
            // - SlotA / SlotB (v16 r3) -> verifies manifest CRC32C + bion_generation_id + all shards;
            //   on any mismatch or power-loss tear, rolls back to fallback_slot if valid, else ColdReinitFromSeed.
            Status recover_paired_with_bion( const BionRecoveryResult& primary_bion,
                                             BionSlotId fallback_slot,
                                             const uint8_t* fallback_bion_bytes,
                                             uint64_t fallback_bion_len,
                                             BionSidecarRecoveryResult& out_result ) const noexcept;

            // Removes dangling *.tmp files in nvme_sidecar_dir without touching committed shards/manifests.
            Status cleanup_orphan_tmp_files( uint32_t& out_removed ) const noexcept;

            void begin_flush_cycle() noexcept;
            void reset_daily_waf_budget() noexcept;
            void set_cold_reinit_mode( bool enabled ) noexcept;
            Status record_external_nvme_write( uint64_t logical_bytes, uint64_t physical_bytes ) noexcept;

            bool initialized() const noexcept { return initialized_; }
            uint64_t dirty_shards_written() const noexcept { return dirty_shards_written_; }
            uint64_t dirty_bytes_written() const noexcept { return dirty_bytes_written_; }
            uint32_t ping_pong_total_bytes() const noexcept { return ping_pong_.total_capacity(); }
            uint32_t cycle_dirty_shards() const noexcept { return cycle_dirty_shards_; }
            uint32_t daily_dirty_shards() const noexcept { return daily_dirty_shards_; }
            uint64_t daily_logical_delta_bytes() const noexcept { return daily_logical_delta_bytes_; }
            uint64_t daily_physical_waf_bytes() const noexcept { return daily_physical_waf_bytes_; }
            bool cold_reinit_mode() const noexcept { return cold_reinit_mode_; }
            bool read_only() const noexcept { return read_only_; }

        private:
            Status check_dirty_shard_budget( uint64_t payload_bytes, uint64_t& out_delta_waf ) const noexcept;
            Status verify_slot_sidecar_pair( BionSlotId slot,
                                             const uint8_t* bion_bytes,
                                             uint64_t bion_len,
                                             bion::SidecarManifest& out_manifest,
                                             uint64_t& out_gen_id ) const noexcept;

        private:
            BionSidecarStoreConfig config_ {};
            bion::SidecarPingPongBuffer ping_pong_;
            uint64_t dirty_shards_written_ = 0uLL;
            uint64_t dirty_bytes_written_ = 0uLL;
            uint32_t cycle_dirty_shards_ = 0u;
            uint32_t daily_dirty_shards_ = 0u;
            uint64_t daily_logical_delta_bytes_ = 0uLL;
            uint64_t daily_physical_waf_bytes_ = 0uLL;
            bool cold_reinit_mode_ = false;
            bool read_only_ = false;
            bool initialized_ = false;
        };
    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
