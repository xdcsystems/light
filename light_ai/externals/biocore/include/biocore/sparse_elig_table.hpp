// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <vector>

#include "biocore/adex_tier1_backend.hpp"
#include "biocore/adex_tier1_soa.hpp"
#include "biocore/flavour.hpp"
#include "core/status.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    // Fixed 4.00 MiB online sparse eligibility table (PR-W7-02 / Unified Architecture v2.1.2).
    inline constexpr uint32_t kSparseEligSlots = 524288u;
    inline constexpr uint32_t kSparseEligMask = kSparseEligSlots - 1u;
    inline constexpr uint32_t kSparseEligLoadThreshold = ( kSparseEligSlots * 3u ) / 4u;  // 393,216 (75%)
    inline constexpr uint64_t kSparseEligTableBytes = static_cast<uint64_t>( kSparseEligSlots ) * 8uLL;  // 4.00 MiB
    inline constexpr uint32_t kSparseEligMaxProbe = 32u;
    inline constexpr uint32_t kSparseEligEvictSweep = 64u;

    inline constexpr uint8_t kSparseEligEmpty = 0u;
    inline constexpr uint8_t kSparseEligOccupied = 1u;
    inline constexpr uint8_t kSparseEligTombstone = 2u;

    struct SparseEligEntry
    {
        uint32_t key = 0u;      // Global EC edge index (0..11,999,999).
        int16_t elig_q114 = 0;  // Q1.14 eligibility trace (matches AdexTier1SoaCore::se_).
        uint8_t state = kSparseEligEmpty;
        uint8_t age_epoch = 0u;
    };
    static_assert( sizeof( SparseEligEntry ) == 8u, "SparseEligEntry must be exactly 8 bytes" );

    // Preallocated 4.00 MiB open-addressing sparse eligibility table with zero post-init heap allocs.
    class SparseEligibilityTable
    {
    public:
        Status init() noexcept;
        void clear() noexcept;

        // Inserts or accumulates delta_elig_q114 for key; enforces 75% load cap via deterministic eviction.
        bool update( uint32_t key, int16_t delta_elig_q114, uint8_t current_epoch ) noexcept;

        // Decays all occupied traces by gamma in [0, 1]; returns count of slots pruned to zero.
        uint32_t decay_all( float gamma ) noexcept;

        // Couples 5-HT (sht in [0, 1]) to eligibility decay gamma via compute_sht_eligibility_gamma().
        uint32_t decay_all_with_sht( double sht, double base_gamma, double min_gamma,
                                     double max_gamma ) noexcept;

        // Applies clamped 3-factor DA modulation to active, learnable, plasticity-gated EC routes.
        Status apply_da_modulation( float da_delta, float lr, std::vector<uint64_t>& ec_entries,
                                    uint32_t& out_updated ) noexcept;

        bool lookup( uint32_t key, int16_t& out_elig_q114 ) const noexcept;

        bool initialized() const noexcept { return initialized_; }
        uint32_t active_count() const noexcept { return active_count_; }
        uint32_t capacity() const noexcept { return initialized_ ? kSparseEligSlots : 0u; }
        uint32_t load_threshold() const noexcept { return kSparseEligLoadThreshold; }
        uint64_t eviction_count() const noexcept { return eviction_count_; }
        uint64_t memory_bytes() const noexcept { return initialized_ ? kSparseEligTableBytes : 0uLL; }
        const SparseEligEntry* slots_data() const noexcept
        {
            return slots_.empty() ? nullptr : slots_.data();
        }

    private:
        uint32_t evict_one_bounded() noexcept;
        uint32_t select_evict_candidate( uint32_t start_slot, uint32_t probe_len,
                                         bool use_quadratic, uint32_t base_hash ) const noexcept;

        bool initialized_ = false;
        uint32_t active_count_ = 0u;
        uint32_t evict_cursor_ = 0u;
        uint64_t eviction_count_ = 0uLL;
        std::vector<SparseEligEntry> slots_;
    };

}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
