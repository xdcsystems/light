// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>

#include "biocore/da_stdp_math.hpp"
#include "biocore/modular_cortex_scale.hpp"
#include "biocore/sparse_elig_table.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    namespace
    {
        uint32_t hash_ec_key( const uint32_t key ) noexcept
        {
            uint32_t x = key;
            x ^= ( x >> 16u );
            x *= 0x7FEB352Du;
            x ^= ( x >> 15u );
            x *= 0x846CA68Bu;
            x ^= ( x >> 16u );
            return x;
        }

        uint32_t probe_slot( const uint32_t base_hash, const uint32_t step, const uint32_t slot_mask ) noexcept
        {
            const uint32_t quad = ( step * ( step + 1u ) ) >> 1u;
            return ( base_hash + quad ) & slot_mask;
        }

        bool is_valid_slot_count( const uint32_t slot_count ) noexcept
        {
            const bool power_of_two = ( slot_count & ( slot_count - 1u ) ) == 0u;
            return power_of_two && slot_count >= kSparseEligEvictSweep && slot_count <= kSparseEligSlots;
        }

        int16_t saturating_add_i16( const int16_t a, const int16_t b ) noexcept
        {
            const int32_t sum = static_cast<int32_t>( a ) + static_cast<int32_t>( b );
            const int32_t lo = static_cast<int32_t>( std::numeric_limits<int16_t>::min() );
            const int32_t hi = static_cast<int32_t>( std::numeric_limits<int16_t>::max() );
            return static_cast<int16_t>( std::clamp( sum, lo, hi ) );
        }

        uint32_t abs_i16_u32( const int16_t v ) noexcept
        {
            const int32_t wide = static_cast<int32_t>( v );
            return static_cast<uint32_t>( ( wide < 0 ) ? -wide : wide );
        }

        bool is_better_evict_victim( const SparseEligEntry& cand, const SparseEligEntry& best ) noexcept
        {
            const uint32_t cand_mag = abs_i16_u32( cand.elig_q114 );
            const uint32_t best_mag = abs_i16_u32( best.elig_q114 );
            if ( cand_mag != best_mag )
            {
                return cand_mag < best_mag;
            }
            return cand.age_epoch < best.age_epoch;
        }

        int16_t apply_ec_weight_delta_q87( const int16_t weight_q, const float delta_pa ) noexcept
        {
            if ( !std::isfinite( delta_pa ) )
            {
                return weight_q;
            }
            const double scaled = static_cast<double>( delta_pa ) * 128.0;
            const double next = static_cast<double>( weight_q ) + scaled;
            if ( !std::isfinite( next ) )
            {
                return weight_q;
            }
            const double clamped = std::clamp( next, -32768.0, 32767.0 );
            return static_cast<int16_t>( std::llround( clamped ) );
        }

    }  // namespace

    Status SparseEligibilityTable::init( const uint32_t slot_count ) noexcept
    {
        if ( !is_valid_slot_count( slot_count ) )
        {
            return Status( Errc::Invalid, "SparseEligibilityTable slot count must be a power of two in [64, 524288]" );
        }
        std::vector<SparseEligEntry> next_slots;
        try
        {
            next_slots.assign( slot_count, SparseEligEntry{} );
        }
        catch ( const std::bad_alloc& )
        {
            return Status( Errc::NoMemory, "failed to allocate SparseEligibilityTable" );
        }
        slots_.swap( next_slots );
        slot_count_ = slot_count;
        initialized_ = true;
        active_count_ = 0u;
        evict_cursor_ = 0u;
        eviction_count_ = 0uLL;
        return Status{};
    }

    void SparseEligibilityTable::clear() noexcept
    {
        if ( !initialized_ )
        {
            return;
        }
        std::fill( slots_.begin(), slots_.end(), SparseEligEntry{} );
        active_count_ = 0u;
        evict_cursor_ = 0u;
        eviction_count_ = 0uLL;
    }

    uint32_t SparseEligibilityTable::select_evict_candidate( const uint32_t start_slot,
                                                             const uint32_t probe_len,
                                                             const bool use_quadratic,
                                                             const uint32_t base_hash ) const noexcept
    {
        uint32_t best_idx = slot_count_;
        for ( uint32_t p = 0u; p < probe_len; ++p )
        {
            const uint32_t idx = use_quadratic ? probe_slot( base_hash, p, slot_count_ - 1u )
                                               : ( ( start_slot + p ) & ( slot_count_ - 1u ) );
            if ( slots_[ idx ].state != kSparseEligOccupied )
            {
                continue;
            }
            if ( best_idx == slot_count_ ||
                 is_better_evict_victim( slots_[ idx ], slots_[ best_idx ] ) )
            {
                best_idx = idx;
            }
        }
        return best_idx;
    }

    uint32_t SparseEligibilityTable::evict_one_bounded() noexcept
    {
        const uint32_t victim = select_evict_candidate( evict_cursor_, kSparseEligEvictSweep,
                                                        false, 0u );
        evict_cursor_ = ( evict_cursor_ + kSparseEligEvictSweep ) & ( slot_count_ - 1u );
        if ( victim < slot_count_ )
        {
            slots_[ victim ].state = kSparseEligTombstone;
            slots_[ victim ].elig_q114 = 0;
            if ( active_count_ > 0u )
            {
                --active_count_;
            }
            ++eviction_count_;
            return victim;
        }
        for ( uint32_t step = 0u; step < slot_count_; ++step )
        {
            const uint32_t idx = ( evict_cursor_ + step ) & ( slot_count_ - 1u );
            if ( slots_[ idx ].state == kSparseEligOccupied )
            {
                slots_[ idx ].state = kSparseEligTombstone;
                slots_[ idx ].elig_q114 = 0;
                if ( active_count_ > 0u )
                {
                    --active_count_;
                }
                ++eviction_count_;
                evict_cursor_ = ( idx + 1u ) & ( slot_count_ - 1u );
                return idx;
            }
        }
        return slot_count_;
    }

    bool SparseEligibilityTable::update( const uint32_t key, const int16_t delta_elig_q114,
                                         const uint8_t current_epoch ) noexcept
    {
        if ( !initialized_ )
        {
            return false;
        }
        const uint32_t base_hash = hash_ec_key( key );
        uint32_t first_free = slot_count_;

        for ( uint32_t p = 0u; p < kSparseEligMaxProbe; ++p )
        {
            const uint32_t idx = probe_slot( base_hash, p, slot_count_ - 1u );
            SparseEligEntry& slot = slots_[ idx ];
            if ( slot.state == kSparseEligOccupied && slot.key == key )
            {
                slot.elig_q114 = saturating_add_i16( slot.elig_q114, delta_elig_q114 );
                slot.age_epoch = current_epoch;
                return true;
            }
            if ( slot.state != kSparseEligOccupied && first_free == slot_count_ )
            {
                first_free = idx;
            }
            if ( slot.state == kSparseEligEmpty )
            {
                break;
            }
        }

        if ( delta_elig_q114 == 0 )
        {
            return true;
        }

        if ( first_free == slot_count_ )
        {
            const uint32_t victim = select_evict_candidate( 0u, kSparseEligMaxProbe, true,
                                                            base_hash );
            if ( victim >= slot_count_ )
            {
                return false;
            }
            slots_[ victim ].state = kSparseEligTombstone;
            slots_[ victim ].elig_q114 = 0;
            if ( active_count_ > 0u )
            {
                --active_count_;
            }
            ++eviction_count_;
            first_free = victim;
        }

        if ( active_count_ >= load_threshold() )
        {
            static_cast<void>( evict_one_bounded() );
        }

        SparseEligEntry& dst = slots_[ first_free ];
        dst.key = key;
        dst.elig_q114 = delta_elig_q114;
        dst.state = kSparseEligOccupied;
        dst.age_epoch = current_epoch;
        ++active_count_;
        return true;
    }

    uint32_t SparseEligibilityTable::decay_all( const float gamma ) noexcept
    {
        if ( !initialized_ || !std::isfinite( gamma ) || gamma < 0.0f || gamma > 1.0f )
        {
            return 0u;
        }
        uint32_t pruned = 0u;
        for ( uint32_t i = 0u; i < slot_count_; ++i )
        {
            SparseEligEntry& slot = slots_[ i ];
            if ( slot.state != kSparseEligOccupied )
            {
                continue;
            }
            const float scaled = static_cast<float>( slot.elig_q114 ) * gamma;
            const int16_t next_q = static_cast<int16_t>( std::clamp( scaled, -32768.0f, 32767.0f ) );
            if ( next_q == 0 )
            {
                slot.elig_q114 = 0;
                slot.state = kSparseEligTombstone;
                if ( active_count_ > 0u )
                {
                    --active_count_;
                }
                ++pruned;
                continue;
            }
            slot.elig_q114 = next_q;
        }
        if ( active_count_ == 0u )
        {
            std::fill( slots_.begin(), slots_.end(), SparseEligEntry{} );
            evict_cursor_ = 0u;
        }
        return pruned;
    }

    uint32_t SparseEligibilityTable::decay_all_with_sht( const double sht, const double base_gamma,
                                                         const double min_gamma,
                                                         const double max_gamma ) noexcept
    {
        const double eff_gamma = compute_sht_eligibility_gamma( sht, base_gamma, min_gamma,
                                                                max_gamma );
        return decay_all( static_cast<float>( eff_gamma ) );
    }

    Status SparseEligibilityTable::apply_da_modulation( const float da_delta, const float lr,
                                                        std::vector<uint64_t>& ec_entries,
                                                        uint32_t& out_updated,
                                                        const uint32_t first_key ) noexcept
    {
        if ( !initialized_ )
        {
            return Status( Errc::Invalid, "SparseEligibilityTable not initialized" );
        }
        if ( !std::isfinite( da_delta ) || !std::isfinite( lr ) || lr < 0.0f )
        {
            return Status( Errc::Invalid, "invalid da_delta or learning rate" );
        }
        const float clamped_da = std::clamp( da_delta, -kAdexDaClamp, kAdexDaClamp );
        const float coeff = lr * clamped_da * kSoaInvEligScale;
        if ( !std::isfinite( coeff ) )
        {
            return Status( Errc::Invalid, "da modulation coefficient overflow" );
        }
        uint32_t updated = 0u;

        for ( uint32_t i = 0u; i < slot_count_; ++i )
        {
            const SparseEligEntry& slot = slots_[ i ];
            if ( slot.state != kSparseEligOccupied || slot.elig_q114 == 0 )
            {
                continue;
            }
            if ( slot.key < first_key || static_cast<std::size_t>( slot.key - first_key ) >= ec_entries.size() )
            {
                continue;
            }
            uint64_t& entry = ec_entries[ slot.key - first_key ];
            EcRouteFields f = unpack_ec_route64( entry );
            const bool can_learn = ( ( f.tag_flags & kEcRouteFlagActive ) != 0u ) &&
                                   ( ( f.tag_flags & kEcRouteFlagLearnable ) != 0u ) &&
                                   ec_plasticity_gate_open( f.tag_flags );
            if ( !can_learn )
            {
                continue;
            }
            const float delta_pa = coeff * static_cast<float>( slot.elig_q114 );
            f.weight_q = apply_ec_weight_delta_q87( f.weight_q, delta_pa );
            entry = pack_ec_route64( f );
            ++updated;
        }
        out_updated = updated;
        return Status{};
    }

    bool SparseEligibilityTable::lookup( const uint32_t key, int16_t& out_elig_q114 ) const noexcept
    {
        if ( !initialized_ )
        {
            return false;
        }
        const uint32_t base_hash = hash_ec_key( key );
        for ( uint32_t p = 0u; p < kSparseEligMaxProbe; ++p )
        {
            const uint32_t idx = probe_slot( base_hash, p, slot_count_ - 1u );
            const SparseEligEntry& slot = slots_[ idx ];
            if ( slot.state == kSparseEligOccupied && slot.key == key )
            {
                out_elig_q114 = slot.elig_q114;
                return true;
            }
            if ( slot.state == kSparseEligEmpty )
            {
                return false;
            }
        }
        return false;
    }

    ShardedSparseEligTable::ShardedSparseEligTable( SparseEligibilityTable& base,
                                                    SparseEligibilityTable& extension ) noexcept
        : base_( base ), extension_( extension )
    {
    }

    bool ShardedSparseEligTable::routes_to_extension( const uint32_t key ) const noexcept
    {
        // floor( hash * capacity / 2^32 ) is uniform in [0, capacity); the slot index uses the low bits of the same hash.
        // Without the extension the value stays below the base capacity.
        const uint64_t scaled = ( static_cast<uint64_t>( hash_ec_key( key ) ) * capacity() ) >> 32u;
        return base_.initialized() && scaled >= base_.capacity();
    }

    bool ShardedSparseEligTable::update( const uint32_t key, const int16_t delta_elig_q114,
                                         const uint8_t current_epoch ) noexcept
    {
        SparseEligibilityTable& shard = routes_to_extension( key ) ? extension_ : base_;
        return shard.update( key, delta_elig_q114, current_epoch );
    }

    bool ShardedSparseEligTable::lookup( const uint32_t key, int16_t& out_elig_q114 ) const noexcept
    {
        const SparseEligibilityTable& shard = routes_to_extension( key ) ? extension_ : base_;
        return shard.lookup( key, out_elig_q114 );
    }

    uint32_t ShardedSparseEligTable::decay_all( const float gamma ) noexcept
    {
        return base_.decay_all( gamma ) + extension_.decay_all( gamma );
    }

    Status ShardedSparseEligTable::apply_da_modulation( const float da_delta, const float lr,
                                                        std::vector<uint64_t>& ec_entries,
                                                        uint32_t& out_updated,
                                                        const uint32_t first_key ) noexcept
    {
        uint32_t base_updated = 0u;
        const Status base_st = base_.apply_da_modulation( da_delta, lr, ec_entries, base_updated, first_key );
        if ( !base_st.ok() )
        {
            return base_st;
        }
        uint32_t extension_updated = 0u;
        if ( extension_.initialized() )
        {
            // The same arguments passed the checks of the base table, so this call cannot fail halfway.
            const Status ext_st =
                extension_.apply_da_modulation( da_delta, lr, ec_entries, extension_updated, first_key );
            if ( !ext_st.ok() )
            {
                return ext_st;
            }
        }
        out_updated = base_updated + extension_updated;
        return Status{};
    }

}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
