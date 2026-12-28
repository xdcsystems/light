// SPDX-License-Identifier: MIT
// externals/biocore/src/cpu_neon_fp64_backend.cpp
// Deterministic IEEE-754 FP64 CPU reference BioCore engine (0 ULP A55 vs A76, 0 hot-path allocs).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <new>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include "biocore/basal_ganglia.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/da_stdp_math.hpp"
#include "biocore/grn68.hpp"
#include "core/bit_cast.hpp"
#include "core/crc32c.hpp"

namespace
{
    constexpr double kRestVmMv = -65.0;
    constexpr double kSpikeThresholdMv = 0.0;
    constexpr double kCapUfCm2 = 1.0;
    constexpr double kAxialConductance = biocore::kDefaultAxialConductance;
    constexpr double kFaradayScale = 1.0e-7;
    // Na+/K+ ATPase linearized around the resting intracellular Na+ level (1/ms): every cycle moves 3 Na+ out, 2 K+ in.
    constexpr double kNaKPumpRatePerMs = 2.0e-3;
    constexpr double kNaPerPumpCycle = 3.0;
    constexpr double kKPerPumpCycle = 2.0;
    // First-order restoring fluxes (1/ms) towards rest: K+ buffering (Kir / glia), Ca2+ (PMCA / NCX), Cl- (KCC2).
    constexpr double kKBufferRatePerMs = 2.0e-3;
    constexpr double kCaExtrusionRatePerMs = 5.0e-3;
    constexpr double kClRestoreRatePerMs = 2.0e-3;
    constexpr double kSgPassiveNaPerm = 1.0e-7;
    constexpr double kThermalVoltageMv = 26.7;
    constexpr double kStdpDecayPre = 0.995;
    constexpr double kStdpDecayPost = 0.995;
    constexpr double kEligibilityDecay = 0.999;
    constexpr double kFiringRateDecay = 0.9995;
    constexpr double kStdpLtpGain = 0.004;
    constexpr double kStdpLtdGain = 0.002;
    constexpr double kWeightMin = 0.01;
    constexpr double kWeightMax = 4.0;
    constexpr double kDaStdpLearnRate = 0.02;
    constexpr uint64_t kFnvOffsetBasis = 14695981039346656037uLL;
    constexpr uint64_t kFnvPrime = 1099511628211uLL;

    void hash_bytes( const void* const data, const size_t len, uint64_t& fnv, uint32_t& crc ) noexcept
    {
        const auto* const bytes = static_cast<const uint8_t*>( data );
        for ( size_t i = 0u; i < len; ++i )
        {
            fnv ^= static_cast<uint64_t>( bytes[i] );
            fnv *= kFnvPrime;
        }
        crc = core::crc32c_update( crc, data, len );
    }

    // A synapse touches the BG motor / gating slice when its pre neuron or its post neuron is in [208, 256); the slice
    // exists only in a >= 256N connectome.
    bool touches_motor_slice( const uint16_t pre, const uint16_t post_comp, const uint16_t comps_per_neuron,
                              const uint16_t neurons ) noexcept
    {
        if ( neurons < biocore::kBgMotorSliceEnd || comps_per_neuron == 0u )
        {
            return false;
        }
        const uint16_t post = static_cast<uint16_t>( post_comp / comps_per_neuron );
        const auto in_slice = []( const uint16_t n ) noexcept
        { return n >= biocore::kBgMotorSliceBegin && n < biocore::kBgMotorSliceEnd; };
        return in_slice( pre ) || in_slice( post );
    }

    template <typename T>
    void write_pod( std::vector<uint8_t>& buf, size_t& cursor, const T& val ) noexcept
    {
        std::memcpy( buf.data() + cursor, &val, sizeof( T ) );
        cursor += sizeof( T );
    }

    template <typename T>
    void write_span( std::vector<uint8_t>& buf, size_t& cursor, const T* const data, const size_t count ) noexcept
    {
        const size_t bytes = count * sizeof( T );
        if ( bytes > 0u )
        {
            std::memcpy( buf.data() + cursor, data, bytes );
            cursor += bytes;
        }
    }

    template <typename T>
    bool read_pod( const uint8_t* const buf, const size_t end, size_t& cursor, T& out ) noexcept
    {
        if ( sizeof( T ) > ( end - cursor ) )
        {
            return false;
        }
        std::memcpy( &out, buf + cursor, sizeof( T ) );
        cursor += sizeof( T );
        return true;
    }

    template <typename T>
    bool read_span( const uint8_t* const buf, const size_t end, size_t& cursor, T* const out, const size_t count ) noexcept
    {
        const size_t bytes = count * sizeof( T );
        if ( bytes > ( end - cursor ) )
        {
            return false;
        }
        if ( bytes > 0u )
        {
            std::memcpy( out, buf + cursor, bytes );
            cursor += bytes;
        }
        return true;
    }

    bool read_delay_ring_bit( const std::vector<uint64_t>& d_ring,
                              const uint32_t slot,
                              const uint16_t neuron_idx ) noexcept
    {
        const size_t base = static_cast<size_t>( slot ) * 6u;
        const size_t word = static_cast<size_t>( neuron_idx ) / 64u;
        const uint32_t bit = static_cast<uint32_t>( neuron_idx % 64u );
        return ( ( d_ring[base + word] >> bit ) & 1uLL ) != 0uLL;
    }

    void set_delay_ring_bit( std::vector<uint64_t>& d_ring, const uint32_t slot, const uint16_t neuron_idx ) noexcept
    {
        const size_t base = static_cast<size_t>( slot ) * 6u;
        const size_t word = static_cast<size_t>( neuron_idx ) / 64u;
        const uint32_t bit = static_cast<uint32_t>( neuron_idx % 64u );
        d_ring[base + word] |= ( 1uLL << bit );
    }

    bool is_bit_set( const uint64_t* const words, const uint32_t idx ) noexcept
    {
        return ( ( words[idx / 64u] >> ( idx % 64u ) ) & 1uLL ) != 0uLL;
    }

    void set_bit( uint64_t* const words, const uint32_t idx ) noexcept
    {
        words[idx / 64u] |= ( 1uLL << ( idx % 64u ) );
    }

    template <typename T>
    void hash_vec( const std::vector<T>& vec, uint64_t& fnv, uint32_t& crc ) noexcept
    {
        hash_bytes( vec.data(), vec.size() * sizeof( T ), fnv, crc );
    }

    template <typename T>
    void hash_pod( const T& val, uint64_t& fnv, uint32_t& crc ) noexcept
    {
        hash_bytes( &val, sizeof( T ), fnv, crc );
    }

    bool all_finite( const std::vector<double>& vec ) noexcept
    {
        return std::all_of( vec.begin(), vec.end(), []( const double x ) noexcept { return std::isfinite( x ); } );
    }

    bool all_in_range( const std::vector<double>& vec, const double lo, const double hi ) noexcept
    {
        return std::all_of( vec.begin(), vec.end(), [lo, hi]( const double x ) noexcept { return x >= lo && x <= hi; } );
    }

    bool in_unit_range( const double x ) noexcept
    {
        return x >= 0.0 && x <= 1.0;
    }

    size_t compute_topology_section_len( const uint16_t active_compartments, const uint16_t active_synapses ) noexcept
    {
        return ( 6u * sizeof( uint64_t ) ) + ( 256u * sizeof( uint64_t ) ) + ( 256u * sizeof( uint64_t ) ) +
               ( static_cast<size_t>( active_synapses ) * sizeof( uint8_t ) ) +
               ( static_cast<size_t>( active_compartments ) * ( sizeof( int32_t ) + ( 2u * sizeof( double ) ) ) ) +
               ( static_cast<size_t>( active_synapses ) * ( ( 3u * sizeof( uint16_t ) ) + sizeof( uint8_t ) + sizeof( double ) ) );
    }

    size_t compute_fast_section_len( const uint16_t active_neurons,
                                     const uint16_t active_compartments,
                                     const uint16_t active_synapses,
                                     const uint32_t delay_ring_depth ) noexcept
    {
        return sizeof( bion::FastStateHeader ) +
               ( static_cast<size_t>( active_compartments ) *
                 ( sizeof( double ) + sizeof( biocore::HhGates ) + sizeof( biocore::IonMolarPool ) ) ) +
               ( static_cast<size_t>( active_synapses ) * ( 4u * sizeof( double ) ) ) +
               ( static_cast<size_t>( active_neurons ) * sizeof( double ) ) +
               ( static_cast<size_t>( delay_ring_depth ) * 6u * sizeof( uint64_t ) );
    }

    size_t compute_slow_section_len( const uint16_t active_neurons ) noexcept
    {
        return sizeof( biocore::NeuromodulatorState ) + sizeof( biocore::CuratorVoiceState ) + sizeof( bion::BioRngState ) +
               ( static_cast<size_t>( active_neurons ) * ( 2u * sizeof( double ) ) ) + sizeof( biocore::BgState );
    }

    bool bg_state_valid( const biocore::BgState& bg ) noexcept
    {
        const auto finite_val = []( const double v ) noexcept { return std::isfinite( v ); };
        const bool rpe_ok = std::isfinite( bg.rpe ) && bg.rpe >= -1.0 && bg.rpe <= 1.0;
        const bool thresh_ok = in_unit_range( bg.theta_go ) && in_unit_range( bg.conflict_threshold );
        return rpe_ok && thresh_ok && std::all_of( bg.go.begin(), bg.go.end(), in_unit_range ) &&
               std::all_of( bg.no_go.begin(), bg.no_go.end(), in_unit_range ) &&
               std::all_of( bg.gpi.begin(), bg.gpi.end(), finite_val ) &&
               std::all_of( bg.stn_gpe.begin(), bg.stn_gpe.end(), finite_val );
    }

    bool validate_ion_pool( const biocore::IonMolarPool& pool ) noexcept
    {
        for ( uint32_t ion = 0u; ion < biocore::kIonCount; ++ion )
        {
            const double in_m = pool.intra_mol[ion];
            const double ex_m = pool.extra_mol[ion];
            const bool in_range = in_m >= 0.0 && ex_m >= 0.0 && ( in_m + ex_m ) < biocore::kIonMaxPoolMol;  // false for NaN
            if ( !in_range )
            {
                return false;
            }
        }
        return true;
    }

    // Hines order: local compartment 0 is the root (-1), every other parent index is below its child.
    bool validate_parents( const uint16_t comps_per_neuron, const std::vector<int32_t>& parent_local ) noexcept
    {
        for ( size_t c = 0u; c < parent_local.size(); ++c )
        {
            const auto lc = static_cast<int32_t>( c % comps_per_neuron );
            const int32_t p = parent_local[c];
            const bool good = ( lc == 0 ) ? ( p == -1 ) : ( p >= 0 && p < lc );
            if ( !good )
            {
                return false;
            }
        }
        return true;
    }

    bool validate_cable_params( const std::vector<double>& cm, const std::vector<double>& g_axial ) noexcept
    {
        const bool cm_ok = std::all_of( cm.begin(), cm.end(), []( const double x ) noexcept { return std::isfinite( x ) && x > 0.0; } );
        const bool ga_ok =
            std::all_of( g_axial.begin(), g_axial.end(), []( const double x ) noexcept { return std::isfinite( x ) && x >= 0.0; } );
        return cm_ok && ga_ok;
    }

    bool validate_gates( const std::vector<biocore::HhGates>& gates ) noexcept
    {
        return std::all_of( gates.begin(), gates.end(), []( const biocore::HhGates& g ) noexcept {
            return in_unit_range( g.m ) && in_unit_range( g.h ) && in_unit_range( g.n );
        } );
    }

    bool all_compartments_finite( const double* const v_m, const uint16_t count ) noexcept
    {
        for ( uint16_t lc = 0u; lc < count; ++lc )
        {
            if ( !std::isfinite( v_m[lc] ) )
            {
                return false;
            }
        }
        return true;
    }
}  // namespace

namespace biocore
{
    Status validate_step_inputs( const FastStepConfig& cfg, const SensorySpikeBatch& spikes, const uint16_t active_neurons ) noexcept
    {
        if ( ( spikes.neuron_count > 0u && spikes.neuron_indices == nullptr ) ||
             ( spikes.current_count > 0u && spikes.input_currents_na == nullptr ) || ( spikes.neuron_count != spikes.current_count ) )
        {
            return make_status( Errc::Invalid, "biocore malformed SensorySpikeBatch" );
        }
        for ( std::size_t i = 0u; i < spikes.neuron_count; ++i )
        {
            if ( spikes.neuron_indices[i] >= active_neurons || !std::isfinite( spikes.input_currents_na[i] ) )
            {
                return make_status( Errc::Invalid, "biocore sensory spike index out of range or non-finite current" );
            }
        }
        if ( cfg.run_slow_stdp != 0u && cfg.da_stdp_gate != 0u && !std::isfinite( cfg.da_delta ) )
        {
            return make_status( Errc::Invalid, "biocore non-finite da_delta for the DA-STDP pass" );
        }
        return {};
    }

    void CpuNeonFp64Backend::reset() noexcept
    {
        const uint64_t next_gen = init_generation_ + 1uLL;
        *this = CpuNeonFp64Backend{};
        init_generation_ = next_gen;
    }

    Status CpuNeonFp64Backend::init( const BioBackendInitConfig& cfg )
    {
        if ( holds_production_state() )
        {
            return make_status( Errc::Busy, "biocore live production connectome; checkpoint and reset() before init" );
        }
        if ( cfg.active_neurons == 0u || cfg.active_neurons > bion::kMaxNeuronsPool )
        {
            return make_status( Errc::Invalid, "biocore active_neurons out of bounds" );
        }
        if ( cfg.active_compartments < cfg.active_neurons || cfg.active_compartments > bion::kMaxCompsPool ||
             ( cfg.active_compartments % cfg.active_neurons ) != 0u )
        {
            return make_status( Errc::Invalid, "biocore active_compartments must be a valid multiple of active_neurons" );
        }
        if ( cfg.active_synapses > bion::kMaxSynapsesPool || cfg.min_axonal_delay_ticks == 0u )
        {
            return make_status( Errc::Invalid, "biocore synapse count or axonal delay invalid" );
        }

        const uint16_t comps_per_n = static_cast<uint16_t>( cfg.active_compartments / cfg.active_neurons );
        if ( cfg.min_axonal_delay_ticks > kMaxSynapseDelayTicks - kSynapseDelaySpreadTicks )
        {
            return make_status( Errc::Invalid, "biocore min_axonal_delay_ticks exceeds the uint16 synapse delay range" );
        }
        const uint32_t ring_depth = compute_delay_ring_depth(
            ring_max_axonal_delay_ticks( cfg.min_axonal_delay_ticks ), cfg.min_axonal_delay_ticks );
        const uint32_t max_delay_ticks = actual_max_axonal_delay_ticks( cfg.min_axonal_delay_ticks );
        if ( ring_depth == 0u || ring_depth < max_delay_ticks + cfg.min_axonal_delay_ticks )
        {
            return make_status( Errc::Invalid, "biocore axonal delay too large for the delay ring" );
        }
        const BucketSpec bucket{ cfg.active_neurons, comps_per_n };
        const LayoutBudgetResult budget = compute_l2_budget( &bucket, 1u, cfg.active_synapses, ring_depth );
        if ( !budget.within_l2_budget )
        {
            return make_status( Errc::Invalid, "biocore topology exceeds 768 KiB L2 hot budget" );
        }
        RetinaGeometry retina_geo{};
        const Status retina_st = make_retina_geometry(
            cfg.retina_width, cfg.retina_height, cfg.retina_stride_bytes, cfg.active_neurons, retina_geo );
        if ( !retina_st.ok() )
        {
            return retina_st;
        }

        static_assert( std::is_move_assignable_v<CpuNeonFp64Backend> );
        CpuNeonFp64Backend tmp{};
        tmp.active_neurons_ = cfg.active_neurons;
        tmp.comps_per_neuron_ = comps_per_n;
        tmp.active_compartments_ = cfg.active_compartments;
        tmp.active_synapses_ = cfg.active_synapses;
        tmp.min_axonal_delay_ticks_ = cfg.min_axonal_delay_ticks;
        tmp.delay_ring_depth_ = ring_depth;
        tmp.delay_ring_cursor_ = 0u;
        tmp.w_hot_bytes_ = budget.w_hot_bytes;
        tmp.retina_geo_ = retina_geo;
        tmp.tick_count_ = 0uLL;
        tmp.last_dt_ms_ = 0.05;
        tmp.last_fused_k_ = std::min<uint32_t>( 10u, tmp.min_axonal_delay_ticks_ );

        try
        {
            tmp.assign_arenas();
            tmp.init_topology_and_pools();
            tmp.build_post_synaptic_csr();
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "biocore CPU init: arena allocation failed" );
        }
        tmp.curator_ = curator_;
        tmp.initialized_ = true;
        tmp.init_generation_ = init_generation_ + 1uLL;
        *this = std::move( tmp );
        return {};
    }

    void CpuNeonFp64Backend::assign_arenas()
    {
        parent_local_.assign( active_compartments_, -1 );
        cm_.assign( active_compartments_, kCapUfCm2 );
        g_axial_.assign( active_compartments_, kAxialConductance );
        v_m_.assign( active_compartments_, kRestVmMv );
        gates_.assign( active_compartments_, HhGates{} );
        ion_pools_.assign( active_compartments_, IonMolarPool{} );
        inv_comp_flags_.assign( active_compartments_, 0u );
        v_m_prev_tick_.assign( active_compartments_, kRestVmMv );
        comp_i_syn_.assign( active_compartments_, 0.0 );
        comp_g_tot_.assign( active_compartments_, 0.0 );
        comp_i_drive_.assign( active_compartments_, 0.0 );
        hines_diag_.assign( comps_per_neuron_, 0.0 );
        hines_rhs_.assign( comps_per_neuron_, 0.0 );
        hines_upper_.assign( comps_per_neuron_, 0.0 );

        neuron_ext_current_.assign( active_neurons_, 0.0 );
        retina_current_.assign( active_neurons_, 0.0f );
        neuron_prev_v_.assign( active_neurons_, kRestVmMv );
        post_trace_.assign( active_neurons_, 0.0 );
        firing_rate_ema_.assign( active_neurons_, 0.0 );
        last_step_neuron_spikes_.assign( active_neurons_, 0u );
        homeo_scale_.assign( active_neurons_, 1.0 );

        syn_pre_neuron_.assign( active_synapses_, 0u );
        syn_post_comp_.assign( active_synapses_, 0u );
        syn_delay_ticks_.assign( active_synapses_, min_axonal_delay_ticks_ );
        syn_type_.assign( active_synapses_, 0u );
        prune_streak_.assign( active_synapses_, 0u );
        w_init_.assign( active_synapses_, 0.5 );
        w_curr_.assign( active_synapses_, 0.5 );
        w_late_.assign( active_synapses_, 0.5 );
        e_ij_.assign( active_synapses_, 0.0 );
        pre_trace_.assign( active_synapses_, 0.0 );

        d_ring_.assign( static_cast<size_t>( delay_ring_depth_ ) * 6u, 0uLL );
        mod_table_256nt_.assign( kModTableEntries, 1.0 );
        grn_matrix_.assign( static_cast<size_t>( kGrnGeneCount ) * static_cast<size_t>( active_neurons_ ), 0.5 );
        grn_flags_ = grn_invariant_flags( grn_matrix_.data(), grn_matrix_.size() );
    }

    void CpuNeonFp64Backend::init_topology_and_pools() noexcept
    {
        active_mask_.fill( 0uLL );
        syn_active_.fill( 0uLL );
        syn_structural_lock_.fill( 0uLL );
        m_total_ref_mol_.fill( 0.0 );

        for ( uint16_t n = 0u; n < active_neurons_; ++n )
        {
            set_bit( active_mask_.data(), n );
            for ( uint16_t lc = 0u; lc < comps_per_neuron_; ++lc )
            {
                const size_t c = ( static_cast<size_t>( n ) * comps_per_neuron_ ) + lc;
                parent_local_[c] = static_cast<int32_t>( lc ) - 1;
                g_axial_[c] = ( lc == 0u ) ? 0.0 : kAxialConductance;
                for ( uint32_t ion = 0u; ion < kIonCount; ++ion )
                {
                    ion_pools_[c].intra_mol[ion] = kRestIntraMol[ion];
                    ion_pools_[c].extra_mol[ion] = kRestExtraMol[ion];
                    m_total_ref_mol_[ion] += kRestIntraMol[ion] + kRestExtraMol[ion];
                }
            }
        }

        for ( uint16_t s = 0u; s < active_synapses_; ++s )
        {
            set_bit( syn_active_.data(), s );
            const uint16_t pre = static_cast<uint16_t>( s % active_neurons_ );
            const uint16_t post_n = static_cast<uint16_t>( ( pre + 1u + ( s / active_neurons_ ) ) % active_neurons_ );
            const uint16_t post_lc =
                static_cast<uint16_t>( ( comps_per_neuron_ > 1u ) ? ( 1u + ( s % ( comps_per_neuron_ - 1u ) ) ) : 0u );
            syn_pre_neuron_[s] = pre;
            syn_post_comp_[s] = static_cast<uint16_t>( ( post_n * comps_per_neuron_ ) + post_lc );
            syn_delay_ticks_[s] = static_cast<uint16_t>( min_axonal_delay_ticks_ + ( s % 4u ) );
            const SynType type = ( ( s % 5u ) == 4u ) ? SynType::kD2 : SynType::kD1;
            syn_type_[s] = syn_type_byte( type );
            const double weight = canonical_synapse_init_weight( s );
            w_init_[s] = weight;
            w_curr_[s] = weight;
            w_late_[s] = weight;
            if ( touches_motor_slice( pre, syn_post_comp_[s], comps_per_neuron_, active_neurons_ ) )
            {
                set_bit( syn_structural_lock_.data(), s );
            }
        }
    }

    void CpuNeonFp64Backend::build_post_synaptic_csr()
    {
        post_syn_row_ptr_.assign( static_cast<size_t>( active_neurons_ ) + 1u, 0u );
        for ( uint16_t s = 0u; s < active_synapses_; ++s )
        {
            const uint16_t post_n = static_cast<uint16_t>( syn_post_comp_[s] / comps_per_neuron_ );
            ++post_syn_row_ptr_[static_cast<size_t>( post_n ) + 1u];
        }
        std::partial_sum( post_syn_row_ptr_.begin(), post_syn_row_ptr_.end(), post_syn_row_ptr_.begin() );
        post_syn_indices_.assign( active_synapses_, 0u );
        std::vector<uint32_t> write_pos = post_syn_row_ptr_;
        for ( uint16_t s = 0u; s < active_synapses_; ++s )
        {
            const uint16_t post_n = static_cast<uint16_t>( syn_post_comp_[s] / comps_per_neuron_ );
            const uint32_t slot = write_pos[post_n]++;
            post_syn_indices_[slot] = s;
        }
    }

    Status CpuNeonFp64Backend::run_canary() noexcept
    {
        const double b0 = bernoulli_fp64( 0.0 );
        const double b_neg = bernoulli_fp64( -50.0 );
        const double b_pos = bernoulli_fp64( 800.0 );
        const double eq_flux = sg_flux_fp64( 1.0, 1.0, std::exp( 1.0 ), 1.0 );
        if ( std::fabs( b0 - 1.0 ) > 1.0e-15 || std::fabs( b_neg - 50.0 ) > 1.0e-12 || b_pos != 0.0 ||
             std::fabs( eq_flux ) > 1.0e-14 )
        {
            return make_status( Errc::Failed, "biocore CPU FP64 numerical canary failed" );
        }
        return {};
    }

    Status CpuNeonFp64Backend::set_synaptic_decay_tau_ms( const double tau_ms ) noexcept
    {
        if ( !std::isfinite( tau_ms ) || tau_ms < 0.0 )
        {
            return make_status( Errc::Invalid, "biocore invalid tau_syn_ms" );
        }
        tau_syn_ms_ = ( tau_ms == 0.0 ) ? 0.0 : tau_ms;
        return {};
    }

    Status CpuNeonFp64Backend::set_axial_conductance( const double g_axial ) noexcept
    {
        if ( !initialized_ )
        {
            return make_status( Errc::Invalid, "biocore CPU backend not initialized" );
        }
        if ( !std::isfinite( g_axial ) || g_axial <= 0.0 )
        {
            return make_status( Errc::Invalid, "biocore invalid g_axial" );
        }
        g_axial_scalar_ = g_axial;
        for ( uint16_t n = 0u; n < active_neurons_; ++n )
        {
            const size_t base = static_cast<size_t>( n ) * comps_per_neuron_;
            for ( uint16_t lc = 1u; lc < comps_per_neuron_; ++lc )
            {
                g_axial_[base + lc] = g_axial;
            }
        }
        return {};
    }

    Status CpuNeonFp64Backend::apply_variant_c_synapse_profile() noexcept
    {
        const Status gst = set_axial_conductance( kVariantCAxialConductance );
        if ( !gst.ok() )
        {
            return gst;
        }
        return set_synaptic_decay_tau_ms( kVariantCTauSynMs );
    }

    void CpuNeonFp64Backend::apply_synaptic_inputs_and_stdp( const FastStepConfig& cfg ) noexcept
    {
        if ( tau_syn_ms_ == 0.0 )
        {
            std::fill( comp_i_syn_.begin(), comp_i_syn_.end(), 0.0 );
        }
        else
        {
            const double decay = std::exp( -cfg.dt_ms / tau_syn_ms_ );
            for ( double& current : comp_i_syn_ )
            {
                current *= decay;
            }
        }
        const uint32_t ring_mask = delay_ring_depth_ - 1u;

        for ( uint16_t s = 0u; s < active_synapses_; ++s )
        {
            if ( !is_bit_set( syn_active_.data(), s ) )
            {
                continue;
            }
            pre_trace_[s] *= kStdpDecayPre;
            e_ij_[s] *= kEligibilityDecay;

            const uint32_t read_slot = ( delay_ring_cursor_ - syn_delay_ticks_[s] ) & ring_mask;
            if ( read_delay_ring_bit( d_ring_, read_slot, syn_pre_neuron_[s] ) )
            {
                const double sign = ( syn_type_[s] == 0u ) ? 1.0 : -1.0;
                const uint16_t post_comp = syn_post_comp_[s];
                const uint16_t post_n = static_cast<uint16_t>( post_comp / comps_per_neuron_ );
                comp_i_syn_[post_comp] += sign * w_curr_[s] * kSynapticCurrentScaleNa * homeo_scale_[post_n];
                pre_trace_[s] += 1.0;

                if ( cfg.da_stdp_gate != 0u )
                {
                    // Anti-causal (post-before-pre) LTD eligibility update.
                    e_ij_[s] -= kStdpLtdGain * post_trace_[post_n];
                }
            }
        }
    }

    void CpuNeonFp64Backend::apply_post_spike_ltp( const uint16_t post_neuron, const uint8_t da_stdp_gate ) noexcept
    {
        if ( da_stdp_gate == 0u )
        {
            return;
        }
        const uint32_t begin = post_syn_row_ptr_[post_neuron];
        const uint32_t end = post_syn_row_ptr_[static_cast<size_t>( post_neuron ) + 1u];
        for ( uint32_t idx = begin; idx < end; ++idx )
        {
            const uint16_t s = post_syn_indices_[idx];
            if ( is_bit_set( syn_active_.data(), s ) )
            {
                // Causal (pre-before-post) LTP eligibility update.
                e_ij_[s] += kStdpLtpGain * pre_trace_[s];
            }
        }
    }

    void CpuNeonFp64Backend::apply_homeostatic_pumps( const size_t comp_idx, const double dt_ms ) noexcept
    {
        const double v_dimless = v_m_[comp_idx] / kThermalVoltageMv;
        IonMolarPool& pool = ion_pools_[comp_idx];

        // Passive Na+ leak: Scharfetter-Gummel electrodiffusion down the electrochemical gradient.
        const double na_leak = sg_flux_fp64( v_dimless, pool.intra_mol[kIonNa], pool.extra_mol[kIonNa], kSgPassiveNaPerm );
        apply_conservative_ion_flux( pool, kIonNa, dt_ms * na_leak );

        // Na+/K+ ATPase, driven by the intracellular Na+ load; it never runs backwards. Fluxes use the pre-pump levels.
        const double na_load = std::max( pool.intra_mol[kIonNa] - kRestIntraMol[kIonNa], 0.0 );
        const double pump_cycles = dt_ms * ( kNaKPumpRatePerMs / kNaPerPumpCycle ) * na_load;
        const double k_buffer = dt_ms * kKBufferRatePerMs * ( kRestIntraMol[kIonK] - pool.intra_mol[kIonK] );
        const double ca_restore = dt_ms * kCaExtrusionRatePerMs * ( kRestIntraMol[kIonCa] - pool.intra_mol[kIonCa] );
        const double cl_restore = dt_ms * kClRestoreRatePerMs * ( kRestIntraMol[kIonCl] - pool.intra_mol[kIonCl] );
        apply_conservative_ion_flux( pool, kIonNa, -( kNaPerPumpCycle * pump_cycles ) );
        apply_conservative_ion_flux( pool, kIonK, ( kKPerPumpCycle * pump_cycles ) + k_buffer );
        apply_conservative_ion_flux( pool, kIonCa, ca_restore );
        apply_conservative_ion_flux( pool, kIonCl, cl_restore );
    }

    void CpuNeonFp64Backend::apply_da_stdp_pass( const float da_delta,
                                                 const uint8_t da_stdp_gate,
                                                 BioInvariantTelemetry& tel ) noexcept
    {
        const double raw_rpe = static_cast<double>( da_delta );
        if ( da_stdp_gate == 0u || !std::isfinite( raw_rpe ) )
        {
            return;
        }
        ++slow_stdp_pass_count_;
        const double rpe = std::clamp( raw_rpe, -kDaDeltaClampAbs, kDaDeltaClampAbs );
        const bool consume_elig = ( rpe != 0.0 );
        for ( uint16_t s = 0u; s < active_synapses_; ++s )
        {
            if ( !is_bit_set( syn_active_.data(), s ) )
            {
                continue;
            }
            tel.flags |= weight_invariant_flags( w_curr_[s] ) | weight_invariant_flags( w_late_[s] );
            w_curr_[s] = da_apply( w_curr_[s], e_ij_[s], rpe, kDaStdpLearnRate, kWeightMin, kWeightMax, da_stdp_gate,
                                   syn_type_from_byte( syn_type_[s] ) );
            w_late_[s] = ( 0.999 * w_late_[s] ) + ( 0.001 * w_curr_[s] );
            // Intentional divergence from Mali biocore_slow_stdp (kernels/biocore_step.cl:1035), which still
            // zeroes e_ij unconditionally when da_stdp_gate != 0 even at da_delta == 0. CPU preserves e_ij
            // until a non-zero RPE arrives (PR-FIX-06c, H16); w_late smoothing stays unconditional.
            if ( consume_elig )
            {
                e_ij_[s] = 0.0;
            }
            tel.flags |= weight_invariant_flags( w_curr_[s] ) | weight_invariant_flags( w_late_[s] );
        }
    }

    void CpuNeonFp64Backend::update_neuromodulators( const double dt_ms, const uint32_t tick_spikes ) noexcept
    {
        const double dt_s = dt_ms * 1.0e-3;
        const double activity = static_cast<double>( tick_spikes ) / static_cast<double>( active_neurons_ );
        mods_.da = std::clamp( mods_.da + ( dt_s * ( 0.5 - mods_.da ) * 0.2 ), 0.0, 1.0 );
        mods_.ne = std::clamp( mods_.ne + ( dt_s * ( ( 0.4 + activity ) - mods_.ne ) * 0.5 ), 0.0, 1.0 );
        mods_.sht = std::clamp( mods_.sht + ( dt_s * ( 0.5 - mods_.sht ) * 0.1 ), 0.0, 1.0 );
        mods_.ach = std::clamp( mods_.ach + ( dt_s * ( ( 0.35 + ( 0.5 * activity ) ) - mods_.ach ) * 0.3 ), 0.0, 1.0 );
        mods_.adenosine = std::clamp( mods_.adenosine + ( dt_s * ( 1.0e-4 + ( 1.0e-3 * activity ) ) ), 0.0, 1.0 );
    }

    void CpuNeonFp64Backend::step_single_tick( const FastStepConfig& cfg, uint32_t& tick_spikes, uint8_t& nan_flag ) noexcept
    {
        apply_synaptic_inputs_and_stdp( cfg );

        const uint32_t ring_mask = delay_ring_depth_ - 1u;
        const uint32_t write_slot = delay_ring_cursor_ & ring_mask;
        const size_t ring_base = static_cast<size_t>( write_slot ) * 6u;
        std::fill_n( d_ring_.begin() + static_cast<std::ptrdiff_t>( ring_base ), 6u, 0uLL );

        const double scale = -( cfg.dt_ms * kFaradayScale );
        for ( uint16_t n = 0u; n < active_neurons_; ++n )
        {
            if ( !is_bit_set( active_mask_.data(), n ) )
            {
                continue;
            }
            const size_t base = static_cast<size_t>( n ) * comps_per_neuron_;
            const HhCurrentResult hh = step_hh_gates_and_currents(
                gates_[base], v_m_[base], cfg.dt_ms, neuron_ext_current_[n] + comp_i_syn_[base] );
            comp_g_tot_[base] = hh.g_total_ms_cm2;
            comp_i_drive_[base] = hh.i_drive_ua_cm2;
            apply_conservative_ion_flux( ion_pools_[base], kIonNa, scale * hh.i_na_ua_cm2 );
            apply_conservative_ion_flux( ion_pools_[base], kIonK, scale * hh.i_k_ua_cm2 );
            apply_conservative_ion_flux( ion_pools_[base], kIonCa, 0.5 * scale * hh.i_ca_ua_cm2 );
            apply_conservative_ion_flux( ion_pools_[base], kIonCl, -scale * hh.i_cl_ua_cm2 );
            apply_homeostatic_pumps( base, cfg.dt_ms );

            for ( uint16_t lc = 1u; lc < comps_per_neuron_; ++lc )
            {
                const size_t c = base + lc;
                constexpr double g_dend_leak = 0.3;
                constexpr double e_dend_leak = -54.387;
                comp_g_tot_[c] = g_dend_leak;
                comp_i_drive_[c] = ( g_dend_leak * e_dend_leak ) + comp_i_syn_[c];
                apply_conservative_ion_flux( ion_pools_[c], kIonCl, -scale * g_dend_leak * ( v_m_[c] - e_dend_leak ) );
                apply_homeostatic_pumps( c, cfg.dt_ms );
            }

            const bool hines_ok = solve_hines_cn_tree( comps_per_neuron_,
                                                       parent_local_.data() + base,
                                                       cm_.data() + base,
                                                       g_axial_.data() + base,
                                                       comp_g_tot_.data() + base,
                                                       comp_i_drive_.data() + base,
                                                       cfg.dt_ms,
                                                       v_m_.data() + base,
                                                       hines_diag_.data(),
                                                       hines_rhs_.data(),
                                                       hines_upper_.data() );
            if ( !hines_ok || !all_compartments_finite( v_m_.data() + base, comps_per_neuron_ ) )
            {
                inv_comp_flags_[base] |= kInvNonFinite;
                nan_flag = 1u;
                return;
            }
            const double v_soma = v_m_[base];
            post_trace_[n] *= kStdpDecayPost;
            firing_rate_ema_[n] *= kFiringRateDecay;
            if ( neuron_prev_v_[n] < kSpikeThresholdMv && v_soma >= kSpikeThresholdMv )
            {
                set_delay_ring_bit( d_ring_, write_slot, n );
                post_trace_[n] += 1.0;
                firing_rate_ema_[n] = std::min( firing_rate_ema_[n] + 0.01, 1.0 );
                apply_post_spike_ltp( n, cfg.da_stdp_gate );
                ++last_step_neuron_spikes_[n];
                ++tick_spikes;
            }
            neuron_prev_v_[n] = v_soma;
        }

        delay_ring_cursor_ = ( delay_ring_cursor_ + 1u ) & ring_mask;
        ++tick_count_;
    }

    Status CpuNeonFp64Backend::add_retina_currents( const int retina_y8_dma_fd, const int retina_release_fence_fd ) noexcept
    {
        if ( retina_y8_dma_fd < 0 )
        {
            if ( retina_release_fence_fd >= 0 )
            {
                return make_status( Errc::Invalid, "biocore retina release fence given without a Y8 dma-buf" );
            }
            return {};
        }
        if ( !retina_geo_.enabled )
        {
            return make_status( Errc::Invalid, "biocore retina dma-buf given but retina input is disabled" );
        }
        const Status fence_st = wait_sync_fence( retina_release_fence_fd, kRetinaFenceTimeoutMs );
        if ( !fence_st.ok() )
        {
            return fence_st;
        }
        const Status read_st =
            read_retina_currents_mapped( retina_y8_dma_fd, retina_geo_, active_neurons_, retina_current_.data() );
        if ( !read_st.ok() )
        {
            return read_st;
        }
        // Double add; the Mali biocore_retina_y8_inject kernel performs the same add in DD on the float2 (hi, lo) current.
        for ( uint32_t n = 0u; n < active_neurons_; ++n )
        {
            neuron_ext_current_[n] += static_cast<double>( retina_current_[n] );
        }
        const auto bad = []( const double v ) { return !std::isfinite( v ); };
        if ( std::any_of( neuron_ext_current_.begin(), neuron_ext_current_.end(), bad ) )
        {
            return make_status( Errc::Invalid, "biocore retina current overflows" );
        }
        return {};
    }

    Status CpuNeonFp64Backend::prepare_ext_currents( const SensorySpikeBatch& spikes,
                                                     const int retina_y8_dma_fd,
                                                     const int retina_release_fence_fd ) noexcept
    {
        std::fill( neuron_ext_current_.begin(), neuron_ext_current_.end(), 0.0 );
        for ( size_t i = 0u; i < spikes.neuron_count; ++i )
        {
            neuron_ext_current_[spikes.neuron_indices[i]] += static_cast<double>( spikes.input_currents_na[i] );
        }
        // The Mali kernel reads the sums as float: reject what either side cannot represent.
        const auto bad_sum = []( const double s ) { return !std::isfinite( s ) || !std::isfinite( static_cast<float>( s ) ); };
        if ( std::any_of( neuron_ext_current_.begin(), neuron_ext_current_.end(), bad_sum ) )
        {
            std::fill( neuron_ext_current_.begin(), neuron_ext_current_.end(), 0.0 );
            return make_status( Errc::Invalid, "biocore accumulated sensory current overflows" );
        }
        const Status retina_st = add_retina_currents( retina_y8_dma_fd, retina_release_fence_fd );
        if ( !retina_st.ok() )
        {
            std::fill( neuron_ext_current_.begin(), neuron_ext_current_.end(), 0.0 );
            return retina_st;
        }
        return {};
    }

    namespace
    {
        uint32_t scan_ion_pool_invariants( const IonMolarPool& pool, float& min_ion ) noexcept
        {
            uint32_t flags = 0u;
            for ( uint32_t ion = 0u; ion < kIonCount; ++ion )
            {
                const double in_m = pool.intra_mol[ion];
                const double ex_m = pool.extra_mol[ion];
                flags |= ion_invariant_flags( ion, in_m ) | ion_invariant_flags( ion, ex_m ) |
                         ion_floor_invariant_flags( in_m ) | ion_floor_invariant_flags( ex_m );
                if ( std::isfinite( in_m ) )
                {
                    const float clamped = ( in_m <= 0.0 ) ? 0.0f : static_cast<float>( in_m );
                    min_ion = std::min( min_ion, clamped );
                }
                if ( std::isfinite( ex_m ) )
                {
                    const float clamped = ( ex_m <= 0.0 ) ? 0.0f : static_cast<float>( ex_m );
                    min_ion = std::min( min_ion, clamped );
                }
            }
            return flags;
        }
    }  // namespace

    // Window edges, bits OR-ed into inv_comp_flags_ and tel.flags. Entry: every soma's HH gates (rush_larsen clamps
    // every later value to [0, 1], so later ticks cannot raise GateRange). Exit: both ion pools of every compartment.
    void CpuNeonFp64Backend::scan_edge_invariants( BioInvariantTelemetry& tel, const bool window_exit ) noexcept
    {
        float min_ion = tel.min_ion_conc;
        for ( size_t c = 0u; c < active_compartments_; ++c )
        {
            uint32_t local = 0u;
            if ( window_exit )
            {
                local = scan_ion_pool_invariants( ion_pools_[c], min_ion );
            }
            if ( !window_exit && ( c % comps_per_neuron_ == 0u ) )  // HH gates live on the soma compartment (lc == 0) only
            {
                const HhGates& g = gates_[c];
                local |= gate_invariant_flags( g.m ) | gate_invariant_flags( g.h ) | gate_invariant_flags( g.n );
            }
            inv_comp_flags_[c] |= local;
            tel.flags |= local;
        }
        tel.min_ion_conc = min_ion;
    }

    // After every tick: V_m of every compartment (VmBound / NonFinite) and the running max of the finite |V_m|.
    void CpuNeonFp64Backend::scan_vm_invariants( BioInvariantTelemetry& tel, const double dt_ms ) noexcept
    {
        float max_abs = tel.max_abs_vm;
        float max_dv = tel.max_abs_dv_dt;
        for ( size_t c = 0u; c < active_compartments_; ++c )
        {
            const double v = v_m_[c];
            uint32_t local = vm_invariant_flags( v );
            const float abs_v = static_cast<float>( std::fabs( v ) );
            max_abs = ( std::isfinite( v ) && abs_v > max_abs ) ? abs_v : max_abs;
            const uint16_t neuron_idx = static_cast<uint16_t>( c / comps_per_neuron_ );
            if ( is_bit_set( active_mask_.data(), neuron_idx ) )
            {
                const double dv_dt = ( v - v_m_prev_tick_[c] ) / dt_ms;
                local |= dv_dt_invariant_flags( dv_dt );
                const float abs_dv = static_cast<float>( std::fabs( dv_dt ) );
                max_dv = ( std::isfinite( dv_dt ) && abs_dv > max_dv ) ? abs_dv : max_dv;
            }
            inv_comp_flags_[c] |= local;
            tel.flags |= local;
        }
        tel.max_abs_vm = max_abs;
        tel.max_abs_dv_dt = max_dv;
    }

    // Mirrors the Mali kernel's window scan: the soma gates on entry, V_m after every tick and the ion pools after the
    // last tick only. A tick whose Hines solve fails (or yields NaN/Inf) marks that neuron's soma non-finite (the
    // kernel's fault rule) and fails closed before the poisoned state is scanned; a non-finite entry gate also fails
    // closed, after that first tick (so both backends count the same compartments).
    Status CpuNeonFp64Backend::run_fused_ticks( const FastStepConfig& cfg, BioInvariantTelemetry& tel, uint32_t& total_spikes ) noexcept
    {
        std::fill( inv_comp_flags_.begin(), inv_comp_flags_.end(), 0u );
        std::fill( last_step_neuron_spikes_.begin(), last_step_neuron_spikes_.end(), 0u );
        scan_edge_invariants( tel, false );
        for ( uint32_t k = 0u; k < cfg.fused_k; ++k )
        {
            std::copy_n( v_m_.data(), active_compartments_, v_m_prev_tick_.data() );
            uint32_t tick_spikes = 0u;
            uint8_t nan_flag = 0u;
            step_single_tick( cfg, tick_spikes, nan_flag );
            if ( nan_flag != 0u )
            {
                tel.flags |= kInvNonFinite;
                return make_status( Errc::Failed, "biocore NaN/Inf or Hines solver fault during step_fused" );
            }
            scan_vm_invariants( tel, cfg.dt_ms );
            if ( k + 1u == cfg.fused_k )
            {
                scan_edge_invariants( tel, true );
            }
            if ( ( tel.flags & kInvNonFinite ) != 0u )
            {
                return make_status( Errc::Failed, "biocore non-finite state during step_fused" );
            }
            total_spikes += tick_spikes;
            update_neuromodulators( cfg.dt_ms, tick_spikes );
        }
        return {};
    }

    // After a clean fused window: the optional DA-STDP pass, the low-frequency GRN loop (one regulated slow tick per
    // kGrnSlowTickPeriodTicks fast ticks crossed) and the ion conservation drift; folds the GRN / drift flags into tel.
    double CpuNeonFp64Backend::run_window_slow_passes( const FastStepConfig& cfg,
                                                       const uint64_t tick_before,
                                                       BioInvariantTelemetry& tel ) noexcept
    {
        if ( cfg.run_slow_stdp != 0u )
        {
            apply_da_stdp_pass( cfg.da_delta, cfg.da_stdp_gate, tel );
        }
        const uint64_t slow_ticks = ( tick_count_ / kGrnSlowTickPeriodTicks ) - ( tick_before / kGrnSlowTickPeriodTicks );
        if ( slow_ticks != 0uLL )
        {
            const double slow_dt_s = static_cast<double>( slow_ticks * kGrnSlowTickPeriodTicks ) * cfg.dt_ms * 1.0e-3;
            grn68_slow_tick_matrix( grn_matrix_.data(), active_neurons_, slow_dt_s, mods_ );
            grn68_compute_homeo_scale_per_neuron( grn_matrix_.data(), active_neurons_, homeo_scale_.data() );
            grn_flags_ = grn_invariant_flags( grn_matrix_.data(), grn_matrix_.size() );
        }
        tel.flags |= grn_flags_;
        const double ion_drift = compute_ion_drift_max( ion_pools_.data(), active_compartments_, m_total_ref_mol_.data() );
        tel.flags |= std::isfinite( ion_drift ) ? 0u : kInvNonFinite;
        return ion_drift;
    }

    Status CpuNeonFp64Backend::step_fused( const FastStepConfig& cfg,
                                           const SensorySpikeBatch& spikes,
                                           const int retina_y8_dma_fd,
                                           const int retina_release_fence_fd,
                                           FastStepMetrics& out ) noexcept
    {
        if ( !initialized_ )
        {
            return make_status( Errc::Invalid, "biocore CPU backend not initialized" );
        }
        if ( !std::isfinite( cfg.dt_ms ) || cfg.dt_ms <= 0.0 || cfg.fused_k == 0u || cfg.fused_k > min_axonal_delay_ticks_ )
        {
            return make_status( Errc::Invalid, "biocore invalid dt_ms or fused_k > min_axonal_delay_ticks" );
        }
        if ( delay_ring_depth_ < actual_max_axonal_delay_ticks( min_axonal_delay_ticks_ ) + cfg.fused_k )
        {
            return make_status( Errc::Invalid, "biocore delay ring shallower than max delay + fused_k" );
        }

        const Status in_st = validate_step_inputs( cfg, spikes, active_neurons_ );
        if ( !in_st.ok() )
        {
            return in_st;
        }

        const auto t0 = std::chrono::steady_clock::now();
        const Status ext_st = prepare_ext_currents( spikes, retina_y8_dma_fd, retina_release_fence_fd );
        if ( !ext_st.ok() )
        {
            return ext_st;
        }

        // Error path: tick_count_, delay_ring_cursor_, mods_ and `out` stay as they were; last_telemetry_ is populated.
        const uint64_t tick_before = tick_count_;
        const uint64_t slow_passes_before = slow_stdp_pass_count_;
        const uint32_t cursor_before = delay_ring_cursor_;
        const NeuromodulatorState mods_before = mods_;
        BioInvariantTelemetry tel{};
        tel.flags = grn_flags_;
        uint32_t total_spikes = 0u;
        const Status run_st = run_fused_ticks( cfg, tel, total_spikes );
        const double ion_drift = ( run_st.ok() && ( tel.flags & kInvNonFinite ) == 0u )
                                     ? run_window_slow_passes( cfg, tick_before, tel )
                                     : std::numeric_limits<double>::quiet_NaN();
        tally_faulted_compartments( tel );
        // An aborted window has no defined V_m / dV_m/dt maximum (CPU stops at faulting neuron, GPU does not).
        if ( ( tel.flags & kInvNonFinite ) != 0u )
        {
            tel.max_abs_vm = 0.0f;
            tel.max_abs_dv_dt = 0.0f;
        }
        last_telemetry_ = tel;
        if ( !run_st.ok() || ( tel.flags & kInvNonFinite ) != 0u )
        {
            tick_count_ = tick_before;
            slow_stdp_pass_count_ = slow_passes_before;
            delay_ring_cursor_ = cursor_before;
            mods_ = mods_before;
            std::fill( last_step_neuron_spikes_.begin(), last_step_neuron_spikes_.end(), 0u );
            initialized_ = false;
            return run_st.ok() ? make_status( Errc::Failed, "biocore non-finite GRN / ion conservation total during step_fused" )
                               : run_st;
        }

        last_dt_ms_ = cfg.dt_ms;
        last_fused_k_ = cfg.fused_k;

        const auto t1 = std::chrono::steady_clock::now();
        const double elapsed_ms = std::chrono::duration<double, std::milli>( t1 - t0 ).count();
        FastStepMetrics metrics{};
        metrics.ion_drift_max = ion_drift;
        metrics.wall_time_ms = static_cast<float>( elapsed_ms );
        metrics.spike_count = total_spikes;
        metrics.w_hot_bytes = w_hot_bytes_;
        metrics.nan_inf_detected = 0u;
        out = metrics;
        return {};
    }

    void CpuNeonFp64Backend::tally_faulted_compartments( BioInvariantTelemetry& tel ) const noexcept
    {
        uint32_t fault_cnt = 0u;
        uint32_t first_comp = kNoFaultCompartment;
        for ( size_t c = 0u; c < inv_comp_flags_.size(); ++c )
        {
            if ( inv_comp_flags_[c] != 0u )
            {
                ++fault_cnt;
                if ( first_comp == kNoFaultCompartment )
                {
                    first_comp = static_cast<uint32_t>( c );
                }
            }
        }
        tel.fault_count = fault_cnt;
        tel.first_fault_compartment = first_comp;
    }

    Status CpuNeonFp64Backend::pull_dirty_for_sleep( double* const canonical_fp64_out, const std::size_t count ) const noexcept
    {
        if ( !initialized_ || canonical_fp64_out == nullptr || count < active_compartments_ )
        {
            return make_status( Errc::Invalid, "biocore pull_dirty_for_sleep invalid buffer" );
        }
        std::copy_n( v_m_.data(), active_compartments_, canonical_fp64_out );
        return {};
    }

    Status CpuNeonFp64Backend::export_parity_state( BiocoreParityState& out ) const noexcept
    {
        if ( !initialized_ )
        {
            return make_status( Errc::Invalid, "biocore export_parity_state before init" );
        }
        // Build into a local snapshot and publish with one move: on any failure `out` is left untouched.
        BiocoreParityState tmp {};
        try
        {
            const size_t ion_slots = static_cast<size_t>( active_compartments_ ) * kIonCount;
            tmp.ion_intra.assign( ion_slots, 0.0 );
            tmp.ion_extra.assign( ion_slots, 0.0 );
            for ( size_t i = 0u; i < ion_slots; ++i )
            {
                tmp.ion_intra[i] = ion_pools_[i / kIonCount].intra_mol[i % kIonCount];
                tmp.ion_extra[i] = ion_pools_[i / kIonCount].extra_mol[i % kIonCount];
            }
            tmp.w_curr = w_curr_;
            tmp.w_late = w_late_;
            tmp.w_init = w_init_;
            tmp.e_ij = e_ij_;
            tmp.pre_trace = pre_trace_;
            tmp.post_trace = post_trace_;
            tmp.firing_rate_ema = firing_rate_ema_;
            tmp.gate_m.assign( active_neurons_, 0.0 );
            tmp.gate_h.assign( active_neurons_, 0.0 );
            tmp.gate_n.assign( active_neurons_, 0.0 );
            for ( uint16_t n = 0u; n < active_neurons_; ++n )
            {
                const HhGates& g = gates_[static_cast<size_t>( n ) * comps_per_neuron_];
                tmp.gate_m[n] = g.m;
                tmp.gate_h[n] = g.h;
                tmp.gate_n[n] = g.n;
            }
            tmp.d_ring = d_ring_;
            tmp.comp_i_syn = comp_i_syn_;
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "biocore export_parity_state allocation failed" );
        }
        tmp.mods = mods_;
        tmp.delay_ring_cursor = delay_ring_cursor_;
        tmp.comps_per_neuron = comps_per_neuron_;
        out = std::move( tmp );
        return {};
    }

    Status CpuNeonFp64Backend::push_consolidated_topology_sync( const double* const canonical_fp64_in,
                                                                const std::size_t count ) noexcept
    {
        if ( !initialized_ || canonical_fp64_in == nullptr || count < active_compartments_ )
        {
            return make_status( Errc::Invalid, "biocore push_consolidated_topology_sync invalid buffer" );
        }
        for ( std::size_t c = 0u; c < active_compartments_; ++c )
        {
            const double v = canonical_fp64_in[c];
            if ( !std::isfinite( v ) || !std::isfinite( static_cast<float>( v ) ) )
            {
                return make_status( Errc::Invalid, "biocore push_consolidated_topology_sync non-finite input" );
            }
        }
        std::copy_n( canonical_fp64_in, active_compartments_, v_m_.data() );
        sync_prev_soma_v();
        return {};
    }

    void CpuNeonFp64Backend::sync_prev_soma_v() noexcept
    {
        for ( uint16_t n = 0u; n < active_neurons_; ++n )
        {
            neuron_prev_v_[n] = v_m_[static_cast<size_t>( n ) * comps_per_neuron_];
        }
    }

    void CpuNeonFp64Backend::run_sleep_ion_renormalize( double out_delta_mol[kIonCount] ) noexcept
    {
        renormalize_ion_pools_fp64( ion_pools_.data(), active_compartments_, m_total_ref_mol_.data(), out_delta_mol );
    }

    double CpuNeonFp64Backend::compute_live_ion_drift_max() const noexcept
    {
        if ( !initialized_ || ion_pools_.empty() )
        {
            return std::numeric_limits<double>::infinity();
        }
        return compute_ion_drift_max( ion_pools_.data(), active_compartments_, m_total_ref_mol_.data() );
    }

    bool CpuNeonFp64Backend::synapse_active( const std::size_t s ) const noexcept
    {
        return s < active_synapses_ && is_bit_set( syn_active_.data(), static_cast<uint32_t>( s ) );
    }

    bool CpuNeonFp64Backend::motor_slice_locked() const noexcept
    {
        for ( uint16_t s = 0u; s < active_synapses_; ++s )
        {
            const bool touches = touches_motor_slice( syn_pre_neuron_[s], syn_post_comp_[s], comps_per_neuron_, active_neurons_ );
            if ( touches && !is_bit_set( syn_structural_lock_.data(), s ) )
            {
                return false;
            }
        }
        return true;
    }

    Status CpuNeonFp64Backend::apply_sleep_synapse_commit( const uint64_t* const syn_active,
                                                           const double* const w_late,
                                                           const std::size_t n,
                                                           const uint8_t* const prune_streak ) noexcept
    {
        if ( !initialized_ || syn_active == nullptr || w_late == nullptr || n != active_synapses_ )
        {
            return make_status( Errc::Invalid, "biocore sleep commit: bad buffers" );
        }
        for ( uint32_t s = 0u; s < n; ++s )
        {
            const bool changed = is_bit_set( syn_active, s ) != is_bit_set( syn_active_.data(), s );
            const bool weight_ok = std::isfinite( w_late[s] ) && w_late[s] >= 0.0 && w_late[s] <= kWeightMax;
            if ( !weight_ok || ( changed && is_bit_set( syn_structural_lock_.data(), s ) ) )
            {
                return make_status( Errc::Invalid, "biocore sleep commit: locked synapse or bad weight" );
            }
        }
        for ( uint32_t s = 0u; s < n; ++s )
        {
            const bool now = is_bit_set( syn_active, s );
            if ( now == is_bit_set( syn_active_.data(), s ) )
            {
                if ( prune_streak != nullptr && !is_bit_set( syn_structural_lock_.data(), s ) )
                {
                    prune_streak_[s] = prune_streak[s];
                }
                continue;
            }
            syn_active_[s >> 6u] ^= ( 1uLL << ( s & 63u ) );
            w_curr_[s] = now ? w_late[s] : 0.0;
            w_late_[s] = now ? w_late[s] : 0.0;
            e_ij_[s] = 0.0;
            prune_streak_[s] = 0u;
        }
        return {};
    }

    void CpuNeonFp64Backend::debug_perturb_ion( const std::size_t comp, const uint32_t ion, const double delta_mol ) noexcept
    {
        if ( comp < ion_pools_.size() && ion < kIonCount )
        {
            ion_pools_[comp].intra_mol[ion] += delta_mol;
        }
    }

    void CpuNeonFp64Backend::debug_perturb_ion_dd( const std::size_t comp,
                                                   const uint32_t ion,
                                                   const double delta_hi,
                                                   const double delta_lo ) noexcept
    {
        if ( comp < ion_pools_.size() && ion < kIonCount )
        {
            ion_pools_[comp].intra_mol[ion] += delta_hi;
            ion_pools_[comp].intra_mol[ion] += delta_lo;
        }
    }

    void CpuNeonFp64Backend::debug_set_synapse_weight_raw( const std::size_t s, const double w ) noexcept
    {
        if ( s < w_curr_.size() )
        {
            w_curr_[s] = w;
        }
    }

    void CpuNeonFp64Backend::debug_set_gate( const std::size_t neuron, const uint32_t gate_idx, const double value ) noexcept
    {
        const std::size_t soma = neuron * comps_per_neuron_;
        if ( neuron < active_neurons_ && soma < gates_.size() && gate_idx < 3u )
        {
            HhGates& g = gates_[soma];
            g.m = ( gate_idx == 0u ) ? value : g.m;
            g.h = ( gate_idx == 1u ) ? value : g.h;
            g.n = ( gate_idx == 2u ) ? value : g.n;
        }
    }

    void CpuNeonFp64Backend::debug_set_vm( const std::size_t comp, const double v_mv ) noexcept
    {
        if ( comp < v_m_.size() )
        {
            v_m_[comp] = v_mv;
        }
    }

    void CpuNeonFp64Backend::debug_set_grn( const std::size_t idx, const double value ) noexcept
    {
        if ( idx < grn_matrix_.size() )
        {
            grn_matrix_[idx] = value;
            grn68_compute_homeo_scale_per_neuron( grn_matrix_.data(), active_neurons_, homeo_scale_.data() );
            grn_flags_ = grn_invariant_flags( grn_matrix_.data(), grn_matrix_.size() );
        }
    }

    void CpuNeonFp64Backend::debug_set_synapse( const std::size_t s, const double w, const uint8_t prune_streak ) noexcept
    {
        if ( s < active_synapses_ && s < w_late_.size() )
        {
            w_curr_[s] = w;
            w_late_[s] = w;
            prune_streak_[s] = prune_streak;
        }
    }

    double CpuNeonFp64Backend::synapse_weight( const size_t idx ) const noexcept
    {
        return ( idx < w_curr_.size() ) ? w_curr_[idx] : 0.0;
    }

    double CpuNeonFp64Backend::firing_rate_ema( const size_t neuron ) const noexcept
    {
        return ( neuron < firing_rate_ema_.size() ) ? firing_rate_ema_[neuron] : 0.0;
    }

    IonLevels CpuNeonFp64Backend::ion_levels( const uint32_t ion_idx ) const noexcept
    {
        if ( ion_idx >= kIonCount || ion_pools_.empty() )
        {
            return {};
        }
        const double intra0 = ion_pools_.front().intra_mol[ion_idx];
        const double extra0 = ion_pools_.front().extra_mol[ion_idx];
        IonLevels levels{ intra0, intra0, extra0, extra0 };
        for ( const IonMolarPool& pool : ion_pools_ )
        {
            levels.intra_min = std::min( levels.intra_min, pool.intra_mol[ion_idx] );
            levels.intra_max = std::max( levels.intra_max, pool.intra_mol[ion_idx] );
            levels.extra_min = std::min( levels.extra_min, pool.extra_mol[ion_idx] );
            levels.extra_max = std::max( levels.extra_max, pool.extra_mol[ion_idx] );
        }
        return levels;
    }

    StateDigest CpuNeonFp64Backend::compute_state_digest() const noexcept
    {
        uint64_t fnv = kFnvOffsetBasis;
        uint32_t crc = 0u;
        // Every field the next tick reads is hashed, so equal digests mean equal trajectories of the neural state. Left out:
        // per-tick scratch, the CSR index derived from syn_post_comp_, and the config and clock anchor of CuratorVoice (a
        // restore re-anchors the clock on purpose).
        hash_vec( v_m_, fnv, crc );
        hash_vec( gates_, fnv, crc );
        hash_vec( ion_pools_, fnv, crc );
        hash_vec( neuron_prev_v_, fnv, crc );
        hash_vec( w_init_, fnv, crc );
        hash_vec( w_curr_, fnv, crc );
        hash_vec( w_late_, fnv, crc );
        hash_vec( e_ij_, fnv, crc );
        hash_vec( pre_trace_, fnv, crc );
        hash_vec( post_trace_, fnv, crc );
        hash_vec( firing_rate_ema_, fnv, crc );
        hash_vec( homeo_scale_, fnv, crc );

        // Topology.
        hash_vec( parent_local_, fnv, crc );
        hash_vec( cm_, fnv, crc );
        hash_vec( g_axial_, fnv, crc );
        hash_vec( syn_pre_neuron_, fnv, crc );
        hash_vec( syn_post_comp_, fnv, crc );
        hash_vec( syn_delay_ticks_, fnv, crc );
        hash_vec( syn_type_, fnv, crc );
        hash_vec( prune_streak_, fnv, crc );
        hash_pod( active_mask_, fnv, crc );
        hash_pod( syn_active_, fnv, crc );
        hash_pod( syn_structural_lock_, fnv, crc );

        // Delay ring, counters, slow state.
        hash_vec( d_ring_, fnv, crc );
        hash_vec( mod_table_256nt_, fnv, crc );
        hash_vec( grn_matrix_, fnv, crc );
        hash_pod( delay_ring_depth_, fnv, crc );
        hash_pod( delay_ring_cursor_, fnv, crc );
        hash_pod( min_axonal_delay_ticks_, fnv, crc );
        hash_pod( tick_count_, fnv, crc );
        hash_pod( m_total_ref_mol_, fnv, crc );
        hash_pod( mods_, fnv, crc );
        hash_pod( curator_.state(), fnv, crc );
        hash_pod( rng_state_, fnv, crc );
        hash_pod( bg_state_, fnv, crc );
        if ( tau_syn_ms_ > 0.0 )
        {
            hash_pod( tau_syn_ms_, fnv, crc );
            hash_vec( comp_i_syn_, fnv, crc );
        }

        StateDigest digest{};
        digest.fnv1a_64 = fnv;
        digest.crc32c = crc;
        digest.tick_count = tick_count_;
        digest.ion_drift_max = compute_ion_drift_max( ion_pools_.data(), active_compartments_, m_total_ref_mol_.data() );
        digest.soma_v0_mv = v_m_.empty() ? 0.0 : v_m_[0];
        return digest;
    }

    bool CpuNeonFp64Backend::write_bion_sections( const bion::HeaderV15& hdr,
                                                  const bion::BionHorizonContract* const contract,
                                                  std::vector<uint8_t>& out_bytes ) const noexcept
    {
        size_t cur = static_cast<size_t>( hdr.sections[bion::kSecTopologyHines].offset_bytes );
        write_span( out_bytes, cur, active_mask_.data(), active_mask_.size() );
        write_span( out_bytes, cur, syn_active_.data(), syn_active_.size() );
        write_span( out_bytes, cur, syn_structural_lock_.data(), syn_structural_lock_.size() );
        write_span( out_bytes, cur, prune_streak_.data(), prune_streak_.size() );
        write_span( out_bytes, cur, parent_local_.data(), parent_local_.size() );
        write_span( out_bytes, cur, cm_.data(), cm_.size() );
        write_span( out_bytes, cur, g_axial_.data(), g_axial_.size() );
        write_span( out_bytes, cur, syn_pre_neuron_.data(), syn_pre_neuron_.size() );
        write_span( out_bytes, cur, syn_post_comp_.data(), syn_post_comp_.size() );
        write_span( out_bytes, cur, syn_delay_ticks_.data(), syn_delay_ticks_.size() );
        write_span( out_bytes, cur, syn_type_.data(), syn_type_.size() );
        write_span( out_bytes, cur, w_init_.data(), w_init_.size() );

        cur = static_cast<size_t>( hdr.sections[bion::kSecFastState].offset_bytes );
        const bion::FastStateHeader fhdr{ tick_count_, last_dt_ms_, last_fused_k_, delay_ring_depth_, delay_ring_cursor_, 0u };
        write_pod( out_bytes, cur, fhdr );
        write_span( out_bytes, cur, v_m_.data(), v_m_.size() );
        write_span( out_bytes, cur, gates_.data(), gates_.size() );
        write_span( out_bytes, cur, ion_pools_.data(), ion_pools_.size() );
        write_span( out_bytes, cur, w_curr_.data(), w_curr_.size() );
        write_span( out_bytes, cur, w_late_.data(), w_late_.size() );
        write_span( out_bytes, cur, e_ij_.data(), e_ij_.size() );
        write_span( out_bytes, cur, pre_trace_.data(), pre_trace_.size() );
        write_span( out_bytes, cur, post_trace_.data(), post_trace_.size() );
        write_span( out_bytes, cur, d_ring_.data(), d_ring_.size() );

        cur = static_cast<size_t>( hdr.sections[bion::kSecModifiers256Nt].offset_bytes );
        write_span( out_bytes, cur, mod_table_256nt_.data(), mod_table_256nt_.size() );

        cur = static_cast<size_t>( hdr.sections[bion::kSecSlowBioCurator].offset_bytes );
        write_pod( out_bytes, cur, mods_ );
        write_pod( out_bytes, cur, curator_.state() );
        write_pod( out_bytes, cur, rng_state_ );
        write_span( out_bytes, cur, firing_rate_ema_.data(), firing_rate_ema_.size() );
        write_span( out_bytes, cur, homeo_scale_.data(), homeo_scale_.size() );
        write_pod( out_bytes, cur, bg_state_ );
        if ( contract != nullptr )
        {
            bion::serialize_horizon_contract_le( *contract, out_bytes.data() + cur );
        }

        // Section 4 shares one FP64 wire format with grn68 (grn68_serialize_section4).
        cur = static_cast<size_t>( hdr.sections[bion::kSecEpigeneticGrnPool].offset_bytes );
        const size_t expected_grn = grn68_section4_bytes( active_neurons_ );
        const size_t grn_cap = ( cur <= out_bytes.size() ) ? ( out_bytes.size() - cur ) : 0u;
        const size_t written = grn68_serialize_section4( grn_matrix_.data(), active_neurons_, out_bytes.data() + cur, grn_cap );
        return written > 0u && written == expected_grn && written == hdr.sections[bion::kSecEpigeneticGrnPool].length_bytes;
    }

    Status CpuNeonFp64Backend::init_rollback_state( CpuRollbackState& out ) const
    {
        if ( !initialized_ )
        {
            return make_status( Errc::Invalid, "biocore init_rollback_state before init" );
        }
        CpuRollbackState tmp {};
        try
        {
            tmp.v_m.assign( v_m_.size(), 0.0 );
            tmp.gates.assign( gates_.size(), HhGates {} );
            tmp.ion_pools.assign( ion_pools_.size(), IonMolarPool {} );
            tmp.neuron_prev_v.assign( neuron_prev_v_.size(), 0.0 );
            tmp.post_trace.assign( post_trace_.size(), 0.0 );
            tmp.firing_rate_ema.assign( firing_rate_ema_.size(), 0.0 );
            tmp.w_curr.assign( w_curr_.size(), 0.0 );
            tmp.w_late.assign( w_late_.size(), 0.0 );
            tmp.e_ij.assign( e_ij_.size(), 0.0 );
            tmp.pre_trace.assign( pre_trace_.size(), 0.0 );
            tmp.d_ring.assign( d_ring_.size(), 0uLL );
            tmp.grn_matrix.assign( grn_matrix_.size(), 0.0 );
            tmp.comp_i_syn.assign( comp_i_syn_.size(), 0.0 );
            tmp.g_axial.assign( g_axial_.size(), 0.0 );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "biocore init_rollback_state allocation failed" );
        }
        tmp.valid = false;
        out = std::move( tmp );
        return {};
    }

    bool CpuNeonFp64Backend::rollback_sizes_match( const CpuRollbackState& snap ) const noexcept
    {
        const bool comp_ok = ( snap.v_m.size() == v_m_.size() ) && ( snap.gates.size() == gates_.size() ) &&
                             ( snap.ion_pools.size() == ion_pools_.size() ) &&
                             ( snap.comp_i_syn.size() == comp_i_syn_.size() ) &&
                             ( snap.g_axial.size() == g_axial_.size() );
        const bool neuron_ok = ( snap.neuron_prev_v.size() == neuron_prev_v_.size() ) &&
                               ( snap.post_trace.size() == post_trace_.size() ) &&
                               ( snap.firing_rate_ema.size() == firing_rate_ema_.size() );
        const bool syn_ok = ( snap.w_curr.size() == w_curr_.size() ) && ( snap.w_late.size() == w_late_.size() ) &&
                            ( snap.e_ij.size() == e_ij_.size() ) && ( snap.pre_trace.size() == pre_trace_.size() );
        const bool misc_ok = ( snap.d_ring.size() == d_ring_.size() ) &&
                             ( snap.grn_matrix.size() == grn_matrix_.size() );
        return comp_ok && neuron_ok && syn_ok && misc_ok;
    }

    void CpuNeonFp64Backend::capture_rollback_state( CpuRollbackState& out ) const noexcept
    {
        if ( !initialized_ || !rollback_sizes_match( out ) )
        {
            out.valid = false;
            return;
        }
        std::copy_n( v_m_.data(), v_m_.size(), out.v_m.data() );
        std::copy_n( gates_.data(), gates_.size(), out.gates.data() );
        std::copy_n( ion_pools_.data(), ion_pools_.size(), out.ion_pools.data() );
        std::copy_n( neuron_prev_v_.data(), neuron_prev_v_.size(), out.neuron_prev_v.data() );
        std::copy_n( post_trace_.data(), post_trace_.size(), out.post_trace.data() );
        std::copy_n( firing_rate_ema_.data(), firing_rate_ema_.size(), out.firing_rate_ema.data() );
        std::copy_n( w_curr_.data(), w_curr_.size(), out.w_curr.data() );
        std::copy_n( w_late_.data(), w_late_.size(), out.w_late.data() );
        std::copy_n( e_ij_.data(), e_ij_.size(), out.e_ij.data() );
        std::copy_n( pre_trace_.data(), pre_trace_.size(), out.pre_trace.data() );
        std::copy_n( d_ring_.data(), d_ring_.size(), out.d_ring.data() );
        std::copy_n( grn_matrix_.data(), grn_matrix_.size(), out.grn_matrix.data() );
        std::copy_n( comp_i_syn_.data(), comp_i_syn_.size(), out.comp_i_syn.data() );
        std::copy_n( g_axial_.data(), g_axial_.size(), out.g_axial.data() );
        out.mods = mods_;
        out.bg_state = bg_state_;
        out.delay_ring_cursor = delay_ring_cursor_;
        out.grn_flags = grn_flags_;
        out.tick_count = tick_count_;
        out.last_dt_ms = last_dt_ms_;
        out.tau_syn_ms = tau_syn_ms_;
        out.g_axial_scalar = g_axial_scalar_;
        out.last_fused_k = last_fused_k_;
        out.valid = true;
    }

    Status CpuNeonFp64Backend::restore_rollback_state( const CpuRollbackState& snap ) noexcept
    {
        if ( !snap.valid || !rollback_sizes_match( snap ) )
        {
            return make_status( Errc::Failed, "biocore restore_rollback_state: invalid or mismatched snapshot" );
        }
        std::copy_n( snap.v_m.data(), v_m_.size(), v_m_.data() );
        std::copy_n( snap.gates.data(), gates_.size(), gates_.data() );
        std::copy_n( snap.ion_pools.data(), ion_pools_.size(), ion_pools_.data() );
        std::copy_n( snap.neuron_prev_v.data(), neuron_prev_v_.size(), neuron_prev_v_.data() );
        std::copy_n( snap.post_trace.data(), post_trace_.size(), post_trace_.data() );
        std::copy_n( snap.firing_rate_ema.data(), firing_rate_ema_.size(), firing_rate_ema_.data() );
        std::copy_n( snap.w_curr.data(), w_curr_.size(), w_curr_.data() );
        std::copy_n( snap.w_late.data(), w_late_.size(), w_late_.data() );
        std::copy_n( snap.e_ij.data(), e_ij_.size(), e_ij_.data() );
        std::copy_n( snap.pre_trace.data(), pre_trace_.size(), pre_trace_.data() );
        std::copy_n( snap.d_ring.data(), d_ring_.size(), d_ring_.data() );
        std::copy_n( snap.grn_matrix.data(), grn_matrix_.size(), grn_matrix_.data() );
        std::copy_n( snap.comp_i_syn.data(), comp_i_syn_.size(), comp_i_syn_.data() );
        std::copy_n( snap.g_axial.data(), g_axial_.size(), g_axial_.data() );
        grn68_compute_homeo_scale_per_neuron( grn_matrix_.data(), active_neurons_, homeo_scale_.data() );
        mods_ = snap.mods;
        bg_state_ = snap.bg_state;
        delay_ring_cursor_ = snap.delay_ring_cursor;
        grn_flags_ = snap.grn_flags;
        tick_count_ = snap.tick_count;
        last_dt_ms_ = snap.last_dt_ms;
        tau_syn_ms_ = snap.tau_syn_ms;
        g_axial_scalar_ = snap.g_axial_scalar;
        last_fused_k_ = snap.last_fused_k;
        initialized_ = true;
        ++init_generation_;
        // last_telemetry_ is intentionally preserved so callers can inspect the triggering fault flags.
        return {};
    }

    std::size_t CpuNeonFp64Backend::estimate_bion_v15_bytes( const bool include_horizon ) const noexcept
    {
        if ( !initialized_ )
        {
            return 0u;
        }
        const size_t horizon_extra = include_horizon ? static_cast<size_t>( bion::kHorizonContractBytes ) : 0u;
        const std::array<size_t, bion::kSecCount> sec_lens = { {
            compute_topology_section_len( active_compartments_, active_synapses_ ),
            compute_fast_section_len( active_neurons_, active_compartments_, active_synapses_, delay_ring_depth_ ),
            mod_table_256nt_.size() * sizeof( double ),
            compute_slow_section_len( active_neurons_ ) + horizon_extra,
            grn_matrix_.size() * sizeof( double ),
        } };
        uint64_t offset = bion::kHeaderBytes;
        for ( uint32_t i = 0u; i < bion::kSecCount; ++i )
        {
            offset = bion::align_up_64( offset + sec_lens[i] );
        }
        return static_cast<std::size_t>( offset );
    }

    Status CpuNeonFp64Backend::export_bion_v15( const uint64_t generation_id,
                                                const uint64_t timestamp_utc_ns,
                                                std::vector<uint8_t>& out_bytes ) const
    {
        return export_bion_v15_impl( generation_id, timestamp_utc_ns, nullptr, false, true, out_bytes );
    }

    Status CpuNeonFp64Backend::export_bion_v15_noalloc( const uint64_t generation_id,
                                                        const uint64_t timestamp_utc_ns,
                                                        std::vector<uint8_t>& out_bytes ) const noexcept
    {
        return export_bion_v15_impl( generation_id, timestamp_utc_ns, nullptr, false, false, out_bytes );
    }

    Status CpuNeonFp64Backend::export_bion_v15_with_horizon( const uint64_t generation_id,
                                                             const uint64_t timestamp_utc_ns,
                                                             const bion::BionHorizonContract& contract,
                                                             std::vector<uint8_t>& out_bytes ) const
    {
        const Status vst = bion::validate_horizon_contract( contract );
        if ( !vst.ok() )
        {
            return vst;
        }
        if ( contract.snapshot_reason != bion::kSnapshotNormal )
        {
            return make_status( Errc::Invalid, "canonical export_bion_v15_with_horizon requires Normal snapshot_reason" );
        }
        return export_bion_v15_impl( generation_id, timestamp_utc_ns, &contract, false, true, out_bytes );
    }

    Status CpuNeonFp64Backend::export_bion_v15_with_horizon_noalloc( const uint64_t generation_id,
                                                                     const uint64_t timestamp_utc_ns,
                                                                     const bion::BionHorizonContract& contract,
                                                                     std::vector<uint8_t>& out_bytes ) const noexcept
    {
        const Status vst = bion::validate_horizon_contract( contract );
        if ( !vst.ok() )
        {
            return vst;
        }
        if ( contract.snapshot_reason != bion::kSnapshotNormal )
        {
            return make_status( Errc::Invalid, "canonical export_bion_v15_with_horizon requires Normal snapshot_reason" );
        }
        return export_bion_v15_impl( generation_id, timestamp_utc_ns, &contract, false, false, out_bytes );
    }

    Status CpuNeonFp64Backend::export_bion_v15_quarantined( const uint64_t generation_id,
                                                            const uint64_t timestamp_utc_ns,
                                                            const bion::BionHorizonContract& contract,
                                                            std::vector<uint8_t>& out_bytes ) const
    {
        const Status vst = bion::validate_horizon_contract( contract );
        if ( !vst.ok() )
        {
            return vst;
        }
        if ( contract.snapshot_reason == bion::kSnapshotNormal )
        {
            return make_status( Errc::Invalid, "quarantined export requires non-Normal snapshot_reason" );
        }
        return export_bion_v15_impl( generation_id, timestamp_utc_ns, &contract, true, true, out_bytes );
    }

    Status CpuNeonFp64Backend::load_canonical_parity( const CanonicalParitySnapshot& snap ) noexcept
    {
        if ( !initialized_ || snap.parity == nullptr || snap.v_m == nullptr || snap.grn_matrix == nullptr )
        {
            return make_status( Errc::Invalid, "biocore parity export: uninitialized or null snapshot payload" );
        }
        const BiocoreParityState& p = *snap.parity;
        const size_t ion_len = static_cast<size_t>( active_compartments_ ) * kIonCount;
        const bool sizes_ok = ( snap.v_m->size() == v_m_.size() ) && ( snap.grn_matrix->size() == grn_matrix_.size() ) &&
                              ( p.w_curr.size() == w_curr_.size() ) && ( p.w_late.size() == w_late_.size() ) &&
                              ( p.e_ij.size() == e_ij_.size() ) && ( p.pre_trace.size() == pre_trace_.size() ) &&
                              ( p.post_trace.size() == post_trace_.size() ) &&
                              ( p.firing_rate_ema.size() == firing_rate_ema_.size() ) &&
                              ( p.gate_m.size() == active_neurons_ ) && ( p.gate_h.size() == active_neurons_ ) &&
                              ( p.gate_n.size() == active_neurons_ ) && ( p.ion_intra.size() == ion_len ) &&
                              ( p.ion_extra.size() == ion_len ) && ( p.d_ring.size() == d_ring_.size() ) &&
                              ( p.comp_i_syn.empty() || ( p.comp_i_syn.size() == comp_i_syn_.size() ) ) &&
                              std::isfinite( snap.tau_syn_ms ) && ( snap.tau_syn_ms >= 0.0 ) &&
                              std::isfinite( snap.g_axial_scalar ) && ( snap.g_axial_scalar > 0.0 ) &&
                              ( p.delay_ring_cursor < delay_ring_depth_ );
        if ( !sizes_ok )
        {
            return make_status( Errc::Invalid, "biocore parity export: mismatched payload dimensions" );
        }
        std::copy_n( snap.v_m->data(), v_m_.size(), v_m_.data() );
        for ( uint16_t n = 0u; n < active_neurons_; ++n )
        {
            const size_t soma = static_cast<size_t>( n ) * comps_per_neuron_;
            gates_[soma] = HhGates { p.gate_m[n], p.gate_h[n], p.gate_n[n] };
        }
        for ( uint16_t c = 0u; c < active_compartments_; ++c )
        {
            const size_t base = static_cast<size_t>( c ) * kIonCount;
            std::copy_n( p.ion_intra.data() + base, kIonCount, ion_pools_[c].intra_mol.data() );
            std::copy_n( p.ion_extra.data() + base, kIonCount, ion_pools_[c].extra_mol.data() );
        }
        std::copy_n( p.w_curr.data(), w_curr_.size(), w_curr_.data() );
        std::copy_n( p.w_late.data(), w_late_.size(), w_late_.data() );
        std::copy_n( p.e_ij.data(), e_ij_.size(), e_ij_.data() );
        std::copy_n( p.pre_trace.data(), pre_trace_.size(), pre_trace_.data() );
        std::copy_n( p.post_trace.data(), post_trace_.size(), post_trace_.data() );
        std::copy_n( p.firing_rate_ema.data(), firing_rate_ema_.size(), firing_rate_ema_.data() );
        std::copy_n( p.d_ring.data(), d_ring_.size(), d_ring_.data() );
        if ( !p.comp_i_syn.empty() )
        {
            std::copy_n( p.comp_i_syn.data(), comp_i_syn_.size(), comp_i_syn_.data() );
        }
        else
        {
            std::fill( comp_i_syn_.begin(), comp_i_syn_.end(), 0.0 );
        }
        (void) set_axial_conductance( snap.g_axial_scalar );
        (void) set_synaptic_decay_tau_ms( snap.tau_syn_ms );
        std::copy_n( snap.grn_matrix->data(), grn_matrix_.size(), grn_matrix_.data() );
        grn68_compute_homeo_scale_per_neuron( grn_matrix_.data(), active_neurons_, homeo_scale_.data() );
        grn_flags_ = grn_invariant_flags( grn_matrix_.data(), grn_matrix_.size() );
        m_total_ref_mol_ = snap.m_total_ref_mol;
        mods_ = p.mods;
        bg_state_ = snap.bg_state;
        delay_ring_cursor_ = p.delay_ring_cursor;
        tick_count_ = snap.tick_count;
        last_dt_ms_ = snap.last_dt_ms;
        last_fused_k_ = snap.last_fused_k;
        sync_prev_soma_v();
        return {};
    }

    Status export_bion_v15_from_parity( const BioBackendInitConfig& init_cfg,
                                        const CanonicalParitySnapshot& snap,
                                        const uint64_t generation_id,
                                        const uint64_t timestamp_utc_ns,
                                        std::vector<uint8_t>& out_bytes )
    {
        CpuNeonFp64Backend tmp {};
        const Status init_st = tmp.init( init_cfg );
        if ( !init_st.ok() )
        {
            return init_st;
        }
        const Status load_st = tmp.load_canonical_parity( snap );
        if ( !load_st.ok() )
        {
            return load_st;
        }
        return tmp.export_bion_v15( generation_id, timestamp_utc_ns, out_bytes );
    }

    Status CpuNeonFp64Backend::export_bion_v15_impl( const uint64_t generation_id,
                                                     const uint64_t timestamp_utc_ns,
                                                     const bion::BionHorizonContract* const contract,
                                                     const bool allow_quarantined,
                                                     const bool allow_alloc,
                                                     std::vector<uint8_t>& out_bytes ) const noexcept
    {
        // Fail closed (N4): pre-resize validation/capacity checks leave out_bytes untouched; late serialization or
        // finalize errors clear out_bytes. Callers must check Status::ok() before reading out_bytes. When
        // allow_alloc is false (RT path), insufficient capacity returns Errc::NoMemory without allocating.
        if ( !initialized_ )
        {
            return make_status( Errc::Invalid, "biocore cannot export uninitialized state" );
        }
        // PR-VERIFY-1: canonical exports refuse any window that raised an invariant bit (or non-finite watchdog).
        if ( !allow_quarantined && !invariant_telemetry_clean( last_telemetry_ ) )
        {
            return make_status( Errc::Invalid, "biocore export refused: invariant telemetry flags set" );
        }
        // Never write what import_bion_v15() would refuse: a damaged state must not become the newest checkpoint.
        const Status sane = validate_state();
        if ( !sane.ok() )
        {
            return sane;
        }

        const size_t horizon_extra = ( contract != nullptr ) ? static_cast<size_t>( bion::kHorizonContractBytes ) : 0u;
        const std::array<size_t, bion::kSecCount> sec_lens = { {
            compute_topology_section_len( active_compartments_, active_synapses_ ),
            compute_fast_section_len( active_neurons_, active_compartments_, active_synapses_, delay_ring_depth_ ),
            mod_table_256nt_.size() * sizeof( double ),
            compute_slow_section_len( active_neurons_ ) + horizon_extra,
            grn_matrix_.size() * sizeof( double ),
        } };

        bion::HeaderV15 hdr{};
        std::memcpy( hdr.magic, bion::kMagic.data(), bion::kMagic.size() );
        hdr.format_version = bion::kFormatVersion;
        hdr.endian_marker = bion::kEndianMarker;
        hdr.header_bytes = bion::kHeaderBytes;
        hdr.generation_id = generation_id;
        hdr.timestamp_utc_ns = timestamp_utc_ns;
        hdr.struct_schema_hash = kBioCoreSchemaHashV15;
        hdr.active_neurons = active_neurons_;
        hdr.active_compartments = active_compartments_;
        hdr.active_synapses = active_synapses_;
        hdr.min_axonal_delay_ticks = min_axonal_delay_ticks_;
        std::copy_n( m_total_ref_mol_.begin(), std::size( hdr.m_total_ref_mol ), hdr.m_total_ref_mol );

        uint64_t offset = bion::kHeaderBytes;
        for ( uint32_t i = 0u; i < bion::kSecCount; ++i )
        {
            hdr.sections[i].section_id = i;
            hdr.sections[i].flags = ( i == bion::kSecSlowBioCurator && contract != nullptr )
                                        ? bion::kSecFlagHasHorizonContract
                                        : 0u;
            hdr.sections[i].offset_bytes = offset;
            hdr.sections[i].length_bytes = sec_lens[i];
            offset = bion::align_up_64( offset + sec_lens[i] );
        }
        hdr.total_file_bytes = offset;
        const size_t total_len = static_cast<size_t>( offset );
        if ( !allow_alloc && ( out_bytes.capacity() < total_len ) )
        {
            return make_status( Errc::NoMemory, "biocore .bion v15 export buffer capacity insufficient" );
        }
        try
        {
            if ( out_bytes.capacity() < total_len )
            {
                out_bytes.reserve( total_len );
            }
            out_bytes.resize( total_len );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "biocore .bion v15 export buffer allocation failed" );
        }
        std::memset( out_bytes.data(), 0, total_len );

        if ( !write_bion_sections( hdr, contract, out_bytes ) )
        {
            out_bytes.clear();
            return make_status( Errc::Invalid, "biocore .bion v15 section serialization failed" );
        }

        const Status fin = bion::finalize_header_v15( hdr, out_bytes.data(), offset );
        if ( !fin.ok() )
        {
            out_bytes.clear();
            return fin;
        }
        std::memcpy( out_bytes.data(), &hdr, sizeof( hdr ) );
        return {};
    }

    bool CpuNeonFp64Backend::read_bion_sections( const bion::HeaderV15& hdr, const uint8_t* const file_bytes )
    {
        size_t cur = static_cast<size_t>( hdr.sections[bion::kSecTopologyHines].offset_bytes );
        size_t end = cur + static_cast<size_t>( hdr.sections[bion::kSecTopologyHines].length_bytes );
        bool ok = read_span( file_bytes, end, cur, active_mask_.data(), active_mask_.size() ) &&
                  read_span( file_bytes, end, cur, syn_active_.data(), syn_active_.size() ) &&
                  read_span( file_bytes, end, cur, syn_structural_lock_.data(), syn_structural_lock_.size() ) &&
                  read_span( file_bytes, end, cur, prune_streak_.data(), prune_streak_.size() ) &&
                  read_span( file_bytes, end, cur, parent_local_.data(), parent_local_.size() ) &&
                  read_span( file_bytes, end, cur, cm_.data(), cm_.size() ) &&
                  read_span( file_bytes, end, cur, g_axial_.data(), g_axial_.size() ) &&
                  read_span( file_bytes, end, cur, syn_pre_neuron_.data(), syn_pre_neuron_.size() ) &&
                  read_span( file_bytes, end, cur, syn_post_comp_.data(), syn_post_comp_.size() ) &&
                  read_span( file_bytes, end, cur, syn_delay_ticks_.data(), syn_delay_ticks_.size() ) &&
                  read_span( file_bytes, end, cur, syn_type_.data(), syn_type_.size() ) &&
                  read_span( file_bytes, end, cur, w_init_.data(), w_init_.size() ) && cur == end;

        cur = static_cast<size_t>( hdr.sections[bion::kSecFastState].offset_bytes );
        end = cur + static_cast<size_t>( hdr.sections[bion::kSecFastState].length_bytes );
        bion::FastStateHeader fhdr{};
        ok = ok && read_pod( file_bytes, end, cur, fhdr );
        // init() derived the ring depth from the header; a file that disagrees would index outside the ring.
        if ( !ok || fhdr.delay_ring_depth != delay_ring_depth_ || fhdr.delay_ring_cursor >= delay_ring_depth_ )
        {
            return false;
        }
        tick_count_ = fhdr.tick_count;
        last_dt_ms_ = fhdr.dt_ms;
        last_fused_k_ = fhdr.fused_k;
        delay_ring_cursor_ = fhdr.delay_ring_cursor;

        ok = ok && read_span( file_bytes, end, cur, v_m_.data(), v_m_.size() ) &&
             read_span( file_bytes, end, cur, gates_.data(), gates_.size() ) &&
             read_span( file_bytes, end, cur, ion_pools_.data(), ion_pools_.size() ) &&
             read_span( file_bytes, end, cur, w_curr_.data(), w_curr_.size() ) &&
             read_span( file_bytes, end, cur, w_late_.data(), w_late_.size() ) &&
             read_span( file_bytes, end, cur, e_ij_.data(), e_ij_.size() ) &&
             read_span( file_bytes, end, cur, pre_trace_.data(), pre_trace_.size() ) &&
             read_span( file_bytes, end, cur, post_trace_.data(), post_trace_.size() ) &&
             read_span( file_bytes, end, cur, d_ring_.data(), d_ring_.size() ) && cur == end;

        cur = static_cast<size_t>( hdr.sections[bion::kSecModifiers256Nt].offset_bytes );
        end = cur + static_cast<size_t>( hdr.sections[bion::kSecModifiers256Nt].length_bytes );
        ok = ok && read_span( file_bytes, end, cur, mod_table_256nt_.data(), mod_table_256nt_.size() ) && cur == end;

        cur = static_cast<size_t>( hdr.sections[bion::kSecSlowBioCurator].offset_bytes );
        end = cur + static_cast<size_t>( hdr.sections[bion::kSecSlowBioCurator].length_bytes );
        const bool has_horizon = ( hdr.sections[bion::kSecSlowBioCurator].flags & bion::kSecFlagHasHorizonContract ) != 0u;
        if ( has_horizon )
        {
            if ( ( end - cur ) < static_cast<size_t>( bion::kHorizonContractBytes ) )
            {
                return false;
            }
            bion::BionHorizonContract hc{};
            bion::deserialize_horizon_contract_le( file_bytes + ( end - static_cast<size_t>( bion::kHorizonContractBytes ) ), hc );
            if ( !bion::validate_horizon_contract( hc ).ok() || hc.snapshot_reason != bion::kSnapshotNormal )
            {
                return false;
            }
            end -= static_cast<size_t>( bion::kHorizonContractBytes );
        }
        CuratorVoiceState curator_state{};
        ok = ok && read_pod( file_bytes, end, cur, mods_ ) && read_pod( file_bytes, end, cur, curator_state ) &&
             read_pod( file_bytes, end, cur, rng_state_ ) &&
             read_span( file_bytes, end, cur, firing_rate_ema_.data(), firing_rate_ema_.size() ) &&
             read_span( file_bytes, end, cur, homeo_scale_.data(), homeo_scale_.size() ) &&
             read_pod( file_bytes, end, cur, bg_state_ ) && cur == end;
        curator_.load_state( curator_state );
        // Validate serialized homeo_scale_ before canonical GRN recomputation so corrupt snapshots fail closed.
        ok = ok && all_in_range( homeo_scale_, 0.5, 1.5 );

        cur = static_cast<size_t>( hdr.sections[bion::kSecEpigeneticGrnPool].offset_bytes );
        end = cur + static_cast<size_t>( hdr.sections[bion::kSecEpigeneticGrnPool].length_bytes );
        ok = ok && end >= cur && grn68_deserialize_section4( grn_matrix_.data(), active_neurons_, file_bytes + cur, end - cur );
        if ( ok )
        {
            grn68_compute_homeo_scale_per_neuron( grn_matrix_.data(), active_neurons_, homeo_scale_.data() );
        }
        grn_flags_ = grn_invariant_flags( grn_matrix_.data(), grn_matrix_.size() );
        return ok;
    }

    bool CpuNeonFp64Backend::synapses_valid() const noexcept
    {
        for ( size_t s = 0u; s < syn_pre_neuron_.size(); ++s )
        {
            const bool index_ok = syn_pre_neuron_[s] < active_neurons_ && syn_post_comp_[s] < active_compartments_;
            const bool delay_ok = syn_delay_ticks_[s] >= min_axonal_delay_ticks_ && syn_delay_ticks_[s] < delay_ring_depth_;
            if ( !index_ok || !delay_ok || syn_type_[s] > 1u )
            {
                return false;
            }
        }
        return all_in_range( w_init_, 0.0, kWeightMax ) && all_in_range( w_curr_, 0.0, kWeightMax ) &&
               all_in_range( w_late_, 0.0, kWeightMax ) && all_finite( e_ij_ ) && all_finite( pre_trace_ );
    }

    bool CpuNeonFp64Backend::slow_state_valid() const noexcept
    {
        const std::array<double, 6> levels{ mods_.da, mods_.sht, mods_.ne, mods_.ach, mods_.adenosine, mods_.melatonin };
        return std::all_of( levels.begin(), levels.end(), in_unit_range ) && bg_state_valid( bg_state_ ) &&
               all_finite( post_trace_ ) && all_in_range( firing_rate_ema_, 0.0, 1.0 ) &&
               all_in_range( homeo_scale_, 0.5, 1.5 ) && all_finite( mod_table_256nt_ ) &&
               all_in_range( grn_matrix_, 0.0, 1.0 );
    }

    Status CpuNeonFp64Backend::validate_state() const noexcept
    {
        if ( !std::isfinite( last_dt_ms_ ) || last_dt_ms_ <= 0.0 || last_fused_k_ == 0u || last_fused_k_ > min_axonal_delay_ticks_ )
        {
            return make_status( Errc::Invalid, "biocore invalid dt_ms or fused_k" );
        }
        const auto ref_ok = []( const double ref ) noexcept { return std::isfinite( ref ) && ref > 0.0; };
        if ( !std::all_of( m_total_ref_mol_.begin(), m_total_ref_mol_.end(), ref_ok ) )
        {
            return make_status( Errc::Invalid, "biocore invalid m_total_ref_mol" );
        }
        if ( !validate_parents( comps_per_neuron_, parent_local_ ) || !validate_cable_params( cm_, g_axial_ ) )
        {
            return make_status( Errc::Invalid, "biocore cable parameter or parent index out of bounds" );
        }
        if ( !all_in_range( v_m_, -static_cast<double>( kVmAbsMaxMv ), static_cast<double>( kVmAbsMaxMv ) ) ||
             !validate_gates( gates_ ) ||
             !std::all_of( ion_pools_.begin(), ion_pools_.end(), validate_ion_pool ) )
        {
            return make_status( Errc::Invalid, "biocore membrane, gate or ion state out of range" );
        }
        if ( !synapses_valid() )
        {
            return make_status( Errc::Invalid, "biocore synapse index, delay, type or weight out of bounds" );
        }
        if ( !slow_state_valid() )
        {
            return make_status( Errc::Invalid, "biocore trace or slow state out of range" );
        }
        return {};
    }

    Status CpuNeonFp64Backend::import_bion_v15( const uint8_t* const file_bytes, const uint64_t file_len )
    {
        const Status valid = bion::validate_file_v15( file_bytes, file_len );
        if ( !valid.ok() )
        {
            return valid;
        }

        bion::HeaderV15 hdr{};
        std::memcpy( &hdr, file_bytes, sizeof( hdr ) );
        const Status schema = bion::validate_schema_compatibility( hdr, kBioCoreSchemaHashV15 );
        if ( !schema.ok() )
        {
            return schema;
        }
        if ( initialized_ )
        {
            const Status cont_in = validate_connectome_continuity( hdr.active_neurons, active_neurons_ );
            const Status cont_live = validate_connectome_continuity( active_neurons_, hdr.active_neurons );
            if ( !cont_in.ok() )
            {
                return cont_in;
            }
            if ( !cont_live.ok() )
            {
                return cont_live;
            }
        }

        // Transactional parse into temporary instance so live state stays undamaged on any error.
        CpuNeonFp64Backend tmp{};
        const BioBackendInitConfig init_cfg{
            hdr.active_neurons,
            hdr.active_compartments,
            hdr.active_synapses,
            hdr.min_axonal_delay_ticks,
            nullptr,
            static_cast<uint16_t>( retina_geo_.width ),  // the retina plane is runtime config, not checkpoint state
            static_cast<uint16_t>( retina_geo_.height ),
            retina_geo_.stride_bytes
        };
        const Status st = tmp.init( init_cfg );
        if ( !st.ok() )
        {
            return st;
        }
        tmp.curator_ = curator_;  // keeps the CuratorVoice config; load_state() replaces its state
        std::memcpy( tmp.m_total_ref_mol_.data(), hdr.m_total_ref_mol, sizeof( hdr.m_total_ref_mol ) );

        if ( !tmp.read_bion_sections( hdr, file_bytes ) )
        {
            return make_status( Errc::Invalid, "biocore .bion v15 truncated or malformed section payload" );
        }
        const Status checked = tmp.validate_state();
        if ( !checked.ok() )
        {
            return checked;
        }
        if ( tmp.active_neurons_ > 0u && tmp.comps_per_neuron_ >= 2u )
        {
            tmp.g_axial_scalar_ = tmp.g_axial_[1u];
        }
        try
        {
            tmp.build_post_synaptic_csr();
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "biocore .bion v15 import CSR allocation failed" );  // live state untouched
        }
        tmp.sync_prev_soma_v();
        tmp.init_generation_ = init_generation_ + 1uLL;

        *this = std::move( tmp );
        return {};
    }
}  // namespace biocore
