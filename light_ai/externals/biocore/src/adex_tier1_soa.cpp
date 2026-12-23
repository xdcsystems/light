// SPDX-License-Identifier: MIT
// externals/biocore/src/adex_tier1_soa.cpp
// PR-W4-05 (PR-TIER1-L1-SOA-INT16): SoA int16/int32 Tier 1 AdEx core, Q1.14 eligibility,
// unified Q24 decay LUT (>> 24), deterministic Weyl phases, FP32 reference oracle,
// Wasserstein-1 metric, and AC-05-N1 bottleneck parity.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <utility>
#include <vector>

#include "biocore/adex_tier1_soa.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    namespace
    {
        // Canonical AdEx RS cortical parameters (identical to adex_tier1_backend.cpp).
        constexpr float kSoaInvCm = 1.0f / 200.0f;
        constexpr float kSoaGl = 10.0f;
        constexpr float kSoaEl = -70.0f;
        constexpr float kSoaVt = -50.0f;
        constexpr float kSoaDeltaT = 2.0f;
        constexpr float kSoaInvDeltaT = 0.5f;
        constexpr float kSoaA = 2.0f;
        constexpr float kSoaInvTauW = 1.0f / 120.0f;
        constexpr float kSoaB = 60.0f;
        constexpr float kSoaVReset = -58.0f;
        constexpr float kSoaVPeak = 20.0f;
        constexpr float kSoaVMin = -120.0f;
        constexpr float kSoaExpArgMin = -20.0f;
        constexpr float kSoaExpArgMax = 10.0f;

        // Unified Q24 LUT constants: round(exp(-dt / tau) * 2^24).
        constexpr uint32_t kQ24ExcDt05 = 15180653u;   // exp(-0.5 / 5.0)
        constexpr uint32_t kQ24InhDt05 = 13736023u;   // exp(-0.5 / 2.5)
        constexpr uint32_t kQ24PostDt05 = 16362985u;  // exp(-0.5 / 20.0)
        constexpr uint32_t kQ24EligDt05 = 16735325u;  // exp(-0.5 / 200.0)
        constexpr uint32_t kQ24WDt05 = 16707456u;     // exp(-0.5 / 120.0)

        constexpr uint32_t kQ24ExcDt10 = 13736023u;   // exp(-1.0 / 5.0)
        constexpr uint32_t kQ24InhDt10 = 11246104u;   // exp(-1.0 / 2.5)
        constexpr uint32_t kQ24PostDt10 = 15958982u;  // exp(-1.0 / 20.0)
        constexpr uint32_t kQ24EligDt10 = 16693539u;  // exp(-1.0 / 200.0)
        constexpr uint32_t kQ24WDt10 = 16637987u;     // exp(-1.0 / 120.0)

        // Eligibility calibration: E[elig] ~= r * tau_elig (tau_elig = 0.2 s).
        // Each presynaptic spike increments elig by +0.125 (2048 in Q1.14) when
        // combined with post-trace, keeping E[elig] well inside [-2.0, +1.9999]
        // (sat_flag == 0) up to ~15 Hz firing.
        constexpr int32_t kEligBasePulseQ14 = 2048;   // 0.125 in Q1.14
        constexpr int32_t kEligPostGainQ14 = 2048;    // +0.125 * post_trace_norm
        constexpr int32_t kPostTraceSpikeQ26 = 64;    // +1.0 in Q2.6 (max 3.984)

        // Golden ratio fractional constant in 32-bit fixed point: floor(phi^-1 * 2^32).
        constexpr uint32_t kGoldenRatioU32 = 2654435769u;

        // Current clamp in Q23.8 (+-4,000,000 pA).
        constexpr int64_t kMaxINetQ8 = 1024000000LL;
        constexpr float kSoaDaGainPa = 4.0f;

        int16_t clamp_i16_sat( const int32_t v, const uint32_t flag_bit, uint32_t& sat_flag ) noexcept
        {
            if ( v > static_cast<int32_t>( std::numeric_limits<int16_t>::max() ) )
            {
                sat_flag |= flag_bit;
                return std::numeric_limits<int16_t>::max();
            }
            if ( v < static_cast<int32_t>( std::numeric_limits<int16_t>::min() ) )
            {
                sat_flag |= flag_bit;
                return std::numeric_limits<int16_t>::min();
            }
            return static_cast<int16_t>( v );
        }

        int32_t float_i_net_to_q8( const float i_pa, uint32_t& sat_flag ) noexcept
        {
            if ( !std::isfinite( i_pa ) )
            {
                sat_flag |= kSoaSatNonFinite;
                return 0;
            }
            const double scaled = static_cast<double>( i_pa ) * static_cast<double>( kSoaIScale );
            const double clamped =
                std::clamp( scaled, -static_cast<double>( kMaxINetQ8 ), static_cast<double>( kMaxINetQ8 ) );
            if ( clamped != scaled )
            {
                sat_flag |= kSoaSatI;
            }
            return static_cast<int32_t>( std::llround( clamped ) );
        }

        int32_t clamp_i_net_q8( const int64_t v, uint32_t& sat_flag ) noexcept
        {
            if ( v > kMaxINetQ8 )
            {
                sat_flag |= kSoaSatI;
                return static_cast<int32_t>( kMaxINetQ8 );
            }
            if ( v < -kMaxINetQ8 )
            {
                sat_flag |= kSoaSatI;
                return static_cast<int32_t>( -kMaxINetQ8 );
            }
            return static_cast<int32_t>( v );
        }

        int16_t float_to_vm_q78( const float v_mv, uint32_t& sat_flag ) noexcept
        {
            if ( !std::isfinite( v_mv ) )
            {
                sat_flag |= kSoaSatNonFinite;
                return static_cast<int16_t>( std::lrintf( kSoaEl * kSoaVmScale ) );
            }
            const float clamped = std::clamp( v_mv, kSoaVMin, kSoaVPeak + 4.0f );
            if ( clamped != v_mv )
            {
                sat_flag |= kSoaSatVm;
            }
            const double scaled = static_cast<double>( clamped ) * static_cast<double>( kSoaVmScale );
            return clamp_i16_sat( static_cast<int32_t>( std::llround( scaled ) ), kSoaSatVm, sat_flag );
        }

        int16_t float_to_w_q114( const float w_pa, uint32_t& sat_flag ) noexcept
        {
            if ( !std::isfinite( w_pa ) )
            {
                sat_flag |= kSoaSatNonFinite;
                return 0;
            }
            const double scaled = static_cast<double>( w_pa ) * static_cast<double>( kSoaWScale );
            if ( scaled >= static_cast<double>( std::numeric_limits<int16_t>::max() ) )
            {
                if ( scaled > static_cast<double>( std::numeric_limits<int16_t>::max() ) )
                {
                    sat_flag |= kSoaSatW;
                }
                return std::numeric_limits<int16_t>::max();
            }
            if ( scaled <= static_cast<double>( std::numeric_limits<int16_t>::min() ) )
            {
                if ( scaled < static_cast<double>( std::numeric_limits<int16_t>::min() ) )
                {
                    sat_flag |= kSoaSatW;
                }
                return std::numeric_limits<int16_t>::min();
            }
            return static_cast<int16_t>( std::llround( scaled ) );
        }

        void step_single_neuron_fp32( float& v, float& w, const float i_total, const float dt_ms, bool& spiked ) noexcept
        {
            const float exp_arg = std::clamp( ( v - kSoaVt ) * kSoaInvDeltaT, kSoaExpArgMin, kSoaExpArgMax );
            const float i_exp = kSoaGl * kSoaDeltaT * std::exp( exp_arg );
            const float dv = ( -kSoaGl * ( v - kSoaEl ) + i_exp - w + i_total ) * kSoaInvCm;
            const float dw = ( kSoaA * ( v - kSoaEl ) - w ) * kSoaInvTauW;

            float v_next = v + dt_ms * dv;
            float w_next = w + dt_ms * dw;
            spiked = false;
            if ( v_next >= kSoaVPeak )
            {
                spiked = true;
                v_next = kSoaVReset;
                w_next += kSoaB;
            }
            if ( v_next < kSoaVMin )
            {
                v_next = kSoaVMin;
            }
            v = v_next;
            w = w_next;
        }

        void step_single_neuron_soa( uint32_t& vw_word,
                                     const float i_total,
                                     const float dt_ms,
                                     const uint8_t weyl_phi,
                                     const bool use_weyl,
                                     bool& spiked,
                                     uint32_t& sat_flag ) noexcept
        {
            const float v = static_cast<float>( unpack_soa_v_q78( vw_word ) ) * kSoaInvVmScale;
            const float w = static_cast<float>( unpack_soa_w_q114( vw_word ) ) * kSoaInvWScale;
            // Deterministic Weyl sub-LSB phase jitter (+-0.5 LSB of Q7.8 = +-1/512 mV) breaks lockstep bias.
            const float weyl_bias = use_weyl ? ( ( static_cast<float>( weyl_phi ) * ( 1.0f / 256.0f ) - 0.5f ) * kSoaInvVmScale ) : 0.0f;

            float v_cur = v;
            float w_cur = w;
            step_single_neuron_fp32( v_cur, w_cur, i_total, dt_ms, spiked );
            if ( !spiked )
            {
                v_cur = std::clamp( v_cur + weyl_bias, kSoaVMin, kSoaVPeak + 4.0f );
            }
            const int16_t v_q = float_to_vm_q78( v_cur, sat_flag );
            const int16_t w_q = float_to_w_q114( w_cur, sat_flag );
            vw_word = pack_soa_vw( v_q, w_q );
        }

        Status validate_soa_topology( const uint32_t n_neurons, const AdexTier1Topology& topo ) noexcept
        {
            if ( n_neurons == 0u || n_neurons > kAdexMaxNeurons )
            {
                return make_status( Errc::Invalid, "soa tier1 n_neurons out of bounds" );
            }
            if ( topo.csr_row_ptr.size() != static_cast<size_t>( n_neurons ) + 1u )
            {
                return make_status( Errc::Invalid, "soa tier1 csr_row_ptr size mismatch" );
            }
            const uint32_t n_edges = topo.csr_row_ptr.back();
            if ( topo.csr_syn_packed.size() != n_edges || topo.shadow_w.size() != n_edges )
            {
                return make_status( Errc::Invalid, "soa tier1 edge array size mismatch" );
            }
            if ( topo.csr_row_ptr[0] != 0u )
            {
                return make_status( Errc::Invalid, "soa tier1 csr_row_ptr[0] must be 0" );
            }
            for ( uint32_t i = 0u; i < n_neurons; ++i )
            {
                if ( topo.csr_row_ptr[i] > topo.csr_row_ptr[i + 1u] )
                {
                    return make_status( Errc::Invalid, "soa tier1 csr_row_ptr not monotonic" );
                }
            }
            for ( uint32_t e = 0u; e < n_edges; ++e )
            {
                const uint32_t dst = topo.csr_syn_packed[e] & kAdexSynDstMask;
                if ( dst >= n_neurons || !std::isfinite( topo.shadow_w[e] ) )
                {
                    return make_status( Errc::Invalid, "soa tier1 invalid synapse dst or shadow_w" );
                }
            }
            return {};
        }
    }  // namespace

    uint32_t pack_soa_vw( const int16_t v_q78, const int16_t w_q114 ) noexcept
    {
        const uint32_t lo = static_cast<uint32_t>( static_cast<uint16_t>( v_q78 ) );
        const uint32_t hi = static_cast<uint32_t>( static_cast<uint16_t>( w_q114 ) );
        return lo | ( hi << 16u );
    }

    int16_t unpack_soa_v_q78( const uint32_t vw ) noexcept
    {
        return static_cast<int16_t>( static_cast<uint16_t>( vw & 0xFFFFu ) );
    }

    int16_t unpack_soa_w_q114( const uint32_t vw ) noexcept
    {
        return static_cast<int16_t>( static_cast<uint16_t>( ( vw >> 16u ) & 0xFFFFu ) );
    }

    uint32_t pack_soa_ft( const uint16_t last_fire_tick, const uint8_t weyl_phi, const uint8_t post_trace_q26 ) noexcept
    {
        return static_cast<uint32_t>( last_fire_tick ) |
               ( static_cast<uint32_t>( weyl_phi ) << 16u ) |
               ( static_cast<uint32_t>( post_trace_q26 ) << 24u );
    }

    uint16_t unpack_soa_last_fire_tick( const uint32_t ft ) noexcept
    {
        return static_cast<uint16_t>( ft & 0xFFFFu );
    }

    uint8_t unpack_soa_weyl_phi( const uint32_t ft ) noexcept
    {
        return static_cast<uint8_t>( ( ft >> 16u ) & 0xFFu );
    }

    uint8_t unpack_soa_post_trace_q26( const uint32_t ft ) noexcept
    {
        return static_cast<uint8_t>( ( ft >> 24u ) & 0xFFu );
    }

    uint32_t pack_soa_se( const int16_t shadow_w_q87, const int16_t elig_q114 ) noexcept
    {
        const uint32_t lo = static_cast<uint32_t>( static_cast<uint16_t>( shadow_w_q87 ) );
        const uint32_t hi = static_cast<uint32_t>( static_cast<uint16_t>( elig_q114 ) );
        return lo | ( hi << 16u );
    }

    int16_t unpack_soa_shadow_w_q87( const uint32_t se ) noexcept
    {
        return static_cast<int16_t>( static_cast<uint16_t>( se & 0xFFFFu ) );
    }

    int16_t unpack_soa_elig_q114( const uint32_t se ) noexcept
    {
        return static_cast<int16_t>( static_cast<uint16_t>( ( se >> 16u ) & 0xFFFFu ) );
    }

    int16_t quantize_q114_sat( const float val, uint32_t& sat_flag ) noexcept
    {
        if ( !std::isfinite( val ) )
        {
            sat_flag |= kSoaSatNonFinite;
            return 0;
        }
        const double scaled = static_cast<double>( val ) * static_cast<double>( kSoaEligScale );
        if ( scaled > static_cast<double>( std::numeric_limits<int16_t>::max() ) )
        {
            sat_flag |= kSoaSatElig;
            return std::numeric_limits<int16_t>::max();
        }
        if ( scaled < static_cast<double>( std::numeric_limits<int16_t>::min() ) )
        {
            sat_flag |= kSoaSatElig;
            return std::numeric_limits<int16_t>::min();
        }
        return static_cast<int16_t>( std::llround( scaled ) );
    }

    int16_t add_q114_sat( const int16_t a, const int32_t delta, uint32_t& sat_flag ) noexcept
    {
        const int32_t sum = static_cast<int32_t>( a ) + delta;
        return clamp_i16_sat( sum, kSoaSatElig, sat_flag );
    }

    int32_t apply_q24_decay( const int32_t x, const uint32_t lut_q24 ) noexcept
    {
        // Symmetric magnitude shift (round-toward-zero): avoids C++17 signed right-shift UB
        // and prevents negative eligibility/currents from hanging permanently at -1.
        const uint32_t safe_lut = std::min<uint32_t>( lut_q24, kSoaQ24One );
        const uint64_t mag = ( x >= 0 ) ? static_cast<uint64_t>( x ) : static_cast<uint64_t>( -static_cast<int64_t>( x ) );
        const uint64_t decayed = ( mag * static_cast<uint64_t>( safe_lut ) ) >> static_cast<uint32_t>( kSoaQ24Shift );
        return ( x >= 0 ) ? static_cast<int32_t>( decayed ) : static_cast<int32_t>( -static_cast<int64_t>( decayed ) );
    }

    uint8_t compute_weyl_phase_u8( const uint32_t neuron_idx ) noexcept
    {
        const uint32_t prod = neuron_idx * kGoldenRatioU32;
        return static_cast<uint8_t>( prod >> 24u );
    }

    Status resolve_soa_q24_lut( const float dt_ms, SoaQ24DecayLut& out_lut ) noexcept
    {
        if ( dt_ms == kAdexDt05Ms )
        {
            out_lut = SoaQ24DecayLut{
                kQ24ExcDt05, kQ24InhDt05, kQ24PostDt05, kQ24EligDt05, kQ24WDt05, kAdexDt05Ms
            };
            return {};
        }
        if ( dt_ms == kAdexDt10Ms )
        {
            out_lut = SoaQ24DecayLut{
                kQ24ExcDt10, kQ24InhDt10, kQ24PostDt10, kQ24EligDt10, kQ24WDt10, kAdexDt10Ms
            };
            return {};
        }
        return make_status( Errc::Invalid, "soa tier1 unsupported dt_ms (allowed: 0.5 or 1.0)" );
    }

    SoaTier1MemoryBudget compute_soa_tier1_budget( const uint32_t n_neurons, const uint32_t n_edges ) noexcept
    {
        SoaTier1MemoryBudget b{};
        b.hot_bytes = static_cast<uint64_t>( n_neurons ) * kSoaHotBytesPerNeuron;
        b.csr_row_ptr_bytes = ( static_cast<uint64_t>( n_neurons ) + 1uLL ) * sizeof( uint32_t );
        b.csr_syn_bytes = static_cast<uint64_t>( n_edges ) * sizeof( uint32_t );
        b.cold_se_bytes = static_cast<uint64_t>( n_edges ) * kSoaColdSeBytesPerEdge;
        b.syn_total_bytes = b.csr_syn_bytes + b.cold_se_bytes;
        b.total_bytes = b.hot_bytes + b.csr_row_ptr_bytes + b.syn_total_bytes;
        return b;
    }

    double compute_wasserstein_1_ms( const std::vector<double>& a_ms, const std::vector<double>& b_ms ) noexcept
    {
        if ( a_ms.empty() && b_ms.empty() )
        {
            return 0.0;
        }
        if ( a_ms.empty() || b_ms.empty() )
        {
            return std::numeric_limits<double>::infinity();
        }
        const size_t n = a_ms.size();
        const size_t m = b_ms.size();
        // Exact 1D empirical Wasserstein-1 via quantile integration over uniform [0, 1].
        size_t i = 0u;
        size_t j = 0u;
        double cdf_prev = 0.0;
        double acc = 0.0;
        while ( i < n && j < m )
        {
            const double ca = static_cast<double>( i + 1u ) / static_cast<double>( n );
            const double cb = static_cast<double>( j + 1u ) / static_cast<double>( m );
            const double c_next = ( ca < cb ) ? ca : cb;
            acc += ( c_next - cdf_prev ) * std::fabs( a_ms[i] - b_ms[j] );
            cdf_prev = c_next;
            if ( ca <= cb )
            {
                ++i;
            }
            if ( cb <= ca )
            {
                ++j;
            }
        }
        return acc;
    }

    bool simulate_adex_single_fp32_first_spike( const float i_ext_pa,
                                                const float dt_ms,
                                                const float t_max_ms,
                                                double& out_t1_ms ) noexcept
    {
        out_t1_ms = 0.0;
        if ( !std::isfinite( i_ext_pa ) || !std::isfinite( dt_ms ) || !std::isfinite( t_max_ms ) ||
             dt_ms <= 0.0f || t_max_ms <= 0.0f )
        {
            return false;
        }
        const double raw_steps = std::ceil( static_cast<double>( t_max_ms ) / static_cast<double>( dt_ms ) );
        if ( !std::isfinite( raw_steps ) || raw_steps > static_cast<double>( std::numeric_limits<int32_t>::max() ) )
        {
            return false;
        }
        float v = kSoaEl;
        float w = 0.0f;
        const int32_t steps = static_cast<int32_t>( raw_steps );
        for ( int32_t k = 1; k <= steps; ++k )
        {
            bool spiked = false;
            step_single_neuron_fp32( v, w, i_ext_pa, dt_ms, spiked );
            if ( spiked )
            {
                out_t1_ms = static_cast<double>( k ) * static_cast<double>( dt_ms );
                return true;
            }
        }
        return false;
    }

    bool simulate_adex_single_soa_first_spike( const float i_ext_pa,
                                               const float dt_ms,
                                               const float t_max_ms,
                                               double& out_t1_ms,
                                               uint32_t& out_sat_flag ) noexcept
    {
        out_t1_ms = 0.0;
        out_sat_flag = 0u;
        if ( !std::isfinite( i_ext_pa ) || !std::isfinite( dt_ms ) || !std::isfinite( t_max_ms ) ||
             dt_ms <= 0.0f || t_max_ms <= 0.0f )
        {
            out_sat_flag |= kSoaSatNonFinite;
            return false;
        }
        const double raw_steps = std::ceil( static_cast<double>( t_max_ms ) / static_cast<double>( dt_ms ) );
        if ( !std::isfinite( raw_steps ) || raw_steps > static_cast<double>( std::numeric_limits<int32_t>::max() ) )
        {
            out_sat_flag |= kSoaSatNonFinite;
            return false;
        }
        uint32_t vw = pack_soa_vw( float_to_vm_q78( kSoaEl, out_sat_flag ), 0 );
        const int32_t steps = static_cast<int32_t>( raw_steps );
        for ( int32_t k = 1; k <= steps; ++k )
        {
            bool spiked = false;
            step_single_neuron_soa( vw, i_ext_pa, dt_ms, 0u, false, spiked, out_sat_flag );
            if ( spiked )
            {
                out_t1_ms = static_cast<double>( k ) * static_cast<double>( dt_ms );
                return true;
            }
        }
        return false;
    }

    void evaluate_adex_bottleneck_grid( const float dt_ms,
                                        const bool use_soa_int16,
                                        std::vector<AdexBottleneckPoint>& out_points,
                                        uint32_t& out_sat_flag ) noexcept
    {
        out_points.clear();
        out_sat_flag = 0u;
        constexpr std::array<float, 9u> mults = { 1.05f, 1.10f, 1.20f, 1.40f, 1.60f, 1.80f, 2.00f, 2.50f, 3.00f };
        constexpr float base_pa = 180.0f;
        constexpr float oracle_dt_ms = 0.05f;
        constexpr float t_max_ms = 250.0f;

        try
        {
            out_points.reserve( mults.size() );
        }
        catch ( const std::bad_alloc& )
        {
            out_sat_flag |= kSoaSatNonFinite;
            return;
        }
        for ( const float m : mults )
        {
            AdexBottleneckPoint pt{};
            pt.i_mult = m;
            pt.i_ext_pa = m * base_pa;
            pt.oracle_spiked = simulate_adex_single_fp32_first_spike( pt.i_ext_pa, oracle_dt_ms, t_max_ms, pt.oracle_t1_ms );
            if ( use_soa_int16 )
            {
                uint32_t pt_sat = 0u;
                pt.test_spiked = simulate_adex_single_soa_first_spike( pt.i_ext_pa, dt_ms, t_max_ms, pt.test_t1_ms, pt_sat );
                out_sat_flag |= pt_sat;
            }
            if ( !use_soa_int16 )
            {
                pt.test_spiked = simulate_adex_single_fp32_first_spike( pt.i_ext_pa, dt_ms, t_max_ms, pt.test_t1_ms );
            }
            if ( pt.oracle_spiked && pt.test_spiked )
            {
                pt.dt_err_ms = pt.test_t1_ms - pt.oracle_t1_ms;
            }
            out_points.push_back( pt );
        }
    }

    void AdexTier1SoaCore::init_neuron_states() noexcept
    {
        for ( uint32_t i = 0u; i < n_neurons_; ++i )
        {
            const float v0 = kSoaEl + 0.05f * static_cast<float>( i % 200u );
            const int16_t v_q = float_to_vm_q78( v0, sat_flag_ );
            vw_[i] = pack_soa_vw( v_q, 0 );
            i_net_[i] = 0;
            const uint8_t phi = enable_weyl_phase_ ? compute_weyl_phase_u8( i ) : 0u;
            ft_[i] = pack_soa_ft( 0u, phi, 0u );
            i_ext_q8_[i] = 0;
            if ( !oracle_v_.empty() )
            {
                oracle_v_[i] = v0;
                oracle_w_[i] = 0.0f;
                oracle_i_net_[i] = 0.0f;
            }
#ifdef SNN_REF_FP32
            ref_v_[i] = v0;
            ref_w_[i] = 0.0f;
            ref_i_net_[i] = 0.0f;
#endif
        }
    }

    void AdexTier1SoaCore::init_edge_states( const AdexTier1Topology& topo ) noexcept
    {
        for ( uint32_t e = 0u; e < n_edges_; ++e )
        {
            const uint32_t w_q = quantize_adex_weight_det( topo.shadow_w[e], kAdexMaxWeightPa );
            if ( w_q > 32767u )
            {
                sat_flag_ |= kSoaSatShadowW;
            }
            const int16_t sw_q87 = static_cast<int16_t>( std::min<uint32_t>( w_q, 32767u ) );
            se_[e] = pack_soa_se( sw_q87, 0 );
        }
    }

    Status AdexTier1SoaCore::init( const AdexSoaConfig& cfg, const AdexTier1Topology& topo ) noexcept
    {
        SoaQ24DecayLut lut{};
        const Status lut_st = resolve_soa_q24_lut( cfg.dt_ms, lut );
        if ( !lut_st.ok() )
        {
            return lut_st;
        }
        const Status topo_st = validate_soa_topology( cfg.n_neurons, topo );
        if ( !topo_st.ok() )
        {
            return topo_st;
        }
        const uint32_t n = cfg.n_neurons;
        const uint32_t e = topo.csr_row_ptr.back();
        const SoaTier1MemoryBudget budget = compute_soa_tier1_budget( n, e );
        if ( budget.hot_bytes > kSoaMaxHotL2Bytes )
        {
            return make_status( Errc::Invalid, "soa tier1 hot buffer exceeds 768 KiB L2 budget" );
        }

        // Transactional staging: zero mutation of existing state on allocation failure.
        AdexTier1SoaCore staged;
        try
        {
            staged.vw_.assign( n, 0u );
            staged.i_net_.assign( n, 0 );
            staged.ft_.assign( n, 0u );
            staged.csr_row_ptr_ = topo.csr_row_ptr;
            staged.csr_syn_packed_ = topo.csr_syn_packed;
            staged.se_.assign( e, 0u );
            staged.i_ext_q8_.assign( n, 0 );
            staged.spike_list_.reserve( n );
            if ( cfg.enable_oracle )
            {
                staged.oracle_v_.assign( n, 0.0f );
                staged.oracle_w_.assign( n, 0.0f );
                staged.oracle_i_net_.assign( n, 0.0f );
                staged.oracle_spike_list_.reserve( n );
            }
#ifdef SNN_REF_FP32
            staged.ref_v_.assign( n, 0.0f );
            staged.ref_w_.assign( n, 0.0f );
            staged.ref_i_net_.assign( n, 0.0f );
            staged.ref_spike_list_.reserve( n );
#endif
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "soa tier1 allocation failed" );
        }

        staged.initialized_ = true;
        staged.enable_weyl_phase_ = cfg.enable_weyl_phase;
        staged.enable_oracle_ = cfg.enable_oracle;
        staged.n_neurons_ = n;
        staged.n_edges_ = e;
        staged.tick_ = 0u;
        staged.sat_flag_ = 0u;
        staged.lut_ = lut;
        staged.init_neuron_states();
        staged.init_edge_states( topo );

        *this = std::move( staged );
        return {};
    }

    void AdexTier1SoaCore::reset() noexcept
    {
        if ( !initialized_ )
        {
            return;
        }
        tick_ = 0u;
        sat_flag_ = 0u;
        elig_dirty_ = false;
        spike_list_.clear();
        oracle_spike_list_.clear();
#ifdef SNN_REF_FP32
        ref_spike_list_.clear();
#endif
        init_neuron_states();
        for ( uint32_t e = 0u; e < n_edges_; ++e )
        {
            const int16_t sw = unpack_soa_shadow_w_q87( se_[e] );
            se_[e] = pack_soa_se( sw, 0 );
        }
    }

    Status AdexTier1SoaCore::inject_ext_current_pa( const uint32_t neuron_idx, const float current_pa ) noexcept
    {
        if ( !initialized_ || neuron_idx >= n_neurons_ || !std::isfinite( current_pa ) )
        {
            return make_status( Errc::Invalid, "soa tier1 invalid current injection" );
        }
        const double scaled = static_cast<double>( current_pa ) * static_cast<double>( kSoaIScale );
        if ( scaled > static_cast<double>( kMaxINetQ8 ) )
        {
            sat_flag_ |= kSoaSatI;
            i_ext_q8_[neuron_idx] = static_cast<int32_t>( kMaxINetQ8 );
            return {};
        }
        if ( scaled < -static_cast<double>( kMaxINetQ8 ) )
        {
            sat_flag_ |= kSoaSatI;
            i_ext_q8_[neuron_idx] = -static_cast<int32_t>( kMaxINetQ8 );
            return {};
        }
        i_ext_q8_[neuron_idx] = static_cast<int32_t>( std::llround( scaled ) );
        return {};
    }

    Status AdexTier1SoaCore::inject_syn_current_pa( const uint32_t neuron_idx, const float current_pa ) noexcept
    {
        if ( !initialized_ || neuron_idx >= n_neurons_ || !std::isfinite( current_pa ) )
        {
            return make_status( Errc::Invalid, "soa tier1 invalid synaptic current injection" );
        }
        const double scaled = static_cast<double>( current_pa ) * static_cast<double>( kSoaIScale );
        const double max_q8 = static_cast<double>( kMaxINetQ8 );
        if ( scaled > max_q8 || scaled < -max_q8 )
        {
            sat_flag_ |= kSoaSatI;
        }
        const double clamped = std::clamp( scaled, -max_q8, max_q8 );
        const int64_t delta_q8 = static_cast<int64_t>( std::llround( clamped ) );
        i_net_[neuron_idx] = clamp_i_net_q8( static_cast<int64_t>( i_net_[neuron_idx] ) + delta_q8, sat_flag_ );
#ifdef SNN_REF_FP32
        ref_i_net_[neuron_idx] += current_pa;
#endif
        return {};
    }

    void AdexTier1SoaCore::clear_ext_current() noexcept
    {
        std::fill( i_ext_q8_.begin(), i_ext_q8_.end(), 0 );
    }

    void AdexTier1SoaCore::scatter_spikes( const AdexTier1StepConfig& step_cfg ) noexcept
    {
        if ( !step_cfg.recall_gate )
        {
            return;
        }
        for ( const uint32_t src : spike_list_ )
        {
            const uint32_t row_beg = csr_row_ptr_[src];
            const uint32_t row_end = csr_row_ptr_[src + 1u];
            for ( uint32_t e = row_beg; e < row_end; ++e )
            {
                const uint32_t packed = csr_syn_packed_[e];
                const uint32_t dst = packed & kAdexSynDstMask;
                const uint32_t w_q = unpack_adex_weight_q( packed );
                const bool is_inh = ( ( packed >> kAdexSynInhShift ) != 0u );
                // w_q is in 1/128 pA (Q7); i_net_ is in 1/256 pA (Q8) -> shift left by 1.
                const int64_t delta_q8 = is_inh ? -static_cast<int64_t>( w_q << 1u ) : static_cast<int64_t>( w_q << 1u );
                i_net_[dst] = clamp_i_net_q8( static_cast<int64_t>( i_net_[dst] ) + delta_q8, sat_flag_ );
            }
        }
    }

    void AdexTier1SoaCore::decay_and_pulse_eligibility() noexcept
    {
        bool any_nonzero = false;
        // 1. Decay all Q1.14 eligibility traces via unified Q24 LUT (>> 24).
        for ( uint32_t e = 0u; e < n_edges_; ++e )
        {
            const int16_t sw = unpack_soa_shadow_w_q87( se_[e] );
            const int16_t elig = unpack_soa_elig_q114( se_[e] );
            const int16_t elig_dec = static_cast<int16_t>( apply_q24_decay( static_cast<int32_t>( elig ), lut_.decay_elig_q24 ) );
            if ( elig_dec != 0 )
            {
                any_nonzero = true;
            }
            se_[e] = pack_soa_se( sw, elig_dec );
        }

        // 2. Increment eligibility on presynaptic spikes (calibrated E[elig] ~= r * tau).
        for ( const uint32_t src : spike_list_ )
        {
            const uint32_t row_beg = csr_row_ptr_[src];
            const uint32_t row_end = csr_row_ptr_[src + 1u];
            for ( uint32_t e = row_beg; e < row_end; ++e )
            {
                const uint32_t dst = csr_syn_packed_[e] & kAdexSynDstMask;
                const uint8_t post_q26 = unpack_soa_post_trace_q26( ft_[dst] );
                const int32_t inc = kEligBasePulseQ14 + ( ( kEligPostGainQ14 * static_cast<int32_t>( post_q26 ) ) >> 6 );
                const int16_t sw = unpack_soa_shadow_w_q87( se_[e] );
                const int16_t elig = unpack_soa_elig_q114( se_[e] );
                const int16_t elig_next = add_q114_sat( elig, inc, sat_flag_ );
                if ( elig_next != 0 )
                {
                    any_nonzero = true;
                }
                se_[e] = pack_soa_se( sw, elig_next );
            }
        }
        elig_dirty_ = any_nonzero;
    }

    void AdexTier1SoaCore::apply_dopamine_shadow_weights( const float da_clamped ) noexcept
    {
        // 3. Apply dopamine-gated shadow_w update and re-pack csr_syn_packed (only when WRITE gate active).
        for ( uint32_t e = 0u; e < n_edges_; ++e )
        {
            const int16_t sw = unpack_soa_shadow_w_q87( se_[e] );
            const int16_t elig = unpack_soa_elig_q114( se_[e] );
            const float delta_pa = da_clamped * kSoaDaGainPa * ( static_cast<float>( elig ) * kSoaInvEligScale );
            const float sw_raw_pa = static_cast<float>( sw ) * kAdexInvQScale + delta_pa;
            const float sw_next_pa = std::clamp( sw_raw_pa, 0.0f, kAdexMaxWeightPa );
            if ( sw_next_pa != sw_raw_pa )
            {
                sat_flag_ |= kSoaSatShadowW;
            }
            const uint32_t w_q = quantize_adex_weight_det( sw_next_pa, kAdexMaxWeightPa );
            if ( w_q > 32767u )
            {
                sat_flag_ |= kSoaSatShadowW;
            }
            const int16_t sw_next_q = static_cast<int16_t>( std::min<uint32_t>( w_q, 32767u ) );
            se_[e] = pack_soa_se( sw_next_q, elig );
            const uint32_t old_packed = csr_syn_packed_[e];
            const uint16_t dst_u16 = static_cast<uint16_t>( old_packed & kAdexSynDstMask );
            const bool is_inh = ( ( old_packed >> kAdexSynInhShift ) != 0u );
            csr_syn_packed_[e] = pack_adex_synapse( dst_u16, sw_next_pa, is_inh, kAdexMaxWeightPa );
        }
    }

    void AdexTier1SoaCore::apply_plasticity( const AdexTier1StepConfig& step_cfg ) noexcept
    {
        decay_and_pulse_eligibility();
        const float da_clamped = std::clamp( step_cfg.da_delta, -kAdexDaClamp, kAdexDaClamp );
        if ( step_cfg.write_gate && std::fabs( da_clamped ) > 1e-6f )
        {
            apply_dopamine_shadow_weights( da_clamped );
        }
    }

    Status AdexTier1SoaCore::step( const AdexTier1StepConfig& step_cfg, AdexSoaStepMetrics& out_metrics ) noexcept
    {
        if ( !initialized_ )
        {
            return make_status( Errc::Invalid, "soa tier1 not initialized" );
        }
        if ( !std::isfinite( step_cfg.da_delta ) )
        {
            return make_status( Errc::Invalid, "soa tier1 non-finite da_delta" );
        }
#ifdef SNN_REF_FP32
        step_fp32_state( step_cfg, ref_v_, ref_w_, ref_i_net_, ref_spike_list_, out_metrics );
        ++tick_;
        mirror_fp32_to_soa( ref_v_, ref_w_, ref_i_net_, ref_spike_list_ );
        apply_plasticity( step_cfg );
        out_metrics.sat_flag = sat_flag_;
        return {};
#else
        ++tick_;
        spike_list_.clear();
        const uint16_t tick_u16 = static_cast<uint16_t>( tick_ & 0xFFFFu );

        for ( uint32_t i = 0u; i < n_neurons_; ++i )
        {
            // Decay net synaptic current via unified Q24 LUT (>> 24).
            const uint32_t i_decay = ( i_net_[i] >= 0 ) ? lut_.decay_exc_q24 : lut_.decay_inh_q24;
            i_net_[i] = apply_q24_decay( i_net_[i], i_decay );

            // Decay post-synaptic trace via unified Q24 LUT (>> 24).
            const uint16_t last_ft = unpack_soa_last_fire_tick( ft_[i] );
            const uint8_t phi = unpack_soa_weyl_phi( ft_[i] );
            const uint8_t trace_old = unpack_soa_post_trace_q26( ft_[i] );
            uint32_t trace_dec = static_cast<uint32_t>( apply_q24_decay( static_cast<int32_t>( trace_old ), lut_.decay_post_q24 ) );

            const int64_t i_tot_q8 = static_cast<int64_t>( i_net_[i] ) + static_cast<int64_t>( i_ext_q8_[i] );
            const float i_total = static_cast<float>( i_tot_q8 ) * kSoaInvIScale;
            bool spiked = false;
            step_single_neuron_soa( vw_[i], i_total, lut_.dt_ms, phi, enable_weyl_phase_, spiked, sat_flag_ );

            uint16_t next_ft = last_ft;
            if ( spiked )
            {
                spike_list_.push_back( i );
                next_ft = tick_u16;
                trace_dec = std::min<uint32_t>( 255u, trace_dec + static_cast<uint32_t>( kPostTraceSpikeQ26 ) );
            }
            ft_[i] = pack_soa_ft( next_ft, phi, static_cast<uint8_t>( trace_dec ) );
        }

        scatter_spikes( step_cfg );
        apply_plasticity( step_cfg );

        out_metrics.spike_count = static_cast<uint32_t>( spike_list_.size() );
        out_metrics.sat_flag = sat_flag_;
        return {};
#endif
    }

    void AdexTier1SoaCore::step_fp32_state( const AdexTier1StepConfig& step_cfg, std::vector<float>& v_buf,
                                            std::vector<float>& w_buf, std::vector<float>& i_net_buf,
                                            std::vector<uint32_t>& spk_buf,
                                            AdexSoaStepMetrics& out_metrics ) noexcept
    {
        spk_buf.clear();
        const float dec_exc = std::exp( -lut_.dt_ms / 5.0f );
        const float dec_inh = std::exp( -lut_.dt_ms / 2.5f );

        for ( uint32_t i = 0u; i < n_neurons_; ++i )
        {
            const float dec = ( i_net_buf[i] >= 0.0f ) ? dec_exc : dec_inh;
            i_net_buf[i] *= dec;
            const float i_ext = static_cast<float>( i_ext_q8_[i] ) * kSoaInvIScale;
            bool spiked = false;
            step_single_neuron_fp32( v_buf[i], w_buf[i], i_net_buf[i] + i_ext, lut_.dt_ms, spiked );
            if ( spiked )
            {
                spk_buf.push_back( i );
            }
        }

        scatter_fp32_spikes( step_cfg, spk_buf, i_net_buf );

        out_metrics.spike_count = static_cast<uint32_t>( spk_buf.size() );
        out_metrics.sat_flag = 0u;
    }

    Status AdexTier1SoaCore::step_fp32_oracle( const AdexTier1StepConfig& step_cfg, AdexSoaStepMetrics& out_metrics ) noexcept
    {
        if ( !initialized_ )
        {
            return make_status( Errc::Invalid, "soa tier1 oracle not initialized" );
        }
        if ( !enable_oracle_ || oracle_v_.empty() )
        {
            return Status( Errc::Invalid, "fp32 oracle disabled in compact mode" );
        }
        if ( !std::isfinite( step_cfg.da_delta ) )
        {
            return make_status( Errc::Invalid, "soa tier1 oracle non-finite da_delta" );
        }
        step_fp32_state( step_cfg, oracle_v_, oracle_w_, oracle_i_net_, oracle_spike_list_, out_metrics );
        return {};
    }

    void AdexTier1SoaCore::scatter_fp32_spikes( const AdexTier1StepConfig& step_cfg,
                                                const std::vector<uint32_t>& spk_buf,
                                                std::vector<float>& i_net_buf ) noexcept
    {
        if ( !step_cfg.recall_gate )
        {
            return;
        }
        for ( const uint32_t src : spk_buf )
        {
            const uint32_t row_beg = csr_row_ptr_[src];
            const uint32_t row_end = csr_row_ptr_[src + 1u];
            for ( uint32_t e = row_beg; e < row_end; ++e )
            {
                const uint32_t packed = csr_syn_packed_[e];
                const uint32_t dst = packed & kAdexSynDstMask;
                const float w_pa = static_cast<float>( unpack_adex_weight_q( packed ) ) * kAdexInvQScale;
                const bool is_inh = ( ( packed >> kAdexSynInhShift ) != 0u );
                i_net_buf[dst] += is_inh ? -w_pa : w_pa;
            }
        }
    }

    void AdexTier1SoaCore::mirror_fp32_to_soa( const std::vector<float>& v_buf, const std::vector<float>& w_buf,
                                               const std::vector<float>& i_net_buf,
                                               const std::vector<uint32_t>& spk_buf ) noexcept
    {
        spike_list_.clear();
        for ( uint32_t i = 0u; i < n_neurons_; ++i )
        {
            vw_[i] = pack_soa_vw( float_to_vm_q78( v_buf[i], sat_flag_ ), float_to_w_q114( w_buf[i], sat_flag_ ) );
            i_net_[i] = float_i_net_to_q8( i_net_buf[i], sat_flag_ );
            const uint16_t lf = unpack_soa_last_fire_tick( ft_[i] );
            const uint8_t phi = unpack_soa_weyl_phi( ft_[i] );
            const uint8_t pt_dec =
                static_cast<uint8_t>( apply_q24_decay( static_cast<int32_t>( unpack_soa_post_trace_q26( ft_[i] ) ), lut_.decay_post_q24 ) );
            ft_[i] = pack_soa_ft( lf, phi, pt_dec );
        }
        for ( const uint32_t idx : spk_buf )
        {
            spike_list_.push_back( idx );
            const uint8_t phi = unpack_soa_weyl_phi( ft_[idx] );
            const int32_t pt_next = static_cast<int32_t>( unpack_soa_post_trace_q26( ft_[idx] ) ) + kPostTraceSpikeQ26;
            const uint8_t pt_u8 = static_cast<uint8_t>( std::min<int32_t>( pt_next, 255 ) );
            ft_[idx] = pack_soa_ft( static_cast<uint16_t>( tick_ & 0xFFFFu ), phi, pt_u8 );
        }
    }

    bool AdexTier1SoaCore::step_single_neuron_event( const uint32_t neuron_idx, const uint16_t tick_u16,
                                                     bool& out_spiked ) noexcept
    {
        out_spiked = false;
        if ( !initialized_ || ( neuron_idx >= n_neurons_ ) )
        {
            return false;
        }
        const uint32_t ft_old = ft_[neuron_idx];
        const uint16_t last_ft = unpack_soa_last_fire_tick( ft_old );
        const uint8_t phi = unpack_soa_weyl_phi( ft_old );
        const uint8_t trace_old = unpack_soa_post_trace_q26( ft_old );
        uint32_t trace_next = static_cast<uint32_t>( apply_q24_decay( static_cast<int32_t>( trace_old ), lut_.decay_post_q24 ) );
        const int32_t i_ext = i_ext_q8_[neuron_idx];
        bool spiked = false;
        bool state_changed = false;
        bool i_nonzero = false;

#ifdef SNN_REF_FP32
        const float dec = ( ref_i_net_[neuron_idx] >= 0.0f ) ? std::exp( -lut_.dt_ms / 5.0f ) : std::exp( -lut_.dt_ms / 2.5f );
        ref_i_net_[neuron_idx] *= dec;
        const float v_old = ref_v_[neuron_idx];
        const float w_old = ref_w_[neuron_idx];
        const float i_ext_pa = static_cast<float>( i_ext ) * kSoaInvIScale;
        step_single_neuron_fp32( ref_v_[neuron_idx], ref_w_[neuron_idx], ref_i_net_[neuron_idx] + i_ext_pa, lut_.dt_ms, spiked );
        const uint32_t vw_old = vw_[neuron_idx];
        vw_[neuron_idx] =
            pack_soa_vw( float_to_vm_q78( ref_v_[neuron_idx], sat_flag_ ), float_to_w_q114( ref_w_[neuron_idx], sat_flag_ ) );
        i_net_[neuron_idx] = float_i_net_to_q8( ref_i_net_[neuron_idx], sat_flag_ );
        state_changed = ( vw_[neuron_idx] != vw_old ) || ( std::fabs( ref_v_[neuron_idx] - v_old ) > 3e-4f ) ||
                        ( std::fabs( ref_w_[neuron_idx] - w_old ) > 3e-3f );
        i_nonzero = ( std::fabs( ref_i_net_[neuron_idx] ) > 1e-6f );
#else
        const int32_t i_old = i_net_[neuron_idx];
        const uint32_t i_decay = ( i_old >= 0 ) ? lut_.decay_exc_q24 : lut_.decay_inh_q24;
        const int32_t i_next = apply_q24_decay( i_old, i_decay );
        i_net_[neuron_idx] = i_next;
        const int64_t i_tot_q8 = static_cast<int64_t>( i_next ) + static_cast<int64_t>( i_ext );
        const float i_total = static_cast<float>( i_tot_q8 ) * kSoaInvIScale;
        const uint32_t vw_old = vw_[neuron_idx];
        step_single_neuron_soa( vw_[neuron_idx], i_total, lut_.dt_ms, phi, enable_weyl_phase_, spiked, sat_flag_ );
        state_changed = ( vw_[neuron_idx] != vw_old );
        i_nonzero = ( i_next != 0 );
#endif

        uint16_t next_ft = last_ft;
        if ( spiked )
        {
            out_spiked = true;
            next_ft = tick_u16;
            trace_next = std::min<uint32_t>( trace_next + static_cast<uint32_t>( kPostTraceSpikeQ26 ), 255u );
        }
        ft_[neuron_idx] = pack_soa_ft( next_ft, phi, static_cast<uint8_t>( trace_next ) );
        return spiked || i_nonzero || ( i_ext != 0 ) || ( trace_next != 0u ) || state_changed;
    }

    void AdexTier1SoaCore::deliver_sparse_synapse( const uint32_t packed, std::vector<uint64_t>& next_active_bits,
                                                   std::vector<uint32_t>& next_active_queue ) noexcept
    {
        const uint32_t dst = packed & kAdexSynDstMask;
        if ( dst >= n_neurons_ )
        {
            return;
        }
        const uint32_t w_q = unpack_adex_weight_q( packed );
        const bool is_inh = ( ( packed >> kAdexSynInhShift ) != 0u );
#ifdef SNN_REF_FP32
        const float w_pa = static_cast<float>( w_q ) * kAdexInvQScale;
        ref_i_net_[dst] += is_inh ? -w_pa : w_pa;
        i_net_[dst] = float_i_net_to_q8( ref_i_net_[dst], sat_flag_ );
#else
        const int64_t delta_q8 = is_inh ? -static_cast<int64_t>( w_q << 1u ) : static_cast<int64_t>( w_q << 1u );
        i_net_[dst] = clamp_i_net_q8( static_cast<int64_t>( i_net_[dst] ) + delta_q8, sat_flag_ );
#endif
        const uint32_t word_idx = dst >> 6u;
        const uint64_t bit_mask = uint64_t { 1u } << ( dst & 63u );
        if ( ( word_idx < next_active_bits.size() ) && ( ( next_active_bits[word_idx] & bit_mask ) == 0uLL ) )
        {
            next_active_bits[word_idx] |= bit_mask;
            if ( next_active_queue.size() < next_active_queue.capacity() )
            {
                next_active_queue.push_back( dst );
            }
        }
    }

    void AdexTier1SoaCore::scatter_sparse_spikes( const std::vector<uint32_t>& spikes, const uint32_t spike_count,
                                                  const AdexTier1StepConfig& step_cfg,
                                                  std::vector<uint64_t>& next_active_bits,
                                                  std::vector<uint32_t>& next_active_queue ) noexcept
    {
        if ( !initialized_ || !step_cfg.recall_gate )
        {
            return;
        }
        const uint32_t count = std::min<uint32_t>( spike_count, static_cast<uint32_t>( spikes.size() ) );
        for ( uint32_t k = 0u; k < count; ++k )
        {
            const uint32_t src = spikes[k];
            if ( src >= n_neurons_ )
            {
                continue;
            }
            const uint32_t row_beg = csr_row_ptr_[src];
            const uint32_t row_end = csr_row_ptr_[src + 1u];
            for ( uint32_t e = row_beg; e < row_end; ++e )
            {
                deliver_sparse_synapse( csr_syn_packed_[e], next_active_bits, next_active_queue );
            }
        }
    }

    void AdexTier1SoaCore::advance_event_tick( const AdexTier1StepConfig& step_cfg,
                                               const std::vector<uint32_t>& spikes, const uint32_t spike_count ) noexcept
    {
        if ( !initialized_ )
        {
            return;
        }
        ++tick_;
        spike_list_.clear();
#ifdef SNN_REF_FP32
        ref_spike_list_.clear();
#endif
        const uint32_t count = std::min<uint32_t>( spike_count, static_cast<uint32_t>( spikes.size() ) );
        for ( uint32_t k = 0u; k < count; ++k )
        {
            if ( spike_list_.size() < spike_list_.capacity() )
            {
                spike_list_.push_back( spikes[k] );
            }
#ifdef SNN_REF_FP32
            if ( ref_spike_list_.size() < ref_spike_list_.capacity() )
            {
                ref_spike_list_.push_back( spikes[k] );
            }
#endif
        }
        if ( count > 0u )
        {
            elig_dirty_ = true;
        }
        if ( elig_dirty_ || step_cfg.write_gate )
        {
            apply_plasticity( step_cfg );
        }
    }

    float AdexTier1SoaCore::read_v_mv( const uint32_t neuron_idx ) const noexcept
    {
        if ( neuron_idx >= n_neurons_ )
        {
            return 0.0f;
        }
        return static_cast<float>( unpack_soa_v_q78( vw_[neuron_idx] ) ) * kSoaInvVmScale;
    }

    float AdexTier1SoaCore::read_w_pa( const uint32_t neuron_idx ) const noexcept
    {
        if ( neuron_idx >= n_neurons_ )
        {
            return 0.0f;
        }
        return static_cast<float>( unpack_soa_w_q114( vw_[neuron_idx] ) ) * kSoaInvWScale;
    }

    float AdexTier1SoaCore::read_elig( const uint32_t edge_idx ) const noexcept
    {
        if ( edge_idx >= n_edges_ )
        {
            return 0.0f;
        }
        return static_cast<float>( unpack_soa_elig_q114( se_[edge_idx] ) ) * kSoaInvEligScale;
    }

    float AdexTier1SoaCore::read_shadow_w_pa( const uint32_t edge_idx ) const noexcept
    {
        if ( edge_idx >= n_edges_ )
        {
            return 0.0f;
        }
        return static_cast<float>( unpack_soa_shadow_w_q87( se_[edge_idx] ) ) * kAdexInvQScale;
    }

    float AdexTier1SoaCore::read_oracle_v_mv( const uint32_t neuron_idx ) const noexcept
    {
        if ( neuron_idx >= oracle_v_.size() )
        {
            return 0.0f;
        }
        return oracle_v_[neuron_idx];
    }

    uint64_t AdexTier1SoaCore::oracle_memory_bytes() const noexcept
    {
        const uint64_t float_elems = static_cast<uint64_t>( oracle_v_.capacity() ) +
                                     static_cast<uint64_t>( oracle_w_.capacity() ) +
                                     static_cast<uint64_t>( oracle_i_net_.capacity() );
        const uint64_t spike_bytes =
            static_cast<uint64_t>( oracle_spike_list_.capacity() ) * sizeof( uint32_t );
        return ( float_elems * sizeof( float ) ) + spike_bytes;
    }
}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
